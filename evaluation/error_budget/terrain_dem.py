#!/usr/bin/env python3
"""
Height above ground of every published frame, from the flight's own elevation model.

The corrected camera pose (published pose + `<id>_correction.json`) is placed over the digital elevation model that
the renderer uses for the flight (`<id>_dem.glb` with `<id>_dem.json`), and the height above ground is the camera
height minus the terrain height at the nadir point. This is the height the projection itself works with: the pose
correction and the elevation model belong together, so the result does not depend on the vertical datum of either.

Appends the column agl_dem to <data>/agl/<id>_agl.csv (written by terrain.py). The elevation models of flights over
the same site are identical and are rasterised once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common as C   # noqa: E402
import frame_dem_animation as fa   # noqa: E402

NODATA = -1000.0


def dem_grid(glb: Path, meta: dict, cache: Path) -> np.ndarray:
    """Terrain height in the local frame of the model on the raster of `<id>_dem.json` (rows north to south)."""
    key = hashlib.md5(f"{glb.stat().st_size}:{json.dumps(meta, sort_keys=True)}".encode()).hexdigest()[:16]
    dest = cache / f"{key}.npy"
    if dest.exists():
        return np.load(dest)
    import trimesh
    v = np.asarray(trimesh.load(glb, force="mesh", process=False, skip_materials=True).vertices, dtype=float)
    t, o = meta["transform"], meta["origin"]
    col = np.rint((v[:, 0] + o[0] - t[2]) / t[0] - 0.5).astype(int)
    row = np.rint((v[:, 1] + o[1] - t[5]) / t[4] - 0.5).astype(int)
    # the vertices lie on the raster up to a constant sub-pixel shift; align the index range to the raster
    col -= col.min(); row -= row.min()
    g = np.full((row.max() + 1, col.max() + 1), np.nan)
    z = np.where(v[:, 2] < NODATA, np.nan, v[:, 2])
    g[row, col] = z
    np.save(dest, g)
    return g


def sample(g: np.ndarray, meta: dict, x_local: np.ndarray, y_local: np.ndarray, v_xy0: tuple) -> np.ndarray:
    """Bilinear terrain height at local positions; v_xy0 = local (x, y) of grid cell (row 0, col 0)."""
    t = meta["transform"]
    c = (x_local - v_xy0[0]) / t[0]
    r = (y_local - v_xy0[1]) / t[4]
    c0 = np.floor(c).astype(int); r0 = np.floor(r).astype(int)
    ok = (c0 >= 0) & (r0 >= 0) & (c0 < g.shape[1] - 1) & (r0 < g.shape[0] - 1)
    out = np.full(len(c), np.nan)
    c0, r0, fc, fr = c0[ok], r0[ok], (c - np.floor(c))[ok], (r - np.floor(r))[ok]
    out[ok] = (g[r0, c0] * (1 - fc) * (1 - fr) + g[r0, c0 + 1] * fc * (1 - fr)
               + g[r0 + 1, c0] * (1 - fc) * fr + g[r0 + 1, c0 + 1] * fc * fr)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("/home/user/data"))
    ap.add_argument("--dems", type=Path, required=True, help="directory with <id>_dem.glb and <id>_dem.json")
    ap.add_argument("--flights", nargs="*", default=None)
    args = ap.parse_args()
    out = args.data / "agl"
    cache = out / "dem_local"
    cache.mkdir(parents=True, exist_ok=True)
    from pyproj import Transformer
    import trimesh
    for fl in C.flights(args.data, args.flights):
        dest = out / f"{fl.fid}_agl.csv"
        glb, mj = args.dems / f"{fl.fid}_dem.glb", args.dems / f"{fl.fid}_dem.json"
        if not dest.exists() or not glb.exists() or not mj.exists():
            print(f"flight {fl.fid}: skipped (no height table or no elevation model)", flush=True)
            continue
        rows = list(csv.DictReader(open(dest)))
        if rows and "agl_dem" in rows[0]:
            continue
        try:
            meta = json.load(open(mj))
            g = dem_grid(glb, meta, cache)
            t, o = meta["transform"], meta["origin"]
            # local position of grid cell (0, 0): the model's vertices start at the raster's first cell centre
            xy0_file = cache / (hashlib.md5(f"{glb.stat().st_size}:{json.dumps(meta, sort_keys=True)}".encode()).hexdigest()[:16] + "_xy0.json")
            if xy0_file.exists():
                xy0 = tuple(json.load(open(xy0_file)))
            else:
                v = np.asarray(trimesh.load(glb, force="mesh", process=False, skip_materials=True).vertices, dtype=float)
                xy0 = (float(v[:, 0].min()), float(v[:, 1].max()))
                json.dump(xy0, open(xy0_file, "w"))
            poses = C.load_poses(fl)
            j = json.load(open(fl.path("matched_poses.json")))
            img = j["images"]
            corr = fl.path("correction.json")
            t_corr, _ = fa.load_corrections(corr, poses["n"]) if corr.exists() else (np.zeros((poses["n"], 3)), None)
            # horizontal position from the geographic coordinates, which every pose carries, in the model's frame;
            # the vertical coordinate of local poses is relative to the model's origin
            tr = Transformer.from_crs("EPSG:4326", meta.get("crs", "EPSG:32633"), always_xy=True)
            e, n = tr.transform(poses["lng"], poses["lat"])
            x, y = np.asarray(e) - o[0], np.asarray(n) - o[1]
            if img and "location" in img[0]:
                z = np.array([e_["location"][2] for e_ in img], dtype=float)
            else:
                z = poses["alt"] - o[2]
            x = x + t_corr[:, 0]; y = y + t_corr[:, 1]; z = z + t_corr[:, 2]
            ground = sample(g, meta, x, y, xy0)
            agl = z - ground
            with open(dest, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["agl_dem"])
                wr.writeheader()
                for r, vv in zip(rows, agl):
                    r["agl_dem"] = round(float(vv), 2) if np.isfinite(vv) else ""
                    wr.writerow(r)
            print(f"flight {fl.fid}: {poses['n']} frames, height over the flight's DEM median {np.nanmedian(agl):.1f} m "
                  f"(p5 {np.nanpercentile(agl, 5):.1f}, p95 {np.nanpercentile(agl, 95):.1f}), {np.isnan(agl).mean() * 100:.0f} % outside", flush=True)
        except Exception as exc:   # noqa: BLE001
            print(f"flight {fl.fid}: failed: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
