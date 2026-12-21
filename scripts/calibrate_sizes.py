"""Estimate ONE scale factor for the runway sizes, using perfect labelled corners from the TRAIN labels (no model involved).
Why: with perfect corners, PnP's distance should match the dataset's distance. If it is off by the same percentage at every
distance, the runway sizes (or the camera's focal length) are off by that percentage, and PnP scales every answer by it (Lesson 4).
Usage (from the repo root):
  python scripts/calibrate_sizes.py --labels data/lard_subset/labels_train.csv --sizes data/runway_sizes.csv --out data/runway_sizes_cal.csv"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from src.geometry.camera import intrinsics_from_fov
from src.geometry.pnp import runway_corners_3d, solve_pose

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--sizes", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=800)
args = ap.parse_args()

K = intrinsics_from_fov(1024, 1024, 60)
sz = pd.read_csv(args.sizes)
df = pd.read_csv(args.labels).merge(sz, on=["airport", "runway"], how="left")
df = df[(df["runway_in_cone"] == "IN_ODD") & df["length_m"].notna() & df["width_m"].notna() & (df["dist_m"] < 4000)]
df = df.sample(n=min(args.n, len(df)), random_state=0).reset_index(drop=True)

rows = []
for r in df.itertuples(index=False):
    px = np.array([[r.x_BL, r.y_BL], [r.x_BR, r.y_BR], [r.x_TR, r.y_TR], [r.x_TL, r.y_TL]], dtype=float)
    out = solve_pose(runway_corners_3d(r.length_m, r.width_m), px, K)
    if out is not None:
        C = out[2]
        rows.append(dict(dist=r.dist_m, range_ratio=-C[0] / r.dist_m, height_ratio=C[2] / r.height_m))
res = pd.DataFrame(rows)
res["bin"] = pd.cut(res["dist"], [0, 1000, 2000, 3000, 4000])
print("estimated / true, with perfect corners and the current runway sizes (1.00 = perfect):")
print(res.groupby("bin", observed=True).agg(n=("dist", "size"), range_med=("range_ratio", "median"),
      range_q25=("range_ratio", lambda s: s.quantile(.25)), range_q75=("range_ratio", lambda s: s.quantile(.75)),
      height_med=("height_ratio", "median")).round(3).to_string())
s = 1.0 / res["range_ratio"].median()
print(f"\nOne scale factor for all runway sizes: {s:.3f}")
print(f"After scaling, the median range error with perfect corners would be about {np.median(np.abs(res['range_ratio'] * s - 1) * res['dist']):.0f} m")
print("If the medians above are about the same at every distance, a single scale factor explains the bias (good sign).")
for c in ["length_m", "width_m", "length_eff_m", "displaced_m"]:
    sz[c] = sz[c] * s
sz.to_csv(args.out, index=False)
print("saved", args.out)