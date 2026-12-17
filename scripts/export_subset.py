"""Copy a random subset of the LARD parquet files out to plain JPEG files plus one small label table per split.
Usage: python export_subset.py data/lard_ges data/ges_subset --train-frac 0.3 --test-frac 0.15
Images are written exactly as stored (no re-encoding). Distances and heights are converted to meters."""
import argparse, glob, os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NM_TO_M, FT_TO_M = 1852.0, 0.3048          # the unit guess confirmed by check_labels.py

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--train-frac", type=float, default=0.3)
ap.add_argument("--test-frac", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

KEEP = ["airport", "runway", "runway_in_cone", "scenario", "slant_distance", "along_track_distance", "height_above_runway",
        "lateral_path_angle", "vertical_path_angle", "yaw", "pitch", "roll", "watermark_height",
        "x_BL", "y_BL", "x_BR", "y_BR", "x_TR", "y_TR", "x_TL", "y_TL"]

for split, frac in (("train", args.train_frac), ("test", args.test_frac)):
    files = sorted(glob.glob(os.path.join(args.src, "**", f"{split}-*.parquet"), recursive=True))
    out_dir = os.path.join(args.dst, "images", split)
    os.makedirs(out_dir, exist_ok=True)
    rows, n_written = [], 0
    for f in files:
        pf = pq.ParquetFile(f)
        img_col = next(fld.name for fld in pf.schema_arrow if pa.types.is_struct(fld.type))
        start = 0
        for batch in pf.iter_batches(batch_size=64):           # 64 rows at a time keeps memory small
            d = batch.to_pandas()
            pick = np.flatnonzero(rng.random(len(d)) < frac)
            for i in pick:
                name = f"{os.path.basename(f).split('.')[0]}_{start + i:04d}.jpg"
                with open(os.path.join(out_dir, name), "wb") as fh:
                    fh.write(d.iloc[i][img_col]["bytes"])
                rec = {k: d.iloc[i][k] for k in KEEP if k in d.columns}
                rec["file"] = f"images/{split}/{name}"
                rows.append(rec)
            n_written += len(pick)
            start += len(d)
        print(f"{split}: {os.path.basename(f)} done, {n_written} images so far")
    lab = pd.DataFrame(rows)
    lab["dist_m"] = lab["along_track_distance"].abs() * NM_TO_M
    lab["slant_m"] = lab["slant_distance"] * NM_TO_M
    lab["height_m"] = lab["height_above_runway"] * FT_TO_M
    lab.to_csv(os.path.join(args.dst, f"labels_{split}.csv"), index=False)
    print(f"{split}: wrote {len(lab)} rows to labels_{split}.csv")