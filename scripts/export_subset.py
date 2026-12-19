"""Copy a random subset of LARD parquet files from lard_ges and lard_flsim out to plain JPEG files
plus one label table per split.

Usage:
  python export_subset.py --train-frac 0.3 --test-frac 0.15
  # Or pass custom source folders and destination:
  python export_subset.py data/lard_ges data/lard_flsim data/lard_subset --train-frac 0.3 --test-frac 0.15

Images are written exactly as stored (no re-encoding). Distances and heights are converted to meters.
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NM_TO_M, FT_TO_M = 1852.0, 0.3048  # unit conversion constants

KEEP = [
    "airport", "runway", "runway_in_cone", "scenario",
    "slant_distance", "along_track_distance", "height_above_runway",
    "lateral_path_angle", "vertical_path_angle", "yaw", "pitch", "roll",
    "watermark_height", "x_BL", "y_BL", "x_BR", "y_BR", "x_TR", "y_TR", "x_TL", "y_TL",
]

DEFAULT_SOURCES = [
    os.path.join("data", "lard_ges"),
    os.path.join("data", "lard_flsim"),
]
DEFAULT_DST = os.path.join("data", "lard_subset")


def parse_args():
    ap = argparse.ArgumentParser(description="Export subset from lard_ges and lard_flsim parquet files.")
    ap.add_argument(
        "paths",
        nargs="*",
        help="Optional: [src1 src2 ... dst]. Defaults to data/lard_ges, data/lard_flsim -> data/lard_subset.",
    )
    ap.add_argument("--sources", nargs="+", default=None, help="Explicit list of source directories.")
    ap.add_argument("--dst", default=None, help="Destination directory.")
    ap.add_argument("--train-frac", type=float, default=0.3)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.sources is not None and args.dst is not None:
        sources, dst = args.sources, args.dst
    elif len(args.paths) >= 2:
        *sources, dst = args.paths
    elif len(args.paths) == 0:
        sources, dst = DEFAULT_SOURCES, DEFAULT_DST
    else:
        ap.error("Pass at least one source folder and a destination folder, or omit positional args to use defaults.")

    return sources, dst, args


def infer_tag(src_dir: str) -> str:
    """Derive a clean prefix ('lard_ges' -> 'ges', 'lard_flsim' -> 'flsim') from folder name."""
    base = os.path.basename(os.path.normpath(src_dir)).lower()
    for known in ("flsim", "ges"):
        if known in base:
            return known
    return base or "dataset"


def main():
    sources, dst, args = parse_args()
    rng = np.random.default_rng(args.seed)

    for split, frac in (("train", args.train_frac), ("test", args.test_frac)):
        out_dir = os.path.join(dst, "images", split)
        os.makedirs(out_dir, exist_ok=True)

        rows, n_written = [], 0
        for src in sources:
            if not os.path.isdir(src):
                print(f"[{split}] Warning: source folder not found, skipping: {src}")
                continue

            tag = infer_tag(src)
            files = sorted(glob.glob(os.path.join(src, "**", f"{split}-*.parquet"), recursive=True))
            if not files:
                print(f"[{split}] No parquet files matching '{split}-*.parquet' in {src}")
                continue

            for f in files:
                pf = pq.ParquetFile(f)
                img_col = next(fld.name for fld in pf.schema_arrow if pa.types.is_struct(fld.type))
                stem = os.path.basename(f).split(".")[0]
                start = 0

                for batch in pf.iter_batches(batch_size=64):  # keep peak memory low
                    d = batch.to_pandas()
                    pick = np.flatnonzero(rng.random(len(d)) < frac)
                    for i in pick:
                        name = f"{tag}_{stem}_{start + i:04d}.jpg"
                        with open(os.path.join(out_dir, name), "wb") as fh:
                            fh.write(d.iloc[i][img_col]["bytes"])

                        rec = {k: d.iloc[i][k] for k in KEEP if k in d.columns}
                        rec["source"] = tag
                        rec["file"] = f"images/{split}/{name}"
                        rows.append(rec)

                    n_written += len(pick)
                    start += len(d)

                print(f"{split} ({tag}): {os.path.basename(f)} done, {n_written} images total so far")

        lab = pd.DataFrame(rows)
        if not lab.empty:
            if "along_track_distance" in lab.columns:
                lab["dist_m"] = lab["along_track_distance"].abs() * NM_TO_M
            if "slant_distance" in lab.columns:
                lab["slant_m"] = lab["slant_distance"] * NM_TO_M
            if "height_above_runway" in lab.columns:
                lab["height_m"] = lab["height_above_runway"] * FT_TO_M
        csv_path = os.path.join(dst, f"labels_{split}.csv")
        lab.to_csv(csv_path, index=False)
        print(f"{split}: wrote {len(lab)} rows to {csv_path}")


if __name__ == "__main__":
    main()