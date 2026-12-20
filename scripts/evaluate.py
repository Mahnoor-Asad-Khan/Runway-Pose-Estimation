"""Evaluate the trained SegFormer end to end (mask -> corners -> pose) by distance, next to the best case where PnP gets
the perfect labelled corners. Run from the repo root:
  python scripts/evaluate.py --root data/subset --labels data/lard_subset/labels_test.csv --sizes data/runway_sizes.csv --model runs/seg_b0/best --in-odd-only
Optional: --degrade fog:2   (uses src/augment/degrade.py: degrade(img_rgb_uint8, kind, severity) -> img_rgb_uint8)"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
import pandas as pd

from src.geometry.camera import intrinsics_from_fov
from src.geometry.corners import mask_to_corners
from src.geometry.pnp import runway_corners_3d, solve_pose

OFF = 256                                  # fixed central 512x512 crop: no label is used to find the runway
BINS = [0, 1000, 2000, 3000, 4000, 6000, 9000]
K = intrinsics_from_fov(1024, 1024, 60)
FILE_COL_CANDIDATES = ("file", "image", "filename", "file_name", "path", "img_path", "relative_path")


def resolve_file_col(df):
    for col in FILE_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(f"Could not find an image column in CSV. Available: {list(df.columns)}")


def _clean_runway(val):
    if pd.isna(val):
        return ""
    s = str(val).strip().upper()
    if s.endswith(".0"):
        s = s[:-2]
    s = re.split(r"[-/]", s)[0].strip()
    m = re.fullmatch(r"0*(\d+)([LRC]?)", s)
    return f"{int(m.group(1))}{m.group(2)}" if m else s


def _normalize_keys(df, cols=("airport", "runway")):
    out = df.copy()
    if "airport" in out.columns:
        out["airport"] = out["airport"].astype(str).str.strip().str.upper()
    if "runway" in out.columns:
        out["runway"] = out["runway"].map(_clean_runway)
    return out


def evaluate(df, masks, length_col="length_m"):
    """One table row per image: corner error, and pose error from labelled corners (_t) and from predicted corners (_p)."""
    df = df.reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("evaluate() received an empty DataFrame.")

    rec, est_t, est_p = [], [], []
    for r, m in zip(df.itertuples(index=False), masks):
        px_t = np.array([[r.x_BL, r.y_BL], [r.x_BR, r.y_BR], [r.x_TR, r.y_TR], [r.x_TL, r.y_TL]], dtype=float)
        obj = runway_corners_3d(getattr(r, length_col), r.width_m)
        out_t = solve_pose(obj, px_t, K)
        c = None if m is None else mask_to_corners(m)
        px_p = None if c is None else c + OFF
        out_p = None if px_p is None else solve_pose(obj, px_p, K)
        est_t.append(None if out_t is None else out_t[2])
        est_p.append(None if out_p is None else out_p[2])
        rec.append(dict(dist=r.dist_m, found=px_p is not None,
                        corner_err=float(np.linalg.norm(px_p - px_t, axis=1).mean()) if px_p is not None else np.nan))
    res = pd.DataFrame(rec)
    lat = (df["dist_m"] * np.tan(np.radians(df["lateral_path_angle"]))).to_numpy()
    diffs = [abs(e[1] - lat[i]) for i, e in enumerate(est_t) if e is not None]
    if diffs:
        sign = min((+1, -1), key=lambda s: np.median([abs(e[1] - s * lat[i]) for i, e in enumerate(est_t) if e is not None]))
    else:
        sign = +1
    for tag, est in (("t", est_t), ("p", est_p)):
        err = np.full((len(df), 3), np.nan)
        for i, e in enumerate(est):
            if e is not None:
                err[i] = np.abs(e - np.array([-df["dist_m"].iloc[i], sign * lat[i], df["height_m"].iloc[i]]))
        res[f"along_{tag}"], res[f"lat_{tag}"], res[f"h_{tag}"] = err[:, 0], err[:, 1], err[:, 2]
    return res, sign


def summarize(res):
    res = res.copy()
    res["bin"] = pd.cut(res["dist"], BINS)
    groups = [(f"{int(b.left)}-{int(b.right)}", g) for b, g in res.groupby("bin", observed=True)] + [("all", res)]
    rows = []
    for name, g in groups:
        ok = g[g["found"]]
        rows.append({"dist_m": name, "n": len(g), "found_%": round(100 * g["found"].mean(), 1),
                     "corner_px_med": ok["corner_err"].median(), "corner_px_p90": ok["corner_err"].quantile(0.9),
                     "range_labelled_med": g["along_t"].median(), "range_pred_med": ok["along_p"].median(),
                     "range_pred_p90": ok["along_p"].quantile(0.9), "lateral_pred_med": ok["lat_p"].median(),
                     "height_pred_med": ok["h_p"].median()})
    return pd.DataFrame(rows).round(1)


def make_predictor(model_dir, root, degrade):
    import torch
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation
    from src.data.dataset import MEAN, STD
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(device).eval()

    def predict_all(df, batch=16):
        file_col = resolve_file_col(df)
        masks = []
        for s in range(0, len(df), batch):
            imgs = []
            for f in df[file_col].iloc[s:s + batch]:
                img_path = os.path.join(root, str(f))
                bgr = cv2.imread(img_path)
                if bgr is None:
                    raise FileNotFoundError(f"Could not read image: {img_path}")
                img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[OFF:OFF + 512, OFF:OFF + 512]
                if degrade:
                    img = degrade(img)
                imgs.append(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
            x = torch.from_numpy(np.stack(imgs)).to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=(512, 512), mode="bilinear", align_corners=False)
            masks += list(logits.argmax(1).cpu().numpy().astype(np.uint8))
            print(f"  predicted {len(masks)}/{len(df)}", flush=True)
        return masks
    return predict_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--sizes", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--length-col", default="length_m")
    ap.add_argument("--in-odd-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="evaluate a random sample of this many images (0 = all)")
    ap.add_argument("--degrade", default="", help="e.g. fog:2")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    labels = _normalize_keys(pd.read_csv(args.labels))
    sizes = _normalize_keys(pd.read_csv(args.sizes)).drop_duplicates(subset=["airport", "runway"])
    df = labels.merge(sizes, on=["airport", "runway"], how="left")
    if args.in_odd_only and "runway_in_cone" in df.columns:
        df = df[df["runway_in_cone"] == "IN_ODD"]

    matched = df[args.length_col].notna() & df["width_m"].notna()
    print(f"loaded {len(labels)} label rows; matched sizes for {matched.sum()} rows")
    df = df[matched]

    if len(df) == 0:
        fallback_len = sizes[args.length_col].median()
        fallback_w = sizes["width_m"].median()
        print(f"warning: 0 exact airport/runway matches; falling back to median runway size ({fallback_len:.1f}m x {fallback_w:.1f}m)")
        df = labels.copy()
        if args.in_odd_only and "runway_in_cone" in df.columns:
            df = df[df["runway_in_cone"] == "IN_ODD"]
        df[args.length_col] = fallback_len
        df["width_m"] = fallback_w

    inside = ((df[["x_BL", "x_BR", "x_TR", "x_TL", "y_BL", "y_BR", "y_TR", "y_TL"]] >= OFF) &
              (df[["x_BL", "x_BR", "x_TR", "x_TL", "y_BL", "y_BR", "y_TR", "y_TL"]] < OFF + 512)).all(axis=1)
    print(f"{len(df)} images with a runway size; {(~inside).sum()} have a corner outside the central crop (kept, counted as misses)")
    if args.limit and len(df) > args.limit:
        df = df.sample(n=args.limit, random_state=0)
    df = df.reset_index(drop=True)

    degrade = None
    if args.degrade:
        from src.augment.degrade import degrade as _d
        kind, sev = args.degrade.split(":")
        degrade = lambda img: _d(img, kind, int(sev))
    masks = make_predictor(args.model, args.root, degrade)(df)

    res, sign = evaluate(df, masks, args.length_col)
    tbl = summarize(res)
    print(f"\nlateral sign used: {sign:+d}\n")
    print(tbl.to_string(index=False))
    os.makedirs(args.out, exist_ok=True)
    tbl.to_csv(os.path.join(args.out, f"{args.tag}_table.csv"), index=False)
    res.to_csv(os.path.join(args.out, f"{args.tag}_rows.csv"), index=False)

    noise = tbl[tbl["dist_m"] != "all"].copy()                      # corner noise by distance, used by kalman_study.py
    noise["dist_lo"] = noise["dist_m"].str.split("-").str[0].astype(float)
    noise["dist_hi"] = noise["dist_m"].str.split("-").str[1].astype(float)
    noise["sigma_px"] = noise["corner_px_med"] / 1.1774            # median of a 2D error = 1.1774 * sigma per axis
    noise[["dist_lo", "dist_hi", "corner_px_med", "sigma_px"]].to_csv(os.path.join(args.out, f"{args.tag}_corner_noise.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = tbl[tbl["dist_m"] != "all"]
        plt.figure(figsize=(7, 4))
        plt.plot(t["dist_m"], t["range_labelled_med"], "o-", label="perfect labelled corners")
        plt.plot(t["dist_m"], t["range_pred_med"], "o-", label="corners from SegFormer")
        plt.xlabel("distance to runway (m)"); plt.ylabel("median range error (m)"); plt.yscale("log"); plt.legend(); plt.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(args.out, f"{args.tag}_range_error.png"), dpi=150)
        print("saved chart to", os.path.join(args.out, f"{args.tag}_range_error.png"))
    except ImportError:
        print("(matplotlib not installed, skipped the chart: pip install matplotlib)")


if __name__ == "__main__":
    main()