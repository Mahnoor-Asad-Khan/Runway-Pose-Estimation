import numpy as np
import pandas as pd


# ---------- single-frame metrics ----------

def mask_iou(pred, gt):
    """Intersection-over-union of two binary masks (1.0 = perfect)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else np.logical_and(pred, gt).sum() / union


def corner_error_px(px_est, px_true):
    """Mean distance in pixels between matching corners (both 4x2, same order)."""
    return float(np.linalg.norm(np.asarray(px_est) - np.asarray(px_true), axis=1).mean())


def rotation_error_deg(R_est, R_true):
    """Angle (degrees) of the rotation that takes the estimated attitude to the true one."""
    cos = (np.trace(R_est.T @ R_true) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def make_record(C_true, C_est=None, R_true=None, R_est=None, px_true=None, px_est=None):
    """One row of results for one frame. Pass C_est=None if the pipeline failed
    (no corners found / PnP failed): the row is kept and counted as a failure.
    Errors are est - true in the runway frame: [along-track, lateral, height]."""
    C_true = np.asarray(C_true, dtype=np.float64)
    rec = {"dist": -C_true[0], "ok": C_est is not None,
           "err_along": np.nan, "err_lat": np.nan, "err_h": np.nan,
           "err_3d": np.nan, "rot_err_deg": np.nan, "corner_err_px": np.nan}
    if C_est is not None:
        e = np.asarray(C_est, dtype=np.float64) - C_true
        rec.update(err_along=e[0], err_lat=e[1], err_h=e[2], err_3d=np.linalg.norm(e))
        if R_true is not None and R_est is not None:
            rec["rot_err_deg"] = rotation_error_deg(R_est, R_true)
        if px_true is not None and px_est is not None:
            rec["corner_err_px"] = corner_error_px(px_est, px_true)
    return rec


# ---------- summaries over many frames ----------

def summarize_by_distance(records, bins=(0, 1000, 2000, 3000, 4000, 6000)):
    """Table of errors per distance bin. Failures count against 'ok %', never silently dropped.
    Uses median and 90th percentile (PnP can be wildly off now and then,
    which makes means and RMSE misleading)."""
    df = pd.DataFrame(records)
    df["bin"] = pd.cut(df["dist"], bins=list(bins))
    rows = []
    for b, g in df.groupby("bin", observed=True):
        ok = g[g["ok"]]
        row = {"dist_m": f"{int(b.left)}-{int(b.right)}", "n": len(g),
               "ok_%": round(100 * g["ok"].mean(), 1)}
        for name, col in [("along", "err_along"), ("lat", "err_lat"), ("height", "err_h")]:
            a = ok[col].abs()
            row[f"{name}_med"] = round(a.median(), 1)
            row[f"{name}_p90"] = round(a.quantile(0.9), 1)
        row["rot_med_deg"] = round(ok["rot_err_deg"].median(), 2)
        rows.append(row)
    return pd.DataFrame(rows)