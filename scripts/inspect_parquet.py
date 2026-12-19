"""Inspect LARD v2 parquet files without loading the images.
Usage: python inspect_parquet.py data/lard_ges
Writes labels_only.csv (everything except the image bytes) and a few corner-check pictures."""
import glob, os, sys
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/lard_flsim"
files = sorted(glob.glob(os.path.join(ROOT, "**", "*.parquet"), recursive=True))
if not files:
    sys.exit("No .parquet files under " + ROOT)

print(len(files), "parquet files")
for f in files:
    md = pq.ParquetFile(f).metadata
    print(f"  {os.path.relpath(f, ROOT)}  {os.path.getsize(f) / 1e6:.0f} MB  {md.num_rows} rows")

pf = pq.ParquetFile(files[0])
print("\nSchema (every column and its type):")
print(pf.schema_arrow)
img_col = next((fld.name for fld in pf.schema_arrow if pa.types.is_struct(fld.type)), None)
label_cols = [n for n in pf.schema_arrow.names if n != img_col]
print("image column:", img_col)

parts = []
for f in files:
    d = pq.read_table(f, columns=label_cols).to_pandas()
    d["_file"] = os.path.relpath(f, ROOT)
    parts.append(d)
df = pd.concat(parts, ignore_index=True)
df.to_csv(os.path.join(ROOT, "labels_only.csv"), index=False)
print("\nTotal rows:", len(df), "| saved labels to", os.path.join(ROOT, "labels_only.csv"))

def col(*keys):
    return next((n for n in df.columns if all(k in n.lower() for k in keys)), None)

print("\nExample row:")
print(df.iloc[0].to_string())

# --- split clues: which airports live in which file
ap = col("airport")
print("\nAirports per file (the official split is by airport, so look for file-name hints like train/test):")
for fname, g in df.groupby("_file"):
    print(f"  {fname}: {g[ap].nunique()} airports, e.g. {sorted(g[ap].unique())[:5]}")
by_name = {}
for fname, g in df.groupby("_file"):
    for tag in ("train", "test", "val"):
        if tag in os.path.basename(fname).lower():
            by_name.setdefault(tag, set()).update(g[ap].unique())
if len(by_name) > 1:
    tags = sorted(by_name)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            print(f"  airports shared by {tags[i]} and {tags[j]}:", sorted(by_name[tags[i]] & by_name[tags[j]]) or "none (good)")

# --- how many runways, flags
rw, cone = col("runway"), col("cone") or col("odd")
if rw: print("\nrunway column:", rw, "| distinct (airport, runway) pairs:", df[[ap, rw]].drop_duplicates().shape[0])
if cone: print(cone, "values:", df[cone].value_counts().to_dict())

# --- ranges of the key numbers
num_keys = [c for c in df.columns if any(w in c.lower() for w in ["dist", "angle", "yaw", "pitch", "roll", "above", "time"]) and pd.api.types.is_numeric_dtype(df[c])]
print("\nRanges:")
print(df[num_keys].agg(["min", "max"]).round(2).to_string())

# --- do the pose columns agree with each other? (decides how we convert them to meters)
S, A, H, LA, VA = col("slant"), col("along"), col("height", "runway") or col("above"), col("lateral"), col("vertical")
if all([S, A, H, LA, VA]):
    a, h, s = df[A].abs(), df[H], df[S]
    lat = a * np.tan(np.radians(df[LA]))
    print("\nConsistency checks (median relative or absolute difference):")
    print("  slant vs sqrt(along^2 + height^2):               ", (abs(s - np.sqrt(a**2 + h**2)) / s).median().round(4))
    print("  slant vs sqrt(along^2 + lateral^2 + height^2):   ", (abs(s - np.sqrt(a**2 + lat**2 + h**2)) / s).median().round(4), " (lateral = along * tan(lateral angle))")
    print("  height vs (along + 305) * tan(vertical angle), m:", abs(h - (a + 305) * np.tan(np.radians(df[VA].abs()))).median().round(2))
    print("  height vs along * tan(vertical angle), m:        ", abs(h - a * np.tan(np.radians(df[VA].abs()))).median().round(2))
else:
    print("\nCould not find all of slant/along/height/lateral/vertical columns:", S, A, H, LA, VA)

# --- corner columns and a visual check
corners = {}
for c in ["BL", "BR", "TR", "TL"]:
    xs = [n for n in df.columns if c.lower() in n.lower() and "x" in n.lower().replace(c.lower(), "")]
    ys = [n for n in df.columns if c.lower() in n.lower() and "y" in n.lower().replace(c.lower(), "")]
    if xs and ys:
        corners[c] = (xs[0], ys[0])
print("\nCorner columns found (x, y):", corners)

if corners and img_col:
    os.makedirs("results", exist_ok=True)
    batch = next(pf.iter_batches(batch_size=4)).to_pandas()
    for n, (_, row) in enumerate(batch.iterrows()):
        img = cv2.imdecode(np.frombuffer(row[img_col]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        for k, (name, (cx, cy)) in enumerate(corners.items(), start=1):
            p = (int(round(row[cx])), int(round(row[cy])))
            cv2.circle(img, p, 6, (0, 0, 255), 2)
            cv2.putText(img, f"{name}", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out = f"results/corner_check_{n}.png"
        cv2.imwrite(out, img)
        print("wrote", out, "| shape", img.shape)