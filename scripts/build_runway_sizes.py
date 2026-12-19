"""Look up real runway length and width (meters) for every airport/runway pair in the labels,
using the public-domain OurAirports table.
Usage: python scripts/build_runway_sizes.py data/lard_ges/labels_only.csv data/runway_sizes.csv [runways.csv]
Without a third argument the table is downloaded from OurAirports (needs internet)."""
import re
import sys
import pandas as pd

URL = "https://davidmegginson.github.io/ourairports-data/runways.csv"
FT = 0.3048


def norm(name):
    """'8r' -> '08R', '26L' -> '26L'. Makes runway names comparable."""
    s = str(name).strip().upper()
    m = re.match(r"^(\d{1,2})([LRC]?)$", s)
    return f"{int(m.group(1)):02d}{m.group(2)}" if m else s


labels = pd.read_csv(sys.argv[1])
out_path = sys.argv[2]
rw = pd.read_csv(sys.argv[3] if len(sys.argv) > 3 else URL, low_memory=False)
rw["le_n"], rw["he_n"] = rw["le_ident"].map(norm), rw["he_ident"].map(norm)

rows = []
for ap, name in labels[["airport", "runway"]].drop_duplicates().itertuples(index=False):
    n = norm(name)
    r = rw[(rw["airport_ident"] == ap) & ((rw["le_n"] == n) | (rw["he_n"] == n))]
    if r.empty:
        rows.append(dict(airport=ap, runway=name))
        continue
    r = r.iloc[0]
    landing_on_le = r["le_n"] == n
    disp = r["le_displaced_threshold_ft"] if landing_on_le else r["he_displaced_threshold_ft"]
    disp = 0.0 if pd.isna(disp) else float(disp)
    rows.append(dict(airport=ap, runway=name, length_m=r["length_ft"] * FT, width_m=r["width_ft"] * FT,
                     displaced_m=disp * FT, length_eff_m=(r["length_ft"] - disp) * FT))

sizes = pd.DataFrame(rows)
sizes.to_csv(out_path, index=False)
found = sizes["length_m"].notna()
print(f"{found.sum()} of {len(sizes)} airport/runway pairs matched ({found.mean() * 100:.0f}%)")
print("unmatched examples:", sizes[~found][["airport", "runway"]].head(8).values.tolist())
print(sizes[found][["length_m", "width_m", "displaced_m"]].describe().round(1).to_string())
print("saved", out_path)