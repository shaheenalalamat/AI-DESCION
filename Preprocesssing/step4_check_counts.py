import sys
import hashlib
import numpy as np
import pandas as pd

CSV_PATH = "ResizedMeasurements.csv"
OUT_PATH = "EXP-M-001_split_reproduced.csv"

df = pd.read_csv(CSV_PATH)
need = ["HashedFileName", "Calc", "CalcValue"]
missing = [c for c in need if c not in df.columns]
if missing:
    print("missing columns:", missing)
    print("csv columns:", list(df.columns))
    sys.exit(1)

try:
    wide = df.pivot(index="HashedFileName", columns="Calc", values="CalcValue").reset_index()
except ValueError as e:
    print("pivot failed, his code would fail on this csv too:", e)
    sys.exit(1)

np.random.seed(42)
mask = np.random.rand(len(wide))
conditions = [mask < 0.87, (mask >= 0.87) & (mask < 0.97)]
wide["split"] = np.select(conditions, ["train", "val"], default="test")

print("videos:", len(wide))
print("counts:", wide["split"].value_counts().to_dict())
ids = ",".join(sorted(wide["HashedFileName"].astype(str)))
print("fingerprint of the video list:", hashlib.sha256(ids.encode()).hexdigest()[:12])

wide[["HashedFileName", "split"]].to_csv(OUT_PATH, index=False)
print("saved ->", OUT_PATH)

if "split" in df.columns:
    hers = df.drop_duplicates("HashedFileName").set_index("HashedFileName")["split"].astype(str).str.lower()
    mine = wide.set_index("HashedFileName")["split"]
    print("\nrows = your split column, columns = his generated split")
    print(pd.crosstab(hers.reindex(mine.index), mine))

