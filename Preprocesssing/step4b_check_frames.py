import sys
from pathlib import Path
import pandas as pd

SPLIT_CSV = "EXP-M-001_split_reproduced.csv"
FRAMES_DIR = r"resized_frames"
OUT_PATH = "EXP-M-001_missing_frames.csv"

frames = Path(FRAMES_DIR)
if not frames.is_dir():
    print("frames folder not found:", frames.resolve())
    sys.exit(1)

df = pd.read_csv(SPLIT_CSV)
for c in ("HashedFileName", "split"):
    if c not in df.columns:
        print("missing column:", c, "| columns:", list(df.columns))
        sys.exit(1)

df["exists"] = [(frames / f"{v}.png").exists() for v in df["HashedFileName"]]

print("per split (found / total):")
for s, g in df.groupby("split"):
    print(f"  {s}: {int(g['exists'].sum())} / {len(g)}")

missing = df[~df["exists"]]
print("missing frames in total:", len(missing))
if len(missing):
    print(missing.head(10).to_string(index=False))
    missing.to_csv(OUT_PATH, index=False)
    print("saved ->", OUT_PATH)
