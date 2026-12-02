import os
from pathlib import Path

print("working folder:", os.getcwd())
needed = [
    "EXP-M-001_split_reproduced.csv",
    "FinalCleanMeasurements.csv",
    "resized_frames",
    "EXP-M-001_checkpoint/best_deeplabv3_exp_m_001.pth",
    "EXP-M-001_checkpoint/EXP-M-001_checkpoint.json",
]
for n in needed:
    p = Path(n)
    if p.exists():
        print("OK      ", n)
    else:
        print("MISSING ", n)
        for q in Path.home().rglob(p.name):
            print("          found at:", q)

