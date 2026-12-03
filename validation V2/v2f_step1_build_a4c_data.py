"""
V2f / Step 1: builds the A4C images (invalid kind "a4c", label 0) from CAMUS.

- source: camus_raw/patientXXXX/patientXXXX_4CH_ED.nii.gz and _4CH_ES.nii.gz (2 frames per patient)
- split is done on PATIENTS (70/15/15), never on frames, so no patient appears in two splits
- every frame: transpose (apex up), scale to 0-255, 3 gray channels, resize 256x256 (INTER_AREA)
- with 500 patients: 350/75/75 patients -> 700/150/150 images, same as the other V2 kinds

Outputs (gate_dataset_v2_a4c):
    {train,val,test}/a4c/*.png
    manifest.csv       file, label, split, kind, source_video, frame_idx, source_file   (same columns as the ood manifest)
    sanity_{split}.png look at them with your eyes
    build_report.json

Re-run safe: if the output folder exists it only rebuilds in a temp folder and prints OK or CHANGED.
Cite for any use of CAMUS: Leclerc et al., IEEE TMI 2019, doi 10.1109/TMI.2019.2900516
"""
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

# ----------------------------- CONFIG ---------------------------------------
CAMUS_DIR = Path(r"C:\Users\rahma\OneDrive\Desktop\validation\val2017\Resources")
OUT_DIR = Path("gate_dataset_v2_a4c")
VIEW = "4CH"
PHASES = ("ED", "ES")
SPLIT = (0.70, 0.15, 0.15)     # train / val / test, by patient
IMG_SIZE = 256
SEED = 42
# -----------------------------------------------------------------------------

SPLITS = ("train", "val", "test")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_counts(total, ratios):
    c = [int(total * r) for r in ratios]
    c[0] += total - sum(c)
    return dict(zip(SPLITS, c))


def load_frame(path):
    a = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    a = np.squeeze(a)
    assert a.ndim == 2, f"{path.name}: expected one 2D frame, got shape {a.shape}"
    g = np.clip(a.T, 0, 255).astype(np.uint8)          # transpose: apex at the top
    g = cv2.resize(g, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.stack([g, g, g], axis=-1)


def build(out_dir, patients):
    rng = random.Random(SEED)
    order = patients[:]
    rng.shuffle(order)
    cnt, cur, rows = split_counts(len(order), SPLIT), 0, []
    for s in SPLITS:
        for p in order[cur:cur + cnt[s]]:
            for ph in PHASES:
                f = CAMUS_DIR / p / f"{p}_{VIEW}_{ph}.nii.gz"
                rel = Path(s) / "a4c" / f"{p}_{VIEW}_{ph}.png"
                (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(load_frame(f)).save(out_dir / rel)
                rows.append(dict(file=rel.as_posix(), label=0, split=s, kind="a4c",
                                 source_video=p, frame_idx=ph, source_file=f.name))
        cur += cnt[s]
    return pd.DataFrame(rows)


def sanity_grid(df, split, out_dir, n=24, cols=8):
    sub = df[df.split == split]
    sub = sub.sample(min(n, len(sub)), random_state=SEED)
    rows = math.ceil(len(sub) / cols)
    canvas = Image.new("RGB", (cols * 128, rows * 128 + 24), (30, 30, 30))
    ImageDraw.Draw(canvas).text((6, 6), f"{split} / a4c (n={len(sub)})", fill=(255, 255, 255))
    for i, f in enumerate(sub.file):
        canvas.paste(Image.open(out_dir / f).resize((128, 128)), ((i % cols) * 128, 24 + (i // cols) * 128))
    canvas.save(out_dir / f"sanity_{split}.png")


def main():
    if abs(sum(SPLIT) - 1) > 1e-9:
        sys.exit("SPLIT must sum to 1")
    if not CAMUS_DIR.is_dir():
        sys.exit(f"CAMUS_DIR not found: {CAMUS_DIR}")
    patients = sorted(p.name for p in CAMUS_DIR.glob("patient*") if p.is_dir())
    ok = [p for p in patients
          if all((CAMUS_DIR / p / f"{p}_{VIEW}_{ph}.nii.gz").exists() for ph in PHASES)]
    print(f"patient folders: {len(patients)} | with {VIEW} {'+'.join(PHASES)}: {len(ok)}")
    if len(ok) < 20:
        sys.exit("too few patients, download the dataset first (camus_download.py)")
    if len(ok) < 500:
        print(f"WARNING: only {len(ok)} of 500 patients, the dataset will be smaller than 1000 images")

    if OUT_DIR.exists():
        tmp = OUT_DIR.parent / "_check_a4c"
        shutil.rmtree(tmp, ignore_errors=True)
        new = build(tmp, ok)
        old = pd.read_csv(OUT_DIR / "manifest.csv")
        same = new.astype(str).equals(old.astype(str)) and \
            all(sha256(tmp / f) == sha256(OUT_DIR / f) for f in new.file)
        shutil.rmtree(tmp, ignore_errors=True)
        print("OK: same dataset as before" if same else "CHANGED: rebuilt data differs from the saved one (nothing overwritten)")
        return

    df = build(OUT_DIR, ok)
    df.to_csv(OUT_DIR / "manifest.csv", index=False)
    for s in SPLITS:
        sanity_grid(df, s, OUT_DIR)

    sets = {s: set(df[df.split == s].source_video) for s in SPLITS}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    counts = df.groupby("split").size().to_dict()
    report = {"seed": SEED, "patients": {s: len(sets[s]) for s in SPLITS}, "images": counts,
              "patient_overlap_between_splits": overlap, "duplicate_filenames": int(df.file.duplicated().sum()),
              "citation": "Leclerc et al., IEEE TMI 38(9):2198-2210, 2019, doi 10.1109/TMI.2019.2900516"}
    (OUT_DIR / "build_report.json").write_text(json.dumps(report, indent=2))

    print("\nimages per split:", counts)
    print("patients per split:", report["patients"])
    print("patient overlap between splits (must be 0):", overlap)
    assert all(v == 0 for v in overlap.values()), "LEAKAGE: a patient is in two splits"
    assert report["duplicate_filenames"] == 0
    assert len(df) == 2 * len(ok)
    print(f"\nOK: saved in {OUT_DIR}/. Open sanity_train.png, sanity_val.png, sanity_test.png and check by eye.")


if __name__ == "__main__":
    main()
