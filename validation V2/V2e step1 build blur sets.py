"""
V2e / step 1: extra blur sets for the robustness check (radius 7, 8, 10). No torch here.

Same recipe as Exp 2 (Step3_exp2a_build_sets.py): the 60 real val echo frames of gate_dataset_v2,
Gaussian blur (PIL) on the 256x256 image, saved as png. Only the VAL split is used, the test split is not touched.

  blur_r10 : expected invalid (REJECT_FROM = 10, agreed with Shaheen: accept up to radius 5, reject from radius 10)
  blur_r7, blur_r8 : the zone between 5 and 10, no expected label, only the number accepted is reported

The sets of Exp 2 (exp2/sets) are not touched. Output goes to exp2/sets_extra.
Re-run safe: if exp2/sets_extra already exists it only compares and prints OK or CHANGED.
"""
import hashlib
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFilter

# ----------------------------- CONFIG ---------------------------------------
DATASET_DIR = Path("gate_dataset_v2")
OUT_DIR = Path("exp2/sets_extra")
BLUR_RADII = (7, 8, 10)
REJECT_FROM = 10           # radius >= this is expected invalid
# -----------------------------------------------------------------------------


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(out_dir, val_valid):
    rows = []
    for r in BLUR_RADII:
        for _, row in val_valid.iterrows():
            with Image.open(DATASET_DIR / row.file) as im:
                out = im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=r))
            rel = Path(f"blur_r{r}") / Path(row.file).name
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            out.save(out_dir / rel)
            rows.append(dict(file=rel.as_posix(), set=f"blur_r{r}", expected=0 if r >= REJECT_FROM else -1,
                             source_video=row.source_video, frame_idx=row.frame_idx, param=r))
    return pd.DataFrame(rows)


def main():
    m = pd.read_csv(DATASET_DIR / "manifest.csv")
    val_valid = m[(m.split == "val") & (m.label == 1)].reset_index(drop=True)
    print(f"val: {len(val_valid)} real echo frames from {val_valid.source_video.nunique()} videos")

    if OUT_DIR.exists():
        tmp = OUT_DIR.parent / "_check_extra_blur"
        shutil.rmtree(tmp, ignore_errors=True)
        new = build(tmp, val_valid)
        old = pd.read_csv(OUT_DIR / "exp2_sets_extra_manifest.csv")
        same = new.astype(str).equals(old.astype(str))
        if same:
            same = all(sha256(tmp / f) == sha256(OUT_DIR / f) for f in new.file)
        shutil.rmtree(tmp, ignore_errors=True)
        print("OK: same sets as before" if same else "CHANGED: rebuilt sets differ from the saved ones (nothing overwritten)")
        return

    df = build(OUT_DIR, val_valid)
    df.to_csv(OUT_DIR / "exp2_sets_extra_manifest.csv", index=False)
    print("\nimages per set:")
    print(df.groupby("set").size().to_string())
    assert (df.groupby("set").size() == len(val_valid)).all()
    print(f"\nOK: saved in {OUT_DIR}/ (manifest: exp2_sets_extra_manifest.csv)")


if __name__ == "__main__":
    main()
