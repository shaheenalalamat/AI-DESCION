"""
V2 / build the extra rejected-class data (fetal, liver, thyroid, kidney). No torch here.

All images are label 0 (must be rejected by the gate), saved as 256x256 RGB png like Step 1.
Splits (seed 42, 70/15/15):
  fetal   : split by PATIENT (Patient_num from the csv), then a Plane-balanced sample per split
  liver   : split by PATIENT (55 patients x 10 images in the .mat)
  thyroid : by image (no patient information in the dataset)
  kidney  : by image (no patient information; Roboflow README says no augmentation was applied)
Outputs under OUT_DIR: {train,val,test}/<kind>/*.png, manifest_extra.csv, build_report.json
Re-run safe: if OUT_DIR exists it rebuilds in a temp folder and only prints OK or CHANGED.
"""
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
from PIL import Image

# ----------------------------- CONFIG ---------------------------------------
FETAL_DIR = Path("FETAL_PLANES_ZENODO")      # has Images/ and FETAL_PLANES_DB_data.csv (searched in all subfolders)
LIVER_MAT = None                              # path of the .mat; None = search for *liver*.mat under "."
THYROID_DIR = Path("TGN dataset")
KIDNEY_DIR = Path("Ultrasound Normal KIdney Image.v1i.coco")
OUT_DIR = Path("gate_dataset_v2_extra")
TARGET = {"fetal": 1000, "kidney": 1000}      # liver (550) and thyroid (100) use everything
SPLIT = (0.70, 0.15, 0.15)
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


def counts(total):
    c = [int(total * r) for r in SPLIT]
    c[0] += total - sum(c)
    return dict(zip(SPLITS, c))


def save(rgb_or_gray, path):
    a = np.asarray(rgb_or_gray)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    a = cv2.resize(a, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def load_rgb(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def split_groups(ids, rng):
    """Assign whole groups (patients) to splits, as close to 70/15/15 of the groups as possible."""
    ids = sorted(ids)
    rng.shuffle(ids)
    c = counts(len(ids))
    out, i = {}, 0
    for s in SPLITS:
        for g in ids[i:i + c[s]]:
            out[g] = s
        i += c[s]
    return out


def build_fetal(out, rng):
    csvs = list(FETAL_DIR.rglob("FETAL_PLANES_DB_data.csv"))
    if not csvs:
        sys.exit(f"FETAL_PLANES_DB_data.csv not found under {FETAL_DIR}")
    d = pd.read_csv(csvs[0], sep=";")
    d.columns = [c.strip() for c in d.columns]
    imgs = {p.stem: p for p in FETAL_DIR.rglob("*.png")}
    d = d[d.Image_name.isin(imgs)].reset_index(drop=True)
    if d.empty:
        sys.exit("no fetal image of the csv was found on disk")
    pat = split_groups(d.Patient_num.unique().tolist(), rng)
    d["split"] = d.Patient_num.map(pat)
    rows = []
    for s in SPLITS:
        g = d[d.split == s]
        n = counts(TARGET["fetal"])[s]
        planes = sorted(g.Plane.unique())
        per = n // len(planes)
        pick = []
        for pl in planes:                      # equal share per plane, leftover filled from the rest
            names = sorted(g[g.Plane == pl].Image_name)
            rng.shuffle(names)
            pick += names[:per]
        rest = sorted(set(g.Image_name) - set(pick))
        rng.shuffle(rest)
        pick += rest[:max(0, n - len(pick))]
        for name in sorted(pick):
            r = g[g.Image_name == name].iloc[0]
            rel = Path(s) / "fetal" / f"{name}.png"
            save(load_rgb(imgs[name]), out / rel)
            rows.append(dict(file=rel.as_posix(), label=0, split=s, kind="fetal", source_id=f"patient{r.Patient_num}",
                             detail=r.Plane))
    return rows


def build_liver(out, rng):
    mats = [Path(LIVER_MAT)] if LIVER_MAT else list(Path(".").rglob("*liver*.mat"))
    if not mats:
        sys.exit("liver .mat not found (set LIVER_MAT)")
    data = sio.loadmat(str(mats[0]))["data"][0]
    ids = [int(data[i]["id"].item()) for i in range(len(data))]
    pat = split_groups(ids, rng)
    rows = []
    for i in range(len(data)):
        pid, ims = ids[i], data[i]["images"]
        for j in range(ims.shape[0]):
            s = pat[pid]
            rel = Path(s) / "liver" / f"liver_p{pid}_{j}.png"
            save(ims[j], out / rel)
            rows.append(dict(file=rel.as_posix(), label=0, split=s, kind="liver", source_id=f"patient{pid}", detail=""))
    return rows


def build_by_image(kind, files, target, out, rng):
    files = sorted(files, key=lambda p: p.name)
    rng.shuffle(files)
    files = files[:target] if target else files
    c, rows, i = counts(len(files)), [], 0
    for s in SPLITS:
        for f in files[i:i + c[s]]:
            rel = Path(s) / kind / f"{kind}_{f.stem}.png"
            save(load_rgb(f), out / rel)
            rows.append(dict(file=rel.as_posix(), label=0, split=s, kind=kind, source_id=f.stem, detail=""))
        i += c[s]
    return rows


def build(out):
    rng = random.Random(SEED)
    rows = build_fetal(out, rng) + build_liver(out, rng)
    tg = sorted(THYROID_DIR.rglob("*.jpg"))
    kd = sorted(KIDNEY_DIR.rglob("*.jpg"))
    if not tg or not kd:
        sys.exit("thyroid or kidney images not found")
    rows += build_by_image("thyroid", tg, 0, out, rng)
    rows += build_by_image("kidney", kd, TARGET["kidney"], out, rng)
    return pd.DataFrame(rows)


def check(df):
    for kind in ("fetal", "liver"):
        g = df[df.kind == kind]
        sets = {s: set(g[g.split == s].source_id) for s in SPLITS}
        for a in SPLITS:
            for b in SPLITS:
                if a < b:
                    assert not sets[a] & sets[b], f"LEAKAGE: a {kind} patient is in {a} and {b}"
    assert not df.file.duplicated().any(), "duplicate file names"
    assert (df.label == 0).all()


def main():
    if OUT_DIR.exists():
        tmp = OUT_DIR.parent / "_check_extra"
        shutil.rmtree(tmp, ignore_errors=True)
        new = build(tmp)
        check(new)
        old = pd.read_csv(OUT_DIR / "manifest_extra.csv")
        same = new.fillna("").astype(str).equals(old.fillna("").astype(str)) and \
            all(sha256(tmp / f) == sha256(OUT_DIR / f) for f in new.file)
        shutil.rmtree(tmp, ignore_errors=True)
        print("OK: same data as before" if same else "CHANGED: rebuilt data differs from the saved one (nothing overwritten)")
        return
    df = build(OUT_DIR)
    check(df)
    df.to_csv(OUT_DIR / "manifest_extra.csv", index=False)
    table = df.groupby(["kind", "split"]).size().unstack(fill_value=0)[list(SPLITS)]
    pat = {k: {s: int(df[(df.kind == k) & (df.split == s)].source_id.nunique()) for s in SPLITS} for k in ("fetal", "liver")}
    (OUT_DIR / "build_report.json").write_text(json.dumps(
        dict(seed=SEED, images=table.to_dict(orient="index"), patients=pat, target=TARGET), indent=2))
    print("images per kind/split:\n", table.to_string())
    print("patients per split:", pat)
    print("fetal planes per split:\n", df[df.kind == "fetal"].groupby(["split", "detail"]).size().unstack(fill_value=0).to_string())
    print(f"\nOK: saved in {OUT_DIR}/ (manifest_extra.csv, build_report.json). No patient is in two splits.")


if __name__ == "__main__":
    main()