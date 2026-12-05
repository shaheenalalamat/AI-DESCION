"""
V2f / training: exp_v2e settings + A4C (apical 4-chamber) images as a new rejected kind

ONE change compared with exp_v2e: the invalid class gets a new kind "a4c" (CAMUS 4CH frames, built by
V2f_step1_build_a4c_data.py, split by patient). Everything else is identical:
MobileNetV3-Small (ImageNet weights), AdamW lr 1e-4, wd 1e-4, batch 16, BCE loss, seed 42, 5 epochs,
class-balanced sampler (half valid, half invalid per epoch), Gaussian noise augmentation on train
(prob 0.5, std in [0, 0.05]), best epoch = lowest class-balanced val loss, threshold = rule of Exp 3 on val.
The data is the same as exp_v2e (gate_dataset_v2 + gate_dataset_v2_ood + gate_dataset_v2_extra, TEST rows dropped when read)
plus the a4c folder(s) listed in A4C_DIRS (TEST rows dropped when read too).

The blur recipe is the one of exp_v2e, unchanged (Gaussian, PIL, on the 256x256 image, same as the sets of Exp 2), TRAIN echo frames only:
  - valid  : each train echo frame is blurred with prob BLUR_PROB_VALID, radius uniform in [0, ACCEPT_UP_TO]  -> label 1
  - invalid: REJECT_COPIES extra copies of every train echo frame, always blurred, radius uniform in [REJECT_FROM, REJECT_MAX] -> label 0
  - radius between ACCEPT_UP_TO and REJECT_FROM is not trained (no label)
  The val split stays clean and identical to exp_v2d, so the blur sets of the robustness check are not used to choose
  the epoch or the threshold. No val frame is used to make a blurred training image.

Written BEFORE running (decision rule), on val and on the robustness sets (V2e_step4_robustness.py):
  1. val at the chosen threshold: FP = 0 for every invalid kind (a4c included) and FN = 0 for echo
     (FP = 0 is true by construction of the threshold rule, the information is in the margin and in FN)
  2. robustness (V2e_step4_robustness.py with V2_DIR = exp_v2g): middle frames 31 of 31 accepted, blur r2 60 of 60 accepted, blur r5 60 of 60 accepted,
     blur r10, r15 and r25: 0 accepted, noise 0.03 and 0.05: FP = 0 and FN = 0
     (blur r7 and r8 have no label, only the number accepted is reported)
  If 1 or 2 fails, the result is reported as it is. The threshold is not changed afterwards. The test split is not read.

exp_v2e is not touched. Output goes to exp_v2g (exp_v2f is the other model, trained on the v2c base).
Run:  python V2g_step3_train_a4c_on_v2e.py            (real run)
      python V2g_step3_train_a4c_on_v2e.py --smoke    (1 epoch on ~100 images, only to check that the script runs)
Not re-runnable on purpose: if OUT_DIR/best.pth exists it stops (delete the folder to train again).
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from step2_model import INPUT_SIZE, MEAN, STD, build_model

# ----------------------------- CONFIG ---------------------------------------
OLD_DIR = Path("gate_dataset_v2")
OOD_DIR = Path("gate_dataset_v2_ood")
EXTRA_DIR = Path("gate_dataset_v2_extra")
A4C_DIRS = [Path("gate_dataset_v2_a4c")]   # one folder per A4C source (same manifest format as V2f_step1)
REQUIRED_KINDS = ("random_images", "other_medical", "fetal", "liver", "thyroid", "kidney", "a4c")
ACCEPT_UP_TO = 5       # echo blurred up to this radius = valid
REJECT_FROM = 10       # echo blurred from this radius = invalid
REJECT_MAX = 30        # upper end of the invalid radius range (Step 1 used 15-30)
BLUR_PROB_VALID = 0.5
REJECT_COPIES = 2      # blurred invalid copies per train echo frame (280 frames -> 560 images)
EPOCHS = 5
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42
NUM_WORKERS = 0
PRETRAINED = True
SMOKE = "--smoke" in sys.argv
OUT_DIR = Path("exp_v2g_smoke" if SMOKE else "exp_v2g")
MAX_NOISE = 0.05       # same as exp_v2e
NOISE_PROB = 0.5
# -----------------------------------------------------------------------------


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class GateDataset(Dataset):
    """blur=True: uses the column blur_mode ('valid' = random mild blur, 'reject' = always strong blur, '' = none)."""
    def __init__(self, df, noise_max=0.0, noise_prob=0.0, blur=False):
        self.paths = df["path"].tolist()
        self.y = df["label"].to_numpy(np.float32)
        self.mode = df["blur_mode"].tolist() if blur else [""] * len(df)
        self.resize, self.to_t, self.norm = T.Resize((INPUT_SIZE, INPUT_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)
        self.noise_max, self.noise_prob = noise_max, noise_prob

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        if self.mode[i] == "reject":
            im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(REJECT_FROM, REJECT_MAX)))
        elif self.mode[i] == "valid" and random.random() < BLUR_PROB_VALID:
            im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, ACCEPT_UP_TO)))
        x = self.to_t(self.resize(im))
        if self.noise_max > 0 and random.random() < self.noise_prob:
            x = x + torch.randn_like(x) * random.uniform(0, self.noise_max)
        return self.norm(x), torch.tensor([self.y[i]])


def load_manifests():
    old = pd.read_csv(OLD_DIR / "manifest.csv")
    ood = pd.read_csv(OOD_DIR / "manifest.csv")
    extra = pd.read_csv(EXTRA_DIR / "manifest_extra.csv")
    assert (extra.label == 0).all(), "the extra manifest must only have invalid images"
    a4c = []
    for root in A4C_DIRS:
        a = pd.read_csv(root / "manifest.csv")
        assert (a.label == 0).all() and (a.kind == "a4c").all(), f"{root}: the a4c manifest must only have invalid a4c images"
        a["path"] = [str(root / f) for f in a.file]
        a["source_file"] = "a4c/" + root.name + "/" + a.source_video.astype(str)     # one PATIENT in two splits is caught
        a4c.append(a)
    for d, root in ((old, OLD_DIR), (ood, OOD_DIR), (extra, EXTRA_DIR)):
        d["path"] = [str(root / f) for f in d.file]
    # the extra manifest has no source_file: use kind/source_id, so a fetal or liver PATIENT in two splits is caught too
    extra["source_file"] = extra.kind + "/" + extra.source_id.astype(str)
    m = pd.concat([old, ood, extra] + a4c, ignore_index=True)
    m["blur_mode"] = np.where((m.kind == "echo") & (m.label == 1), "valid", "")
    return m[m.split.isin(["train", "val"])].reset_index(drop=True)      # test rows are dropped here


def balanced_sampler(y):
    y = np.asarray(y)
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())
    g = torch.Generator().manual_seed(SEED)
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(y), replacement=True, generator=g)


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device)).cpu().numpy().ravel())
    return np.concatenate(out)


def balanced_loss(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(0.5 * l[y == 1].mean() + 0.5 * l[y == 0].mean())


def counts(p, y, thr):
    acc = p >= thr
    return dict(fp=int((acc & (y == 0)).sum()), fn=int((~acc & (y == 1)).sum()))


def exp3_threshold(p, y):
    """Rule of Exp 3: smallest FN with FP = 0, threshold in the middle of the allowed interval."""
    lo = float(p[y == 0].max())
    above = p[(y == 1) & (p > lo)]
    if len(above) == 0:
        return None
    hi = float(above.min())
    return dict(highest_invalid_prob=lo, lowest_valid_prob_above_it=hi, margin=hi - lo,
                chosen_threshold=round((lo + hi) / 2, 4), fn_min=int(((p <= lo) & (y == 1)).sum()))


def main():
    if (OUT_DIR / "best.pth").exists():
        print(f"{OUT_DIR / 'best.pth'} already exists: not training again. Delete {OUT_DIR}/ if you really want to retrain.")
        return
    seed_everything(SEED)
    # earlier scripts can leave autograd off in a Spyder console; training needs gradients
    torch.set_grad_enabled(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| smoke run" if SMOKE else "")

    m = load_manifests()
    assert "test" not in set(m.split), "a test row is in the data"
    if not SMOKE:
        missing = [k for k in REQUIRED_KINDS if k not in set(m.kind)]
        if missing:
            sys.exit(f"missing kinds in the manifests: {missing}. Build them first, "
                     f"or edit REQUIRED_KINDS if you really want to train without them.")
    tr, va = m[m.split == "train"].reset_index(drop=True), m[m.split == "val"].reset_index(drop=True)
    assert all(Path(p).exists() for p in m.path), "some image files of the manifests are missing on disk"
    assert set(tr.path).isdisjoint(set(va.path)), "same file in train and val"
    assert set(tr[tr.label == 1].source_video).isdisjoint(set(va[va.label == 1].source_video)), "LEAKAGE: a video is in train and val"
    assert tr.source_file.dropna().isin(set(va.source_file.dropna())).sum() == 0, "LEAKAGE: same source image or patient in train and val"
    if SMOKE:
        tr = pd.concat([g.sample(min(len(g), 32), random_state=SEED) for _, g in tr.groupby("label")], ignore_index=True)
        va = pd.concat([g.sample(min(len(g), 16), random_state=SEED) for _, g in va.groupby("label")], ignore_index=True)

    # blurred invalid copies of the TRAIN echo frames only (made after the leakage checks, never from val)
    echo_tr = tr[(tr.kind == "echo") & (tr.label == 1)]
    copies = pd.concat([echo_tr.assign(label=0, kind="echo_blur_reject", blur_mode="reject")] * REJECT_COPIES, ignore_index=True)
    assert set(copies.path).isdisjoint(set(va.path)), "LEAKAGE: a val frame is used for a blurred training image"
    tr = pd.concat([tr, copies], ignore_index=True)

    print("train:", len(tr), "| val:", len(va))
    print("train per kind:", tr.groupby("kind").size().to_dict())
    print("val per kind:  ", va.groupby("kind").size().to_dict())

    train_loader = DataLoader(GateDataset(tr, MAX_NOISE, NOISE_PROB, blur=True), batch_size=BATCH_SIZE,
                              sampler=balanced_sampler(tr.label), num_workers=NUM_WORKERS)
    val_loader = DataLoader(GateDataset(va), batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=NUM_WORKERS)
    yv = va.label.to_numpy(np.float32)

    model = build_model(pretrained=PRETRAINED).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    OUT_DIR.mkdir(exist_ok=True)
    epochs = 1 if SMOKE else EPOCHS
    history, best = [], float("inf")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        pv = predict(model, val_loader, device)
        vl = balanced_loss(pv, yv)
        c = counts(pv, yv, 0.5)
        history.append(dict(epoch=epoch, train_loss=total / n, val_balanced_loss=vl, val_fp_at_0_5=c["fp"], val_fn_at_0_5=c["fn"],
                            highest_invalid_prob=float(pv[yv == 0].max()), lowest_valid_prob=float(pv[yv == 1].min())))
        flag = ""
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_balanced_loss": vl, "input_size": 224},
                       OUT_DIR / "best.pth")
            flag = "  <- best"
        print(f"epoch {epoch}/{epochs} | train loss {total / n:.4f} | val balanced loss {vl:.4f} | at 0.5: FP {c['fp']} FN {c['fn']} | "
              f"highest invalid {history[-1]['highest_invalid_prob']:.4f} lowest valid {history[-1]['lowest_valid_prob']:.4f} | "
              f"{time.time() - t0:.0f}s{flag}")
    pd.DataFrame(history).to_csv(OUT_DIR / "history.csv", index=False)

    # val report with the best weights
    ck = torch.load(OUT_DIR / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    pv = predict(model, val_loader, device)
    va = va.copy()
    va["prob"] = pv
    va.drop(columns=["path"]).to_csv(OUT_DIR / "val_predictions.csv", index=False)
    rule = exp3_threshold(pv, yv)
    summary = {"smoke": SMOKE, "epochs": epochs, "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY, "seed": SEED,
               "sampler": "class balanced (half valid, half invalid per epoch)",
               "noise_augmentation": {"max_std": MAX_NOISE, "prob": NOISE_PROB, "applies_to": "all train images, val stays clean"},
               "blur_training": {"library": "PIL GaussianBlur on the 256x256 image", "accept_up_to": ACCEPT_UP_TO,
                                 "valid_prob": BLUR_PROB_VALID, "reject_from": REJECT_FROM, "reject_max": REJECT_MAX,
                                 "reject_copies": REJECT_COPIES, "source": "train echo frames only, val stays clean"},
               "change_vs_exp_v2e": "data only: a4c (CAMUS 4CH) added as a rejected kind",
               "a4c_dirs": [str(p) for p in A4C_DIRS],
               "best_epoch": ck["epoch"], "best_val_balanced_loss": ck["val_balanced_loss"],
               "train_per_kind": tr.groupby("kind").size().to_dict(), "val_per_kind": va.groupby("kind").size().to_dict(),
               "threshold_rule": rule, "torch": torch.__version__,
               "sha256": {"best_pth": sha256(OUT_DIR / "best.pth"), "old_manifest": sha256(OLD_DIR / "manifest.csv"),
                          "ood_manifest": sha256(OOD_DIR / "manifest.csv"),
                          "extra_manifest": sha256(EXTRA_DIR / "manifest_extra.csv"),
                          **{f"a4c_manifest_{i}": sha256(p / "manifest.csv") for i, p in enumerate(A4C_DIRS)}},
               "note": "test rows were never loaded; threshold and best epoch were chosen on val only"}
    print(f"\nBEST epoch {ck['epoch']} | val balanced loss {ck['val_balanced_loss']:.4f}")
    if rule is None:
        print("NO threshold: no valid val image has a probability above the highest invalid one. The gate does not separate on val.")
    else:
        thr = rule["chosen_threshold"]
        c = counts(pv, yv, thr)
        summary["at_chosen_threshold"] = c
        print(f"threshold (rule of Exp 3): {thr} | highest invalid {rule['highest_invalid_prob']:.4f} | "
              f"lowest valid above it {rule['lowest_valid_prob_above_it']:.4f} | margin {rule['margin']:.4f}")
        print(f"at {thr}: FP {c['fp']} (invalid accepted), FN {c['fn']} (valid rejected, minimum possible {rule['fn_min']})")
        print("\nval, per kind at the chosen threshold (invalid kinds: accepted; echo: rejected):")
        per_kind = {}
        for kind, g in va.groupby("kind"):
            acc = int((g.prob >= thr).sum())
            per_kind[kind] = {"n": int(len(g)), ("rejected" if kind == "echo" else "accepted"): (len(g) - acc if kind == "echo" else acc)}
            print(f"  {kind:14s} n={len(g):4d}  " + (f"rejected {len(g) - acc}" if kind == "echo" else f"accepted {acc}"))
        summary["val_per_kind_at_chosen_threshold"] = per_kind
        fetal = va[va.kind == "fetal"]
        if len(fetal):
            per_plane = {pl: int((g.prob >= thr).sum()) for pl, g in fetal.groupby("detail")}
            summary["val_fetal_accepted_per_plane"] = per_plane
            print("val fetal, accepted per plane:", per_plane)
    json.dump(summary, open(OUT_DIR / "v2_summary.json", "w"), indent=2)
    print(f"\nOK: saved best.pth, history.csv, val_predictions.csv, v2_summary.json in {OUT_DIR}/ (the test split was not used)")


if __name__ == "__main__":
    main()
