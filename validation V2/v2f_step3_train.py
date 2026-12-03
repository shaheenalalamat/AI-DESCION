"""
V2f / step 3: training of the gate with A4C (CAMUS 4CH) as an extra invalid kind

Same as v2_step3b (noise augmentation) plus:
  - data = gate_dataset_v2 + gate_dataset_v2_ood + gate_dataset_v2_a4c   (TEST rows of all three are dropped when the manifests are read)
  - sampler: half of every epoch is valid echo, the other half is split EQUALLY between the invalid kinds
    (black, white, noise, blur, random_images, other_medical, a4c), so the small a4c set (140 train images) is not drowned
  - best epoch = lowest val loss where echo counts 50% and every invalid kind counts 50% / n_kinds (same weights as the sampler)
  - light brightness/contrast jitter on ALL train images (both classes, so it says nothing about the class), then noise
  - val report per kind, with the 95% upper bound (Wilson) of the share of a4c accepted
  - threshold = rule of Exp 3 on val (middle of [highest invalid prob, lowest valid prob above it])

Written BEFORE running (decision rule, nothing is changed after seeing results):
  1. val at the chosen threshold: FP = 0 for every invalid kind including a4c
  2. v2f_step2_before.py logic on the new model: a4c accepted = 0 (val/test of CAMUS), and robustness (step 4) as for exp_v2b:
     middle frames 31/31 accepted, blur r15/r25 0 accepted, noise 0.03/0.05 FP = 0 and FN = 0
  The test split is not read. The a4c val set has only 30 images (15 patients): FP = 0 there is weak evidence
  (upper bound ~11%), and the threshold margin depends on it. Check an external A4C source before trusting the gate.

Needs step2_model.py, gate_dataset_v2, gate_dataset_v2_ood, gate_dataset_v2_a4c in the same folder.
Run:  python v2f_step3_train.py            (real run)
      python v2f_step3_train.py --smoke    (1 epoch on a small subset, only to check that the script runs)
Not re-runnable on purpose: if OUT_DIR/best.pth exists it stops (delete the folder to train again).
"""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from step2_model import INPUT_SIZE, MEAN, STD, build_model

# ----------------------------- CONFIG ---------------------------------------
OLD_DIR = Path("gate_dataset_v2")
OOD_DIR = Path("gate_dataset_v2_ood")
A4C_DIR = Path("gate_dataset_v2_a4c")
EXPECTED_INVALID_KINDS = {"black", "white", "noise", "blur", "random_images", "other_medical", "a4c"}
EPOCHS = 5
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42
NUM_WORKERS = 0
PRETRAINED = True
SMOKE = "--smoke" in sys.argv
OUT_DIR = Path("exp_v2f_smoke" if SMOKE else "exp_v2f")
MAX_NOISE = 0.08       # same as v2_step3b
NOISE_PROB = 0.5
CONTRAST = (0.8, 1.2)  # brightness/contrast jitter on all train images; set JITTER_PROB = 0 to switch it off
BRIGHT_MAX = 0.08
JITTER_PROB = 0.5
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
    def __init__(self, df, train=False):
        self.paths = df["path"].tolist()
        self.y = df["label"].to_numpy(np.float32)
        self.resize, self.to_t, self.norm = T.Resize((INPUT_SIZE, INPUT_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.to_t(self.resize(im.convert("RGB")))
        if self.train:
            if JITTER_PROB > 0 and random.random() < JITTER_PROB:
                c, b = random.uniform(*CONTRAST), random.uniform(-BRIGHT_MAX, BRIGHT_MAX)
                x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
            if MAX_NOISE > 0 and random.random() < NOISE_PROB:
                x = x + torch.randn_like(x) * random.uniform(0, MAX_NOISE)
        return self.norm(x), torch.tensor([self.y[i]])


def load_manifests():
    parts = []
    for d in (OLD_DIR, OOD_DIR, A4C_DIR):
        m = pd.read_csv(d / "manifest.csv")
        m["path"] = [str(d / f) for f in m.file]
        m["frame_idx"] = m["frame_idx"].astype(str)          # a4c has "ED"/"ES", the others numbers
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    return m[m.split.isin(["train", "val"])].reset_index(drop=True)      # test rows are dropped here


def kind_weights(kinds, y):
    """Per-sample weights: 50% total on valid, 50% split equally between the invalid kinds present."""
    kinds, y = np.asarray(kinds), np.asarray(y)
    inv_kinds = sorted(set(kinds[y == 0]))
    w = np.zeros(len(y), dtype=np.float64)
    w[y == 1] = 0.5 / (y == 1).sum()
    for k in inv_kinds:
        sel = (kinds == k) & (y == 0)
        w[sel] = 0.5 / len(inv_kinds) / sel.sum()
    return w


def make_sampler(kinds, y):
    g = torch.Generator().manual_seed(SEED)
    return WeightedRandomSampler(torch.tensor(kind_weights(kinds, y), dtype=torch.double), num_samples=len(y),
                                 replacement=True, generator=g)


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device)).cpu().numpy().ravel())
    return np.concatenate(out)


def balanced_loss(p, y, kinds):
    """Echo counts 0.5, every invalid kind counts 0.5 / n_invalid_kinds (same weights as the sampler)."""
    p, y, kinds = np.clip(p, 1e-7, 1 - 1e-7), np.asarray(y), np.asarray(kinds)
    l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    inv_kinds = sorted(set(kinds[y == 0]))
    tot = 0.5 * l[y == 1].mean()
    for k in inv_kinds:
        tot += 0.5 / len(inv_kinds) * l[(kinds == k) & (y == 0)].mean()
    return float(tot)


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


def wilson_upper(k, n, z=1.96):
    """95% upper bound of the proportion k/n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return min(1.0, c + h)


def main():
    if (OUT_DIR / "best.pth").exists():
        print(f"{OUT_DIR / 'best.pth'} already exists: not training again. Delete {OUT_DIR}/ if you really want to retrain.")
        return
    torch.set_grad_enabled(True)    # V2f_step2_before / step4 scripts switch autograd off globally; a shared Spyder console keeps that
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| smoke run" if SMOKE else "")

    m = load_manifests()
    assert "test" not in set(m.split), "a test row is in the data"
    if not SMOKE:
        inv = set(m[m.label == 0].kind)
        if inv != EXPECTED_INVALID_KINDS:
            sys.exit(f"invalid kinds found {sorted(inv)} differ from the expected {sorted(EXPECTED_INVALID_KINDS)}")
    tr, va = m[m.split == "train"].reset_index(drop=True), m[m.split == "val"].reset_index(drop=True)
    assert set(tr.path).isdisjoint(set(va.path)), "same file in train and val"
    assert set(tr[tr.label == 1].source_video).isdisjoint(set(va[va.label == 1].source_video)), "LEAKAGE: an echo video is in train and val"
    assert set(tr[tr.kind == "a4c"].source_video).isdisjoint(set(va[va.kind == "a4c"].source_video)), "LEAKAGE: a CAMUS patient is in train and val"
    assert tr.source_file.dropna().isin(set(va.source_file.dropna())).sum() == 0, "LEAKAGE: same source image in train and val"
    if SMOKE:
        tr = pd.concat([g.sample(min(len(g), 12), random_state=SEED) for _, g in tr.groupby("kind")], ignore_index=True)
        va = pd.concat([g.sample(min(len(g), 6), random_state=SEED) for _, g in va.groupby("kind")], ignore_index=True)
    print("train:", len(tr), "| val:", len(va))
    print("train per kind:", tr.groupby("kind").size().to_dict())
    print("val per kind:  ", va.groupby("kind").size().to_dict())

    ktr = tr.kind.to_numpy()
    train_loader = DataLoader(GateDataset(tr, train=True), batch_size=BATCH_SIZE, sampler=make_sampler(ktr, tr.label.to_numpy()),
                              num_workers=NUM_WORKERS)
    val_loader = DataLoader(GateDataset(va), batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=NUM_WORKERS)
    yv, kv = va.label.to_numpy(np.float32), va.kind.to_numpy()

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
        vl = balanced_loss(pv, yv, kv)
        c = counts(pv, yv, 0.5)
        a4c_max = float(pv[kv == "a4c"].max()) if (kv == "a4c").any() else float("nan")
        history.append(dict(epoch=epoch, train_loss=total / n, val_balanced_loss=vl, val_fp_at_0_5=c["fp"], val_fn_at_0_5=c["fn"],
                            highest_invalid_prob=float(pv[yv == 0].max()), highest_a4c_prob=a4c_max,
                            lowest_valid_prob=float(pv[yv == 1].min())))
        flag = ""
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_balanced_loss": vl, "input_size": 224},
                       OUT_DIR / "best.pth")
            flag = "  <- best"
        print(f"epoch {epoch}/{epochs} | train loss {total / n:.4f} | val balanced loss {vl:.4f} | at 0.5: FP {c['fp']} FN {c['fn']} | "
              f"highest invalid {history[-1]['highest_invalid_prob']:.4f} (a4c {a4c_max:.4f}) lowest valid {history[-1]['lowest_valid_prob']:.4f} | "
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
               "sampler": "half valid, half split equally between the invalid kinds",
               "noise_augmentation": {"max_std": MAX_NOISE, "prob": NOISE_PROB},
               "jitter_augmentation": {"contrast": list(CONTRAST), "brightness_max": BRIGHT_MAX, "prob": JITTER_PROB, "applies_to": "all train images"},
               "best_epoch": ck["epoch"], "best_val_balanced_loss": ck["val_balanced_loss"],
               "train_per_kind": tr.groupby("kind").size().to_dict(), "val_per_kind": va.groupby("kind").size().to_dict(),
               "threshold_rule": rule, "torch": torch.__version__,
               "sha256": {"best_pth": sha256(OUT_DIR / "best.pth"), "old_manifest": sha256(OLD_DIR / "manifest.csv"),
                          "ood_manifest": sha256(OOD_DIR / "manifest.csv"), "a4c_manifest": sha256(A4C_DIR / "manifest.csv")},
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
        worst = va[va.label == 0].sort_values("prob", ascending=False).iloc[0]
        print(f"the highest invalid prob comes from kind '{worst.kind}' ({worst.file})")
        print("\nval, per kind at the chosen threshold (invalid kinds: accepted; echo: rejected):")
        per_kind = {}
        for kind, g in va.groupby("kind"):
            acc = int((g.prob >= thr).sum())
            if kind == "echo":
                print(f"  {kind:14s} n={len(g):4d}  rejected {len(g) - acc}")
                per_kind[kind] = dict(n=len(g), rejected=len(g) - acc)
            else:
                print(f"  {kind:14s} n={len(g):4d}  accepted {acc}")
                per_kind[kind] = dict(n=len(g), accepted=acc)
        summary["val_per_kind_at_chosen_threshold"] = per_kind
        a = va[va.kind == "a4c"]
        if len(a):
            k = int((a.prob >= thr).sum())
            ub = wilson_upper(k, len(a))
            summary["a4c_val_accepted"] = dict(k=k, n=len(a), upper95=round(ub, 4))
            print(f"\na4c val: {k} of {len(a)} accepted -> 95% upper bound of the accepted share {100 * ub:.1f}%")
            print(f"WARNING: the a4c part of this threshold rests on {len(a)} images from {a.source_video.nunique()} patients; "
                  f"CAMUS is a single source, so check an external A4C set before trusting it.")
    json.dump(summary, open(OUT_DIR / "v2_summary.json", "w"), indent=2)
    print(f"\nOK: saved best.pth, history.csv, val_predictions.csv, v2_summary.json in {OUT_DIR}/ (the test split was not used)")


if __name__ == "__main__":
    main()