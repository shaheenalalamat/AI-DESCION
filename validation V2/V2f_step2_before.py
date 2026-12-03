"""
V2f / step 2: "before" measurement of exp_v2e on the A4C images (CAMUS 4CH, kind a4c).

- images: gate_dataset_v2_a4c (all label 0, so every accepted image is a false positive)
- model: exp_v2e/best.pth (checked against exp_v2e/v2_summary.json), built with step2_model.build_model
- threshold: the one chosen in training (exp_v2e/v2_summary.json, Exp 3 rule); 0.5 reported for reference
- same preprocessing as training (make_eval_transform). Nothing is trained or tuned here.

Needs torch, torchvision and step2_model.py in the same folder.
Re-run safe: if v2f_before/ already has the results it only compares and prints OK or CHANGED.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ----------------------------- CONFIG ---------------------------------------
EXTRA_DIR = Path("gate_dataset_v2_a4c")      # kept the name EXTRA_DIR so the rest of the script is the one of V2b
MODEL_DIR = Path("exp_v2e")
REFERENCE = (0.5,)
OUT_DIR = Path("v2f_before")
BATCH = 32
# -----------------------------------------------------------------------------


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_checkpoint():
    found = sorted(MODEL_DIR.glob("*.pth"))
    if len(found) != 1:
        sys.exit(f"expected exactly one .pth in {MODEL_DIR}/, found: {[p.name for p in found]}")
    rec = json.load(open(MODEL_DIR / "v2_summary.json"))["sha256"]["best_pth"]
    assert sha256(found[0]) == rec, f"{found[0]} is not the checkpoint recorded in v2_summary.json"
    return found[0]


THRESHOLD = json.load(open(MODEL_DIR / "v2_summary.json"))["threshold_rule"]["chosen_threshold"]


def score(ckpt, files):
    import torch
    from step2_model import build_model, make_eval_transform
    torch.set_grad_enabled(False)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        sys.exit(f"{ckpt.name}: expected a dict with a 'model' state_dict, got keys: {list(ck)[:10] if isinstance(ck, dict) else type(ck)}")
    print("checkpoint keys:", list(ck.keys()), "| threshold stored in it:", ck.get("threshold", "not stored"))
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()
    tf = make_eval_transform()
    out = []
    for i in range(0, len(files), BATCH):
        xs = []
        for f in files[i:i + BATCH]:
            with Image.open(EXTRA_DIR / f) as im:
                xs.append(tf(im.convert("RGB")))
        out.append(model(torch.stack(xs)).numpy().ravel())
    return np.concatenate(out)


def summarize(df, p):
    d = df.assign(prob=p)
    def row(g):
        r = dict(n=int(len(g)), accepted_at_thr=int((g.prob >= THRESHOLD).sum()))
        for t in REFERENCE:
            r[f"accepted_at_{t}"] = int((g.prob >= t).sum())
        r.update(p_min=round(float(g.prob.min()), 4), p_mean=round(float(g.prob.mean()), 4), p_max=round(float(g.prob.max()), 4))
        return r
    per_kind = {k: row(g) for k, g in d.groupby("kind")}
    per_split = {s: row(g) for s, g in d.groupby("split")}
    return per_kind, per_split, row(d)


def main():
    m = pd.read_csv(EXTRA_DIR / "manifest.csv")
    assert (m.label == 0).all(), "the extra manifest must only have invalid images"
    assert all((EXTRA_DIR / f).exists() for f in m.file), "missing images of the extra dataset"
    ckpt = find_checkpoint()
    print(f"{len(m)} a4c images | model {ckpt} | threshold {THRESHOLD}")

    p = score(ckpt, list(m.file))
    per_kind, per_split, total = summarize(m, p)
    summary = {"threshold": THRESHOLD, "reference_thresholds": list(REFERENCE), "checkpoint": ckpt.name,
               "per_kind": per_kind, "per_split": per_split, "all": total,
               "sha256": {"checkpoint": sha256(ckpt), "manifest_a4c": sha256(EXTRA_DIR / "manifest.csv")}}

    pd.set_option("display.width", 200)
    print(f"\nA4C images accepted by exp_v2e (all are invalid, should be 0), threshold {THRESHOLD}")
    print("per kind:\n", pd.DataFrame(per_kind).T.to_string())
    print("per split:\n", pd.DataFrame(per_split).T.to_string())
    print("all:", total)

    table = m[["file", "split", "kind", "source_video", "frame_idx"]].copy()
    table["prob"] = p
    pp, sp = OUT_DIR / "probs.csv", OUT_DIR / "summary.json"
    if pp.exists() and sp.exists():
        old = pd.read_csv(pp)
        same = list(old.file) == list(table.file) and np.allclose(old.prob, table.prob, atol=1e-5) \
            and json.loads(sp.read_text()) == json.loads(json.dumps(summary))
        print("\nOK: same results as the saved ones" if same else "\nCHANGED: results differ from the saved ones (nothing overwritten)")
        return
    OUT_DIR.mkdir(exist_ok=True)
    table.to_csv(pp, index=False)
    sp.write_text(json.dumps(summary, indent=2))
    print("\n10 A4C images with the highest probability, look at them:")
    print(table.sort_values("prob", ascending=False).head(10)[["file", "prob"]].to_string(index=False))
    print(f"\nOK: saved probs.csv and summary.json in {OUT_DIR}/")


if __name__ == "__main__":
    main()

