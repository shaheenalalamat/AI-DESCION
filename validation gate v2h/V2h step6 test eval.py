"""
V2h / final test evaluation of the validation gate (run ONCE, model and threshold fixed before looking at the test split).

- test rows of the four manifests used in training: gate_dataset_v2 (echo + black, white, noise, blur),
  gate_dataset_v2_ood (random_images, other_medical), gate_dataset_v2_extra (fetal, kidney, liver, thyroid),
  gate_dataset_v2_a4c (a4c, CAMUS 4CH)
- model = step4_v2h/gate_v2h.onnx (checked against step4_v2h/step4_summary.json)
- threshold = exp_v2h/v2_summary.json (chosen on val in training), also checked against step4_v2h/step4_summary.json
- same preprocessing as the API (numpy), no torch needed
- nothing is tuned here: the threshold is not changed after seeing these results

Written BEFORE running: the expected result is 0 echo rejected and 0 accepted in every invalid kind.
Any other result is reported as it is. A small kind (a4c n=30, thyroid n=15) cannot show more than its
Wilson upper bound, which is printed. a4c is from CAMUS only (one source), so this test says nothing about A4C from another device.

The same test images were already evaluated with exp_v2g (same data, no early stopping), so they are not unseen by the project.
Re-run safe: if test_eval_v2h/ already has the results it only compares and prints OK or CHANGED.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

# ----------------------------- CONFIG ---------------------------------------
OLD_DIR = Path("gate_dataset_v2")
OOD_DIR = Path("gate_dataset_v2_ood")
EXTRA_DIR = Path("gate_dataset_v2_extra")
A4C_DIR = Path("gate_dataset_v2_a4c")
ONNX_PATH = Path("step4_v2h/gate_v2h.onnx")
STEP4_SUMMARY = Path("step4_v2h/step4_summary.json")
TRAIN_SUMMARY = Path("exp_v2h/v2_summary.json")
OUT_DIR = Path("test_eval_v2h")
REFERENCE_THRESHOLD = 0.5      # reported only, next to the chosen one
# -----------------------------------------------------------------------------

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prep(rgb):
    im = Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_all():
    parts = []
    for root, name in ((OLD_DIR, "manifest.csv"), (OOD_DIR, "manifest.csv"),
                       (EXTRA_DIR, "manifest_extra.csv"), (A4C_DIR, "manifest.csv")):
        m = pd.read_csv(root / name)
        m["path"] = [str(root / f) for f in m.file]
        if root == EXTRA_DIR:
            m["source_file"] = m.kind + "/" + m.source_id.astype(str)
        parts.append(m.reindex(columns=["file", "path", "label", "split", "kind", "source_video", "source_file"]))   # missing columns -> NaN
    return pd.concat(parts, ignore_index=True)


def check_no_leakage(m):
    tv, te = m[m.split.isin(["train", "val"])], m[m.split == "test"]
    assert not set(te.path) & set(tv.path), "a test file is also in train/val"
    assert set(te[te.label == 1].source_video).isdisjoint(set(tv[tv.label == 1].source_video)), "LEAKAGE: a test echo video is in train/val"
    assert set(te[te.kind == "a4c"].source_video).isdisjoint(set(tv[tv.kind == "a4c"].source_video)), "LEAKAGE: a CAMUS patient is in train/val"
    assert set(te.source_file.dropna()).isdisjoint(set(tv.source_file.dropna())), "LEAKAGE: same source image in test and train/val"


def main():
    m = load_all()
    check_no_leakage(m)
    te = m[m.split == "test"].reset_index(drop=True)
    assert int(te.label.sum()) == 60, "expected 60 test echo images"
    print(f"test: {len(te)} images ({int(te.label.sum())} valid echo, {int((te.label == 0).sum())} invalid)")
    print("per kind:", te.groupby("kind").size().to_dict())

    assert sha256(ONNX_PATH) == json.load(open(STEP4_SUMMARY))["onnx_sha256"], "gate_v2h.onnx is not the one recorded in step4_summary.json"
    thr = float(json.load(open(TRAIN_SUMMARY))["threshold_rule"]["chosen_threshold"])
    assert abs(thr - json.load(open(STEP4_SUMMARY))["threshold_v2h"]) < 1e-12, "threshold differs between training and step 4 summary"
    print(f"gate_v2h.onnx matches step4_summary.json | threshold from training: {thr}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    s = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    iname, oname = s.get_inputs()[0].name, s.get_outputs()[0].name
    prob = []
    for f in te.path:
        with Image.open(f) as im:
            prob.append(float(s.run([oname], {iname: prep(np.asarray(im.convert("RGB")))})[0].ravel()[0]))
    prob = np.array(prob)
    y = te.label.to_numpy()

    pred = te[["file", "label", "kind", "source_video"]].copy()
    pred["prob"] = prob
    pred["accepted"] = (prob >= thr).astype(int)
    pred["correct"] = (pred.accepted == pred.label).astype(int)

    def block(t):
        acc = prob >= t
        fp, fn = int((acc & (y == 0)).sum()), int((~acc & (y == 1)).sum())
        k = int((pred.assign(c=(acc.astype(int) == y)).c).sum())
        lo, hi = wilson(k, len(y))
        return dict(threshold=t, fp=fp, fn=fn, correct=k, n=int(len(y)), accuracy=k / len(y),
                    accuracy_ci95=[round(lo, 4), round(hi, 4)])

    per_kind = {}
    for kind, g in pred.groupby("kind"):
        if kind == "echo":
            r = int((g.accepted == 0).sum())
            per_kind[kind] = dict(n=int(len(g)), rejected=r)
        else:
            a = int(g.accepted.sum())
            per_kind[kind] = dict(n=int(len(g)), accepted=a, upper95_of_accepted_share=round(wilson(a, len(g))[1], 4))
    summary = dict(
        note="single evaluation on the test split, model and threshold fixed before (training on val), nothing tuned here; the same test images were evaluated before with exp_v2g",
        chosen=block(thr), reference=block(REFERENCE_THRESHOLD), per_kind=per_kind,
        highest_invalid_prob=float(prob[y == 0].max()), lowest_valid_prob=float(prob[y == 1].min()),
        sha256=dict(onnx=sha256(ONNX_PATH), train_summary=sha256(TRAIN_SUMMARY), step4_summary=sha256(STEP4_SUMMARY),
                    manifests={str(r): sha256(r / n) for r, n in ((OLD_DIR, "manifest.csv"), (OOD_DIR, "manifest.csv"),
                                                                   (EXTRA_DIR, "manifest_extra.csv"), (A4C_DIR, "manifest.csv"))}))

    pp, sp = OUT_DIR / "test_predictions.csv", OUT_DIR / "test_summary.json"
    if pp.exists() and sp.exists():
        old = pd.read_csv(pp)
        same = list(old.file) == list(pred.file) and np.allclose(old.prob, pred.prob, atol=1e-6) \
            and json.loads(sp.read_text()) == json.loads(json.dumps(summary))
        print("OK: same results as the saved ones" if same else "CHANGED: results differ from the saved ones (nothing overwritten)")
        return
    OUT_DIR.mkdir(exist_ok=True)
    pred.to_csv(pp, index=False)
    sp.write_text(json.dumps(summary, indent=2))

    for name, r in (("chosen threshold", summary["chosen"]), ("reference", summary["reference"])):
        print(f"\n{name} {r['threshold']}: accuracy {r['correct']}/{r['n']} = {100 * r['accuracy']:.2f}% "
              f"(95% CI {100 * r['accuracy_ci95'][0]:.1f}-{100 * r['accuracy_ci95'][1]:.1f}%)")
        print(f"  FP {r['fp']} (invalid accepted)  FN {r['fn']} (valid rejected)")
    print("\nper kind at the chosen threshold (echo: rejected, invalid kinds: accepted + 95% upper bound of the accepted share):")
    for kind, r in per_kind.items():
        if kind == "echo":
            print(f"  {kind:14s} n={r['n']:4d}  rejected {r['rejected']}")
        else:
            print(f"  {kind:14s} n={r['n']:4d}  accepted {r['accepted']}  (upper bound {100 * r['upper95_of_accepted_share']:.1f}%)")
    print(f"\nhighest invalid prob {summary['highest_invalid_prob']:.4f} | lowest valid prob {summary['lowest_valid_prob']:.4f} | threshold {thr}")
    wrong = pred[pred.correct == 0]
    if len(wrong):
        print("\nwrongly classified at the chosen threshold:")
        print(wrong[["file", "label", "kind", "prob"]].to_string(index=False))
    print(f"\nOK: saved test_predictions.csv and test_summary.json in {OUT_DIR}/")


if __name__ == "__main__":
    main()