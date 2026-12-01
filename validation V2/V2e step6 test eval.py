"""
V2e / final test evaluation of the validation gate (run ONCE, threshold fixed before looking at the test split).

- uses only the 'test' rows of the three manifests: gate_dataset_v2 (60 echo + 60 synthetic invalid),
  gate_dataset_v2_ood (random_images + other_medical) and gate_dataset_v2_extra (fetal, liver, thyroid, kidney)
- model = step5_v2e/gate_v2e.onnx (checked against step5_summary.json)
- threshold = the one chosen in training on val (exp_v2e/v2_summary.json), 0.5 reported only for reference
- same preprocessing as the API (numpy), no torch needed
- nothing is tuned here: the threshold is not changed after seeing these results
- the test split has no blurred images: blur behaviour was measured on val (V2e_step4_robustness.py)

Re-run safe: if test_eval_v2e/ already has the results it only compares and prints OK or CHANGED.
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
ONNX_PATH = Path("step5_v2e/gate_v2e.onnx")
STEP5_SUMMARY = Path("step5_v2e/step5_summary.json")
TRAIN_SUMMARY = Path("exp_v2e/v2_summary.json")
OUT_DIR = Path("test_eval_v2e")
REFERENCE_THRESHOLD = 0.5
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
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def load_manifests():
    old = pd.read_csv(OLD_DIR / "manifest.csv")
    ood = pd.read_csv(OOD_DIR / "manifest.csv")
    extra = pd.read_csv(EXTRA_DIR / "manifest_extra.csv")
    for d, root in ((old, OLD_DIR), (ood, OOD_DIR), (extra, EXTRA_DIR)):
        d["path"] = [str(root / f) for f in d.file]
    extra["source_file"] = extra.kind + "/" + extra.source_id.astype(str)
    return pd.concat([old, ood, extra], ignore_index=True)


def metrics(prob, y, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return dict(threshold=thr, tp=tp, tn=tn, fp=fp, fn=fn, n=int(len(y)),
                accuracy=(tp + tn) / len(y), accuracy_ci95=wilson(tp + tn, len(y)),
                echo_accepted=f"{tp} of {tp + fn}", echo_accepted_ci95=wilson(tp, tp + fn),
                invalid_rejected=f"{tn} of {tn + fp}", invalid_rejected_ci95=wilson(tn, tn + fp))


def main():
    m = load_manifests()
    tr = m[m.split.isin(["train", "val"])]
    te = m[m.split == "test"].reset_index(drop=True)
    assert len(te) == 815 and int(te.label.sum()) == 60, "unexpected test split size"
    assert set(te[te.label == 1].source_video).isdisjoint(set(tr[tr.label == 1].source_video)), "LEAKAGE: a test video is in train/val"
    assert set(te.source_file.dropna()).isdisjoint(set(tr.source_file.dropna())), "LEAKAGE: a test source image or patient is in train/val"
    assert set(te.path).isdisjoint(set(tr.path)), "a test file is in train/val"
    assert all(Path(p).exists() for p in te.path), "missing test images"
    print(f"test: {len(te)} images ({int(te.label.sum())} echo, {int((te.label == 0).sum())} invalid)")
    print("per kind:", te.groupby("kind").size().to_dict())

    assert sha256(ONNX_PATH) == json.load(open(STEP5_SUMMARY))["onnx_sha256"], "the onnx is not the one recorded in step5_summary.json"
    thr = float(json.load(open(TRAIN_SUMMARY))["threshold_rule"]["chosen_threshold"])
    print(f"{ONNX_PATH.name} matches step5_summary.json | threshold from training: {thr}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    s = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    iname, oname = s.get_inputs()[0].name, s.get_outputs()[0].name
    prob = []
    for p in te.path:
        with Image.open(p) as im:
            prob.append(float(s.run([oname], {iname: prep(np.asarray(im.convert("RGB")))})[0].ravel()[0]))
    prob = np.array(prob)
    y = te.label.to_numpy()

    pred = te[["file", "label", "kind", "split"]].copy()
    pred["prob"] = prob
    pred["accepted"] = (prob >= thr).astype(int)
    pred["wrong"] = (pred.accepted != pred.label).astype(int)

    main_m, ref_m = metrics(prob, y, thr), metrics(prob, y, REFERENCE_THRESHOLD)
    per_kind = {k: dict(n=int(len(g)), accepted=int(g.accepted.sum()), wrong=int(g.wrong.sum()))
                for k, g in pred.groupby("kind")}
    summary = dict(
        note="single evaluation on the test split, threshold fixed before (training on val), nothing tuned here",
        chosen=main_m, reference=ref_m, per_kind=per_kind,
        highest_invalid_prob=float(prob[y == 0].max()), lowest_valid_prob=float(prob[y == 1].min()),
        sha256=dict(onnx=sha256(ONNX_PATH), old_manifest=sha256(OLD_DIR / "manifest.csv"), ood_manifest=sha256(OOD_DIR / "manifest.csv"),
                    extra_manifest=sha256(EXTRA_DIR / "manifest_extra.csv"), train_summary=sha256(TRAIN_SUMMARY)))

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

    for name, r in (("chosen threshold", main_m), ("reference", ref_m)):
        print(f"\n{name} {r['threshold']}: accuracy {r['tp'] + r['tn']}/{r['n']} = {100 * r['accuracy']:.2f}% "
              f"(95% CI {100 * r['accuracy_ci95'][0]:.1f}-{100 * r['accuracy_ci95'][1]:.1f}%)")
        print(f"  TP {r['tp']}  TN {r['tn']}  FP {r['fp']} (invalid accepted)  FN {r['fn']} (echo rejected)")
        print(f"  echo accepted {r['echo_accepted']} (95% CI {r['echo_accepted_ci95'][0]}-{r['echo_accepted_ci95'][1]}) | "
              f"invalid rejected {r['invalid_rejected']} (95% CI {r['invalid_rejected_ci95'][0]}-{r['invalid_rejected_ci95'][1]})")
    print("\nper kind at the chosen threshold (echo: wrong = rejected; invalid kinds: wrong = accepted):")
    print(pd.DataFrame(per_kind).T.to_string())
    print(f"\nhighest invalid prob {summary['highest_invalid_prob']:.4f} | lowest valid prob {summary['lowest_valid_prob']:.4f} | threshold {thr}")
    wrong = pred[pred.wrong == 1]
    if len(wrong):
        print("\nwrongly classified at the chosen threshold:")
        print(wrong[["file", "label", "kind", "prob"]].to_string(index=False))
    print(f"\nOK: saved test_predictions.csv and test_summary.json in {OUT_DIR}/")


if __name__ == "__main__":
    main()

