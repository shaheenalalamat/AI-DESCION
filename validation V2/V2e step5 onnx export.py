"""
V2e / ONNX export of exp_v2e (same checks as Step 4)

1. checks exp_v2e/best.pth is the checkpoint recorded in exp_v2e/v2_summary.json
2. exports step5_v2e/gate_v2e.onnx (input 1x3x224x224, dynamic batch, output = probability of 'valid')
3. checks the ONNX file (onnx.checker) and compares ONNX Runtime with PyTorch on every VAL image of the three datasets
   (gate_dataset_v2, _ood, _extra) and on the robustness sets (Exp 2 + blur r7, r8, r10): max probability difference
   and number of decision flips at 0.5 and at the chosen threshold
4. checks that the numpy preprocessing (the one the API uses) equals the torchvision one used in training
5. measures latency on CPU, batch 1: preprocessing, model, and total

The TEST split is not read here. The parity check compares ONNX with PyTorch (the conversion), it is not an accuracy evaluation.
Needs: torch, onnx, onnxruntime, onnxscript, step2_model.py, exp_v2e/, exp2/sets, exp2/sets_extra.
Re-run safe: an existing gate_v2e.onnx is not re-exported, and the summary is written only once.
"""
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image

from step2_model import INPUT_SIZE, MEAN, STD, build_model

# ----------------------------- CONFIG ---------------------------------------
OLD_DIR = Path("gate_dataset_v2")
OOD_DIR = Path("gate_dataset_v2_ood")
EXTRA_DIR = Path("gate_dataset_v2_extra")
MODEL_DIR = Path("exp_v2e")
SETS_DIR = Path("exp2/sets")
EXTRA_SETS_DIR = Path("exp2/sets_extra")
OUT_DIR = Path("step5_v2e")
ONNX_PATH = OUT_DIR / "gate_v2e.onnx"
OPSET = 17
PARITY_TOL = 1e-4          # max allowed |prob_torch - prob_onnx|
PREP_TOL = 1e-4            # max allowed difference numpy preprocessing vs torchvision
WARMUP, RUNS = 20, 300     # latency measurement
# -----------------------------------------------------------------------------

MEAN_A = np.array(MEAN, np.float32)
STD_A = np.array(STD, np.float32)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prep(rgb):
    """RGB uint8 array (H, W, 3) -> float32 (1, 3, 224, 224). This is the preprocessing of the API."""
    im = Image.fromarray(rgb).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN_A) / STD_A
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def stats_ms(t):
    t = np.asarray(t) * 1000
    return dict(median=round(float(np.median(t)), 3), mean=round(float(t.mean()), 3),
                p95=round(float(np.percentile(t, 95)), 3), min=round(float(t.min()), 3),
                max=round(float(t.max()), 3))


def export(model):
    dummy = torch.randn(2, 3, INPUT_SIZE, INPUT_SIZE)
    names = dict(input_names=["input"], output_names=["prob"])
    try:        # attempt 1: classic exporter
        torch.onnx.export(model, dummy, str(ONNX_PATH), opset_version=OPSET, dynamo=False,
                          dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}}, **names)
        return "torchscript exporter"
    except Exception as e1:
        print("attempt 1 (dynamo=False) failed:", repr(e1)[:300])
    try:        # attempt 2: default exporter of this torch version
        ONNX_PATH.unlink(missing_ok=True)
        torch.onnx.export(model, (dummy,), str(ONNX_PATH), opset_version=OPSET, external_data=False,
                          dynamic_shapes={"x": {0: torch.export.Dim("batch")}}, **names)
        return "dynamo exporter"
    except Exception as e2:
        raise SystemExit(f"both export attempts failed.\nattempt 2: {repr(e2)[:500]}")


def val_items():
    """(set name, path) of every val image of the three datasets + the robustness sets."""
    items = []
    for name, root, mf in (("val_old", OLD_DIR, "manifest.csv"), ("val_ood", OOD_DIR, "manifest.csv"),
                           ("val_extra", EXTRA_DIR, "manifest_extra.csv")):
        d = pd.read_csv(root / mf)
        items += [(name, root / f) for f in d[d.split == "val"].file]
    for root, mf in ((SETS_DIR, "exp2_sets_manifest.csv"), (EXTRA_SETS_DIR, "exp2_sets_extra_manifest.csv")):
        d = pd.read_csv(root / mf)
        items += [(r.set, root / r.file) for r in d.itertuples()]
    return items


def main():
    import onnx
    import onnxruntime as ort

    OUT_DIR.mkdir(exist_ok=True)
    torch.set_grad_enabled(False)

    # 1) checkpoint identity + threshold
    s1 = json.load(open(MODEL_DIR / "v2_summary.json"))
    h_pth = sha256(MODEL_DIR / "best.pth")
    assert h_pth == s1["sha256"]["best_pth"], "best.pth is not the checkpoint recorded in v2_summary.json"
    thr = s1["threshold_rule"]["chosen_threshold"]
    print(f"best.pth sha256 matches v2_summary.json: {h_pth[:16]} | threshold from training: {thr}")
    ck = torch.load(MODEL_DIR / "best.pth", map_location="cpu", weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    # 2) export
    if ONNX_PATH.exists():
        how = "existing file, not re-exported"
        print(f"{ONNX_PATH} exists, using it")
    else:
        how = export(model)
        print(f"exported with the {how}")
    onnx.checker.check_model(onnx.load(str(ONNX_PATH)))
    print("onnx.checker: OK")
    assert not list(OUT_DIR.glob("*.data")), "weights were saved in a separate .data file; the API needs one single .onnx file"
    h_onnx, size_mb = sha256(ONNX_PATH), ONNX_PATH.stat().st_size / 1e6
    print(f"{ONNX_PATH.name}: {size_mb:.2f} MB, sha256 {h_onnx[:16]}")

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    print("input:", sess.get_inputs()[0].shape, "output:", sess.get_outputs()[0].shape)

    # 3) parity (torchvision preprocessing, batches of 8 -> also tests the dynamic batch)
    items = val_items()
    assert all(Path(f).exists() for _, f in items), "missing images"
    tf = T.Compose([T.Resize((INPUT_SIZE, INPUT_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
    rows, prep_diff = [], 0.0
    for i in range(0, len(items), 8):
        chunk = items[i:i + 8]
        xs = []
        for _, f in chunk:
            with Image.open(f) as im:
                xs.append(tf(im.convert("RGB")))
        x = torch.stack(xs)
        pt = model(x).numpy().ravel()
        po = sess.run([out_name], {in_name: x.numpy()})[0].ravel()
        for (name, f), a, b, xi in zip(chunk, pt, po, xs):
            prep_diff = max(prep_diff, float(np.abs(prep(load_rgb(f))[0] - xi.numpy()).max()))
            rows.append(dict(set=name, file=Path(f).name, prob_torch=float(a), prob_onnx=float(b), diff=abs(float(a) - float(b))))
    par = pd.DataFrame(rows)
    max_diff = float(par["diff"].max())
    flips = {str(t): int(((par.prob_torch >= t) != (par.prob_onnx >= t)).sum()) for t in (0.5, thr)}
    print(f"\nparity on {len(par)} images: max |torch - onnx| = {max_diff:.2e}, decision flips {flips}")
    print(f"numpy preprocessing vs torchvision: max difference {prep_diff:.2e}")
    assert max_diff < PARITY_TOL, "ONNX output differs from PyTorch"
    assert all(v == 0 for v in flips.values()), "a decision changes between PyTorch and ONNX"
    assert prep_diff < PREP_TOL, "numpy preprocessing is not equal to the training preprocessing"
    par.to_csv(OUT_DIR / "step5_parity.csv", index=False)

    # 4) latency, batch 1, CPU, one real frame (256x256 RGB array, like a frame from cv2)
    old = pd.read_csv(OLD_DIR / "manifest.csv")
    frame = load_rgb(OLD_DIR / old[(old.split == "val") & (old.label == 1)].file.iloc[0])
    lat = {}
    for label, threads in (("default_threads", 0), ("1_thread", 1)):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        s = ort.InferenceSession(str(ONNX_PATH), sess_options=so, providers=["CPUExecutionProvider"])
        x = prep(frame)
        for _ in range(WARMUP):
            s.run([out_name], {in_name: x})
        t_prep, t_model, t_all = [], [], []
        for _ in range(RUNS):
            a = time.perf_counter()
            x = prep(frame)
            b = time.perf_counter()
            s.run([out_name], {in_name: x})
            c = time.perf_counter()
            t_prep.append(b - a); t_model.append(c - b); t_all.append(c - a)
        lat[label] = dict(preprocess_ms=stats_ms(t_prep), model_ms=stats_ms(t_model), total_ms=stats_ms(t_all))
    print(f"\nlatency, CPU, batch 1, {RUNS} runs after {WARMUP} warm-up (ms)")
    for label, d in lat.items():
        print(f"  {label}:")
        for k, v in d.items():
            print(f"    {k:14s} median {v['median']:8.3f} | mean {v['mean']:8.3f} | p95 {v['p95']:8.3f} | max {v['max']:8.3f}")
    if lat["default_threads"]["total_ms"]["median"] >= 1000:
        print("WARNING: median latency is not in the millisecond range")

    summary = dict(
        checkpoint_sha256=h_pth, onnx_sha256=h_onnx, onnx_size_mb=round(size_mb, 3), export=how, opset=OPSET,
        input=dict(name=in_name, shape=sess.get_inputs()[0].shape), output=dict(name=out_name, shape=sess.get_outputs()[0].shape),
        parity=dict(images=int(len(par)), max_abs_diff=max_diff, decision_flips=flips, tolerance=PARITY_TOL),
        numpy_vs_torchvision_preprocess_max_diff=prep_diff, threshold=thr, latency=lat,
        environment=dict(torch=torch.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__,
                         python=platform.python_version(), os=platform.platform(), cpu_count=os.cpu_count(),
                         processor=platform.processor()))
    sp = OUT_DIR / "step5_summary.json"
    if sp.exists():
        print(f"\n{sp} already exists, not overwritten (latency differs a little on every run)")
    else:
        sp.write_text(json.dumps(summary, indent=2))
        print(f"\nOK: saved {ONNX_PATH.name}, step5_parity.csv, step5_summary.json in {OUT_DIR}/")


if __name__ == "__main__":
    main()
