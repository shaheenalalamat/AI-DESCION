"""
V2f / video check: does the gate decide the same on an A4C frame after it went through a video file (like in the API)?

The API receives an .avi, reads frame n//2 and scores it. The A4C training images are lossless frames from NIfTI.
Here, for the A4C patients of one split (default: val), the 4CH half sequence (20 frames) is written as an .avi with
the SAME codec / fps as one EchoNet-LVH video (read from the file, not assumed), then:
  - video path    : cv2 reads frame n//2 of the .avi, API preprocessing, model
  - lossless path : the same frame straight from the NIfTI (no video), API preprocessing, model
Only the compression differs between the two. Nothing is trained or tuned. The TEST split is not used.

Needs: torch, torchvision, nibabel, opencv, step2_model.py, gate_dataset_v2_a4c, exp_v2f (best.pth + v2_summary.json), the LVH videos.
Caveat: cv2 cannot reproduce the exact quality setting of the original LVH encoder, so this tests "a video codec like it",
not byte-identical LVH files. If the codec of the LVH video cannot be written by your OpenCV, it falls back to MJPG and says so.
Overwrites v2f_video_check/ on every run (it is a diagnostic).
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ----------------------------- CONFIG ---------------------------------------
LVH_DIR = Path(r"C:/Users/rahma/OneDrive/Desktop/COR_LVH/EchoNet-LVH")
CAMUS_DIR = Path(r"C:\Users\rahma\OneDrive\Desktop\validation\val2017\Resources")
A4C_DIR = Path("gate_dataset_v2_a4c")
MODEL_DIR = Path("exp_v2f")
OUT_DIR = Path("v2f_video_check")
SPLIT = "val"              # patients of this split of the a4c manifest (do not use "test" before the final evaluation)
VIEW = "4CH"
IMG_SIZE, INPUT_SIZE = 256, 224
# -----------------------------------------------------------------------------

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


def lvh_video_info():
    vids = sorted(p for p in LVH_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".avi")
    if not vids:
        sys.exit(f"no .avi under {LVH_DIR}")
    cap = cv2.VideoCapture(str(vids[0]))
    info = dict(file=vids[0].name, fourcc=fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)), fps=float(cap.get(cv2.CAP_PROP_FPS)),
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def load_sequence(path):
    """NIfTI (W, H, T) -> list of uint8 gray frames (H, W), apex up (same transpose as v2f_step1)."""
    import nibabel as nib
    a = np.squeeze(np.asarray(nib.load(str(path)).dataobj, dtype=np.float32))
    assert a.ndim == 3, f"{path.name}: expected (W, H, T), got {a.shape}"
    return [np.clip(a[..., i].T, 0, 255).astype(np.uint8) for i in range(a.shape[-1])]


def to_bgr(g):
    return np.stack([g, g, g], axis=-1)


def write_video(frames, path, fourcc, fps):
    """Writes the gray frames as a 3-channel video. Returns the fourcc really used."""
    h, w = frames[0].shape
    h, w = h - h % 2, w - w % 2                       # some codecs need even sizes (crops at most 1 px)
    for code in (fourcc, "MJPG"):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, (w, h), True)
        if wr.isOpened():
            for g in frames:
                wr.write(to_bgr(g[:h, :w]))
            wr.release()
            return code
        wr.release()
    sys.exit("could not open a VideoWriter (tried the LVH codec and MJPG)")


def read_middle(path):
    """Exactly what step5_api.center_frame does."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = n // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return (frame if ok else None), idx, n


def to_input(frame_bgr):
    """Exactly what step5_api.to_input does."""
    from PIL import Image
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    im = Image.fromarray(rgb).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def main():
    import torch
    from step2_model import build_model
    torch.set_grad_enabled(False)

    s = json.load(open(MODEL_DIR / "v2_summary.json"))
    thr = s["threshold_rule"]["chosen_threshold"]
    found = sorted(MODEL_DIR.glob("*.pth"))
    assert len(found) == 1 and sha256(found[0]) == s["sha256"]["best_pth"], "checkpoint does not match v2_summary.json"
    ck = torch.load(found[0], map_location="cpu", weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    info = lvh_video_info()
    print("LVH video used as reference:", info)

    m = pd.read_csv(A4C_DIR / "manifest.csv")
    patients = sorted(m[m.split == SPLIT].source_video.unique())
    print(f"{len(patients)} patients of split '{SPLIT}' | threshold {thr}")
    OUT_DIR.mkdir(exist_ok=True)

    rows, used_codec = [], None
    for p in patients:
        seq_path = CAMUS_DIR / p / f"{p}_{VIEW}_half_sequence.nii.gz"
        if not seq_path.exists():
            print("missing:", seq_path.name)
            continue
        frames = load_sequence(seq_path)
        vpath = OUT_DIR / f"{p}_{VIEW}.avi"
        used_codec = write_video(frames, vpath, info["fourcc"], info["fps"])
        fr_video, idx, n = read_middle(vpath)
        assert fr_video is not None, f"cannot read the middle frame of {vpath.name}"
        orig = to_bgr(frames[idx])[: fr_video.shape[0], : fr_video.shape[1]]
        xv, xl = to_input(fr_video), to_input(orig)
        pv, pl = (float(model(torch.from_numpy(x)).numpy().ravel()[0]) for x in (xv, xl))
        rows.append(dict(patient=p, frame=idx, frames=n, prob_lossless=pl, prob_video=pv, abs_diff=abs(pv - pl),
                         pixel_mean_abs_diff=float(np.abs(fr_video.astype(int) - orig.astype(int)).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "video_check.csv", index=False)

    acc_l, acc_v = int((df.prob_lossless >= thr).sum()), int((df.prob_video >= thr).sum())
    flips = int(((df.prob_lossless >= thr) != (df.prob_video >= thr)).sum())
    summ = dict(split=SPLIT, patients=len(df), threshold=thr, reference_video=info, codec_used=used_codec,
                accepted_lossless=acc_l, accepted_video=acc_v, decision_flips=flips,
                max_abs_prob_diff=float(df.abs_diff.max()), mean_pixel_abs_diff=float(df.pixel_mean_abs_diff.mean()),
                sha256={"checkpoint": sha256(found[0]), "a4c_manifest": sha256(A4C_DIR / "manifest.csv")})
    (OUT_DIR / "video_check_summary.json").write_text(json.dumps(summ, indent=2))

    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(f"\ncodec used for writing: {used_codec} (LVH reference: {info['fourcc']})")
    print(f"accepted (prob >= {thr}) of {len(df)} A4C middle frames: lossless {acc_l} | after video {acc_v} | decision flips {flips}")
    print(f"max |prob_video - prob_lossless| = {df.abs_diff.max():.4f} | mean pixel change from compression {df.pixel_mean_abs_diff.mean():.2f} of 255")
    print(f"\nOK: saved video_check.csv, video_check_summary.json and the .avi files in {OUT_DIR}/")


if __name__ == "__main__":
    main()
