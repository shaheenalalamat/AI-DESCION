"""
Step 5 (V2h): FastAPI Inference Integration (COR-LVH AI Validation gate), model trained with a4c and early stopping (exp_v2h)

POST /validate  (multipart, field "file" = echo video, .avi)
  1. extract the center frame
  2. pass it to the ONNX model (step4_v2h/gate_v2h.onnx)
  3. score >= THRESHOLD  -> 200 with the score (the frame is accepted, the next stage takes over)
  4. score <  THRESHOLD  -> HTTP 400 (image rejected)
  unreadable video       -> HTTP 400 too, with a different "error" code
GET /health  -> model loaded + threshold

The frame goes through exactly the same steps as the "midframe" set of Exp 2:
frame n//2 -> RGB -> resize 256x256 (INTER_AREA) -> resize 224 (PIL bilinear) -> ImageNet normalization.

Run from the project folder:   uvicorn step5_api_v2h:app --port 8000
Interactive page:              http://127.0.0.1:8000/docs
"""
import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# ----------------------------- CONFIG ---------------------------------------
ONNX_PATH = Path(os.environ.get("GATE_ONNX", "step4_v2h/gate_v2h.onnx"))
THRESHOLD = 0.5041          # chosen in training of exp_v2h on val (exp_v2h/v2_summary.json, rule of Exp 3), also in step4_v2h/step4_summary.json
IMG_SIZE = 256              # same as the dataset images
INPUT_SIZE = 224            # model input
# -----------------------------------------------------------------------------

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1       # measured in Step 4: 1 thread was faster for this small model
session = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
IN_NAME = session.get_inputs()[0].name
OUT_NAME = session.get_outputs()[0].name

app = FastAPI(title="COR-LVH validation gate")
# the test page (gate_ui_2.html) runs in the browser, so without CORS the browser blocks its calls to this API
# even when the server works ("*" is fine for local testing; set the real page address before any real deployment)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def center_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 1:
        cap.release()
        return None, 0, 0
    idx = n // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return (frame if ok else None), idx, n


def to_input(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    im = Image.fromarray(rgb).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def frame_preview(frame_bgr, max_w=640):
    """The frame the gate checked, as a small JPEG data URL, so the page can show it to the person."""
    h, w = frame_bgr.shape[:2]
    if w > max_w:
        frame_bgr = cv2.resize(frame_bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else None


def score_frame(frame_bgr):
    return float(session.run([OUT_NAME], {IN_NAME: to_input(frame_bgr)})[0].ravel()[0])


@app.get("/health")
def health():
    return {"model": ONNX_PATH.name, "threshold": THRESHOLD}


@app.post("/validate")
async def validate(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, detail={"error": "empty_file"})
    fd, tmp = tempfile.mkstemp(suffix=Path(file.filename or "x.avi").suffix or ".avi")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        frame, idx, n = center_frame(tmp)
    finally:
        os.remove(tmp)
    if frame is None:
        raise HTTPException(400, detail={"error": "unreadable_video"})
    s = score_frame(frame)
    info = {"score": round(s, 4), "threshold": THRESHOLD, "center_frame": idx, "frame_count": n,
            "filename": file.filename, "frame_jpg": frame_preview(frame)}
    if s < THRESHOLD:
        raise HTTPException(400, detail={"error": "invalid_image", **info})
    return {"valid": True, **info}


def ffmpeg_exe():
    """ffmpeg from the imageio-ffmpeg package (python -m pip install imageio-ffmpeg) or from the PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


@app.post("/preview")
def preview(file: UploadFile = File(...)):
    """Only for showing the video in the test page: .avi (any codec) -> H.264 mp4 that browsers can play.
    The gate does NOT use this file: /validate judges the original upload. Plain def, so it runs in a thread
    and does not block /validate."""
    exe = ffmpeg_exe()
    if exe is None:
        raise HTTPException(501, detail={"error": "no_ffmpeg"})
    data = file.file.read()
    if not data:
        raise HTTPException(400, detail={"error": "empty_file"})
    tmp = tempfile.mkdtemp()
    try:
        src, dst = Path(tmp) / ("in" + (Path(file.filename or "x.avi").suffix or ".avi")), Path(tmp) / "out.mp4"
        src.write_bytes(data)
        cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart", str(dst)]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            raise HTTPException(504, detail={"error": "conversion_timeout"})
        if r.returncode != 0 or not dst.exists():
            raise HTTPException(500, detail={"error": "conversion_failed"})
        return Response(dst.read_bytes(), media_type="video/mp4")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
