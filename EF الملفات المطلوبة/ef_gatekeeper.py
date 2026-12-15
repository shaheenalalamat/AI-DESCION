"""
ef_gatekeeper.py - plug-and-play INPUT GATEKEEPER for the EF-prediction pipeline.
Self-contained: needs only torch + torchvision + numpy. No internet / no pretrained download needed.
"""
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 112
N_SAMPLE_FRAMES = 6
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_MSG = {
    "ar": {
        "ok": "مقبول: فيديو إيكو سليم بزاوية A4C (ثقة={c:.1f}%)",
        "bad": "مرفوض: صورة مشوهة، زاوية تصوير غير مطابقة (PLAX)، أو غير مطابقة للإيكو (ثقة={c:.1f}%)",
        "frozen": "مرفوض: الفيديو متجمد ولا يوجد به حركة نبض",
        "short": "مرفوض: الفيديو قصير جداً (يلزم إطاران على الأقل)",
        "mp4": "مرفوض: صيغة MP4 غير مدعومة، يُرجى تمرير إطارات مفكوكة (NumPy/Tensor)",
        "path": "مرفوض: يُرجى تمرير مصفوفة إطارات مفكوكة وليس مسار ملف",
    },
    "en": {
        "ok": "Accepted: valid A4C echocardiogram video (confidence={c:.1f}%)",
        "bad": "Rejected: distorted, wrong echo view (PLAX), or non-echo image (confidence={c:.1f}%)",
        "frozen": "Rejected: video is frozen - no heartbeat motion",
        "short": "Rejected: video too short (need at least 2 frames)",
        "mp4": "Rejected: MP4 format is not supported; provide decoded grayscale frames",
        "path": "Rejected: expected decoded grayscale frames (NumPy/Tensor), not a file path",
    },
}


def build_backbone(arch: str = "mobilenet_v2", pretrained: bool = False, dropout: float = 0.2) -> nn.Module:
    from torchvision import models
    if arch == "mobilenet_v2":
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    elif arch == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    else:
        raise ValueError("unknown arch %r (use 'mobilenet_v2' or 'efficientnet_b0')" % (arch,))
    in_features = net.classifier[-1].in_features
    net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    return net


class GatekeeperModel(nn.Module):
    """(B, 1, 112, 112) float in [0, 1] -> (B,) logit. sigmoid(logit) = P(valid A4C echo)."""

    def __init__(self, arch: str = "mobilenet_v2", pretrained: bool = False, dropout: float = 0.2):
        super().__init__()
        self.arch = arch
        self.net = build_backbone(arch, pretrained, dropout)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        return self.net(x).squeeze(1)

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x))


def _find_default_weights() -> Path:
    here = Path(globals().get("__file__", ".")).resolve().parent
    for folder in (here, Path.cwd(), Path("/kaggle/working")):
        for pattern in ("ef_gatekeeper_mobilenetv2.pth", "ef_gatekeeper_*.pth"):
            hits = sorted(folder.glob(pattern))
            if hits:
                return hits[0]
    raise FileNotFoundError("ef_gatekeeper_*.pth not found - pass weights_path=...")


class EFGatekeeper:
    def __init__(self, weights_path: Optional[Union[str, Path]] = None, device: Optional[str] = None,
                 lang: str = "ar", min_frame_prob: Optional[float] = None, motion_threshold: Optional[float] = None):
        path = Path(weights_path) if weights_path is not None else _find_default_weights()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(str(path), map_location="cpu")
        self.model = GatekeeperModel(ckpt["arch"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        d = ckpt.get("defaults", {})
        self.min_frame_prob = float(min_frame_prob if min_frame_prob is not None else d.get("min_frame_prob", 0.50))
        self.motion_threshold = float(motion_threshold if motion_threshold is not None else d.get("motion_threshold", 1.0))
        self.msg = _MSG.get(lang, _MSG["en"])
        self.weights_path = str(path)

    @staticmethod
    def _as_video(video) -> np.ndarray:
        # Reject MP4 file paths explicitly. This gatekeeper accepts decoded frame arrays,
        # not video files or file paths.
        if isinstance(video, (str, Path)):
            if Path(video).suffix.lower() == ".mp4":
                raise ValueError(
                    "MP4 format is not supported by EF Gatekeeper; "
                    "provide decoded grayscale frames as a NumPy array or Tensor."
                )
            raise TypeError(
                "EF Gatekeeper expects decoded grayscale frames (NumPy array or Tensor), "
                "not a file path."
            )

        if isinstance(video, torch.Tensor):
            video = video.detach().cpu().numpy()
        v = np.asarray(video)
        if v.ndim == 4 and v.shape[1] == 1:
            v = v[:, 0]
        elif v.ndim == 4 and v.shape[-1] == 1:
            v = v[..., 0]
        if v.ndim == 2:
            v = v[None]
        if v.ndim != 3:
            raise ValueError("expected a (L, %d, %d) uint8 video, got shape %s" % (IMG_SIZE, IMG_SIZE, v.shape))
        if v.dtype != np.uint8:
            v = v.astype(np.float32)
            v = np.clip(v * 255.0 if v.size and float(v.max()) <= 1.0 else v, 0, 255).astype(np.uint8)
        if v.shape[1:] != (IMG_SIZE, IMG_SIZE):
            t = F.interpolate(torch.from_numpy(v).float().unsqueeze(1), size=(IMG_SIZE, IMG_SIZE),
                              mode="bilinear", align_corners=False)
            v = t.squeeze(1).round().clamp(0, 255).to(torch.uint8).numpy()
        return np.ascontiguousarray(v)

    @torch.no_grad()
    def analyse(self, video_uint8, threshold: float = 0.85) -> Dict:
        res = {"n_frames": 0, "motion": None, "frame_probs": None, "avg_prob": 0.0, "min_prob": 0.0, "verdict": "too_short"}
        if isinstance(video_uint8, (str, Path)):
            res["verdict"] = "mp4_not_supported" if Path(video_uint8).suffix.lower() == ".mp4" else "invalid_path"
            return res
        v = self._as_video(video_uint8)
        L = int(v.shape[0])
        res["n_frames"] = L
        if L < 2:
            return res
        motion = float(np.abs(np.diff(v.astype(np.float32), axis=0)).mean())
        res["motion"] = motion
        if motion < self.motion_threshold:
            res["verdict"] = "frozen"
            return res
        idx = np.linspace(0, L - 1, N_SAMPLE_FRAMES).astype(int)
        x = torch.from_numpy(v[idx]).to(self.device).float().unsqueeze(1).div_(255.0)
        probs = self.model.predict_proba(x).float().cpu().numpy().reshape(-1)
        res.update(frame_probs=[float(p) for p in probs], avg_prob=float(probs.mean()), min_prob=float(probs.min()))
        ok = res["avg_prob"] >= threshold and res["min_prob"] >= self.min_frame_prob
        res["verdict"] = "ok" if ok else "bad_image"
        return res

    analyze = analyse

    def validate_video(self, video_uint8, threshold: float = 0.85) -> Tuple[bool, float, str]:
        a = self.analyse(video_uint8, threshold)
        v, conf = a["verdict"], a["avg_prob"]
        if v == "ok":
            return True, conf, self.msg["ok"].format(c=conf * 100)
        if v == "bad_image":
            return False, conf, self.msg["bad"].format(c=conf * 100)
        if v == "mp4_not_supported":
            return False, 0.0, self.msg["mp4"]
        if v == "invalid_path":
            return False, 0.0, self.msg["path"]
        return False, 0.0, self.msg["frozen" if v == "frozen" else "short"]

    __call__ = validate_video
