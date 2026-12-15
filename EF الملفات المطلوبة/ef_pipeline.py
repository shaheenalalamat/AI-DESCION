"""
ef_pipeline.py - video -> validation gate (EFGatekeeper) -> EF model -> number + low-EF alert.

    from ef_pipeline import EFPipeline
    pipe = EFPipeline.from_files(weights_dir=".", gate_mode="block")     # load once
    result = pipe.run("video.avi")                                       # dict, see run()

The video is read exactly as in step 9 (first 128 frames, every 2nd, 64 kept, gray 112x112, wrap-padding). The gate and the EF model
see the SAME 64 frames.
gate_mode "block" (default): a video the gate does not accept gets no EF.
gate_mode "warn":  a video the gate does not accept still gets an EF, together with a warning.
Frozen videos, too short videos and unreadable files never get an EF, in both modes.
LOW_EF_CUT is a proposal, not an adopted rule (the EF < 54 cut was chosen on VAL only).
"""
from pathlib import Path
import cv2, numpy as np

T, STRIDE, S = 64, 2, 112
GATE_THRESHOLD = 0.85
LOW_EF_CUT = 54.0
NEVER_EF = ("frozen", "too_short")
MSG = {
    "unreadable": "مرفوض: تعذّر قراءة الفيديو",
    "frozen": "مرفوض: الفيديو متجمد ولا توجد حركة قلب",
    "too_short": "مرفوض: الفيديو قصير جداً",
    "bad_image": "مرفوض: الفيديو لا يبدو إيكو قلب بزاوية A4C واضحة (ثقة {c:.1f}%)",
    "warn": "تحذير: لم يتعرف الفاليديشن على الفيديو كإيكو A4C واضح (ثقة {c:.1f}%). النتيجة قد لا تكون موثوقة، يُرجى مراجعة الفيديو.",
    "low_ef": "تنبيه: EF أقل من {cut:.0f}، يُرجى المراجعة.",
}

def read_clip(path):
    cap = cv2.VideoCapture(str(path)); fr = []; i = 0
    while i < T * STRIDE:
        ok, f = cap.read()
        if not ok:
            break
        if i % STRIDE == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            fr.append(g if g.shape == (S, S) else cv2.resize(g, (S, S), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if not fr:
        raise RuntimeError(f"no frames read from {path}")
    c = np.stack(fr); return c[np.arange(T) % len(c)]


class EFPipeline:
    def __init__(self, gate, ef_predict, gate_mode="block", low_ef_cut=LOW_EF_CUT, reader=read_clip):
        assert gate_mode in ("warn", "block")
        self.gate, self.ef_predict, self.gate_mode, self.cut, self.reader = gate, ef_predict, gate_mode, low_ef_cut, reader

    @classmethod
    def from_files(cls, weights_dir=".", gate_weights=None, device="cpu", gate_mode="block", low_ef_cut=LOW_EF_CUT):
        import torch
        import ef_model
        from ef_gatekeeper import EFGatekeeper
        dev = torch.device(device)
        gate = EFGatekeeper(weights_path=gate_weights, device=device, lang="ar")
        models = ef_model.load_models([Path(weights_dir) / f"final_seed{s}.pt" for s in (0, 1, 2)], dev)
        return cls(gate, lambda clip: ef_model.predict_ensemble(models, clip, dev), gate_mode, low_ef_cut)

    def run(self, video_path):
        """Returns a dict: status ('ok' | 'ok_with_warning' | 'rejected' | 'unreadable'), message, warnings, gate{...},
        ef (rounded, None if no EF), ef_raw, ef_seeds, low_ef (True/False/None)."""
        out = dict(status=None, message=None, warnings=[], gate=None, ef=None, ef_raw=None, ef_seeds=None, low_ef=None)
        try:
            clip = self.reader(video_path)
        except Exception:
            out.update(status="unreadable", message=MSG["unreadable"]); return out
        a = self.gate.analyse(clip, GATE_THRESHOLD)
        v, p = a["verdict"], a["avg_prob"]
        out["gate"] = dict(verdict=v, avg_prob=float(p), min_prob=float(a["min_prob"]),
                           motion=None if a["motion"] is None else float(a["motion"]))
        if v != "ok":
            key = v if v in ("frozen", "too_short") else "bad_image"
            if v in NEVER_EF or self.gate_mode == "block":
                out.update(status="rejected", message=MSG[key].format(c=p * 100)); return out
            out["warnings"].append(MSG["warn"].format(c=p * 100))
        ef, seeds = self.ef_predict(clip)
        out.update(ef_raw=float(ef), ef=round(float(ef), 1), ef_seeds=[round(float(x), 1) for x in seeds], low_ef=bool(ef < self.cut),
                   status="ok" if v == "ok" else "ok_with_warning")
        if out["low_ef"]:
            out["warnings"].append(MSG["low_ef"].format(cut=self.cut))
        return out