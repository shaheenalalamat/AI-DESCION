"""
ef_model.py - the EF model of step 8 / step 9 (3D CNN, 3 seeds, mean ensemble).
Net and the 3-window prediction are copied from step9_test.py; weights final_seed0.pt / final_seed1.pt / final_seed2.pt.
"""
import numpy as np, torch, torch.nn as nn

FR, MU, SD = 32, 55.0, 15.0

def cb(i, o, k=(3, 3, 3), s=(1, 1, 1)):
    return nn.Sequential(nn.Conv3d(i, o, k, stride=s, padding=tuple(x // 2 for x in k), bias=False), nn.BatchNorm3d(o), nn.ReLU(True))
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(cb(1, 16, (3, 5, 5), (1, 2, 2)), cb(16, 32), nn.MaxPool3d((1, 2, 2)), cb(32, 64), nn.MaxPool3d((2, 2, 2)),
                            cb(64, 128), nn.MaxPool3d((2, 2, 2)), cb(128, 256), nn.AdaptiveAvgPool3d(1))
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, x): return s.head(s.f(x).flatten(1)).squeeze(1)

def load_models(paths, dev):
    models = []
    for p in paths:
        m = Net().to(dev); m.load_state_dict(torch.load(str(p), map_location=dev)); models.append(m.eval())
    return models

@torch.no_grad()
def predict_ensemble(models, clip, dev):
    """clip: (64, 112, 112) uint8. Returns (ensemble EF, [EF of each seed]). Each seed = mean of the windows starting at 0, 16, 32."""
    amp = dev.type == "cuda"
    seeds = []
    for m in models:
        ps = []
        for s in (0, 16, 32):
            x = torch.from_numpy(np.ascontiguousarray(clip[None, s:s + FR])).to(dev).float().div(255).unsqueeze(1)
            with torch.autocast(dev.type, enabled=amp):
                ps.append(m(x).float())
        seeds.append(float(torch.stack(ps).mean(0).cpu().numpy()[0]) * SD + MU)
    return float(np.mean(seeds)), seeds
