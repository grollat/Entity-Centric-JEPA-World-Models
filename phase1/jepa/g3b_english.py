"""
v2.1-for-the-paddle: make the model predict the paddle ENGLISH (hit-offset -> outgoing
angle), the aiming control G3b needs. Same recipe as the brick field: offset-rich data
(records_english) + inject the offset at the paddle bounce (masked to the paddle region,
predictor FROZEN) + train to match the true post-bounce slot. Gate = the english check
(predicted outgoing vx correlates with offset), which the base model failed (corr -0.37).
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.data import load_records
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.g2b_v21 import load_replays
from jepa.phaseb_rollout import fit_ball_readout

W, H = 200.0, 240.0
PADY = 220.0
def _norm(x, y): return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)
def in_paddle_region(by):
    return (by > PADY - 24) & (by < PADY + 8)


def build_paddle_cases(replays, stride):
    """ball approaching the paddle just before a paddle_bounce -> (ep, t_approach, offset)."""
    cases = []
    for ep, (f, s, g) in enumerate(replays):
        T = len(s) - 1
        for t in range(stride + 1, T - stride):
            if any("paddle_bounce" in e for e in s[t]["events"]):
                ba = s[t - 1]["ball"]; pa = s[t - 1]["paddle"]
                off = ba["x"] - pa["x"]
                if abs(off) <= 18 and ba["vy"] > 0:        # descending onto the paddle
                    cases.append((ep, t - 1, float(off)))
    return cases


@torch.no_grad()
def materialize(cases, replays, m, dev, stride):
    def stk(f, e):
        idx = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return f[idx].astype(np.float32) / 255.0
    Z0, Z1, Z2, OFF, BY = [], [], [], [], []
    B = 256
    for s0 in range(0, len(cases), B):
        ch = cases[s0:s0 + B]; o0, p0, o1, p1, o2, p2 = [], [], [], [], [], []
        for ep, t, off in ch:
            f, s, g = replays[ep]
            def pv(tt):
                b = s[tt]["ball"]; pd = s[tt]["paddle"]; return np.stack([_norm(b["x"], b["y"]), _norm(pd["x"], PADY)])
            o0.append(stk(f, t - stride)); p0.append(pv(t - stride))
            o1.append(stk(f, t)); p1.append(pv(t))
            o2.append(stk(f, t + stride)); p2.append(pv(t + stride))
            OFF.append(off); BY.append(s[t]["ball"]["y"])
        tt = lambda a: torch.from_numpy(np.stack(a)).to(dev)
        Z0.append(m.bind_cond(tt(o0), tt(p0)).cpu()); Z1.append(m.bind_cond(tt(o1), tt(p1)).cpu()); Z2.append(m.bind_cond(tt(o2), tt(p2)).cpu())
    return dict(z0=torch.cat(Z0), z1=torch.cat(Z1), z2=torch.cat(Z2),
                off=torch.tensor(OFF, dtype=torch.float32), by=torch.tensor(BY, dtype=torch.float32))


class PaddleEnglish(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inj = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, d))
        nn.init.zeros_(self.inj[-1].weight); nn.init.zeros_(self.inj[-1].bias)

    def pred_ball(self, m, z0, z1, off, by, act):
        f = (off / 16.0).unsqueeze(-1)
        inj = self.inj(f) * in_paddle_region(by).float()[:, None]   # masked to the paddle bounce
        z1m = z1.clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + inj
        return z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=PADDLE_SLOT)[:, BALL_SLOT]


def train(records_dir="data/records_english", stride=3, steps=2000, save="jepa/g3b_english.pt"):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    reps = load_replays(records_dir, sparse=True, limit=60)
    cases = build_paddle_cases(reps, stride)
    n_tr = int(len(cases) * 0.8)
    print(f"device={dev}; {len(cases)} paddle-bounce cases ({n_tr} train / {len(cases)-n_tr} held)")
    TR = materialize(cases[:n_tr], reps, m, dev, stride); HD = materialize(cases[n_tr:], reps, m, dev, stride)
    for D in (TR, HD):
        for k in D: D[k] = D[k].to(dev)
    pe = PaddleEnglish(cfg["d_slot"]).to(dev)
    opt = torch.optim.Adam(pe.parameters(), lr=1e-3)
    sig = (TR["z2"][:, BALL_SLOT] - TR["z1"][:, BALL_SLOT]).std().clamp_min(1e-3)
    n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        pred = pe.pred_ball(m, TR["z0"][bi], TR["z1"][bi], TR["off"][bi], TR["by"][bi], act)
        loss = (((pred - TR["z2"][bi][:, BALL_SLOT]) / sig) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0: print(f"  step {step:4d} | ball-align {loss.item():.4f}")
    torch.save({"pe": pe.state_dict(), "config": cfg}, save); print(f"saved {save}")
    gate(save, records_dir, stride, _m=m, _HD=HD, _reps=reps, _pe=pe)


@torch.no_grad()
def gate(ckpt, records_dir, stride, _m=None, _HD=None, _reps=None, _pe=None):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    if _m is None:
        _m, _ = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
        _reps = load_replays(records_dir, sparse=True, limit=60); cases = build_paddle_cases(_reps, stride)
        _HD = materialize(cases[int(len(cases)*0.8):], _reps, _m, dev, stride)
        for k in _HD: _HD[k] = _HD[k].to(dev)
        _pe = PaddleEnglish(cfg["d_slot"]).to(dev)
    _pe.load_state_dict(sd["pe"]); _pe.eval()
    Rball = fit_ball_readout(_m, load_records("data/records,data/records_rand", 20), dev, stride)
    act = torch.zeros(_HD["z1"].shape[0], dtype=torch.long, device=dev)
    # ENGLISH GATE: predicted post-bounce outgoing vx vs the true offset
    pred = _pe.pred_ball(_m, _HD["z0"], _HD["z1"], _HD["off"], _HD["by"], act)
    x_now = Rball(_HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 0]
    pred_vx = Rball(pred.cpu().numpy())[:, 0] - x_now
    base = _HD["z1"][:, BALL_SLOT] + _m.predictor(torch.stack([_HD["z0"], _HD["z1"]], 1), act, effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
    base_vx = Rball(base.cpu().numpy())[:, 0] - x_now
    off = _HD["off"].cpu().numpy()
    cc = np.corrcoef(off, pred_vx)[0, 1]; cb = np.corrcoef(off, base_vx)[0, 1]
    print("=" * 60)
    print(f"ENGLISH GATE (offset -> predicted outgoing vx), {len(off)} held cases:")
    print(f"   BASE model: corr {cb:+.2f}   v2.1-paddle: corr {cc:+.2f}  (base failed at -0.37; want > 0.6)")
    print(f"   {'PASS' if cc > 0.6 else 'FAIL'} — model {'NOW captures' if cc > 0.6 else 'still misses'} the english (aiming control)")
    print("=" * 60)
    np.savez("results/g3b_english_gate.npz", off=off, pred_vx=pred_vx, base_vx=base_vx, corr=cc)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--eval", action="store_true"); p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    if a.eval: gate("jepa/g3b_english.pt", "data/records_english", 3)
    else: train(steps=a.steps)
