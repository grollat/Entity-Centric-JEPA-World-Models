"""
PHASE 4 — perception-only value PRECHECK (Stage 1, scaffold #1 removal): does V(s) hold its AUC when fed PERCEIVED
inputs instead of the oracle entity state? Decisive foundation test before building recruitment / policy on top.

PERCEPTION-ONLY inputs (the model never reads g.info / sim-config / oracle types here):
  • candidates = the proposer's DETECTIONS — jittery position `kp`, presence, 16-d appearance `e` (perceived
    "type"), and velocity from frame-to-frame ASSOCIATION (perceived motion, not sim-config velocity);
  • field gist = statistics of the M1 EVIDENCE map (motion ∪ chroma) — the perceptual field, not oracle counts.
g.step / render produce the sensory frame (allowed); the terminal win/lose is the label (allowed). The VALUE reads
only perception. (Data-gen policy is offline and may be anything; only the value INPUT must be perceived.)

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_perceived_value.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
from softcolor import render_soft
from train_proposer import _chan
from proposer import Proposer
import m1_opponency as m1
import si_attention as A
import si_control as ctrl
from field_precheck import dodge_policy

dev = A.dev
K = 8; FDIM = 2 + 2 + 16; GDIM = 6                              # kp(2)+vel(2)+appearance(16);  perceptual field gist
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "si_perceived_value.pt")


def _proposer():
    m = Proposer(K=K, C=128, in_ch=4).to(dev)
    m.load_state_dict(torch.load(os.path.join(_P0, "proposer_si.pt"), map_location=dev)["model"]); m.eval(); return m


@torch.no_grad()
def perceive(g, prop, prev):
    """one frame → (cand_feats[K,FDIM], mask[K], field_gist[GDIM]) from PERCEPTION ONLY, + carry for next frame."""
    rgb = render_soft(g, Renderer); ch, L = _chan(rgb, prev["L"] if prev else None)        # M1 channels (perception)
    kp, pres, e, _ = prop.detect(torch.from_numpy(ch[None]).float().to(dev))
    kp = kp[0].cpu().numpy(); pres = pres[0].cpu().numpy(); e = e[0].cpu().numpy()
    vel = np.zeros((K, 2), np.float32)                                                       # perceived velocity (assoc)
    if prev is not None:
        pk, pp = prev["kp"], prev["pres"]
        for i in range(K):
            if pres[i] > 0.3:
                d = np.hypot(pk[:, 0] - kp[i, 0], pk[:, 1] - kp[i, 1]) + (pp < 0.3) * 9
                j = int(np.argmin(d))
                if d[j] < 0.18:
                    vel[i] = kp[i] - pk[j]
    feats = np.concatenate([kp, vel * 5.0, e], -1).astype(np.float32)                        # (K, FDIM)
    mask = pres > 0.3
    # perceptual FIELD gist from the M1 evidence map (motion ∪ chroma) — no oracle counts/positions
    motion = ch[3]; chroma = np.abs(ch[1] - 0.5) + np.abs(ch[2] - 0.5)
    ev = np.maximum(motion - 0.04, 0) + np.maximum(chroma - 0.05, 0)                         # (84,84)
    tot = ev.sum() + 1e-6; yy = np.arange(84)[:, None]
    cy = float((ev * yy).sum() / tot) / 84.0                                                 # evidence centroid height
    rows = ev.sum(1); active = np.where(rows > rows.max() * 0.15 + 1e-6)[0]
    low = (active.max() / 84.0) if len(active) else 0.0                                      # lowest active row (→ danger)
    cols = ev.sum(0); acx = np.where(cols > cols.max() * 0.15 + 1e-6)[0]
    spread = ((acx.max() - acx.min()) / 84.0) if len(acx) else 0.0
    gist = np.array([float(ev.mean()), cy, low, spread, float((pres > 0.3).mean()),
                     min(g.steps / g.cfg.max_steps, 1.0)], np.float32)                       # last = own clock (proprioceptive)
    return feats, mask, gist, dict(kp=kp, pres=pres, L=L)


def gen(n_eps=80, base=30000):
    pols = ["opt", "rand", "nododge", "dodgeonly"]; prop = _proposer(); data = []
    for ep in range(n_eps):
        pol = pols[ep % len(pols)]; g = GAMES["space_invaders"](); g.reset(base + ep)
        rng = np.random.default_rng(base + ep); prev = None; rows = []
        for t in range(2400):
            f, mask, gist, prev = perceive(g, prop, prev); rows.append((f, mask, gist))
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice([LEFT, RIGHT, FIRE, NOOP]))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            _, _, done = g.step(int(a))
            if done:
                break
        data.append(dict(rows=rows, Y=1.0 if g.alive.sum() == 0 else 0.0))
    wins = sum(d["Y"] for d in data)
    print(f"perceived data: {len(data)} eps ({wins:.0f} win/{len(data)-wins:.0f} lose), "
          f"{sum(len(d['rows']) for d in data)} states", flush=True)
    return data


if __name__ == "__main__":
    tr = gen(80, 30000); te = gen(24, 50000)
    m = A.AttnValue(fdim=FDIM, gdim=GDIM).to(dev)                # perceived feature/gist dims
    m = A.train_mc(tr, m); print("perceived MC  test", end=""); auc_mc, _ = A.gate(m, te)
    torch.save({"model": m.state_dict(), "fdim": FDIM, "gdim": GDIM}, CKPT)   # MC model (TD collapses on perceived)
    print(f"saved {CKPT}")
    md = A.train_td(tr, A.AttnValue(fdim=FDIM, gdim=GDIM).to(dev)); print("perceived TD  test", end=""); auc_td, _ = A.gate(md, te)
    print(f"\nORACLE reference: AUC ~0.89-0.92.   PERCEIVED: MC {auc_mc:.2f} / TD {auc_td:.2f}")
    print("PASS if perceived AUC holds ~0.85+ → V survives perception; the perception-only foundation is viable.")
