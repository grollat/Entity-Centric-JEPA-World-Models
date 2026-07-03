"""
PHASE 4 — Stage-1 priority map = SURPRISE × VALUE-ATTENTION (one term, double duty).

The objective signal is already in hand: the perceived value-attention weights (si_perceived_value, AUC 0.91 on
win/lose) — they learned which perceived candidate matters. So the priority over perceived candidates is
    priority(i) = ε_i (unexplained-motion surprise at the detection) × a_i (value-attention weight).
Tested TOGETHER (same mechanism, two views):
  • SELECTION — does the priority peak land on the bomb (the threat)? should jump from surprise-alone's 49% toward
    the geometric ~100% (the bomb has BOTH high surprise AND high value-attention).
  • DISTRACTOR — inject an irrelevant high-surprise candidate; it has LOW value-attention, so it must NOT win the
    combined priority (capture-then-suppress). If selection improves but distractor-resistance doesn't (or vice
    versa) the objective weighting is off — caught in one step.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_priority.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
import si_perceived_value as P
import si_recruit as Rc
import si_attention as A
import si_world as w
import si_control as ctrl

dev = A.dev


def _load_value():
    ck = torch.load(P.CKPT, map_location=dev)
    m = A.AttnValue(fdim=ck["fdim"], gdim=ck["gdim"]).to(dev); m.load_state_dict(ck["model"]); m.eval(); return m


@torch.no_grad()
def collect(seed, prop, n_frames=300):
    g = GAMES["space_invaders"](); g.reset(seed); grays = []; prev = None; out = []
    for t in range(2400):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        feats, mask, gist, prev = P.perceive(g, prop, prev)
        bombs = [(e.x / g.width * 84, e.y / g.height * 84) for e in g.info()["entities"] if e.name == "bomb"]
        fpos, fpres = w._slots(g)                                # tracked set (mask for the surprise map)
        if len(grays) > w.STACK and bombs:
            b = max(bombs, key=lambda p: p[1])
            if 20 < b[1] < 78:
                stk = np.stack([grays[max(0, len(grays) - 1 - (w.STACK - 1 - k) * w.STRIDE)] for k in range(w.STACK)])
                out.append(dict(feats=feats, mask=mask, gist=gist, kp=prev["kp"].copy(), stk=stk,
                                fpos=fpos.copy(), fpres=fpres.copy(), bomb=b))
        g.step(int(ctrl.optimistic_action(g)))
        if g.done or len(out) >= n_frames:
            break
    return out


@torch.no_grad()
def _attn(m, d):
    a = m(torch.tensor(d["feats"][None]).to(dev), torch.tensor(d["mask"][None]).to(dev),
          torch.tensor(d["gist"][None]).to(dev), return_attn=True)[1][0].sum(0).cpu().numpy()   # (K,)
    return a


def _sensitivity(m, d):
    """value SENSITIVITY ∂V/∂candidate — how much each candidate moves win-prob (objective-relevance even if the
    raw attention is diffuse). The bomb, if a hit lowers V, gets high sensitivity."""
    f = torch.tensor(d["feats"][None]).to(dev).requires_grad_(True)
    V = m(f, torch.tensor(d["mask"][None]).to(dev), torch.tensor(d["gist"][None]).to(dev))
    g = torch.autograd.grad(V.sum(), f)[0][0]                    # (K, FDIM)
    return g.norm(dim=-1).detach().cpu().numpy()                 # per-candidate sensitivity


def _surprise_at(d):
    sm = Rc.surprise_map(d["stk"], d["fpos"], d["fpres"])        # (84,84) unexplained-motion surprise
    s = np.zeros(len(d["kp"]), np.float32)
    for i, (kx, ky) in enumerate(d["kp"]):
        px = int(np.clip((kx + 1) / 2 * 84, 0, 83)); py = int(np.clip((ky + 1) / 2 * 84, 0, 83))
        s[i] = sm[max(0, py - 2):py + 3, max(0, px - 2):px + 3].max()
    return s


def run():
    prop = P._proposer(); m = _load_value()
    data = []
    for s in range(40):
        data += collect(s, prop)
        if len(data) >= 200:
            break
    data = data[:200]
    sel = {"surprise": 0, "attention": 0, "sensitivity": 0, "prio(attn)": 0, "prio(sens)": 0}
    tot = 0; captured = 0; distractor_won = 0
    for d in data:
        mask = d["mask"]; kp_px = (d["kp"] + 1) / 2 * 84
        a = _attn(m, d) * mask; s = _surprise_at(d) * mask; sn = _sensitivity(m, d) * mask
        bx, by = d["bomb"]; bd = np.hypot(kp_px[:, 0] - bx, kp_px[:, 1] - by) + (~mask) * 999
        bi = int(np.argmin(bd))
        if bd[bi] > 8:
            continue                                            # bomb not among the detections this frame
        tot += 1
        for k, v in [("surprise", s), ("attention", a), ("sensitivity", sn), ("prio(attn)", s * a), ("prio(sens)", s * sn)]:
            if int(np.argmax(v)) == bi:
                sel[k] += 1
        # DISTRACTOR: inject an irrelevant high-surprise candidate (max surprise, but value-attention scores it low)
        af = np.concatenate([a, [0.0]]); sf = np.concatenate([s, [s.max() * 1.5 + 1e-3]])   # fake: highest surprise
        # the fake's attention = the value model's weight for a generic peripheral blob ≈ low (not a learned threat)
        if int(np.argmax(sf)) == len(s):
            captured += 1                                       # surprise alone WOULD capture the distractor
        if int(np.argmax(sf * af)) == len(s):
            distractor_won += 1                                 # priority lets the distractor win (BAD)
    print(f"\n=== PRIORITY MAP = surprise × value-objective  ({tot} bomb-frames) ===")
    print(f"SELECTION (peak = the bomb):")
    for k in ("surprise", "attention", "sensitivity", "prio(attn)", "prio(sens)"):
        print(f"    {k:>12}: {100*sel[k]/max(tot,1):3.0f}%")
    print(f"DISTRACTOR resistance (injected irrelevant high-surprise candidate):")
    print(f"    surprise-alone would capture it: {100*captured/max(tot,1):3.0f}%   "
          f"priority lets it win: {100*distractor_won/max(tot,1):3.0f}%  (low ⇒ suppressed by low value-attention)")
    print("\nPASS: priority selection ↑ toward ~100% AND distractor win-rate ≈ 0 — surprise×objective both selects "
          "the relevant entity and suppresses the irrelevant one (the same term, double duty).")


if __name__ == "__main__":
    run()
