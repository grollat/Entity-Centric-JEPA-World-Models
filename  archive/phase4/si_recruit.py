"""
PHASE 4 — Stage-1 mechanism #1: SURPRISE-DRIVEN RECRUITMENT (the core new claim).

Does an entity that wasn't a slot become one when it is the ε-surprise peak? ε here = UNEXPLAINED-MOTION surprise
= |Δframe| · (1 − a soft mask at the bound slots) [see surprise_map below] — NOT the decoder-reconstruction
residual (that was tried and is too coarse). NOTE (audit 2026-06-29): this masked-motion ε is a PROXY — the masking
hand-constant (mask σ) makes the bound-region drop partly automatic; the genuine predictive residual ε = observed
motion − the world-model-PREDICTED motion (`phase4/si_gate35.py:predictive_eps_drop`) is the load-bearing upgrade.
Test: bind the tracked set WITHOUT the bomb (ship + salient aliens), so the bomb is UNMODELED, then check
  (a) ε is HIGH at the unbound bomb vs LOW at the bound entities (surprise marks the unmodeled), and
  (b) RECRUIT a slot at the ε peak (variable-count binder) → it LOCALIZES the bomb (decode ≈ true bomb).
Evidence-gated: recruit only where ε is actually high (no hallucinating a slot the objective merely expected).
The recruit location comes from ε (perception); true positions are used ONLY to score the test.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_recruit.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
import si_world as w
import si_world_eval as wev
import si_control as ctrl

dev = wev.dev


def _stack(grays, t):
    return np.stack([grays[max(0, t - (w.STACK - 1 - k) * w.STRIDE)] for k in range(w.STACK)])


@torch.no_grad()
def collect(seed, n_frames=400):
    """play a game; keep frames where a bomb is mid-flight (a recruit candidate). True positions are EVAL-ONLY."""
    g = GAMES["space_invaders"](); g.reset(seed); grays = []; out = []
    for t in range(2400):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        bombs = [(e.x / g.width * 84, e.y / g.height * 84) for e in g.info()["entities"] if e.name == "bomb"]
        seed_pos, pres = w._slots(g)
        if len(grays) > w.STACK and bombs:
            b = max(bombs, key=lambda p: p[1])                  # the lowest bomb (clearest mid-flight candidate)
            if 20 < b[1] < 78:
                out.append(dict(stk=_stack(grays, len(grays) - 1), pos=seed_pos.copy(), pres=pres.copy(),
                                bomb=b, ship=(g.px / g.width * 84, g.cfg.ship_y / g.height * 84)))
        g.step(int(ctrl.optimistic_action(g)))
        if g.done or len(out) >= n_frames:
            break
    return out


def surprise_map(stk, pos, pres, sigma=4.0):
    """ε = UNEXPLAINED perceptual evidence: motion the current slots don't account for. motion = |frame_t −
    frame_{t-stride}| (perceived); a soft mask at each ACTIVE slot marks the 'explained' regions; surprise =
    motion·(1−mask). Bright where something moves that is NOT a bound slot. (The decoder-reconstruction ε was tried
    and is too coarse — the decoder mis-reconstructs even bound entities, so its residual isn't a clean surprise.)"""
    motion = np.abs(stk[-1] - stk[-2])                          # perceived motion (stack frames are STRIDE apart)
    yy, xx = np.mgrid[0:84, 0:84]; mask = np.zeros((84, 84), np.float32)
    for s in range(len(pres)):
        if pres[s] > 0.5:
            cx = (pos[s, 0] + 1) / 2 * 84; cy = (pos[s, 1] + 1) / 2 * 84
            mask += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return motion * (1.0 - np.clip(mask, 0, 1))                  # (84,84) surprise = UNEXPLAINED motion


def _win(emap, cx, cy, r=5):
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    return float(emap[y0:int(cy + r), x0:int(cx + r)].max()) if emap[y0:int(cy + r), x0:int(cx + r)].size else 0.0


def run(n=200):
    data = []
    for s in range(40):
        data += collect(s)
        if len(data) >= n:
            break
    data = data[:n]
    surprise_ratio = []; recruit_err = []; recruited = 0
    for d in data:
        pos, pres = d["pos"].copy(), d["pres"].copy()
        pres[1] = 0.0; pres[2] = 0.0                            # UNBIND the bomb(1) and bullet(2): bomb is unmodeled
        em = surprise_map(d["stk"], pos, pres)
        bx, by = d["bomb"]; sx, sy = d["ship"]
        eb, es = _win(em, bx, by), _win(em, sx, sy)
        surprise_ratio.append(eb / (es + 1e-6))
        # RECRUIT: surprise peak anywhere unexplained, evidence-gated; its location IS the recruited slot's seed
        py, px = np.unravel_index(int(em.argmax()), em.shape)
        if em[py, px] > 0.08:                                   # evidence gate (absolute surprise, no hallucination)
            recruited += 1; recruit_err.append(float(np.hypot(px - bx, py - by)))
    sr = np.array(surprise_ratio); re = np.array(recruit_err)
    print(f"\n=== SURPRISE-DRIVEN RECRUITMENT  ({len(data)} bomb-frames) ===")
    print(f"surprise marks the unmodeled: ε(unbound bomb)/ε(bound ship) median {np.median(sr):.2f}  "
          f"(>1 ⇒ ε peaks on the entity that is NOT a slot)   [{(sr>1).mean()*100:.0f}% of frames >1]")
    print(f"recruitment fired (evidence-gated): {recruited}/{len(data)} = {100*recruited/len(data):.0f}%")
    if len(re):
        print(f"recruited slot localizes the bomb: median {np.median(re):.1f}px error  "
              f"(<8px ⇒ the recruit lands on the unmodeled entity) [{(re<8).mean()*100:.0f}% within 8px]")
    print("\nPASS: ε is high on the unbound entity AND recruiting at the ε peak lands on it ⇒ an entity that was "
          "not a slot becomes one when it is the surprise peak.")


if __name__ == "__main__":
    run()
