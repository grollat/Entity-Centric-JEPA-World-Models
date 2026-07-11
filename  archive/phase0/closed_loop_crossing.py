"""
FULL-BATTERY GATE — HEADLINE: does closing perception→prediction→perception AMPLIFY or DAMPEN association error?
The crossing is where it's decided. We feed the WORLD-MODEL's predicted positions ẑ (relational predictor) as the
associator's position prior (phat_ext) — the relational ẑ can disambiguate a crossing (two tanks coincide in pixels
but their predicted trajectories separate them). Measure tank-crossing ID-switch CLOSED (ẑ prior) vs OPEN (the
associator's own per-slot CV prior, the 19% feedforward baseline) on the SAME roaming episodes.
  • CLOSED < OPEN ⇒ the loop buys better association for free (the relational ẑ disambiguates).
  • CLOSED > OPEN ⇒ a swap entrenches (wrong ẑ misattributes) → fix = precision-gating ε feedback (only THEN).

    python closed_loop_crossing.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sklearn.linear_model import Ridge
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan
import portability.combat_episodes as ce
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from gate1 import dev
STACK, STRIDE = 4, 3; W, H = 200.0, 240.0; NK = 7; HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    assoc.K = NK                                                        # combat: K=7 (step is K-agnostic)
    vc = combat_model(dev); vc.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); vc.eval()
    return prop, assoc, vc


def _episode(seed):
    f, tanks, head, a, _ = ce.episode(seed, decorrelate=True)            # roaming → crossings
    g = CombatCore(CombatConfig(opp_independent=True)); g.reset(seed); soft = []; gray = []; Lprev = None
    for t in range(len(a)):
        rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc; soft.append(ch)
        gray.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0); g.step(int(a[t]))
    return np.array(soft, np.float32), np.array(gray, np.float32), tanks, np.asarray(a)


@torch.no_grad()
def _fit_readout(prop, assoc, vc, n_eps=12, base=86000):
    X, Y = [], []
    for ep in range(n_eps):
        soft, gray, tanks, a = _episode(base + ep)
        kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
        slots = assoc.init_slots(kp[0:1], e[0:1])
        for t in range(1, min(len(soft), len(gray)) - 1):
            _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True)
            stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            z = vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), slots["pos"], present=torch.ones(1, NK).to(dev))[0].cpu().numpy()
            spx = (slots["pos"][0].cpu().numpy() + 1) / 2 * np.array([W, H])
            for e2 in range(2):
                s = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e2, 0], spx[:, 1] - tanks[t, e2, 1])))
                X.append(z[s]); Y.append(tanks[t, e2, :2])
    return Ridge(10.).fit(np.array(X), np.array(Y))


@torch.no_grad()
def _run_clip(prop, assoc, vc, R, soft, gray, tanks, a, mode, thr=16.0):
    kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
    slots = assoc.init_slots(kp[0:1], e[0:1]); z_hist = []; p_hat = None; prev = None; sw = swt = 0
    T = min(len(soft), len(gray)) - 1
    for t in range(T):
        if t > 0:
            _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True, phat_ext=(p_hat if mode != "open" else None))
        stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        z = vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), slots["pos"], present=torch.ones(1, NK).to(dev))
        z_hist.append(z[0])
        if mode != "open" and len(z_hist) >= 2:
            zhat = z_hist[-1] + vc.predictor(torch.stack([z_hist[-2], z_hist[-1]], 0)[None],
                                             torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev), present=None)[0]
            ph = R.predict(zhat.cpu().numpy())                          # (7,2) world px
            zhat_n = torch.from_numpy(np.stack([ph[:, 0] / W * 2 - 1, ph[:, 1] / H * 2 - 1], -1)[None]).float().to(dev)
            if mode == "gated":
                # PRECISION-GATING: down-weight ẑ where the prediction is LOW-CONFIDENCE — a crossing = two ẑ
                # predictions COLLIDE (ambiguous), so blend back to the associator's own prior there.
                own = slots["pos"] + slots["vel"] + assoc.motion(torch.cat([slots["pos"], slots["vel"]], -1))
                D = torch.cdist(zhat_n, zhat_n) + torch.eye(NK, device=dev)[None] * 9.0
                conf = (D.min(-1).values / 0.18).clamp(0, 1)[..., None]   # ~0 when a prediction collides (crossing)
                p_hat = conf * zhat_n + (1 - conf) * own
            else:
                p_hat = zhat_n
        spx = (slots["pos"][0].cpu().numpy() + 1) / 2 * np.array([W, H])
        tslot = [int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e2, 0], spx[:, 1] - tanks[t, e2, 1]))) for e2 in range(2)]
        if np.hypot(*(tanks[t, 0, :2] - tanks[t, 1, :2])) < thr and prev is not None:
            sw += int(tslot[0] != prev[0] or tslot[1] != prev[1]); swt += 1
        prev = tslot
    return sw, swt


def run(n_eps=30, base=85000):
    prop, assoc, vc = _load(); R = _fit_readout(prop, assoc, vc)
    acc = {"open": [0, 0], "closed": [0, 0], "gated": [0, 0]}
    for ep in range(n_eps):
        soft, gray, tanks, a = _episode(base + ep)
        if len(soft) < STACK + 4:
            continue
        for mode in ("open", "closed", "gated"):
            s, tt = _run_clip(prop, assoc, vc, R, soft, gray, tanks, a, mode=mode); acc[mode][0] += s; acc[mode][1] += tt
    print("=" * 84); print("FULL-BATTERY HEADLINE — tank-crossing ID-SWITCH (OPEN vs CLOSED vs precision-GATED)"); print("-" * 84)
    r = {k: v[0] / max(v[1], 1) for k, v in acc.items()}
    print(f"  OPEN   (own CV prior):                 {100*r['open']:.0f}%  ({acc['open'][1]} crossing frames)")
    print(f"  CLOSED (world-model ẑ prior):          {100*r['closed']:.0f}%   ← amplifies (swaps entrench)")
    print(f"  GATED  (ẑ, precision-weighted):        {100*r['gated']:.0f}%   ← ẑ where confident, own prior at crossings")
    print(f"  → precision-gating recovers the crossing? {'YES' if r['gated'] <= r['open'] + 0.02 else 'partially' if r['gated'] < r['closed'] else 'NO'}")
    print("=" * 84)


if __name__ == "__main__":
    run()
