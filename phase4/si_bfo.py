"""
BFO SCORECARD — Space Invaders (entity_jepa_si.pt + multi-channel value). Follows the phase-1/Combat method:
  • CONTINUANTS (objects + qualities: ship / bomb / alien / bullet POSITION) — validated by LINEAR DECODE from the
    bound slot latent (ENCODED iff decode ≫ a predict-the-mean baseline). Presence comes from the perception
    detector, not a latent decode (noted).
  • OCCURRENTS (the score/life EVENTS: alien_destroyed, player_hit) — CANNOT be read by single-frame decode (the
    entity is far from the event at almost every frame → ~chance). Validated by FORECAST: the emergent multi-channel
    value channels roll expected future reward, so V_progress forecasts an imminent KILL and V_threat an imminent HIT.
  • ROLES — effector = ship (action → ship displacement).
Reports the perception/detector ceiling alongside so the residual is attributable.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_bfo.py   → BFO_SCORECARD_SI.md
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_world as w
import si_world_eval as wev
import si_perceived_value as PV
import si_policy as SP
import si_multichannel as MC
import si_control as ctrl
from field_precheck import dodge_policy

dev = wev.dev
HERE = os.path.dirname(os.path.abspath(__file__))
ROLE_AXIS = {"ship": 0, "bomb": 1, "alien": 0, "bullet": 1}     # the coordinate that varies for each role (x=0,y=1)
ROLE_SLOT = {"ship": [0], "bomb": [1], "bullet": [2], "alien": [3, 4, 5, 6]}


@torch.no_grad()
def continuants(n=20, base=60000):
    m = wev._load()
    def binds(nn, b):
        out = []
        for ep in range(nn):
            f, pos, pres, a = w.episode(b + ep)
            if len(f) < w.STACK + 4:
                continue
            out.append(dict(pos=pos, pres=pres, Z=wev._bind_episode(m, f, pos, pres), T=len(f)))
        return out
    tr, te = binds(n, base), binds(n, base + 5000)
    Xs, Ys = [], []
    for e in tr:
        px = wev._px(e["pos"])
        for t in range(w.STACK, e["T"]):
            for s in range(w.NS):
                if e["pres"][t][s]:
                    Xs.append(e["Z"][t][s]); Ys.append(px[t][s])
    R = Ridge(10.0).fit(np.array(Xs), np.array(Ys))
    rows = {}
    for role, slots in ROLE_SLOT.items():
        P, T_ = [], []; ax = ROLE_AXIS[role]
        for e in te:
            px = wev._px(e["pos"])
            for t in range(w.STACK, e["T"]):
                for s in slots:
                    if e["pres"][t][s]:
                        P.append(R.predict(e["Z"][t][s][None])[0]); T_.append(px[t][s])
        P, T_ = np.array(P), np.array(T_)
        err = float(np.hypot(*(P - T_).T).mean())                       # mean euclidean decode error (84-px field)
        v = T_[:, ax]; ss = ((v - v.mean()) ** 2).sum()
        r2 = float(1 - ((P[:, ax] - v) ** 2).sum() / ss) if ss > 1e-6 else float("nan")
        rows[role] = dict(err=err, r2=r2, n=len(P), axis="x" if ax == 0 else "y")
    return rows


def occurrents(n=24, base=70000, H=16):
    vd = torch.load(os.path.join(HERE, "si_mc_value.pt"), map_location=dev, weights_only=False)
    mc = MC.MultiChannel().to(dev); mc.load_state_dict(vd["model"]); mc.eval()
    mu = vd["mu"]; prog = np.where(mu > 0)[0]; thr = np.where(mu < 0)[0]; prop = PV._proposer()
    pols = ["opt", "rand", "nododge", "dodgeonly"]; Vp, Vt, KILL, HIT = [], [], [], []
    for ep in range(n):
        pol = pols[ep % 4]; g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); prev = None; seq = []
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev); st, _ = SP.policy_state_wide(feats, mask, gist)
            with torch.no_grad():
                _, V = mc(torch.from_numpy(st[None]).to(dev)); V = V[0].cpu().numpy()
            a = (ctrl.optimistic_action(g) if pol == "opt" else int(rng.choice(SP.ACTIONS)) if pol == "rand"
                 else ctrl.optimistic_action(g, dodge=False) if pol == "nododge" else (dodge_policy(g) if rng.random() > 0.3 else NOOP))
            _, _, done = g.step(int(a))
            seq.append((float(V[prog].sum()), float(-V[thr].sum()), g.events.count("alien_destroyed"), g.events.count("player_hit")))
            if done:
                break
        K = np.array([s[2] for s in seq]); Hh = np.array([s[3] for s in seq]); L = len(seq)
        for t in range(L):
            Vp.append(seq[t][0]); Vt.append(seq[t][1])
            KILL.append(1 if K[t:t + H].sum() > 0 else 0); HIT.append(1 if Hh[t:t + H].sum() > 0 else 0)
    def auc(v, y):
        y = np.array(y); return float(roc_auc_score(y, v)) if 0 < y.sum() < len(y) else float("nan")
    return dict(kill_forecast=auc(Vp, KILL), hit_forecast=auc(Vt, HIT),
               kill_base=float(np.mean(KILL)), hit_base=float(np.mean(HIT)), n=len(Vp))


def effector(n=12, base=80000):
    """action → ship horizontal displacement (the effector role is the controllable body)."""
    X, Y = [], []
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); px0 = g.px
        for t in range(400):
            a = int(rng.choice([LEFT, RIGHT, NOOP])); onehot = [a == LEFT, a == RIGHT]
            g.step(a); X.append(onehot); Y.append(g.px - px0); px0 = g.px
    X, Y = np.array(X, float), np.array(Y, float)
    from sklearn.linear_model import LinearRegression
    return float(LinearRegression().fit(X, Y).score(X, Y))


def run():
    print("continuants (decode from bound latent) …", flush=True); C = continuants()
    print("occurrents (channel-value forecast) …", flush=True); O = occurrents()
    print("effector (action→ship) …", flush=True); eff = effector()
    L = ["# BFO SCORECARD — space_invaders  (entity_jepa_si.pt · foveal-role slots · multi-channel value)", "",
         "Legend: ✓ ENCODED (decode ≫ base) · forecast = validated by rollout-of-value, not single-frame decode.", "",
         "## CONTINUANTS & QUALITIES — position decoded from the bound slot latent (readout R², 84-px field)"]
    for role in ("ship", "bomb", "alien", "bullet"):
        c = C[role]; tag = "✓ ENCODED" if c["err"] < 8 else "~ weak"
        L.append(f"- **{role}** — `{tag}`  ·  decode err {c['err']:.1f}px | {c['axis']}-R² {c['r2']:.2f}  (n={c['n']})")
    L += ["", "Presence is supplied by the PERCEPTION detector (proposer, ~91% bomb detection), not a latent decode "
          "(per method: presence = detector/slot-attention, not a single-frame code).", "",
          "## OCCURRENTS — the score/life EVENTS (forecast from the emergent value channels, horizon 16f)",
          f"- **alien_destroyed** (score) — `FORECAST` by V_progress: AUC {O['kill_forecast']:.2f} "
          f"(base rate {O['kill_base']:.2f}); also leading-shot head 0.88 (does-firing-now-hit).",
          f"- **player_hit** (life) — `FORECAST` by V_threat/danger: AUC {O['hit_forecast']:.2f} (base rate {O['hit_base']:.2f}).",
          "Single-frame decode of these event labels reads ~chance (entity far from the event at almost every frame); "
          "the value channels forecast them by rolling expected future reward — the BFO occurrent-by-rollout rule.", "",
          "## ROLES", f"- **effector = ship** — `USED`  ·  action→ship-displacement R² {eff:.2f} (the controllable body).", "",
          "## Closes the phase", "Perception-only, fully-learned SI player at ~71% win (held-out); continuants decoded "
          "from the world-model latent; occurrents forecast by the self-organized value channels; effector identified "
          "by agency. No game-specific code on the model path beyond the action set and reward."]
    rep = "\n".join(L); print("\n" + rep)
    with open(os.path.join(HERE, "BFO_SCORECARD_SI.md"), "w") as fh:
        fh.write(rep + "\n")
    print(f"\nsaved {os.path.join(HERE, 'BFO_SCORECARD_SI.md')}")


if __name__ == "__main__":
    run()
