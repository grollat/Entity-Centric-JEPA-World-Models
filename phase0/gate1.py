"""
GATE 1 — Stage-A proposer alone. Two checks, all 3 games (phase2 sim; soft-colour+M1 → proposer, grayscale →
the frozen binder at the proposer's positions):
  (1a) COVERAGE — presence-thresholded detections cover the true entities ≥ the per-game seeds.
  (1b) ORACLE-IDENTITY BINDING R² → +1.00 — assign each detection to its nearest TRUE entity (perfect identity,
       the proposer's own sub-pixel positions), bind the FROZEN model, decode → must hit the fixed-count
       reference. Isolates the proposer's PRECISION from association (the whole attribution rests on this).

    python gate1.py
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
from sklearn.metrics import r2_score
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
import m1_opponency as m1
from proposer import Proposer
from train_proposer import _chan, ACTS, GAP
from jepa.models import EntityJEPA

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HERE = os.path.dirname(os.path.abspath(__file__)); STACK, STRIDE = 4, 3
PRES_THR = 0.5


def _load_proposer():
    m = Proposer(K=8, C=128, in_ch=4).to(dev); m.load_state_dict(torch.load(os.path.join(HERE, "proposer.pt"), map_location=dev)["model"]); m.eval(); return m


def _pong_model():
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=3, motion_content=True).to(dev)
    m.load_state_dict(torch.load(os.path.join(_P2, "portability", "entity_jepa_pong.pt"), map_location=dev)["model"], strict=False)
    m.eval(); return m


def _entities_true(game, info):
    W, Hh = game.width, game.height
    return [(e.name, e.x / W * 84, e.y / Hh * 84) for e in info["entities"]]


@torch.no_grad()
def _collect(game_name, n_eps, base):
    """returns per-frame: proposer detections (px, presence), grayscale-stack binder input, true entities (px)."""
    prop = _load_proposer(); out = []
    for ep in range(n_eps):
        g = GAMES[game_name](); g.reset(base + ep); rng = np.random.default_rng(base + ep); acts = ACTS[game_name]
        soft, gray, trues = [], [], []; Lprev = None
        for t in range(70):
            rgb = render_soft(g, Renderer); ch, L = _chan(rgb, Lprev); Lprev = L
            soft.append(ch); gray.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            trues.append(_entities_true(g, g.info())); _, _, done = g.step(int(rng.choice(acts)))
            if done:
                g.reset(base + 9000 + t)
        soft = np.array(soft, np.float32); gray = np.array(gray, np.float32)
        kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
        det_px = ((kp.cpu().numpy() + 1) / 2 * 84)                         # (T,K,2) px
        out.append(dict(det=det_px, pres=pres.cpu().numpy(), gray=gray, trues=trues, soft=soft))
    return out


def coverage(eps, name, tol):
    hit = tot = 0; errs = []; spur = sp_tot = 0                           # coverage + spurious gated together (item 3)
    for ep in eps:
        for t in range(len(ep["trues"])):
            dets = ep["det"][t][ep["pres"][t] > PRES_THR]
            for _, tx, ty in ep["trues"][t]:
                tot += 1
                if len(dets):
                    e = float(np.min(np.hypot(dets[:, 0] - tx, dets[:, 1] - ty))); errs.append(e)
                    if e < tol:
                        hit += 1
            for dx, dy in dets:                                          # spurious: a present det near NO entity
                sp_tot += 1
                if all(np.hypot(dx - tx, dy - ty) >= tol for _, tx, ty in ep["trues"][t]):
                    spur += 1
    errs = np.array(errs); spur_rate = 100 * spur / max(sp_tot, 1)
    # DIRECT precision (no binding/R² confound): median nearest-det error among COVERED entities (e<tol) and ≤2px.
    cov = errs[errs < tol]
    print(f"  {name} coverage @{tol}px: {100*hit/max(tot,1):.0f}%  spurious {spur_rate:.0f}%  "
          f"| covered-median err {np.median(cov) if len(cov) else float('nan'):.1f}px, ≤2px {100*np.mean(errs < 2):.0f}%")
    return hit / max(tot, 1)


@torch.no_grad()
def oracle_binding(eps, model, entity_names, n_dynamic, cov_tol=6.0):
    """assign each true entity its NEAREST proposer detection (oracle identity) → bind frozen model → slot→pos R².
    Records per entity-frame whether it was COVERED (nearest det < cov_tol px) → the conditional probe that
    ISOLATES precision from coverage: R² on covered-only frames tests precision with coverage held perfect."""
    Z = {n: [] for n in entity_names}; P = {n: [] for n in entity_names}; COV = {n: [] for n in entity_names}
    for ep in eps:
        gray = ep["gray"]
        for t in range(STACK, len(gray) - 1):
            stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            dets = ep["det"][t]
            seedpos = []; covs = []
            for j, (nm, tx, ty) in enumerate(ep["trues"][t][:n_dynamic]):
                d = np.hypot(dets[:, 0] - tx, dets[:, 1] - ty)
                k = int(np.argmin(d)) if len(d) else 0
                seedpos.append([dets[k, 0] / 84 * 2 - 1, dets[k, 1] / 84 * 2 - 1])
                covs.append(len(d) > 0 and d[k] < cov_tol)
            seedpos = np.array(seedpos, np.float32)
            zt = model.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                                 torch.from_numpy(seedpos)[None].to(dev))[0].cpu().numpy()
            for j, (nm, tx, ty) in enumerate(ep["trues"][t][:n_dynamic]):
                Z[nm].append(zt[j]); P[nm].append([tx, ty]); COV[nm].append(covs[j])
    print(f"  oracle-identity binding (slot→position R²)  [all frames | COVERED-only (<{cov_tol:.0f}px det) — isolates precision]:")
    for nm in entity_names:
        if len(Z[nm]) < 30:
            continue
        cov = np.array(COV[nm])
        # PER-AXIS R² (item 4): a fixed-axis entity (Pong player paddle x≈const) gives x-R²≈undefined that drags
        # variance-weighted R² to ~0 — report x and y separately + median px-error so binding is read honestly.
        def per_axis(X, Y):
            c = int(0.7 * len(X)); rr = []
            for ax in range(2):
                if Y[:, ax].std() < 1.0:
                    rr.append(float("nan")); continue
                R = Ridge(10.0).fit(X[:c], Y[:c, ax]); rr.append(r2_score(Y[c:, ax], R.predict(X[c:])))
            Rxy = Ridge(10.0).fit(X[:c], Y[:c]); err = np.median(np.hypot(*(Y[c:] - Rxy.predict(X[c:])).T))
            return rr[0], rr[1], err
        Xc, Yc = (np.array(Z[nm])[cov], np.array(P[nm])[cov]) if cov.sum() >= 30 else (np.array(Z[nm]), np.array(P[nm]))
        rx, ry, err = per_axis(Xc, Yc)
        print(f"    {nm:>9}: covered Rx {rx:+.2f} Ry {ry:+.2f}  med-err {err:.1f}px  (coverage {100*cov.mean():.0f}%)")


def run():
    print("=" * 80); print("GATE 1 — Stage-A proposer (coverage + oracle-identity binding)"); print("-" * 80)
    cb = _collect("combat", 10, 50000); coverage(cb, "combat", 8)
    pg = _collect("pong", 8, 200); coverage(pg, "pong", 6)
    bk = _collect("breakout", 8, 300); coverage(bk, "breakout", 6)
    print("-" * 80); print("PONG oracle-binding (frozen pong model):")
    oracle_binding(pg, _pong_model(), ["ball", "paddle", "opponent"], 3)
    print("=" * 80)


if __name__ == "__main__":
    run()
