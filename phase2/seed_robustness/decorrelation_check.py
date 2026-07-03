"""
Binding-SEPARATION check (the control the Stage-2 report dropped). A high diagonal R² (opponent-slot decodes
opponent-position) does NOT prove the opponent is bound to its OWN slot — because the opponent TRACKS the
ball, opp_pos and ball_pos are correlated, so a ball slot decodes the opponent FOR FREE (binding ≠ position-
decodability, the paddle-tracks-ball confound). The honest test = the OFF-DIAGONAL on DECORRELATED data.

Here: full slot×entity R² matrix + specialization gap (diagonal − max off-diagonal) on TRACKING vs
RANDOM-opponent (decorrelated) eval data. If the ball↔opponent off-diagonal collapses under decorrelation,
the slots are separable (eval-metric artifact); if it stays high, they are genuinely entangled.

    python -m seed_robustness.decorrelation_check          # cheap: existing model, EntitySeed, track vs random
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from sim import PongCore, PongConfig, Renderer, NOOP, FIRE, UP, DOWN
from portability.entity_seed import EntitySeed
from portability.pong_episodes import ENT_ORDER
from portability.recipe_pong import N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, CKPT, TRANSP

W, H = 200.0, 240.0
OUT = os.path.dirname(os.path.abspath(__file__))


def gen(opp_policy, n_eps, base, n=200):
    """Pong episodes with the given opponent policy. Returns list of (frames01, actions, true(T,3,2))."""
    out = []
    for s in range(n_eps):
        g = PongCore(PongConfig(opp_policy=opp_policy)); g.reset(base + s)
        r = Renderer(g, 84, 84, grayscale=True); fb, acts, tru = [], [], []
        rng = np.random.default_rng(base + s)
        for t in range(n):
            fb.append(r.render().astype(np.float32) / 255.0)
            info = g.info(); tru.append([(e.x, e.y) for e in info["entities"]])
            ball = info["entities"][0]
            a = int(rng.choice([NOOP, UP, DOWN])) if rng.random() < 0.3 else (DOWN if ball.y > g.my_y else UP)
            g.step(a); acts.append(a)
        out.append((np.array(fb), np.array(acts), np.array(tru, np.float32)))
    return out


def _r2(z, y):
    A = np.hstack([z, np.ones((len(z), 1))]); c = np.linalg.lstsq(A, y, rcond=None)[0]
    return max(0.0, 1 - ((A @ c - y) ** 2).sum() / (((y - y.mean(0)) ** 2).sum() + 1e-9))


@torch.no_grad()
def matrix(m, seed_fn, episodes):
    """full slot×entity R² matrix over episodes. seed_fn(frames01, actions) -> (T, N_DYNAMIC, 2) seed pos."""
    Z, TR = [], []
    dev = next(m.parameters()).device
    for fb, acts, tru in episodes:
        sp = seed_fn(fb, acts)
        for t in range(STACK, len(fb) - 1):
            stk = np.stack([fb[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                     torch.from_numpy(sp[t].astype(np.float32))[None].to(dev))[0].cpu().numpy())
            TR.append(tru[t])
    Z = np.array(Z); TR = np.array(TR)
    tn = np.stack([TR[:, :, 0] / W * 2 - 1, TR[:, :, 1] / H * 2 - 1], -1)
    R = np.array([[_r2(Z[:, s], tn[:, e]) for e in range(len(ENT_ORDER))] for s in range(N_DYNAMIC)])
    # opp/ball correlation in the eval data (sanity that 'random' decorrelates)
    corr = np.corrcoef(TR[:, 0, 1], TR[:, 2, 1])[0, 1]   # ball_y vs opponent_y
    return R, corr


def report_matrix(tag, R, corr):
    # Hungarian-assign slots->entities by diagonal, then diagonal vs max off-diagonal per entity
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-R); slot_ent = {int(s): int(e) for s, e in zip(ri, ci)}
    print(f"--- {tag}  (ball_y↔opp_y corr = {corr:+.2f}) ---")
    print(f"  {'slot→entity':<16}" + "".join(f"{n:>10}" for n in ENT_ORDER))
    for s in range(N_DYNAMIC):
        e = slot_ent.get(s, -1)
        print(f"  slot{s}→{ENT_ORDER[e]:<10}" + "".join(f"{R[s, k]:>10.3f}" for k in range(len(ENT_ORDER))))
    for s, e in slot_ent.items():
        offs = [R[s, k] for k in range(len(ENT_ORDER)) if k != e]
        print(f"  {ENT_ORDER[e]:>9}: diag {R[s, e]:.3f}  max off-diag {max(offs):.3f}  "
              f"SPECIALIZATION GAP {R[s, e] - max(offs):+.3f}")
    return slot_ent


def cheap_check():
    dev = get_device()
    sd = torch.load(CKPT, map_location=dev)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    m.load_state_dict(sd["model"]); m.eval()
    es = EntitySeed(dev, TRANSP, num_actions=4)
    seed_fn = lambda fb, acts: es.seed_positions(fb, acts, N_DYNAMIC)[0]
    print("=" * 78)
    print("CHEAP PRECURSOR — existing entity_jepa_pong.pt + EntitySeed; the off-diagonal is the real test")
    print("=" * 78)
    for tag, pol, base in [("TRACKING opponent (correlated — what the report used)", "track", 900),
                           ("RANDOM opponent (DECORRELATED — the honest test)", "random", 1300)]:
        R, corr = matrix(m, seed_fn, gen(pol, 10, base))
        report_matrix(tag, R, corr)
        print()


def candidate_check(cands):
    """full-matrix specialization on DECORRELATED data for the retrained candidate models (saved by stage2),
    each eval'd with its OWN candidate seed. The decisive test: does a correct opponent seed (C1/C2) produce
    a SEPARATED opponent slot (positive gap) where C0's mis-seed fails (−0.899)?"""
    from portability.seed_candidates import SeedCandidates
    dev = get_device(); sc = SeedCandidates(dev, TRANSP, num_actions=4)
    eps = gen("random", 10, 1300)
    print("=" * 78); print("CANDIDATE CHECK — retrained models, DECORRELATED (random-opponent) data, own seed")
    print("=" * 78)
    for cand in cands:
        p = os.path.join(OUT, f"model_{cand}.pt")
        if not os.path.exists(p):
            print(f"  {cand}: no saved model ({p}) — run stage2 first"); continue
        m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                       pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
        m.load_state_dict(torch.load(p, map_location=dev)["model"]); m.eval()
        def seed_fn(fb, acts, _c=cand):
            chans, kp = sc.select(fb, acts, N_DYNAMIC, _c)
            return kp[:, chans]
        R, corr = matrix(m, seed_fn, eps)
        report_matrix(f"{cand} (decorrelated)", R, corr); print()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="cheap", choices=["cheap", "candidates"])
    ap.add_argument("--cands", default="C0,C1,C2")
    a = ap.parse_args()
    if a.mode == "cheap":
        cheap_check()
    else:
        candidate_check(a.cands.split(","))
