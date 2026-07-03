"""
G-bind GATE (probing phase). Does the Pong-trained binder produce slots that ENCODE the entities? For each
slot, fit a linear readout to each true entity's position (eval-only), Hungarian-match slots->entities, and
report per-entity position R². Also report the eval within-slot std (collapse check: ~0 std => dead slots).

    python -m portability.g_bind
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
from portability.seed_candidates import SeedCandidates
from portability.pong_episodes import load_episodes, ENT_ORDER
from portability.recipe_pong import N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, CKPT, TRANSP
from portability.separation_gate import separation, format_report

W, H = 200.0, 240.0
MODEL = CKPT             # canonical production model — now the C2-seeded entity_jepa_pong.pt (adopt complete)


def _r2(z, y):
    """linear readout R²: fit z(N,d)->y(N,2), return 1 - SSres/SStot (clipped at 0)."""
    A = np.hstack([z, np.ones((len(z), 1))])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = ((A @ c - y) ** 2).sum(); tot = ((y - y.mean(0)) ** 2).sum() + 1e-9
    return max(0.0, 1.0 - res / tot)


@torch.no_grad()
def run(n_eps=12, base_seed=900):
    dev = get_device()
    sd = torch.load(MODEL, map_location=dev)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    m.load_state_dict(sd["model"]); m.eval()
    seed = SeedCandidates(dev, TRANSP, num_actions=4)             # configurable perception channel (default C2)
    def seed_fn(fb, acts):
        chans, kp = seed.select(fb, acts, N_DYNAMIC); return kp[:, chans]
    Z, TRUE = [], []
    for f, ents, a in load_episodes(n_eps, base_seed=base_seed, kind="mix"):
        if len(f) < STACK + 2:
            continue
        fr = f.astype(np.float32) / 255.0
        sp = seed_fn(fr, a)
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            obs = torch.from_numpy(stk).float()[None].to(dev)
            pos = torch.from_numpy(sp[t]).float()[None].to(dev)
            z = m.bind_cond(obs, pos)[0].cpu().numpy()            # (K,d)
            Z.append(z); TRUE.append(ents[t])
    Z = np.array(Z); TRUE = np.array(TRUE)                        # (N,K,d), (N,3,4)
    std = Z.std(0).mean(-1)                                       # (K,) within-slot std
    # per (slot, entity) position R²; Hungarian for max total R²
    R = np.zeros((NUM_SLOTS, len(ENT_ORDER)))
    tn = np.stack([TRUE[:, :, 0] / W * 2 - 1, TRUE[:, :, 1] / H * 2 - 1], -1)   # (N,3,2) normalized
    for k in range(NUM_SLOTS):
        for e in range(len(ENT_ORDER)):
            R[k, e] = _r2(Z[:, k, :], tn[:, e, :])
    try:
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(-R[:N_DYNAMIC])           # match dynamic slots to entities
        pairs = list(zip(ri.tolist(), ci.tolist()))
    except Exception:
        pairs = [(i, i) for i in range(len(ENT_ORDER))]
    print("=" * 72)
    print(f"G-bind (probing) — {len(Z)} frames, slots={NUM_SLOTS}, seed mode={seed.mode}, model={os.path.basename(MODEL)}")
    print(f"  within-slot std (collapse check, healthy ~0.05-0.08): {np.round(std, 3).tolist()}")
    print("  [1] DIAGONAL position R² on CORRELATED play (CONFOUND-PRONE — high if entities move together):")
    for s, e in pairs:
        print(f"      slot{s} -> {ENT_ORDER[e]:9s} R² = {R[s, e]:.3f}")
    # [2] the STANDARD separation gate: decorrelated off-diagonal — the AUTHORITATIVE binding status
    sep = separation(m, seed_fn, "pong", N_DYNAMIC, W, H)
    print("  [2] SEPARATION GATE (decorrelated off-diagonal — the authoritative binding status):")
    print(format_report(sep))
    print("=" * 72)
    np.savez(os.path.join(_PHASE1.replace('phase1', 'phase2'), "results", "g_bind.npz"),
             R=R, std=std, pairs=np.array(pairs), sep_gap=str(sep["gap"]), sep_verdict=str(sep["verdict"]))


if __name__ == "__main__":
    run()
