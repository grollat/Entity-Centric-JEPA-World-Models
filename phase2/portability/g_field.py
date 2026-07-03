"""
G-field GATE (probing phase). The portability claim for the FIELD machinery: the rung-3 gated coupling
   corr_k = f(z_k, read_k) − f(z_k, ∅)
self-disables on a game with NO field. Pong's info.field is None, so every slot's field read is the empty
read ∅, and corr_k = f(z,∅) − f(z,∅) ≡ 0 by construction (the game-agnostic gate(0)=0 inductive bias). So the
SAME field-coupling module — unchanged — contributes exactly nothing on Pong and does not need per-game
removal. Here we confirm it numerically: ‖corr‖ = 0 and the predictor is bit-identical with/without it
(functional routing = 0).

    python -m portability.g_field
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
from jepa.gen2_geometric_read import GeomCoupling
from jepa.gen3_gated_coupling import gated_corr           # f(z,read) − f(z,∅)
from portability.seed_candidates import SeedCandidates
from portability.pong_episodes import load_episodes
from portability.recipe_pong import N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, CKPT, TRANSP


@torch.no_grad()
def run(n_eps=4, base_seed=980):
    dev = get_device()
    sd = torch.load(CKPT, map_location=dev)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    m.load_state_dict(sd["model"]); m.eval()
    seed = SeedCandidates(dev, TRANSP, num_actions=4)
    gc = GeomCoupling(d=32, cres=32, npts=9).to(dev)       # the field-coupling module, weights irrelevant here

    # bind a batch of Pong slots
    Z = []
    for f, ents, a in load_episodes(n_eps, base_seed=base_seed, kind="mix"):
        fr = f.astype(np.float32) / 255.0
        sp = seed.seed_positions(fr, a, N_DYNAMIC)
        for t in range(STACK, min(len(f) - 1, STACK + 60)):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            obs = torch.from_numpy(stk).float()[None].to(dev)
            pos = torch.from_numpy(sp[t]).float()[None].to(dev)
            Z.append(m.bind_cond(obs, pos)[0])
    z1 = torch.stack(Z)                                    # (B,K,32)
    B = z1.shape[0]

    # Pong has NO field -> the field read is the empty read for every slot
    empty_read = torch.zeros(B, 9 * 32, device=dev)
    corr = torch.stack([gated_corr(gc, z1[:, k], empty_read) for k in range(NUM_SLOTS)], 1)   # (B,K,32)
    corr_norm = corr.norm(dim=-1).max().item()

    # functional routing: does adding the (zero) correction change the predictor at all?
    act = torch.zeros(B, dtype=torch.long, device=dev)
    base = m.predictor(torch.stack([z1, z1], 1), act, effector_slot=None)
    withc = m.predictor(torch.stack([z1, z1 + corr], 1), act, effector_slot=None)
    func_delta = (withc - base).abs().max().item()

    print("=" * 72)
    print(f"G-field (probing) — gated coupling on Pong (field=None), {B} slot-sets")
    print(f"  ‖gated_corr‖ on the empty Pong field read (max over slots): {corr_norm:.2e}")
    print(f"  functional routing  |pred(+corr) − pred(base)| (max):       {func_delta:.2e}")
    inert = corr_norm < 1e-5 and func_delta < 1e-5
    print(f"  -> field coupling is {'INERT by construction ✓ (gate(0)=0 ports to a fieldless game)' if inert else 'NOT inert ✗'}")
    print("=" * 72)
    np.savez(os.path.join(_PHASE1.replace('phase1', 'phase2'), "results", "g_field.npz"),
             corr_norm=corr_norm, func_delta=func_delta)


if __name__ == "__main__":
    run()
