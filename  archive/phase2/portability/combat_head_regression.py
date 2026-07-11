"""
Phase-1 regression for the build-7 orientation head: models.py was touched, so prove the change is purely
additive and the base pathway is bit-identical.
  (1) the base Breakout/Pong model (entity_jepa_phaseB1_motion.pt, ori_head NOT set) loads strict=False exactly
      as before and its state_dict has NO ori_head/ori_act_emb keys → default path structurally unchanged;
  (2) loading the SAME base checkpoint into the default model and into the ori_head=True model gives BIT-IDENTICAL
      bind_cond + predictor outputs on a fixed input (max-diff 0.0) → the head is inert on the existing pathway,
      it only adds the new predict_ori map (which is unused unless explicitly called).

    python -m portability.combat_head_regression
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
import portability.combat_orientation_state as cos
from portability.combat_core import STACK, N_DYNAMIC, NUM_SLOTS, NUM_ACTIONS

BASE = os.path.join(_PHASE1, "jepa", "entity_jepa_phaseB1_motion.pt")


def _build(dev, ori_head):
    return EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                      conditional=True, n_dynamic=2, motion_content=True, ori_head=ori_head).to(dev)


def run():
    dev = cos.get_device()
    m1 = _build(dev, True)                                   # head model
    sd = torch.load(BASE, map_location=dev)["model"]
    r1 = m1.load_state_dict(sd, strict=False)
    m0 = _build(dev, False)                                  # default model (no head)
    # SYNC shared params: give m0 exactly m1's weights (incl. m1's freshly-inited ori_mlp). Now m0 and m1 differ
    # ONLY by the head params — so any output diff on bind_cond/predictor is attributable to the head alone.
    m0.load_state_dict({k: v for k, v in m1.state_dict().items() if k in set(m0.state_dict())}, strict=True)
    m0.eval(); m1.eval()
    k0 = set(m0.state_dict()); k1 = set(m1.state_dict())
    new_keys = sorted(k1 - k0)
    base_has_head = any("ori_act_emb" in k or "ori_predictor" in k for k in k0)
    miss1 = [k for k in r1.missing_keys if "ori_act_emb" in k or "ori_predictor" in k]  # head not in base ckpt

    g = torch.Generator(device="cpu").manual_seed(0)
    obs = torch.rand(2, STACK, 84, 84, generator=g).to(dev)
    pos = (torch.rand(2, 2, 2, generator=g) * 2 - 1).to(dev)
    ori = (torch.rand(2, 2, 2, generator=g) * 0.2 - 0.1).to(dev)
    act = torch.tensor([2, 4]).to(dev)
    with torch.no_grad():
        # Breakout path (ori=None) AND combat path (ori given) — both must be head-independent
        zb0 = m0.bind_cond(obs, pos); zb1 = m1.bind_cond(obs, pos)
        z0 = m0.bind_cond(obs, pos, ori=ori); z1 = m1.bind_cond(obs, pos, ori=ori)
        win0 = torch.stack([z0, z0], 1); win1 = torch.stack([z1, z1], 1)
        p0 = m0.predictor(win0, act); p1 = m1.predictor(win1, act)
    bind_diff = max((zb0 - zb1).abs().max().item(), (z0 - z1).abs().max().item())
    pred_diff = (p0 - p1).abs().max().item()

    print("=" * 78)
    print("BUILD-7 ORIENTATION-HEAD — phase-1 bit-identical regression")
    print("-" * 78)
    print(f"  base model has ori-head params:      {base_has_head}   (expect False)")
    print(f"  new keys added by ori_head=True:     {new_keys}")
    print(f"  base ckpt supplies head keys?        {'no' if miss1 else 'YES'}   (expect no — head is fresh)")
    print(f"  base load unexpected keys:            {len(r1.unexpected_keys)}")
    print(f"  bind_cond  max|Δ| default-vs-head:   {bind_diff:.2e}   (expect 0.0)")
    print(f"  predictor  max|Δ| default-vs-head:   {pred_diff:.2e}   (expect 0.0)")
    ok = (not base_has_head) and bind_diff == 0.0 and pred_diff == 0.0 and bool(miss1)
    print("-" * 78)
    print(f"  REGRESSION: {'PASS — base pathway bit-identical, head is additive & inert' if ok else 'FAIL'}")
    print("=" * 78)
    return ok


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
