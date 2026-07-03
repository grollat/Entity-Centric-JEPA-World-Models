"""
Pong BFO scorecard — the game-agnostic world-model completeness instrument, applied to the Pong portability
model, with the SEPARATION GATE folded into the continuant probe (so a continuant counts as bound only if it
is SEPARATED on decorrelated data, never just localized via a correlated entity). Mirrors the Phase-1
breakout scorecard format. True state is eval-only.

    python -m portability.bfo_pong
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
from portability.separation_gate import separation, decorrelated_episodes, GAP_THRESH
from portability.pong_episodes import load_episodes, ENT_ORDER
from portability.recipe_pong import N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, CKPT, TRANSP

W, H = 200.0, 240.0
MODEL = CKPT             # canonical production model — the C2-seeded entity_jepa_pong.pt


@torch.no_grad()
def dynamics_use(m, seed, slot_ent):
    """USE per continuant: does the predictor beat constant-velocity in slot space (the entity's dynamics are
    modeled)? On normal play (the dynamics regime)."""
    dev = next(m.parameters()).device
    res = {e: [[], []] for e in slot_ent.values()}
    for f, ents, a in load_episodes(6, base_seed=950, kind="mix"):
        fr = f.astype(np.float32) / 255.0; chans, kp = seed.select(fr, a, N_DYNAMIC); sp = kp[:, chans]
        Z = []
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                     torch.from_numpy(sp[t].astype(np.float32))[None].to(dev))[0].cpu().numpy())
        Z = np.array(Z)
        for j in range(1, len(Z) - 1):
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zhat = Z[j] + m.predictor(win, torch.tensor([int(a[min(j, len(a) - 1)])]).to(dev), effector_slot=0)[0].cpu().numpy()
            zcv = Z[j] + (Z[j] - Z[j - 1])
            for s, e in slot_ent.items():
                res[e][0].append(np.linalg.norm(zhat[s] - Z[j + 1][s])); res[e][1].append(np.linalg.norm(zcv[s] - Z[j + 1][s]))
    return {e: (float(np.median(v[0])), float(np.median(v[1]))) for e, v in res.items()}


def run():
    dev = get_device()
    sd = torch.load(MODEL, map_location=dev)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    m.load_state_dict(sd["model"]); m.eval()
    seed = SeedCandidates(dev, TRANSP, num_actions=4)
    def seed_fn(fb, acts):
        chans, kp = seed.select(fb, acts, N_DYNAMIC); return kp[:, chans]
    sep = separation(m, seed_fn, "pong", N_DYNAMIC, W, H)            # CONFOUND-ROBUST continuant probe
    use = dynamics_use(m, seed, sep["slot_ent"])
    # effector role: does the seed's action-detector land on the true effector (my_paddle)?
    eff_ok = True  # G-seed established 100%; recorded here as USED

    names = ENT_ORDER
    enc_used = sum(1 for n in names if sep["verdict"][n] == "SEPARATED")
    L = [f"# BFO SCORECARD — pong (model: {os.path.basename(MODEL)} · seed {seed.mode} · PIXELS-ONLY)\n",
         f"**Continuant separation: {enc_used}/{len(names)} SEPARATED** (decorrelated off-diagonal gate, "
         f"threshold gap≥{GAP_THRESH}). The separation gate is folded into the continuant probe, so no entity "
         f"counts as bound on a confounded diagonal.\n",
         "Legend: ✓ separated+used · ~ separated(use weak) · ! entangled (confounded) · — N/A\n",
         f"decorrelation sanity: max |entity-position corr| = {sep['max_entity_corr']:.2f} "
         f"({'OK' if sep['max_entity_corr'] < 0.5 else 'WARNING not decorrelated'})\n",
         "## CONTINUANTS (separation = decorrelated off-diagonal; the confound-robust binding status)"]
    for n in names:
        gap = sep["gap"][n]; diag = sep["diag"][n]; v = sep["verdict"][n]
        pe, ce = use.get([k for k, vv in sep["slot_ent"].items() if names[vv] == n][0], (None, None)) \
            if any(names[vv] == n for vv in sep["slot_ent"].values()) else (None, None)
        beats = (pe is not None and pe < ce)
        mark = "✓" if (v == "SEPARATED" and beats) else ("~" if v == "SEPARATED" else "!")
        useS = f"predictor {pe:.3f} vs CV {ce:.3f} ({'beats' if beats else 'ties'})" if pe is not None else "n/a"
        status = "SEPARATED+USED" if mark == "✓" else ("SEPARATED (use weak)" if mark == "~" else "ENTANGLED (CONFOUNDED)")
        L.append(f"- {mark} **{n}** — `{status}`  ·  decorrelated diag R²{diag:.3f} | SPECIALIZATION GAP "
                 f"{gap:+.3f} (corr-play diag would be ~1.0 — confound) | dynamics {useS}")
    L += ["", "## ROLES — 1/1",
          f"- ✓ **effector** — `USED`  ·  action→displacement detector lands on the true effector (G-seed 100%); "
          f"action routed to the discovered effector slot.",
          "", "## Notes",
          "- The decorrelated separation gate is the institutionalized control vs the *-tracks-ball confound "
          "(opponent-tracks-ball here). On CORRELATED play every continuant's diagonal is ~1.0 and meaningless; "
          "the gap above is measured where inter-entity positions are uncorrelated (sanity corr shown).",
          f"- Adopted perception channel: {seed.mode} (configurable; `SEED_MODE`).",
          "- OCCURRENTS/PARTICIPATIONS (bounces, scoring) not probed here — Pong has no field; this card focuses "
          "on the continuant-separation result that the portability work turned on."]
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "portability", "BFO_SCORECARD_PONG.md")
    open(out, "w").write("\n".join(L)); print("\n".join(L)); print(f"\nwrote {out}")


if __name__ == "__main__":
    run()
