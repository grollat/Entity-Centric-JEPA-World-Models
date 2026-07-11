"""
GEN2 writeability — measure the entity->environment WRITE (the ball erasing a brick) HONESTLY, in
rollout, with the three confounds defeated by negative controls. No new capability work; measure only.

The write is the enactment of the `brick_destroy` occurrent — without it, rollout bounces the ball off
already-destroyed bricks, so every multi-step plan over a depleting board is wrong. It only bites in
ROLLOUT (no future frames -> the field is CARRIED as predicted state), which is exactly where the prior
single-step probes were blind.

Confounds & defeats:
  • low-variance target  -> score CONTACT cells only (true occupied->empty flips); metric = recall/precision
  • location-regression  -> 'shortcut' control flips the ball's own cell ignoring occupancy; model must beat it
  • single-step trivial  -> measured in ROLLOUT on the model's OWN predicted ball + carried field
A pass must beat:  null (~0 recall) ·· shortcut (echo ball position) ·· and approach the oracle (~1.0).

  python -m jepa.gen2_writeability
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK, ROWS, COLS, BL, BW, BTOP, BH
from jepa.data import load_records
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.g3b_aiming_full import CombinedAimer, _norm
from jepa.phaseb_rollout import fit_ball_readout

W, H, STRIDE = 200.0, 240.0, 3


def _cell(bx, by):
    return int(np.clip((by - BTOP) / BH, 0, ROWS - 1)), int(np.clip((bx - BL) / BW, 0, COLS - 1))


@torch.no_grad()
def measure(records_dir="data/records_sparse", K=6, n_eps=60, ntr=200):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    C = CombinedAimer(dev, cfg)                          # carries the trained brick-field write head (next_occ)
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    reps = load_replays(records_dir, sparse=True, limit=260)[ntr:ntr + n_eps]

    # accumulate flip SETS per (model / shortcut / oracle) and the TRUE positives, by rollout step
    agg = {k: {"tp": np.zeros(K), "model": np.zeros(K), "true": np.zeros(K)} for k in ["model", "shortcut", "oracle", "null"]}
    depl_err = np.zeros(K); depl_n = np.zeros(K)
    seeds = 0
    for f, s, g in reps:
        g = g.reshape(g.shape[0], ROWS, COLS)
        for t0 in range(STACK * STRIDE, len(s) - (K + 2) * STRIDE, 4 * STRIDE):
            if not s[t0]["launched"]:
                continue
            # only seed where a contact is plausible (ball heading into the brick band soon)
            if s[t0]["ball"]["y"] > 120 and s[t0]["ball"]["vy"] > 0:
                continue
            def stk(e):
                idx = [max(0, e - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
                return torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            pos = lambda tt: torch.from_numpy(np.stack([_norm(s[tt]["ball"]["x"], s[tt]["ball"]["y"]),
                                                        _norm(s[tt]["paddle"]["x"], 220)]).astype(np.float32))[None].to(dev)
            z0 = m.bind_cond(stk(t0 - STRIDE), pos(t0 - STRIDE)); z1 = m.bind_cond(stk(t0), pos(t0))
            O = torch.from_numpy(g[t0].astype(np.float32))[None].to(dev)
            Oor = torch.from_numpy(g[t0].astype(np.float32))[None].to(dev)
            seeds += 1
            for k in range(K):
                p = Rball(z1[:, BALL_SLOT].cpu().numpy())[0]                # model's OWN predicted ball
                bx = torch.tensor([float(p[0])], device=dev); by = torch.tensor([float(p[1])], device=dev)
                off = torch.tensor([0.0], device=dev); act0 = torch.zeros(1, dtype=torch.long, device=dev)
                # --- true flips over this stride (the positives) ---
                ta, tb = t0 + k * STRIDE, min(t0 + (k + 1) * STRIDE, len(g) - 1)
                true_flip = (g[ta] > 0.5) & (g[tb] < 0.5)
                tf = set(map(tuple, np.argwhere(true_flip)))
                # --- model write (carried field, next_occ head) ---
                On = C.update_occ(O, bx, by)
                model_flip = (O[0].cpu().numpy() > 0.5) & (On[0].cpu().numpy() < 0.5)
                mf = set(map(tuple, np.argwhere(model_flip)))
                # --- shortcut: flip the model ball's CURRENT cell, ignore occupancy ---
                sc = {_cell(float(p[0]), float(p[1]))}
                # --- oracle: TRUE ball + true-occupancy flip rule ---
                tbx, tby = s[ta]["ball"]["x"], s[ta]["ball"]["y"]; ocell = _cell(tbx, tby)
                orf = {ocell} if Oor[0, ocell[0], ocell[1]] > 0.5 else set()
                for name, fl in [("model", mf), ("shortcut", sc), ("oracle", orf), ("null", set())]:
                    agg[name]["tp"][k] += len(fl & tf); agg[name]["model"][k] += len(fl); agg[name]["true"][k] += len(tf)
                # depletion: model carried brick count vs true
                depl_err[k] += abs(float(On.sum()) - float(g[tb].sum())); depl_n[k] += 1
                # advance
                z_next = C.pred_full(m, z0, z1, O, bx, by, off, act0)
                if ocell in tf:                                   # oracle erases the truly-broken cell
                    Oor[0, ocell[0], ocell[1]] = 0.0
                O = On; z0, z1 = z1, z_next

    def rp(name):
        a = agg[name]; rec = a["tp"].sum() / max(a["true"].sum(), 1); prec = a["tp"].sum() / max(a["model"].sum(), 1)
        return rec, prec
    print("=" * 78)
    print(f"GEN2 WRITEABILITY — rollout flip-recall on CONTACT cells ({seeds} seeds, K={K}, {int(sum(agg['model']['true'])) } true flips)")
    print(f"  {'source':<12}{'flip-recall':>12}{'flip-precision':>16}   (positives = true occupied→empty)")
    for name in ["oracle", "model", "shortcut", "null"]:
        r, p = rp(name); print(f"  {name:<12}{r:>12.2f}{p:>16.2f}")
    print(f"  depletion |Δbrick-count| over K steps: " + " ".join(f"{depl_err[k]/max(depl_n[k],1):.1f}" for k in range(K)) + "  cells")
    rec_m, prec_m = rp("model"); rec_s, _ = rp("shortcut"); rec_o, _ = rp("oracle")
    verdict = ("MEASURED-OK" if rec_m >= 0.5 and rec_m > rec_s + 0.15 else
               "ECHOES-BALL-POSITION" if abs(rec_m - rec_s) <= 0.15 else "WEAK")
    print(f"  VERDICT: {verdict}  (model {rec_m:.2f} vs shortcut {rec_s:.2f} vs oracle {rec_o:.2f}; null must be ~0)")
    print("=" * 78)
    np.savez("results/gen2_write_rollout.npz", agg={k: {kk: vv for kk, vv in v.items()} for k, v in agg.items()},
             depl_err=depl_err, depl_n=depl_n, seeds=seeds, verdict=verdict)


if __name__ == "__main__":
    measure()
