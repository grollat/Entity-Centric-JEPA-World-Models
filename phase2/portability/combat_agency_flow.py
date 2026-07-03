"""
AGENCY on first-order flow (PROBING phase) — re-pose the effector detector from action→displacement to
action→(translation, curl), and test it lifts Combat's effector ID off the 56% floor WITHOUT regressing the
translation-only games. The rotation probe established curl is a reliable agency SIGN signal at object scale
(sign-acc ~80%, translation confound defeated, action→curl R²=0.125 ≫ displacement 0.002); here we bank the
fix. Curl is used as agency presence/sign ONLY — its magnitude is NOT fed anywhere (SNR-deferred).

Generality is the whole point: the SAME action→first-order-flow detector must keep hitting the paddle 100%
on Pong/Breakout (ω≈0 there ⇒ it must reduce to the old detector), and would be reused by Space Invaders
verbatim. Per-episode distributions + the two-tank discriminative gap, never a single pooled R².

    python -m portability.combat_agency_flow
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from portability.seed_candidates import SeedCandidates
from portability.combat_episodes import load_episodes as combat_eps, TANKS
from portability.pong_episodes import load_episodes as pong_eps, ENT_ORDER as PONG_ENT

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSP_COMBAT = os.path.join(HERE, "transporter_combat.pt")
TRANSP_PONG = os.path.join(HERE, "transporter_pong.pt")
TRANSP_BO = os.path.join(_PHASE1, "jepa", "transporter.pt")
W, H = 200.0, 240.0


def _norm(true_xy):                                            # sim (…,2) -> [-1,1] frame-norm
    return np.stack([true_xy[..., 0] / W * 2 - 1, true_xy[..., 1] / H * 2 - 1], -1)


def _nearest_ch(kp, tn):
    """channel index whose median position best matches the true (normalized) trajectory tn (T,2)."""
    return int(np.argmin([np.median(np.linalg.norm(kp[:, k] - tn, axis=1)) for k in range(kp.shape[1])]))


def _which_entity(kp_ch, ents_tn):
    """which true ENTITY a single channel's trajectory kp_ch (T,2) lands on (robust to duplicate channels —
    this is the g_seed metric: effector channel → nearest entity → is it the effector?). ents_tn (T,E,2)."""
    return int(np.argmin([np.median(np.linalg.norm(kp_ch - ents_tn[:, e], axis=1)) for e in range(ents_tn.shape[1])]))


# ----------------------------------------------------------------------------- Breakout episodes (paddle=effector)
def breakout_eps(n_eps, base=0, n_steps=220):
    out = []
    for s in range(n_eps):
        g = GAMES["breakout"](); g.reset(base + s); r = Renderer(g, 84, 84, grayscale=True)
        rng = np.random.default_rng(base + s); fr, tru, acts = [], [], []
        # DECORRELATED diet: actions independent of ball position. A ball-tracking policy makes the action a
        # function of the ball, spuriously correlating ball-displacement with the action — a policy confound,
        # not agency. Random LEFT/RIGHT/NOOP isolates the entity the action actually controls (the paddle).
        for t in range(n_steps):
            fr.append(r.render().copy()); em = {e.name: e for e in g.info()["entities"]}
            tru.append([[em["ball"].x, em["ball"].y], [em["paddle"].x, em["paddle"].y]])
            # FIRE launches the ball (else it stays glued to the paddle → ball & paddle become one degenerate
            # action-correlated blob); re-fire occasionally in case a life resets it. Movement otherwise.
            a = FIRE if (t < 3 or rng.random() < 0.05) else int(rng.choice([LEFT, RIGHT, LEFT, RIGHT, NOOP]))
            g.step(a); acts.append(a)
        out.append((np.array(fr, np.uint8), np.array(tru, np.float32), np.array(acts, np.int64)))
    return out


# ------------------------------------------------------------------------------------------- COMBAT agency
def combat(n_eps=16, base=900, R=7):                          # R=7: an R-sweep found wider windows dilute curl
    dev = get_device(); seed = SeedCandidates(dev, TRANSP_COMBAT, num_actions=6)
    hit_flow = hit_disp = n = 0; gaps = []; eff_ch_w = []
    for f, tanks, head, acts, sh in combat_eps(n_eps, base, decorrelate=True):
        if len(f) < 16:
            continue
        fr = f.astype(np.float32) / 255.0
        kp = seed.keypoints(fr)
        eff_f, r2 = seed.effector_by_flow(fr, kp, acts, R=R)
        eff_d = int(np.argmax(r2["r2_trans"]))                                    # displacement-only baseline
        tn = _norm(tanks)                                                         # (T,2tanks,2)
        ch = {nm: _nearest_ch(kp, tn[:, e]) for e, nm in enumerate(TANKS)}        # channel per true tank
        hit_flow += int(TANKS[_which_entity(kp[:, eff_f], tn)] == "tank")         # effector lands on the player?
        hit_disp += int(TANKS[_which_entity(kp[:, eff_d], tn)] == "tank"); n += 1
        gaps.append(float(r2["combined"][ch["tank"]] - r2["combined"][ch["opponent"]]))   # two-tank gap
        eff_ch_w.append((float(r2["r2_trans"][ch["tank"]]), float(r2["r2_curl"][ch["tank"]])))
    gaps = np.array(gaps); wt = np.array(eff_ch_w)
    return dict(n=n, hit_flow=hit_flow / n, hit_disp=hit_disp / n, gaps=gaps,
                gap_med=float(np.median(gaps)), gap_pos=float(np.mean(gaps > 0)),
                w_trans=float(wt[:, 0].mean()), w_curl=float(wt[:, 1].mean()))


# ----------------------------------------------------------------- no-regression: translation-only effectors
def no_regress(game):
    dev = get_device()
    if game == "pong":
        eps = pong_eps(12, 0); ck = TRANSP_PONG; order = PONG_ENT; eff_name = "paddle"; na = 4
    else:
        eps = breakout_eps(12, 0); ck = TRANSP_BO; order = ["ball", "paddle"]; eff_name = "paddle"; na = 6
        # na=6: Breakout's paddle moves via LEFT/RIGHT (=4/5 in the unified enum) — the one-hot must span them
    seed = SeedCandidates(dev, ck, num_actions=na)
    hit_flow = hit_disp = n = 0
    for ep in eps:
        f, ents, acts = ep[0], ep[1], ep[2]
        if len(f) < 16:
            continue
        fr = f.astype(np.float32) / 255.0; kp = seed.keypoints(fr)
        eff_f, r2 = seed.effector_by_flow(fr, kp, acts)
        eff_d = int(np.argmax(r2["r2_trans"]))
        etn = _norm(ents[:, :, :2]); eidx = order.index(eff_name)                 # all entities, effector index
        hit_flow += int(_which_entity(kp[:, eff_f], etn) == eidx)                 # effector lands on the paddle?
        hit_disp += int(_which_entity(kp[:, eff_d], etn) == eidx); n += 1
    return dict(n=n, hit_flow=hit_flow / n, hit_disp=hit_disp / n)


SEEDS = [100, 300, 500, 700, 900, 1100, 1300, 1500]                # report the DISTRIBUTION, not one lucky seed


def run():
    # Combat across many seeds — effector-hit is seed-noisy (the curl signal is read at the seed-limited
    # keypoint), so a single seed cherry-picks. Pool the per-episode gaps; mean±std the per-seed hit rates.
    F, D, GP, WC, WT = [], [], [], [], []; gaps_all = []
    for base in SEEDS:
        c = combat(n_eps=16, base=base)
        F.append(c["hit_flow"]); D.append(c["hit_disp"]); GP.append(c["gap_pos"])
        WC.append(c["w_curl"]); WT.append(c["w_trans"]); gaps_all += list(c["gaps"])
    F, D, GP, WC, WT = map(np.array, (F, D, GP, WC, WT)); gaps_all = np.array(gaps_all)
    pong = no_regress("pong"); bo = no_regress("breakout")
    L = []
    L.append("=" * 96)
    L.append("AGENCY = action→(translation, curl) — effector ID & identity, vs the action→displacement baseline")
    L.append(f"COMBAT pooled over {len(SEEDS)} seeds ({len(gaps_all)} episodes), decorrelated play")
    L.append("-" * 96)
    L.append(f"  effector-hit (per-seed mean±std):  action→flow {F.mean():.0%}±{F.std():.0%}   vs   "
             f"action→displacement {D.mean():.0%}±{D.std():.0%}   (g_seed baseline floor ~56%)")
    L.append(f"    flow beats displacement in {np.mean(F > D):.0%} of seeds; per-seed flow = "
             f"[{', '.join(f'{x:.0%}' for x in F)}]")
    L.append(f"  two-tank separation gap (player−enemy combined R², per-EPISODE): median {np.median(gaps_all):+.3f}, "
             f"{np.mean(gaps_all > 0):.0%} of episodes positive")
    L.append(f"  effector channel weights — action→translation R² {WT.mean():.3f} | action→curl R² {WC.mean():.3f} "
             f"(displacement is ~0 for a rotate-in-place tank → curl carries what little agency is recovered)")
    L.append(f"  vs the rotation probe's TRUE-centred action→curl R²=0.125: read at the seed-limited keypoint it "
             f"falls to ~{WC.mean():.3f} → agency is bottlenecked by the unsolved localization, not the concept")
    L.append("-" * 96)
    L.append("  NO-REGRESSION gate (translation-only effectors, ω≈0 — must stay 100%):")
    L.append(f"    Pong     paddle-hit:  action→flow {pong['hit_flow']:.0%}  (displacement {pong['hit_disp']:.0%})")
    L.append(f"    Breakout paddle-hit:  action→flow {bo['hit_flow']:.0%}  (displacement {bo['hit_disp']:.0%})")
    ok_reg = pong["hit_flow"] >= 0.999 and bo["hit_flow"] >= 0.999
    lift = F.mean() - D.mean(); solid = (F.mean() > 0.56) and (np.mean(F > D) >= 0.75) and (F.std() < 0.10)
    L.append("-" * 96)
    L.append(f"  VERDICT: {'QUALIFIED PASS' if ok_reg else 'FAIL'} — no-regression {'Y' if ok_reg else 'N'}; "
             f"Combat lift +{lift:.0%} on average but {'SOLID' if solid else 'SEED-NOISY (not yet solid)'} "
             f"⇒ {'advance' if solid else 'do NOT advance to predictor pose-state; localization gates it'}")
    L.append("=" * 96)
    print("\n".join(L))
    os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_agency_flow.npz"),
             seeds=np.array(SEEDS), combat_hit_flow=F, combat_hit_disp=D, gap_pos_per_seed=GP,
             gaps_pooled=gaps_all, w_curl=WC, w_trans=WT,
             flow_mean=F.mean(), flow_std=F.std(), disp_mean=D.mean(), disp_std=D.std(),
             flow_beats_disp_frac=float(np.mean(F > D)),
             pong_hit_flow=pong["hit_flow"], pong_hit_disp=pong["hit_disp"],
             breakout_hit_flow=bo["hit_flow"], breakout_hit_disp=bo["hit_disp"],
             report="\n".join(L))
    print("saved results/combat_agency_flow.npz")


if __name__ == "__main__":
    run()
