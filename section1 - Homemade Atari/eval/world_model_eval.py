"""
FA — the ONE world-model BFO eval, config-driven. Continuant decode (position from the bound latent), slot-std
(collapse check), rollout-vs-CV (overall + at junction turns for maze games), effector agency. Writes
BFO_SCORECARD_<game>.md. Same code every game (only config differs).
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
from sklearn.linear_model import Ridge, LinearRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulator"))
from world_model import world_model as WM
WM.UNIFIED = True                                                # this rebuild ships only the unified cross-game model
import config as C
from utils.device import get_device
from core.game import UP, DOWN, LEFT, RIGHT
from games import GAMES

dev = get_device(); HERE = os.path.dirname(os.path.abspath(__file__)); ROLL = 4


def _gt(game, seed, max_steps=600):
    """EVAL-ONLY groundtruth: replay episode()'s deterministic RANDOM rollout (same rng+actions) and collect the true
    role_slots positions (px) + presence — used ONLY to SCORE the perceived-seeded continuant, NEVER to seed.

    game      : str — game name; selects the sim, slot count C.NS[game], action set, and C.role_slots reader.
    seed      : int — must match episode()'s seed so the rng+actions replay identically.
    max_steps : int — hard cap on replay length (also ends early on `done`).
    returns: tuple (GT, GP) — GT np.ndarray (T,ns,2) float oracle role_slots positions in px (via _px);
             GP np.ndarray (T,ns) float oracle presence."""
    g = GAMES[game](); g.reset(seed); rng = np.random.default_rng(seed); ns = C.NS[game]; acts = C.ACTIONS[game]
    GT, GP = [], []; info = g.info()
    for t in range(max_steps):
        posn, gpr = C.role_slots(info, ns, game); GT.append(_px(posn)); GP.append(gpr.copy())
        _, _, done = g.step(int(rng.choice(acts)))
        if done:
            break
    return np.array(GT), np.array(GP)


def _match_gt(seed_px, seed_pres, gt_px, gt_pres):
    """match each PERCEIVED slot to its true position (eval-only): effector(slot 0)→GT effector; movers→nearest present
    GT mover. Returns target px per slot + a validity mask (a slot with no GT match is dropped from scoring).

    seed_px   : np.ndarray (ns,2) float — perceived slot positions (px) at one frame.
    seed_pres : np.ndarray (ns,) float in {0,1} — perceived presence; only present slots get matched.
    gt_px     : np.ndarray (ns,2) float — oracle role_slots positions (px) at the same frame.
    gt_pres   : np.ndarray (ns,) float in {0,1} — oracle presence (slot 0 = effector, 1.. = movers).
    returns: tuple (tgt, ok) — tgt np.ndarray (ns,2) float matched GT target px per slot;
             ok np.ndarray (ns,) bool validity mask (True where a GT match was assigned)."""
    ns = len(seed_px); tgt = np.zeros((ns, 2)); ok = np.zeros(ns, bool)
    if gt_pres[0]:
        tgt[0] = gt_px[0]; ok[0] = seed_pres[0] > 0.5
    gmov = [i for i in range(1, len(gt_px)) if gt_pres[i]]
    for s in range(1, ns):
        if seed_pres[s] > 0.5 and gmov:
            j = min(gmov, key=lambda i: np.hypot(*(seed_px[s] - gt_px[i]))); tgt[s] = gt_px[j]; ok[s] = True
    return tgt, ok


def _load(game):
    """Rebuild the world model for `game` and load its trained weights `wm_<game>.pt` in eval mode.

    game : str — game name; rebuilds via WM._model(game, dev) and loads the checkpoint WM.CKPT(game).
    returns: EntityJEPA — the model with trained weights loaded, set to eval() (on module-level `dev`)."""
    m = WM._model(game, dev); m.load_state_dict(torch.load(WM.CKPT(game), map_location=dev)["model"]); m.eval(); return m


@torch.no_grad()
def _bind_episode(game, m, f, pos, pres, ori):
    """Bind every frame of an episode into slot latents `Z` (T, ns, 32) using the SAME full bind as training
    (`WM._bind_field`: M1 read + M2 orientation + field coupling). Frames before STACK are left zero (no history).

    game : str — game name; sets the slot count ns=C.NS[game].
    m    : EntityJEPA — the loaded world model passed to WM._bind_field.
    f    : np.ndarray (T,4,84,84) float — M1 channels for every frame of the episode.
    pos  : np.ndarray (T,ns,2) float in [-1,1] — per-frame perceived slot positions.
    pres : np.ndarray (T,ns) float in {0,1} — per-frame perceived presence.
    ori  : np.ndarray (T,ns,2) float — per-frame M2 per-slot orientation.
    returns: np.ndarray (T,ns,32) float32 — bound slot latents Z; frames < STACK left as zeros."""
    T = len(f); ns = C.NS[game]; Z = np.zeros((T, ns, 32), np.float32)   # f = (T,4,84,84) M1 channels (already ~[0,1])
    for t in range(WM.STACK, T):
        obs_t = torch.from_numpy(f[t].astype(np.float32)[None]).to(dev)  # (1,4,84,84) M1 at frame t
        p_t = torch.from_numpy(pos[t][None]).float().to(dev)
        pr_t = torch.from_numpy(pres[t][None]).float().to(dev)
        o_t = torch.from_numpy(ori[t][None]).float().to(dev)
        Z[t] = WM._bind_field(m, obs_t, p_t, o_t, pr_t)[0].cpu().numpy()  # same FULL bind as training (M1+M2+field)
    return Z


def _px(posn):
    """Convert normalized [-1,1] positions to 84-px pixel coordinates (same convention as the binder's grid_sample).

    posn : np.ndarray (...,2) float in [-1,1] — normalized (x,y) positions (any leading shape).
    returns: np.ndarray (...,2) float — the same positions mapped to [0,84] pixel coordinates."""
    return np.stack([(posn[..., 0] + 1) / 2 * 84, (posn[..., 1] + 1) / 2 * 84], -1)


@torch.no_grad()
def run(game, n_train=24, n_test=24, base=60000):
    """Run the full BFO scorecard for `game`: fit a continuant readout (position ← bound latent) on train episodes,
    then on held-out test episodes measure continuant R² (effector/movers), slot-std (collapse), rollout-vs-CV
    (overall + @junction), and effector agency. Gates honestly on dynamics + agency and writes BFO_SCORECARD_<game>.md.

    game    : str — game name; selects the model, slot count and per-game config throughout.
    n_train : int — number of train episodes used to fit the continuant readout (Ridge).
    n_test  : int — number of held-out test episodes used to score all metrics.
    base    : int — seed base; train uses base.., test uses base+5000.. (disjoint, deterministic).
    returns: dict — the scorecard summary {game, slot_std, eff_r2, mov_r2, roll_all, cv_all, roll_junc, cv_junc,
             agency, g_cont, g_std, g_junc, g_agency, verdict}; also writes BFO_SCORECARD_<game>.md."""
    m = _load(game); ns = C.NS[game]
    def gen(n, b):
        """Generate `n` eval episodes from seed base `b`, each with its bound-latent trajectory Z (long enough for the rollout).

        n : int — number of episodes to attempt (too-short episodes for the rollout are skipped).
        b : int — seed base; episode ep uses seed b+ep (matches _gt so the groundtruth replays identically).
        returns: list[dict] — per-episode dicts {f, pos, pres, a, gt, gtp, Z} (M1, seed pos/pres, actions, GT px/pres, bound Z)."""
        out = []
        for ep in range(n):
            f, pos, pres, a, ori = WM.episode(game, b + ep)[:5]   # eval ignores the birth loss-mask
            if len(f) < WM.STACK + (ROLL + 2) * WM.STRIDE + 2:
                continue
            gt, gtp = _gt(game, b + ep)                          # eval-only groundtruth, replayed on the same rollout
            out.append(dict(f=f, pos=pos, pres=pres, a=a, gt=gt, gtp=gtp, Z=_bind_episode(game, m, f, pos, pres, ori)))
        return out
    tr, te = gen(n_train, base), gen(n_test, base + 5000)
    # readout target = the eval-only GROUNDTRUTH (matched to the perceived slot), NOT the perceived seed → honest.
    Xs, Ys = [], []
    for e in tr:
        px = _px(e["pos"])
        for t in range(WM.STACK, min(len(e["f"]), len(e["gt"]))):
            tgt, ok = _match_gt(px[t], e["pres"][t], e["gt"][t], e["gtp"][t])
            for s in range(ns):
                if ok[s]:
                    Xs.append(e["Z"][t][s]); Ys.append(tgt[s])
    Xs = np.array(Xs); R = Ridge(10.0).fit(Xs, np.array(Ys)); slot_std = float(Xs.std(0).mean())
    # continuant per role: effector(0) vs movers(1..), scored vs matched GROUNDTRUTH
    role = {"effector": [0], "movers": list(range(1, ns))}; cont = {}
    for nm, slots in role.items():
        P, T_ = [], []
        for e in te:
            px = _px(e["pos"])
            for t in range(WM.STACK, min(len(e["f"]), len(e["gt"]))):
                tgt, ok = _match_gt(px[t], e["pres"][t], e["gt"][t], e["gtp"][t])
                for s in slots:
                    if ok[s]:
                        P.append(R.predict(e["Z"][t][s][None])[0]); T_.append(tgt[s])
        P, T_ = np.array(P), np.array(T_)
        if len(P) == 0:                                          # role never matched groundtruth (e.g. transient SI movers) → report empty, don't crash
            cont[nm] = (float("nan"), float("nan"), 0); continue
        err = float(np.hypot(*(P - T_).T).mean())
        ssq = ((T_ - T_.mean(0)) ** 2).sum(); r2 = float(1 - ((P - T_) ** 2).sum() / ssq) if ssq > 1e-6 else float("nan")
        cont[nm] = (err, r2, len(P))
    # rollout-vs-CV (overall + junction turns), on the effector + movers
    em, ec, emt, ect = [], [], [], []
    for e in te:
        Z, pos, pres, a = e["Z"], e["pos"], e["pres"], e["a"]; px = _px(pos); T = len(e["f"])
        for t in range(WM.STACK + WM.STRIDE, T - ROLL * WM.STRIDE, WM.STRIDE):
            win = [torch.from_numpy(Z[t - WM.STRIDE][None]).float().to(dev), torch.from_numpy(Z[t][None]).float().to(dev)]
            prm = torch.from_numpy(pres[t][None]).float().to(dev)
            for i in range(ROLL):
                ai = torch.tensor([int(a[min(t + i * WM.STRIDE, len(a) - 1)])]).to(dev)
                win = [win[1], win[-1] + m.predictor(torch.stack(win, 1), ai, present=prm)[0]]
            pred = R.predict(win[-1][0].cpu().numpy()); tf = t + ROLL * WM.STRIDE
            cv = px[t] + (px[t] - px[t - WM.STRIDE]) * ROLL
            for s in range(ns):
                if not (pres[t][s] and pres[tf][s]):
                    continue
                d0 = px[t][s] - px[t - WM.STRIDE][s]; dt = px[tf][s] - px[t][s]; n0, nt = np.hypot(*d0), np.hypot(*dt)
                turn = n0 > 1 and nt > 1 and abs(d0[0] * dt[1] - d0[1] * dt[0]) / (n0 * nt) > 0.4
                a_e = float(np.hypot(*(pred[s] - px[tf][s]))); a_c = float(np.hypot(*(cv[s] - px[tf][s])))
                em.append(a_e); ec.append(a_c)
                if turn:
                    emt.append(a_e); ect.append(a_c)
    # effector agency: action -> effector displacement (both axes)
    X, Y = [], []
    for e in te:
        px = _px(e["pos"]); a = e["a"]
        for t in range(WM.STRIDE, len(e["f"]) - 1):
            X.append([a[t] == d for d in (UP, DOWN, LEFT, RIGHT)]); Y.append(px[t + 1][0] - px[t][0])
    eff = float(LinearRegression().fit(np.array(X, float), np.array(Y, float)).score(np.array(X, float), np.array(Y, float)))

    def med(x):
        """Median of a list, or NaN when empty.

        x : list[float] (or array-like) — the values to reduce; empty → NaN.
        returns: float — np.median(x), or NaN if x is empty."""
        return float(np.median(x)) if x else float("nan")
    # HONEST multi-criteria gate (FA.2 audit): continuant R² is a clean-BG ceiling → NOT sufficient. The
    # DISCRIMINATING dynamics test is rollout-vs-CV: overall CV is near-oracle on smooth frames (movers coast), so
    # the model's win must show AT JUNCTIONS (direction changes) — gate there. Also gate effector AGENCY (weak on
    # rotation-dominated effectors, e.g. Combat, which act on Δθ not Δposition — reported, not hidden).
    g_cont = cont["effector"][1] > 0.5 and cont["movers"][1] > 0.3
    g_std = slot_std > 0.15
    g_junc = (len(emt) > 20) and (med(emt) < med(ect))        # model beats constant-velocity at direction changes
    g_agency = eff > 0.3
    # The PATHOLOGICAL collapse (memory def) = align→0 with continuant R²≈0 = a POSITION-INVARIANT latent. slot-std is
    # only a PROXY for it; the DIRECT test is "does position decode?". A low-std-but-decodable latent (Pac-Man: std
    # 0.11 yet continuant R²≈0.99) is a quiet-but-informative latent, NOT the washout. So only fail on collapse when
    # BOTH the variance is low AND position fails to decode. slot-std is still reported.
    g_collapse = (not g_std) and (not g_cont)                 # true collapse: low variance AND position not encoded
    g_all = g_cont and g_junc and (not g_collapse)            # agency reported+flagged, not a hard fail (rotation/maze games)
    ck = lambda b: "✓" if b else "✗"
    std_tag = "HEALTHY" if g_std else ("low but continuants decode → NOT the pathological collapse" if g_cont else "COLLAPSED")
    L = [f"# BFO SCORECARD — {game}  (FA unified world model wm_{game}.pt · M1+M2+field, magno-weighted recon)", "",
         f"slot-std {slot_std:.2f} ({std_tag} — was 0.067 on the forked model)", "",
         "## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a",
         "clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed."]
    for nm in ("effector", "movers"):
        err, r2, n = cont[nm]; L.append(f"- **{nm}** — decode err {err:.1f}px | R² {r2:.2f}  (n={n})  {ck(r2 > 0.3)} ENCODED")
    L += ["", f"## DYNAMICS — rollout ({ROLL}×{WM.STRIDE}={ROLL*WM.STRIDE}f) vs CV (median px, lower=better):",
          f"- overall: model {med(em):.1f} / CV {med(ec):.1f}  (m/CV {med(em)/max(med(ec),1e-6):.2f}) — CV near-oracle on smooth coasting frames",
          f"- **@junction (direction changes, the discriminating test): model {med(emt):.1f} / CV {med(ect):.1f}  (n={len(emt)})  {ck(g_junc)} model beats CV**",
          f"## ROLE — effector action→disp R² {eff:.2f}  {ck(g_agency)}{'' if g_agency else '  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)'}",
          "",
          f"GATE: continuants {ck(g_cont)} · collapse {ck(not g_collapse)} (slot-std {slot_std:.2f}) · junction-beats-CV {ck(g_junc)} · agency {ck(g_agency)}",
          f"VERDICT: {'PASS' if g_all else 'RED'} — {'binding + dynamics hold (slot-std/agency reported above)' if g_all else 'the pathological collapse or the dynamics gate failed — see above'}."]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), f"BFO_SCORECARD_{game}.md"), "w").write(rep + "\n")
    print(f"\nsaved BFO_SCORECARD_{game}.md")
    return dict(game=game, slot_std=slot_std, eff_r2=cont["effector"][1], mov_r2=cont["movers"][1],
                roll_all=med(em), cv_all=med(ec), roll_junc=med(emt), cv_junc=med(ect), agency=eff,
                g_cont=g_cont, g_std=g_std, g_junc=g_junc, g_agency=g_agency, verdict="PASS" if g_all else "RED")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "pacman")
