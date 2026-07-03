"""
Combat BFO scorecard — the honest "what is actually modeled?" accounting. Orientation was a sub-problem; the
GAME is shoot-and-don't-get-shot. This scores the current model (build-7 head) on the full Combat BFO inventory
with the project's decode+baseline+USE method, focused on the shooting subsystem the LEDGER flagged as deferred:
  CONTINUANTS  tank, opponent (bound), SHELL (variable-count — bound to any slot at all?)
  OCCURRENTS   my_fire, opp_fire (perceive a shell spawn), my_hit, opp_hit (predict the win/lose event)
A structure scores ENCODED only if it decodes from the latent ABOVE its base rate; the two questions that decide
"can it play" are PREDICT-ahead: will my shot hit (my_hit within H), and will I get hit (opp_hit within H).

    python -m portability.combat_bfo
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import average_precision_score, r2_score
from sim import CombatCore
from sim.combat import CombatConfig
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_redundancy import _render2x
from portability.combat_agency_endtoend import belief_and_ori, _player_slot
from portability.combat_core import _model_head, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); HEAD_CKPT = os.path.join(HERE, "entity_jepa_combat_head.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev); W, H = 200.0, 240.0; TANK = 12.0
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan


@torch.no_grad()
def collect(m, n_eps=80, base=20000, Hpred=25):
    """per-frame: latent (all slots flat), true tank/opp pos+heading, shells(owner), and event-within-H targets."""
    feats, t_pos, o_pos, t_head, sp_on_shell = [], [], [], [], []
    y_shell, y_enemy_shell, shell_pos = [], [], []
    y_myhit, y_opphit, y_oppfire_now = [], [], []
    groups = []
    for ep in range(n_eps):
        sd = base + ep
        f, tanks, head, a, _ = ce.episode(sd, decorrelate=True, turn_rich=True)
        if len(f) < STACK + Hpred + 2:
            continue
        # replay to capture shells(with owner) at each frame + events of each step
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(sd)
        shells_t, events_t = [], []
        for t in range(len(a)):
            shells_t.append([(s["x"], s["y"], s["owner"]) for s in g.shells])
            info, _, _ = g.step(int(a[t])); events_t.append(list(info["events"]))
        # bind
        fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(sd, a)
        route, ori, P = belief_and_ori(sp, g2, a); ps = _player_slot(sp, tanks)
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                            ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy()
            feats.append(Z.reshape(-1))                                   # all slots flat (model's full state)
            t_pos.append(tanks[t, 0, :2]); o_pos.append(tanks[t, 1, :2]); t_head.append(head[t, 0])
            sh = shells_t[t] if t < len(shells_t) else []
            y_shell.append(int(len(sh) > 0)); y_enemy_shell.append(int(any(o == 1 for *_, o in sh)))
            if sh:
                # nearest shell position (any owner)
                d = [np.hypot(x - tanks[t, 0, 0], y - tanks[t, 0, 1]) for x, y, _ in sh]
                shell_pos.append(sh[int(np.argmin(d))][:2])
            else:
                shell_pos.append([np.nan, np.nan])
            # seed-on-shell: is either detected seed nearer a shell than either tank?
            on_shell = 0
            for k in range(N_DYNAMIC):
                sx, sy = (sp[t, k, 0] + 1) / 2 * W, (sp[t, k, 1] + 1) / 2 * H
                dt = min(np.hypot(sx - tanks[t, e, 0], sy - tanks[t, e, 1]) for e in range(2))
                if sh:
                    dsh = min(np.hypot(sx - x, sy - y) for x, y, _ in sh)
                    if dsh < dt:
                        on_shell = 1
            sp_on_shell.append(on_shell)
            ev = sum((events_t[u] for u in range(t, min(t + Hpred, len(events_t)))), [])
            y_myhit.append(int("my_hit" in ev)); y_opphit.append(int("opp_hit" in ev))
            y_oppfire_now.append(int("opp_fire" in (events_t[t] if t < len(events_t) else [])))
            groups.append(ep)
    return dict(X=np.array(feats), tp=np.array(t_pos), op=np.array(o_pos), th=np.array(t_head),
                y_shell=np.array(y_shell), y_enemy=np.array(y_enemy_shell), shell_pos=np.array(shell_pos),
                y_myhit=np.array(y_myhit), y_opphit=np.array(y_opphit), y_oppfire=np.array(y_oppfire_now),
                seed_on_shell=np.array(sp_on_shell), g=np.array(groups))


def _split(g):
    eps = np.unique(g); cut = eps[int(0.7 * len(eps))]
    return g < cut, g >= cut


def _ap(X, y, tr, te):
    if y[tr].sum() < 3 or y[te].sum() < 1:
        return np.nan, float(y.mean())
    c = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X[tr], y[tr])
    return float(average_precision_score(y[te], c.decision_function(X[te]))), float(y[te].mean())


def _r2(X, Y, tr, te):
    r = Ridge(alpha=10.0).fit(X[tr], Y[tr]); return float(r2_score(Y[te], r.predict(X[te]), multioutput="variance_weighted"))


def run():
    m = _model_head(dev); m.load_state_dict(torch.load(HEAD_CKPT, map_location=dev)["model"]); m.eval()
    d = collect(m); X = d["X"]; tr, te = _split(d["g"])
    L = ["=" * 96, "COMBAT BFO SCORECARD — current model (build-7 head). decode AP vs base rate; ENCODED iff AP≫base.", "=" * 96]
    # CONTINUANTS / QUALITIES (contrast — expected modeled)
    L.append("CONTINUANTS & QUALITIES (decode from latent):")
    L.append(f"  tank.position      R² = {_r2(X, d['tp'], tr, te):+.2f}   (field 200×240; expect ENCODED)")
    L.append(f"  opponent.position  R² = {_r2(X, d['op'], tr, te):+.2f}")
    oth = np.stack([np.cos(2 * d['th']), np.sin(2 * d['th'])], 1)
    L.append(f"  tank.heading       R² = {_r2(X, oth, tr, te):+.2f}   (o-tensor [cos2θ,sin2θ])")
    # SHELL continuant — the variable-count entity
    ap_sh, base_sh = _ap(X, d["y_shell"], tr, te); ap_en, base_en = _ap(X, d["y_enemy"], tr, te)
    has = ~np.isnan(d["shell_pos"][:, 0])
    shr2 = _r2(X[has], d["shell_pos"][has], tr[has], te[has]) if has.sum() > 30 else np.nan
    L.append("-" * 96); L.append("SHELL continuant (variable-count; bound to a slot at all?):")
    L.append(f"  shell present?     AP = {ap_sh:+.2f}  (base {base_sh:.2f})   {'ENCODED' if ap_sh>2*base_sh else 'ABSENT'}")
    L.append(f"  enemy shell present AP = {ap_en:+.2f}  (base {base_en:.2f})   {'ENCODED' if ap_en>2*base_en else 'ABSENT'}")
    L.append(f"  shell position     R² = {shr2:+.2f}   (when present)")
    L.append(f"  seed lands on a shell (not a tank): {100*d['seed_on_shell'].mean():.1f}% of frames "
             f"→ shells {'COMPETE for slots' if d['seed_on_shell'].mean()>0.05 else 'NOT bound (slots track the 2 tanks)'}")
    # OCCURRENTS — the win/lose dynamics ("can it play")
    ap_of, base_of = _ap(X, d["y_oppfire"], tr, te)
    ap_mh, base_mh = _ap(X, d["y_myhit"], tr, te); ap_oh, base_oh = _ap(X, d["y_opphit"], tr, te)
    L.append("-" * 96); L.append("OCCURRENTS (the game's win/lose dynamics — decode/predict from latent):")
    L.append(f"  opp_fire now (perceive incoming shell) AP = {ap_of:+.2f}  (base {base_of:.2f})   {'ENCODED' if ap_of>2*base_of else 'ABSENT'}")
    L.append(f"  MY SHOT WILL HIT  (my_hit ≤25 ahead)   AP = {ap_mh:+.2f}  (base {base_mh:.2f})   {'forecastable' if ap_mh>2*base_mh else 'NOT forecastable'}")
    L.append(f"  I WILL BE HIT     (opp_hit ≤25 ahead)  AP = {ap_oh:+.2f}  (base {base_oh:.2f})   {'forecastable' if ap_oh>2*base_oh else 'NOT forecastable'}")
    L.append("=" * 96)
    L.append("READ: tanks (position+heading) are modeled; the SHELL continuant and the fire/hit OCCURRENTS — the")
    L.append("actual game — are the gap. Shells are variable-count and the model has n_dynamic=2 (tanks only).")
    L.append("=" * 96)
    print("\n".join(L))
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_bfo.npz"), report="\n".join(L))
    print("saved results/combat_bfo.npz")


if __name__ == "__main__":
    run()
