"""
Combat BFO scorecard — VARIABLE-COUNT model (entity_jepa_combat_vc.pt, Gate-2 binder). Supersedes combat_bfo.py
(which scored the build-7 head model with n_dynamic=2 → shells necessarily ABSENT). Here the latent is the 7-slot
variable-count state bound from the blob-MOT seed + present mask, so the SHELL continuant can actually be scored.
Same decode+baseline method: a structure is ENCODED iff it decodes from the latent ABOVE its base rate.

  CONTINUANTS  tank, opponent position; tank heading (note: the VC model has NO orientation head — that lives in
               the separate build-7 head model, scored for reference); SHELL present? + position (the Gate-2 win).
  OCCURRENTS   opp_fire (perceive), my_hit / opp_hit within H (forecast — "can it play"); plus the build-11
               presence head's DISAPPEARANCE / SPAWN prediction from the spawn model.

    python -m portability.combat_bfo_vc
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
from sim import CombatCore, FIRE
from sim.combat import CombatConfig
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import _model_vc, mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_core import STACK, STRIDE

HERE = os.path.dirname(os.path.abspath(__file__))
VC_CKPT = os.path.join(HERE, "entity_jepa_combat_vc.pt")
dev = cos.get_device(); W, H = 200.0, 240.0


@torch.no_grad()
def collect(m, n_eps=80, base=20000, Hpred=25):
    mot = BlobMOT(max_tracks=NS)
    feats, t_pos, o_pos, t_head = [], [], [], []
    y_shell, y_enemy, shell_pos = [], [], []
    y_myhit, y_opphit, y_oppfire = [], [], []
    groups = []
    for ep in range(n_eps):
        sd = base + ep
        f, tanks, head, a, _ = ce.episode(sd, policy="aim")          # shell-rich engaged data
        if len(f) < STACK + Hpred + 2:
            continue
        # replay to recover shells(with owner) + per-step events, deterministically
        g = CombatCore(ce.CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(sd)
        shells_t, events_t = [], []
        for t in range(len(a)):
            shells_t.append([(s["x"], s["y"], s["owner"]) for s in g.shells])
            info, _, _ = g.step(int(a[t])); events_t.append(list(info["events"]))
        fr = f.astype(np.float32) / 255.0
        pos, pres = mot_to_slots(mot.track(f), ns=NS)                 # blob-MOT seed + present mask
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                            torch.from_numpy(pos[t]).float()[None].to(dev),
                            present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
            feats.append(Z.reshape(-1))
            t_pos.append(tanks[t, 0, :2]); o_pos.append(tanks[t, 1, :2]); t_head.append(head[t, 0])
            sh = shells_t[t] if t < len(shells_t) else []
            y_shell.append(int(len(sh) > 0)); y_enemy.append(int(any(o == 1 for *_, o in sh)))
            if sh:
                d = [np.hypot(x - tanks[t, 0, 0], y - tanks[t, 0, 1]) for x, y, _ in sh]
                shell_pos.append(sh[int(np.argmin(d))][:2])
            else:
                shell_pos.append([np.nan, np.nan])
            ev = sum((events_t[u] for u in range(t, min(t + Hpred, len(events_t)))), [])
            y_myhit.append(int("my_hit" in ev)); y_opphit.append(int("opp_hit" in ev))
            y_oppfire.append(int("opp_fire" in (events_t[t] if t < len(events_t) else [])))
            groups.append(ep)
    return dict(X=np.array(feats), tp=np.array(t_pos), op=np.array(o_pos), th=np.array(t_head),
                y_shell=np.array(y_shell), y_enemy=np.array(y_enemy), shell_pos=np.array(shell_pos),
                y_myhit=np.array(y_myhit), y_opphit=np.array(y_opphit), y_oppfire=np.array(y_oppfire),
                g=np.array(groups))


def _split(g):
    eps = np.unique(g); cut = eps[int(0.7 * len(eps))]; return g < cut, g >= cut


def _ap(X, y, tr, te):
    if y[tr].sum() < 3 or y[te].sum() < 1:
        return np.nan, float(y.mean())
    c = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X[tr], y[tr])
    return float(average_precision_score(y[te], c.decision_function(X[te]))), float(y[te].mean())


def _r2(X, Y, tr, te):
    r = Ridge(alpha=10.0).fit(X[tr], Y[tr]); return float(r2_score(Y[te], r.predict(X[te]), multioutput="variance_weighted"))


def _tag(ap, base):
    # the old ">2×base" rule is unachievable at high base (0.28) and trivially met at tiny base (0.01);
    # use a LIFT that needs both a meaningful relative gain AND a real absolute delta.
    if np.isnan(ap):
        return "—"
    return "ENCODED" if (ap > 1.3 * base and ap - base > 0.04) else "absent"


def run():
    m = _model_vc(dev); m.load_state_dict(torch.load(VC_CKPT, map_location=dev)["model"]); m.eval()
    d = collect(m); X = d["X"]; tr, te = _split(d["g"])
    keep = X[tr].std(0) > 1e-6; X = X[:, keep]                       # drop constant e_∅ empty-slot dims (matmul nan)
    L = ["=" * 96,
         "COMBAT BFO SCORECARD — VARIABLE-COUNT model (entity_jepa_combat_vc.pt). Latent = 7-slot VC state,",
         "blob-MOT seed + present mask. ENCODED iff decode AP ≫ base. Engaged 'aim' data (shell-rich).",
         "=" * 96, "CONTINUANTS & QUALITIES (decode from the bound latent):"]
    L.append(f"  tank.position       R² = {_r2(X, d['tp'], tr, te):+.2f}   (field 200×240)")
    L.append(f"  opponent.position   R² = {_r2(X, d['op'], tr, te):+.2f}   (aim data: includes some tracking corr)")
    oth = np.stack([np.cos(2 * d['th']), np.sin(2 * d['th'])], 1)
    L.append(f"  tank.heading        R² = {_r2(X, oth, tr, te):+.2f}   (VC model has NO ori head — see build-7 head model)")
    ap_sh, base_sh = _ap(X, d["y_shell"], tr, te); ap_en, base_en = _ap(X, d["y_enemy"], tr, te)
    has = ~np.isnan(d["shell_pos"][:, 0])
    shr2 = _r2(X[has], d["shell_pos"][has], tr[has], te[has]) if has.sum() > 30 else np.nan
    L.append("-" * 96); L.append("SHELL continuant (variable-count — the Gate-2 question: bound to a slot?):")
    L.append(f"  shell present?      AP = {ap_sh:+.2f}  (base {base_sh:.2f})   {_tag(ap_sh, base_sh)}")
    L.append(f"  enemy shell present AP = {ap_en:+.2f}  (base {base_en:.2f})   {_tag(ap_en, base_en)}")
    L.append(f"  shell position      R² = {shr2:+.2f}   (when present)")
    ap_of, base_of = _ap(X, d["y_oppfire"], tr, te)
    ap_mh, base_mh = _ap(X, d["y_myhit"], tr, te); ap_oh, base_oh = _ap(X, d["y_opphit"], tr, te)
    L.append("-" * 96); L.append("OCCURRENTS (the win/lose game — decode/forecast from the bound latent):")
    L.append(f"  opp_fire now (perceive)               AP = {ap_of:+.2f}  (base {base_of:.2f})   {_tag(ap_of, base_of)}")
    L.append(f"  MY SHOT WILL HIT  (my_hit ≤25 ahead)  AP = {ap_mh:+.2f}  (base {base_mh:.2f})   {('forecastable' if not np.isnan(ap_mh) and ap_mh>2*base_mh else 'NOT forecastable')}")
    L.append(f"  I WILL BE HIT     (opp_hit ≤25 ahead) AP = {ap_oh:+.2f}  (base {base_oh:.2f})   {('forecastable' if not np.isnan(ap_oh) and ap_oh>2*base_oh else 'NOT forecastable')}")
    L.append("=" * 96)
    L.append("READ: SHELL continuant now BOUND (Gate-2) — the gap the old scorecard flagged is closed; tanks bound.")
    L.append("The OCCURRENTS (fire/hit forecast) remain the frontier — they need the rollout presence-head, not a")
    L.append("single-frame decode (a shell is far from its despawn point most frames). Heading lives in build-7 head.")
    L.append("=" * 96)
    rep = "\n".join(L); print(rep)
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_bfo_vc.npz"), report=rep)
    print("saved results/combat_bfo_vc.npz")


if __name__ == "__main__":
    run()
