"""
CROSS-GAME COMPLETENESS battery — V1 (attribute encoding) + V2 (appearance disentanglement) on Pong & Breakout,
from the JOINT (all-3-trained) learned front-end. proposer → associator (feedforward) → per-game binder.

⚠ THIS IS *COMPLETENESS*, NOT *GENERALIZATION*. The front-end was trained on all 3 games, so this shows ONE
front-end (same weights/hparams) covers Pong+Breakout — held-out DATA, not a held-out GAME. The held-out-GAME
generalization claim is the separate leave-one-out RETRAIN (v*_loo.py). Do not conflate the two (grollat).

Pong/Breakout are axis-aligned ⇒ orientation o=∅ (no pose cell); fixed-count ⇒ no variable-count presence cell.
Attributes scored: position, velocity (single-frame z vs 2-frame window), identity, + appearance disentanglement.

    python v1v2_crossgame.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
import torch.nn.functional as F
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from sim import GAMES, Renderer
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan, ACTS
from jepa.g2b_brickfield import _load_frozen
from gate1 import _pong_model, _entities_true, dev
STACK, STRIDE = 4, 3; HERE = os.path.dirname(os.path.abspath(__file__)); ALT_HUE = 0.85
CFG = {
    "pong":     dict(names=["ball", "paddle", "opponent"], n=3),
    "breakout": dict(names=["ball", "paddle"], n=2),
}


def _load(prop_ckpt="proposer.pt", assoc_ckpt="associator.pt"):
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/" + prop_ckpt, map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/" + assoc_ckpt, map_location=dev)["model"]); assoc.eval()
    return prop, assoc


def _cd(a, b):
    """guarded cosine distance ∈[0,2]; None if either embedding is degenerate (near-zero norm)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return None
    return float(1 - np.clip(np.dot(a, b) / (na * nb), -1, 1))


def _model(game):
    if game == "pong":
        return _pong_model()
    m, _ = _load_frozen(os.path.join(_P1, "jepa", "entity_jepa_phaseB1_motion.pt"), dev); m.eval(); return m


@torch.no_grad()
def _bind(m, gray, t, pos_n2):
    """bind ALL n entity slots together (the model conditions on the full fixed slot set). pos_n2: (n,2)-norm."""
    stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
    return m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos_n2[None]).float().to(dev))[0].cpu().numpy()


@torch.no_grad()
def run(n_eps=16, games=("pong", "breakout"), prop_ckpt="proposer.pt", assoc_ckpt="associator.pt", tag="COMPLETENESS (joint front-end; held-out DATA, NOT held-out game)"):
    prop, assoc = _load(prop_ckpt, assoc_ckpt)
    for game in games:
        cfg = CFG[game]; names = cfg["names"]; m = _model(game)
        acts = ACTS[game]; base = 4100 if game == "pong" else 4300
        Z = []; ZW = []; POS = []; VEL = []; ID = []                  # V1
        dz_tr = []; de_tr = []; de_re = []; dmot_re = []              # V2 appearance
        for ep in range(n_eps):
            g = GAMES[game](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
            soft = []; softre = []; gray = []; trues = []; Lp = None; Lpr = None
            RECOL = "paddle"                                          # large, slow, chroma-rich → clean appearance target
            for t in range(80):
                info = g.info(); names_e = [e.name for e in info["entities"]]
                pidx = names_e.index(RECOL) if RECOL in names_e else 0
                rgb = render_soft(g, Renderer); ch, Lp = _chan(rgb, Lp); soft.append(ch)
                rgbre = render_soft(g, Renderer, hue_override={pidx: ALT_HUE}); chre, Lpr = _chan(rgbre, Lpr); softre.append(chre)
                gray.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
                trues.append(_entities_true(g, g.info())); _, _, done = g.step(int(rng.choice(acts)))
                if done:
                    break
            soft = np.array(soft, np.float32); softre = np.array(softre, np.float32); gray = np.array(gray, np.float32)
            kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
            kpre, _, ere, _ = prop.detect(torch.from_numpy(softre).to(dev))
            slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]
            for t in range(1, len(soft)):
                _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
            track = np.array(track); zprev = {}; ball_seq = []         # ball_seq: (z, e_ref, e_re, motΔ) per frame
            for t in range(STACK, len(gray) - 1):
                tr = {nm: (tx, ty) for nm, tx, ty in trues[t]}
                if len(tr) < cfg["n"]:
                    continue
                sp = (track[t] + 1) / 2 * 84
                ent_slot = []; ok = True
                for nm in names:
                    s = int(np.argmin(np.hypot(sp[:, 0] - tr[nm][0], sp[:, 1] - tr[nm][1])))
                    if np.hypot(sp[s, 0] - tr[nm][0], sp[s, 1] - tr[nm][1]) > 6:
                        ok = False; break
                    ent_slot.append(s)
                if not ok:
                    continue
                zt = _bind(m, gray, t, track[t][ent_slot])             # (n,32), zt[ci] = entity ci
                prevtr = {n: (x, y) for n, x, y in trues[t - 1]}
                for ci, nm in enumerate(names):
                    z = zt[ci]
                    if nm not in prevtr:
                        zprev[nm] = z; continue
                    vel = (tr[nm][0] - prevtr[nm][0], tr[nm][1] - prevtr[nm][1])
                    if nm in zprev:
                        Z.append(z); ZW.append(np.concatenate([zprev[nm], z])); POS.append(tr[nm]); VEL.append(vel); ID.append(ci)
                    zprev[nm] = z
                # V2 appearance (PADDLE): recolour at equal L → e moves, z (grayscale) invariant, motion blind
                bs = names.index("paddle"); s = ent_slot[bs]
                kpn = kp[t].cpu().numpy(); kprn = kpre[t].cpu().numpy()
                d = int(np.argmin(np.hypot(kpn[:, 0] - track[t][s, 0], kpn[:, 1] - track[t][s, 1])))
                dre = int(np.argmin(np.hypot(kprn[:, 0] - track[t][s, 0], kprn[:, 1] - track[t][s, 1])))
                ball_seq.append((zt[bs], e[t, d].cpu().numpy(), ere[t, dre].cpu().numpy(), float(np.abs(softre[t, 3] - soft[t, 3]).mean())))
            for i in range(1, len(ball_seq)):
                cd = _cd(ball_seq[i][1], ball_seq[i - 1][1])           # TRANSLATE: ball moved, colour fixed → e ~same
                if cd is not None:
                    dz_tr.append(float(np.linalg.norm(ball_seq[i][0] - ball_seq[i - 1][0]))); de_tr.append(cd)
            for z, er, ere_, mot in ball_seq:
                cd = _cd(er, ere_)                                     # RECOLOUR: same geometry, hue changed → e moves
                if cd is not None:
                    de_re.append(cd); dmot_re.append(mot)
        Z = np.array(Z); ZW = np.array(ZW); POS = np.array(POS); VEL = np.array(VEL); ID = np.array(ID); c = int(0.7 * len(Z))
        def r2(Y, feat=Z):
            return r2_score(Y[c:], Ridge(10.).fit(feat[:c], Y[:c]).predict(feat[c:]), multioutput="variance_weighted")
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Z[:c], ID[:c])
        id_acc = (clf.predict(Z[c:]) == ID[c:]).mean(); base_acc = max(np.bincount(ID)) / len(ID)
        # column-normalize each column by ITS OWN max (bounded [0,1], interpretable diagonal-dominance)
        pcol = np.array([np.mean(dz_tr), 0.0]); acol = np.array([np.mean(de_tr), np.mean(de_re)])
        pcol = pcol / max(pcol.max(), 1e-9); acol = acol / max(acol.max(), 1e-9)
        S = np.array([[pcol[0], acol[0]], [pcol[1], acol[1]]])         # rows TRANSLATE/RECOLOUR, cols pos/app
        dd = (S[0, 0] + S[1, 1]) / 2 - (S[0, 1] + S[1, 0]) / 2
        print("=" * 84); print(f"{game.upper()} — {tag}  [{len(Z)} reads]"); print("-" * 84)
        print(f"  V1  position R² {r2(POS):+.2f}   velocity R² {r2(VEL):+.2f}→{r2(VEL, ZW):+.2f}(window)   "
              f"identity {100*id_acc:.0f}% vs {100*base_acc:.0f}% base")
        print(f"  V2  appearance disentanglement (TRANSLATE pos {S[0,0]:.2f}/app {S[0,1]:.2f} | RECOLOUR pos {S[1,0]:.2f}/app {S[1,1]:.2f})"
              f"  → diag-dominance {dd:+.2f}; recolour Δmotion {np.mean(dmot_re):.4f} (magno colour-blind)")
    print("=" * 84)


if __name__ == "__main__":
    run()
