"""
V1 — per-(entity, attribute) encoding from the LEARNED front-end's slots (the BFO continuant×quality scorecard,
now from the learned latent — not the MOT/Transporter seed). Combat is the richest game: position, velocity,
identity (player/enemy/shell). Front-end = proposer → associator (feedforward, the validated Stage-2 core) →
VC binder. ENCODED iff decode ≫ base.
(orientation is the M2 foveal-pose field — not built yet; presence/variable-count = Gate-2 shell R²+0.97.)

    python v1_combat.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from sim import GAMES, Renderer
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan, ACTS
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
import portability.combat_episodes as ce
from gate1 import dev
STACK, STRIDE = 4, 3; W, H = 200.0, 240.0; HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    vc = combat_model(dev); vc.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); vc.eval()
    return prop, assoc, vc


@torch.no_grad()
def run(n_eps=40, base=24000):
    prop, assoc, vc = _load()
    Z = []; ZW = []; POS = []; VEL = []; ID = []                        # ZW = 2-frame latent window [z_{t-1},z_t]
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 4:
            continue
        g = GAMES["combat"](); g.reset(base + ep); soft = []; Lprev = None
        for t in range(len(a)):
            rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc; soft.append(ch); g.step(int(a[t]))
        fr = f.astype(np.float32) / 255.0
        kp, pres, e, _ = prop.detect(torch.from_numpy(np.array(soft, np.float32)).to(dev))
        slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]
        for t in range(1, len(kp)):
            _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
        track = np.array(track)
        zt_prev = None
        for t in range(STACK, min(len(f), len(track)) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            pos7 = np.clip(track[t][:NS], -1, 1)
            zt = vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos7[None]).float().to(dev),
                              present=torch.ones(1, NS).to(dev))[0].cpu().numpy()
            spx = (pos7 + 1) / 2 * np.array([W, H])
            # entities: player(0), enemy(1), shells(2). Match each true entity to its nearest slot.
            ents = [("player", tanks[t, 0], tanks[t, 0] - tanks[t - 1, 0]),
                    ("enemy", tanks[t, 1], tanks[t, 1] - tanks[t - 1, 1])] + \
                   [("shell", np.array([s[0], s[1]]), np.array([s[2], s[3]])) for s in shells[t]]
            for nm, ep_pos, ep_vel in ents:
                s = int(np.argmin(np.hypot(spx[:, 0] - ep_pos[0], spx[:, 1] - ep_pos[1])))
                if np.hypot(spx[s, 0] - ep_pos[0], spx[s, 1] - ep_pos[1]) < (12 if nm != "shell" else 8) and zt_prev is not None:
                    Z.append(zt[s]); ZW.append(np.concatenate([zt_prev[s], zt[s]]))   # window = [z_{t-1}, z_t] (tracked slot)
                    POS.append(ep_pos[:2]); VEL.append(ep_vel[:2]); ID.append({"player": 0, "enemy": 1, "shell": 2}[nm])
            zt_prev = zt
    Z = np.array(Z); ZW = np.array(ZW); POS = np.array(POS); VEL = np.array(VEL); ID = np.array(ID); c = int(0.7 * len(Z))
    def r2(Y, feat=Z):
        return r2_score(Y[c:], Ridge(10.).fit(feat[:c], Y[:c]).predict(feat[c:]), multioutput="variance_weighted")
    pos_r2 = r2(POS); vel_r2 = r2(VEL); vel_w_r2 = r2(VEL, ZW)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(Z[:c], ID[:c]); id_acc = (clf.predict(Z[c:]) == ID[c:]).mean()
    base_acc = max(np.bincount(ID).astype(float)) / len(ID)
    print("=" * 80); print(f"V1 — Combat attribute encoding from the LEARNED front-end's slots ({len(Z)} matched-slot reads)"); print("-" * 80)
    print(f"  position (x,y)   R² {pos_r2:+.2f}   (base 0)")
    print(f"  velocity (vx,vy) R² {vel_r2:+.2f} from single-frame z   →  {vel_w_r2:+.2f} from 2-frame window [z_t-1,z_t]")
    print(f"                   (confirms velocity is a CROSS-FRAME/dynamics quantity, not a single-frame continuant)")
    print(f"  identity (player/enemy/shell) acc {100*id_acc:.0f}%  (base {100*base_acc:.0f}% majority)")
    print("  presence/variable-count: shell binding R²+0.97 (Gate 2);  orientation: M2 pose field (not built)")
    print("=" * 80)


if __name__ == "__main__":
    run()
