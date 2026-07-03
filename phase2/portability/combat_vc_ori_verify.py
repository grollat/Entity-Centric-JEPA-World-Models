"""
Verify the UNIFIED model (entity_jepa_combat_vc_ori.pt) carries BOTH capabilities at once:
  (A) VC shell binding intact   — shell/tank position decodable from the bound latent (continuant decode).
  (B) orientation head works     — predicted Δo beats constant-velocity at turn ONSET (the build-7 metric).
Compares against CV (the strong baseline) on the same frames. Pixels-only reads; true state is the reference only.

    python -m portability.combat_vc_ori_verify
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_agency_endtoend import belief_and_ori
from portability.combat_vc_ori import _model, CKPT, _render2x_aim
from portability.combat_core import STACK, STRIDE

dev = cos.get_device(); W, H = 200.0, 240.0
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan


@torch.no_grad()
def run(n_eps=40, base=30000):
    m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS)
    Xs, t_pos, sh_pos, th = [], [], [], []
    mc, cc = [], []                                   # onset Δo cosine: model-head vs CV
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 4:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        g2 = _render2x_aim(base + ep, a); _, ori2, P = belief_and_ori(pos[:, :2], g2, a)
        T = len(f); ori7 = np.zeros((T, NS, 2), np.float32); route7 = np.zeros((T, NS), np.float32)
        n = min(T, len(ori2)); ori7[:n, :2] = ori2[:n]; route7[:n, :2] = P[:n]
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                            present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
            Xs.append(Z.reshape(-1)); t_pos.append(tanks[t, 0, :2]); th.append(head[t, 0])
            sh = shells[t]
            sh_pos.append(sh[0][:2] if sh else [np.nan, np.nan])
        # (B) orientation head onset: player slot = argmax route; Δo cosine head vs CV at turn-onset frames
        ps = P.argmax(1)
        for t in range(STACK + 2, len(f) - 1):
            s = int(ps[t])
            true_do = ori7[t, s] - ori7[t - 1, s]
            if np.linalg.norm(true_do) < 1e-3:
                continue
            prev_do = ori7[t - 1, s] - ori7[t - 2, s]
            if np.linalg.norm(true_do - prev_do) < 0.6 * np.linalg.norm(true_do):
                continue                              # keep ONSET frames (Δo changes sharply)
            oc = torch.from_numpy(ori7[t - 1]).float()[None].to(dev)
            dop = torch.from_numpy((ori7[t - 1] - ori7[t - 2])[None]).float().to(dev)
            rt = torch.from_numpy(route7[t - 1]).float()[None].to(dev)
            pred_do = m.predict_ori(oc, torch.tensor([int(a[min(t - 1, len(a) - 1)])]).to(dev), route=rt, do_prev=dop)[0, s].cpu().numpy()
            mc.append(cosfn(pred_do, true_do)); cc.append(cosfn(prev_do, true_do))
    X = np.array(Xs); cut = int(0.7 * len(X)); tr = slice(0, cut); te = slice(cut, len(X))

    def r2(Y):
        Y = np.array(Y); ok = ~np.isnan(Y[:, 0])
        Xo, Yo = X[ok], Y[ok]; c = int(0.7 * len(Xo))
        return r2_score(Yo[c:], Ridge(alpha=10.).fit(Xo[:c], Yo[:c]).predict(Xo[c:]), multioutput="variance_weighted")
    oth = np.stack([np.cos(2 * np.array(th)), np.sin(2 * np.array(th))], 1)
    mc, cc = np.array(mc), np.array(cc)
    print("=" * 80)
    print("UNIFIED MODEL VERIFY — entity_jepa_combat_vc_ori.pt (variable_count + ori_head)")
    print("-" * 80)
    print("(A) CONTINUANT binding intact (decode from latent):")
    print(f"     tank.position  R² {r2(t_pos):+.2f}    shell.position R² {r2(sh_pos):+.2f}    heading R² {r2(oth):+.2f}")
    print("(B) ORIENTATION HEAD at turn-onset (Δo cosine vs the strong CV baseline):")
    print(f"     head {np.nanmean(mc):+.2f}   CV {np.nanmean(cc):+.2f}   ({len(mc)} onset frames)  "
          f"{'HEAD BEATS CV' if np.nanmean(mc) > np.nanmean(cc) + 0.05 else 'tie/loss'}")
    print("=" * 80)


if __name__ == "__main__":
    run()
