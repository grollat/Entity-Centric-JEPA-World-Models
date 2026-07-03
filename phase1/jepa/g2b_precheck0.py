"""
G2b v2.1 — PRECHECK 0: settle the coupling form (A/B/C) on collision-rich sparse-board
natural data, on DISJOINT train/held-out episode splits. Per-case arrays persisted for
review. Decision rule (pre-committed): highest held-out present-bounce rate SUBJECT TO
ghost < 0.10; tie within noise -> prefer C (signed gate, ghost-suppression by construction).

Forms (occupancy O read locally at the ball, on the frozen base predictor):
  A additive signed residual: pred = frozen + corr(z_ball, O_local)
  B input injection (frozen predictor): pred = z1_ball + predictor([z0, z1+proj(O_local)])
  C signed occupancy gate: pred = frozen + (2*g(O_local)-1) * bounce(z_ball)
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device                       # noqa: E402
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT          # noqa: E402
from jepa.data import load_records                      # noqa: E402
from jepa.g2b_brickfield import BrickField, _load_frozen, BL, BW, BTOP, BH, ROWS, COLS, STACK  # noqa: E402
from jepa.g2b_v21 import load_replays, build_cases      # noqa: E402
from jepa.phaseb_rollout import fit_ball_readout        # noqa: E402

W, H = 200.0, 240.0
def _norm(x, y): return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)


def geom_balance(cases):
    """Balance present/empty within (geometry + NEIGHBOR-DENSITY) bins, so neither geometry
    NOR neighbor occupancy can separate them -> the TARGET cell occupancy is the only cue."""
    from collections import defaultdict
    b = defaultdict(lambda: [[], []])
    for i, c in enumerate(cases):
        key = (int(c["col"]), int(c["row"]), round(float(c["subx"]) * 4) / 4, int(c["vybin"]), int(c["dens"]))
        if c["present"] and c["bounced"]: b[key][0].append(i)
        elif (not c["present"]) and (not c["bounced"]): b[key][1].append(i)
    idx = []
    for pp, ee in b.values():
        m = min(len(pp), len(ee)); idx += pp[:m] + ee[:m]
    return np.array(idx)


@torch.no_grad()
def materialize(cases, replays, m, dev, stride):
    """For each case -> (z0,z1,z2 ball slots, O grid, bx,by, present, y_now). Batched bind_cond."""
    def stack_at(frames, e):
        idx = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return frames[idx].astype(np.float32) / 255.0
    Z0, Z1, Z2, Og, BX, BY, VY, PR = [], [], [], [], [], [], [], []
    B = 512
    for s0 in range(0, len(cases), B):
        chunk = cases[s0:s0 + B]
        o0, p0, o1, p1, o2, p2, Ogr, bxy, vyc = [], [], [], [], [], [], [], [], []
        for c in chunk:
            f, st, g = replays[int(c["ep"])]; t = int(c["t"]); g = g.reshape(g.shape[0], ROWS, COLS)
            def pos(tt):
                b = st[tt]["ball"]; pd = st[tt]["paddle"]
                return np.stack([_norm(b["x"], b["y"]), _norm(pd["x"], 220)])
            o0.append(stack_at(f, t - stride)); p0.append(pos(t - stride))
            o1.append(stack_at(f, t)); p1.append(pos(t))
            o2.append(stack_at(f, t + stride)); p2.append(pos(t + stride))
            Ogr.append(g[t]); bxy.append([st[t]["ball"]["x"], st[t]["ball"]["y"]]); vyc.append(st[t]["ball"]["vy"])
        tt = lambda a: torch.from_numpy(np.stack(a)).to(dev)
        z0 = m.bind_cond(tt(o0), tt(p0)); z1 = m.bind_cond(tt(o1), tt(p1)); z2 = m.bind_cond(tt(o2), tt(p2))
        Z0.append(z0.cpu()); Z1.append(z1.cpu()); Z2.append(z2.cpu())   # FULL slot window
        Og.append(torch.from_numpy(np.stack(Ogr)).float()); bxy = np.array(bxy)
        BX.append(torch.from_numpy(bxy[:, 0]).float()); BY.append(torch.from_numpy(bxy[:, 1]).float())
        VY.append(torch.from_numpy(np.array(vyc)).float()); PR.append(torch.from_numpy(chunk["present"].astype(np.float32)))
    return dict(z0=torch.cat(Z0), z1=torch.cat(Z1), z2=torch.cat(Z2), O=torch.cat(Og),
                bx=torch.cat(BX), by=torch.cat(BY), vy=torch.cat(VY), present=torch.cat(PR),
                col=torch.from_numpy(cases["col"].astype(np.int64)), row=torch.from_numpy(cases["row"].astype(np.int64)))


class FormA(nn.Module):
    def __init__(s, d): super().__init__(); s.net = nn.Sequential(nn.Linear(d + 9, 64), nn.ReLU(), nn.Linear(64, d))
    def corr(s, zb, loc, frozen): return frozen + s.net(torch.cat([zb, loc], -1))
class FormB(nn.Module):
    def __init__(s, d): super().__init__(); s.proj = nn.Linear(9, d)
    def inject(s, loc): return s.proj(loc)
class FormC(nn.Module):
    def __init__(s, d):
        super().__init__(); s.g = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 1))
        s.b = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, d))
    def corr(s, zb, loc, frozen): return frozen + (2 * torch.sigmoid(s.g(loc)) - 1) * s.b(zb)


def run(records_dir="data/records_sparse", stride=3, steps=1500):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    bf = BrickField(cfg["d_slot"]).to(dev)            # for local_read only
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    replays = load_replays(records_dir, sparse=True, limit=160)
    tr_r, hd_r = replays[:120], replays[120:]
    tr_c = build_cases(tr_r, stride); hd_c = build_cases(hd_r, stride)
    tr_bal = geom_balance(tr_c)
    # re-certify decorrelation INCLUDING neighbor density (the new balance key)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    bc = tr_c[tr_bal]
    Xc = np.stack([bc["col"], bc["row"], bc["subx"], bc["vybin"], bc["dens"]], 1).astype(np.float64)
    yc = bc["present"].astype(np.float64)
    aucc = cross_val_score(LogisticRegression(max_iter=500), Xc, yc, cv=4, scoring="roc_auc").mean()
    print(f"train balanced {len(tr_bal)} cases (120 eps) | held-out {len(hd_c)} cases (40 eps, disjoint)")
    print(f"  CONFOUND re-cert (geometry+NEIGHBOR-DENSITY -> present): AUC {aucc:.3f} "
          f"{'PASS (target-cell occupancy is the only cue)' if abs(aucc-0.5)<0.07 else 'STILL LEAKY'}")
    TR = materialize(tr_c[tr_bal], tr_r, m, dev, stride)
    HD = materialize(hd_c, hd_r, m, dev, stride)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)

    act0 = lambda b: torch.zeros(b, dtype=torch.long, device=dev)
    def frozen_ball(z0, z1):                               # genuine frozen next ball slot
        return z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1], 1), act0(z1.shape[0]),
                                              effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
    def predict(name, form, z0, z1, loc):
        if name == "B":
            z1i = z1.clone(); z1i[:, BALL_SLOT] = z1i[:, BALL_SLOT] + form.inject(loc)
            return z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1i], 1), act0(z1.shape[0]),
                                                  effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
        return form.corr(z1[:, BALL_SLOT], loc, frozen_ball(z0, z1))
    sig = (TR["z2"][:, BALL_SLOT] - TR["z1"][:, BALL_SLOT]).std().clamp_min(1e-3)
    results = {}
    # FROZEN baseline reference (no coupling): occupancy-AVERAGED region bounce
    with torch.no_grad():
        fb_pred = frozen_ball(HD["z0"], HD["z1"])
        y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]
        fdy = Rball(fb_pred.cpu().numpy())[:, 1] - y0; vy0 = HD["vy"].cpu().numpy()
        fmask = HD["present"].cpu().numpy() > 0.5
        frev = np.sign(fdy) != np.sign(vy0)
        frozen_dy = fdy
        print(f"  FROZEN base (no coupling): reversal on true-present {np.mean(frev[fmask]):.2f}  "
              f"on true-empty {np.mean(frev[~fmask]):.2f}  (the averaged region-bounce the coupling must reshape)")
    for name, Form in [("A", FormA), ("B", FormB), ("C", FormC)]:
        torch.manual_seed(0)
        form = Form(cfg["d_slot"]).to(dev)
        opt = torch.optim.Adam(form.parameters(), lr=1e-3)
        n = TR["z1"].shape[0]
        for step in range(steps):
            bi = torch.randint(0, n, (256,), device=dev)
            loc = bf.local_read(TR["O"][bi], TR["bx"][bi], TR["by"][bi])
            pred = predict(name, form, TR["z0"][bi], TR["z1"][bi], loc)
            loss = (((pred - TR["z2"][bi][:, BALL_SLOT]) / sig) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        # held-out counterfactual: present vs gap at the case cell (+below)
        with torch.no_grad():
            idx = torch.arange(HD["z1"].shape[0], device=dev)
            Op = HD["O"].clone(); Og = HD["O"].clone()
            for rr in (HD["row"], (HD["row"] + 1).clamp(0, ROWS - 1)):
                Op[idx, rr, HD["col"]] = 1.0; Og[idx, rr, HD["col"]] = 0.0
            locp = bf.local_read(Op, HD["bx"], HD["by"]); locg = bf.local_read(Og, HD["bx"], HD["by"])
            pp = predict(name, form, HD["z0"], HD["z1"], locp)
            pg = predict(name, form, HD["z0"], HD["z1"], locg)
            y_now = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]
            vp = Rball(pp.cpu().numpy())[:, 1] - y_now
            vg = Rball(pg.cpu().numpy())[:, 1] - y_now
            vy = HD["vy"].cpu().numpy()
            pres_mask = HD["present"].cpu().numpy() > 0.5   # true present-bounce cases
            empt_mask = ~pres_mask
        # BOUNCE = vertical REVERSAL relative to current vy (not raw Δy sign)
        rev_p = np.sign(vp) != np.sign(vy)                  # present-cell prediction reverses?
        rev_g = np.sign(vg) != np.sign(vy)                  # gap prediction reverses (wrongly)?
        present_bounce = float(np.mean(rev_p[pres_mask]))    # true collisions: forced-present reverses?
        ghost = float(np.mean(rev_g[empt_mask]))             # true empties: forced-gap wrongly reverses?
        sep = float(np.mean((rev_p & ~rev_g)[pres_mask]))    # present reverses AND gap doesn't (per-case gating)
        results[name] = dict(vp=vp, vg=vg, vy=vy, present_bounce=present_bounce, ghost=ghost, sep=sep,
                             pres_mask=pres_mask)
        print(f"  FORM {name}: present-bounce {present_bounce:.2f}  ghost {ghost:.2f}  "
              f"per-case gated {sep:.2f}  | present|Δrev| {np.abs(vp[pres_mask]).mean():.2f}")
    # decision rule
    elig = {k: v for k, v in results.items() if v["ghost"] < 0.10}
    print("\nDECISION RULE: max present-bounce s.t. ghost<0.10; tie->C")
    if elig:
        win = max(elig, key=lambda k: (elig[k]["present_bounce"], k == "C"))
        print(f"  WINNER: Form {win} (present-bounce {elig[win]['present_bounce']:.2f}, ghost {elig[win]['ghost']:.2f})")
    else:
        win = None; print("  NO FORM meets ghost<0.10 -> all in false-alarm regime; see arrays (data volume? gating loss needed?)")
    np.savez("results/g2b_v2.1_precheck0.npz",
             **{f"{k}_vp": v["vp"] for k, v in results.items()},
             **{f"{k}_vg": v["vg"] for k, v in results.items()},
             **{f"{k}_present_bounce": v["present_bounce"] for k, v in results.items()},
             **{f"{k}_ghost": v["ghost"] for k, v in results.items()},
             vy=results["A"]["vy"], frozen_dy=frozen_dy, pres_mask=results["A"]["pres_mask"],
             confound_auc=aucc, winner=str(win))
    print("  saved per-case arrays -> results/g2b_v2.1_precheck0.npz")
    return results


if __name__ == "__main__":
    run()
