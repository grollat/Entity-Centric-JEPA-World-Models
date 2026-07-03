"""
Combat build-9 STAGE 0 — ORACLE-heading precheck (cheap, eval-only, NO training): does feeding a clean heading
into the slot's orientation channel improve POSITION prediction? Gates the expensive feed-forward build (Stage 2).

The hypothesis: Combat position is heading-coupled (the tank drives forward along its heading), so if the slot
carried a correct heading the relational predictor should predict position better. Two clean tests on the
build-7 model (orientation already in-slot via ori_mlp, standard predictor):
  • 0a SENSITIVITY (no inject/subtract confound): bind z_t with the CORRECT pixel-o vs a 90°-ROTATED o (axis
    negated, o↦−o), predict 1 step, decode position. If correct-heading position error < rotated → the predictor
    USES heading for position.
  • 0b ORACLE ROLLOUT (the spec's test): inject the TRUE sim heading (eval-only) into the player slot each rollout
    step via inject/subtract, roll position H steps, vs no-overwrite baseline and vs constant-velocity.

CAVEAT baked into interpretation: the o-tensor is mod-π (AXIS, not full 360° heading) — it cannot encode
forward-vs-backward, so this bounds the achievable heading-coupling. A null may mean "axis isn't enough", not
"no coupling".

    python -m portability.combat_headslot
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_redundancy import _render2x
from portability.combat_agency_endtoend import belief_and_ori, _player_slot, NORM_A
from portability.combat_core import _model_head, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); HEAD_CKPT = os.path.join(HERE, "entity_jepa_combat_head.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev); W, H = 200.0, 240.0


def _ridge(X, Y):
    A = np.hstack([X, np.ones((len(X), 1))]); lam = max(1.0, 1e-2 * float(np.trace(A.T @ A) / A.shape[1]))
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


@torch.no_grad()
def _episode_slots(m, f, a, ep, ori_override=None):
    """bind every t over the episode; ori_override(t)->(n_dynamic,2) lets us swap the injected orientation."""
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(ep, a)
    route, ori, P = belief_and_ori(sp, g2, a); idx = list(range(STACK, len(f) - 1)); Z = []
    for t in idx:
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        oin = ori[t] if ori_override is None else ori_override(t, ori)
        Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                 ori=torch.from_numpy(oin).float()[None].to(dev))[0].cpu().numpy())
    return np.array(Z), np.array(idx), sp, ori, route


@torch.no_grad()
def _oinj(m, K, o_nd2):
    """ori_mlp contribution (K,d) for orientation o (n_dynamic,2) padded to K slots."""
    opad = np.zeros((K, 2), np.float32); opad[:len(o_nd2)] = o_nd2
    return m.ori_mlp(torch.from_numpy(opad).float()[None].to(dev))[0].cpu().numpy()


@torch.no_grad()
def stage0a_sensitivity(m, bands):
    """1-step position-pred error with CORRECT vs 90°-rotated (o↦−o) injected orientation. Paired per frame."""
    rows = []
    for tb in bands:
        # position readout on this band's calib (correct-ori binding)
        Zc, idxc, spc, oric, rtc, tnc = [], None, None, None, None, []
        Za, Pa = [], []
        for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, tb - 1000, decorrelate=True, turn_rich=True)):
            if len(f) < STACK + 3:
                continue
            Z, idx, sp, ori, route = _episode_slots(m, f, a, tb - 1000 + ep); ps = _player_slot(sp, tanks)
            for j, t in enumerate(idx):
                Za.append(Z[j, ps[t]]); Pa.append(tanks[t, 0, :2])
        pro = _ridge(np.array(Za), np.array(Pa)); dp = lambda z: np.concatenate([z, [1.0]]) @ pro
        ec, er = [], []
        for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(12, tb, decorrelate=True, turn_rich=True)):
            if len(f) < STACK + 3:
                continue
            Zc, idx, sp, ori, route = _episode_slots(m, f, a, tb + ep)
            Zr, _, _, _, _ = _episode_slots(m, f, a, tb + ep, ori_override=lambda t, o: -o[t])  # 90° rotate = negate
            ps = _player_slot(sp, tanks)
            for j in range(len(idx) - 1):
                t = idx[j]; s = ps[t]; act = int(a[min(t, len(a) - 1)])
                r = torch.from_numpy(route[min(t, len(route) - 1)]).float()[None].to(dev)
                for Z, store in ((Zc, ec), (Zr, er)):
                    win = torch.from_numpy(np.stack([Z[max(j - 1, 0)], Z[j]])).float()[None].to(dev)
                    zt = Z[j] + m.predictor(win, torch.tensor([act]).to(dev), route=r)[0].cpu().numpy()
                    p = dp(zt[s]); store.append(np.hypot(p[0] - tanks[t + 1, 0, 0], p[1] - tanks[t + 1, 0, 1]))
        rows.append((tb, float(np.median(ec)), float(np.median(er)), len(ec)))
    return rows


@torch.no_grad()
def stage0b_rollout(m, bands, Hroll=5):
    """oracle-heading injected each rollout step (inject/subtract) vs no-overwrite baseline vs CV. Player position."""
    out = []
    for tb in bands:
        Za, Pa = [], []
        for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, tb - 1000, decorrelate=True, turn_rich=True)):
            if len(f) < STACK + 3:
                continue
            Z, idx, sp, ori, route = _episode_slots(m, f, a, tb - 1000 + ep); ps = _player_slot(sp, tanks)
            for j, t in enumerate(idx):
                Za.append(Z[j, ps[t]]); Pa.append(tanks[t, 0, :2])
        Za = np.array(Za); pro = _ridge(Za, np.array(Pa)); dp = lambda z: np.concatenate([z, [1.0]]) @ pro
        # o-readout for inject/subtract (decode the slot's current orientation to remove it)
        Oa = []
        for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, tb - 1000, decorrelate=True, turn_rich=True)):
            if len(f) < STACK + 3:
                continue
            Z, idx, sp, ori, route = _episode_slots(m, f, a, tb - 1000 + ep); ps = _player_slot(sp, tanks)
            for j, t in enumerate(idx):
                Oa.append(ori[t, ps[t]])
        oo = _ridge(Za, np.array(Oa)); do = lambda z: np.concatenate([z, [1.0]]) @ oo
        eb = [[] for _ in range(Hroll)]; eo = [[] for _ in range(Hroll)]; ec = [[] for _ in range(Hroll)]
        for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(16, tb, decorrelate=True, turn_rich=True)):
            if len(f) < STACK + Hroll + 3:
                continue
            Z, idx, sp, ori, route = _episode_slots(m, f, a, tb + ep); ps = _player_slot(sp, tanks)
            for j in range(1, len(idx) - Hroll - 1):
                t0 = idx[j]; s = ps[t0]; K = Z.shape[1]
                for mode, store in (("base", eb), ("oracle", eo)):
                    zp, zc = Z[j - 1].copy(), Z[j].copy()
                    for k in range(Hroll):
                        tt = idx[min(j + k, len(idx) - 1)]
                        if mode == "oracle":                                  # overwrite player+opp ori with TRUE heading
                            o_old = np.stack([do(zc[d]) for d in range(N_DYNAMIC)])  # decoded current ori (to remove)
                            th = head[min(tt, len(head) - 1)]                  # (n_entities,) true heading rad
                            o_new = np.stack([[NORM_A * np.cos(2 * th[e]), NORM_A * np.sin(2 * th[e])] for e in range(N_DYNAMIC)]).astype(np.float32)
                            zc = zc - _oinj(m, K, o_old) + _oinj(m, K, o_new)
                        r = torch.from_numpy(route[min(tt, len(route) - 1)]).float()[None].to(dev)
                        win = torch.from_numpy(np.stack([zp, zc])).float()[None].to(dev)
                        zn = zc + m.predictor(win, torch.tensor([int(a[min(tt, len(a) - 1)])]).to(dev), route=r)[0].cpu().numpy()
                        p = dp(zn[s]); store[k].append(np.hypot(p[0] - tanks[min(t0 + k + 1, len(tanks) - 1), 0, 0], p[1] - tanks[min(t0 + k + 1, len(tanks) - 1), 0, 1]))
                        zp, zc = zc, zn
                # CV
                v = tanks[t0, 0, :2] - tanks[t0 - 1, 0, :2]
                for k in range(Hroll):
                    pcv = tanks[t0, 0, :2] + (k + 1) * v
                    ec[k].append(np.hypot(pcv[0] - tanks[min(t0 + k + 1, len(tanks) - 1), 0, 0], pcv[1] - tanks[min(t0 + k + 1, len(tanks) - 1), 0, 1]))
        out.append((tb, [float(np.median(eb[k])) for k in range(Hroll)],
                    [float(np.median(eo[k])) for k in range(Hroll)],
                    [float(np.median(ec[k])) for k in range(Hroll)]))
    return out


def run():
    m = _model_head(dev); m.load_state_dict(torch.load(HEAD_CKPT, map_location=dev)["model"]); m.eval()
    bands = [6000, 8000, 10000, 12000]
    L = ["=" * 92, "BUILD-9 STAGE 0 — does a clean HEADING in the slot help POSITION prediction? (oracle, eval-only)", "=" * 92,
         "[0a] 1-step position error: CORRECT vs 90°-rotated injected orientation (paired) — sensitivity test"]
    sens = stage0a_sensitivity(m, bands)
    impr = []
    for tb, c, r, n in sens:
        L.append(f"     band {tb}:  correct {c:5.1f}px   rotated {r:5.1f}px   Δ {r-c:+5.1f}px  (n={n})")
        impr.append(r - c)
    L.append(f"   → predictor uses heading for position? mean Δ(rot−correct) = {np.mean(impr):+.1f}px "
             f"({'YES' if np.mean(impr) > 1.0 else 'NO/weak'})")
    L.append("-" * 92); L.append("[0b] POSITION rollout error (px) vs horizon — baseline / ORACLE-heading / CV")
    roll = stage0b_rollout(m, bands)
    helped = []
    for tb, eb, eo, ec in roll:
        L.append(f"  band {tb}:")
        L.append(f"     h:        " + "".join(f"{k+1:>8}" for k in range(len(eb))))
        L.append(f"     baseline: " + "".join(f"{v:>8.1f}" for v in eb))
        L.append(f"     ORACLE:   " + "".join(f"{v:>8.1f}" for v in eo))
        L.append(f"     CV:       " + "".join(f"{v:>8.1f}" for v in ec))
        helped.append(np.mean([eb[k] - eo[k] for k in range(len(eb))]))   # +ve = oracle better than baseline
    L.append(f"   → oracle heading improves position rollout vs baseline by mean {np.mean(helped):+.1f}px "
             f"({'YES — heading-coupling real → build Stage 2' if np.mean(helped) > 2.0 else 'NO — skip feed-forward (Stage 2)'})")
    L.append("=" * 92)
    print("\n".join(L))
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_headslot.npz"),
             report="\n".join(L), sens=np.array([(t, c, r) for t, c, r, _ in sens]),
             rollout=np.array([(tb, eb, eo, ec) for tb, eb, eo, ec in roll], dtype=object))
    print("saved results/combat_headslot.npz")


if __name__ == "__main__":
    run()
