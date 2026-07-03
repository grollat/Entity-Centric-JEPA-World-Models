"""
Combat build-5 — isolate the agency-learning floor. STEP 0a FIRST: fix the orientation WINDOW (root cause).
The build-4 read takes its moment support from the FRAME-DIFF connected component (_mask_bbox), which under
TRANSLATION is the body edges only — the thin barrel barely sweeps and is dropped → body≈square → o≈0 → θ
collapses (the GIFs' |o|→0 on straight phases). Fix (object-based attention / proto-objects): LOCATE with the
seed (motion/position), then DELIMIT by region-GROW over appearance — a seeded, contour-bounded connected
component of intensity-similar pixels (stops at edges to walls/background), so the whole figure incl. the
barrel is the support, rotation-independent. Re-test moments AND barrel-vector on the corrected window (the
sweep's "barrel-vec dead" verdict ran on the barrel-excluding window → void).

    python -m portability.combat_agency_floor          # Step 0a gate
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import CombatCore, Renderer
from sim.combat import CombatConfig
import portability.combat_episodes as ce
from portability.combat_foveation_sweep import _mask_bbox
from portability.combat_orientation_state import RES, TANK

W, H = 200.0, 240.0


def _seed_px(frame, sx, sy, win=3):
    """snap the seed to the brightest pixel in a small window (locate on-object despite a few px error)."""
    Hh, Ww = frame.shape; sx, sy = int(np.clip(sx, 0, Ww - 1)), int(np.clip(sy, 0, Hh - 1))
    x0, x1 = max(0, sx - win), min(Ww, sx + win + 1); y0, y1 = max(0, sy - win), min(Hh, sy + win + 1)
    sub = frame[y0:y1, x0:x1]
    if sub.max() < 1:
        return sx, sy
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape); return x0 + dx, y0 + dy


def proto_mask(frame, sx, sy, tol_frac=0.30):
    """PROTO-OBJECT region grow: connected component of pixels within tol_frac·(seed intensity) of the seed,
    containing the seed — contour-bounded (stops at the edge to walls/background). Adaptive extent, no fixed R.
    Game-general: similarity bandwidth relative to the seed, not a value template."""
    sx, sy = _seed_px(frame, sx, sy); si = float(frame[sy, sx])
    if si < 1:
        return None
    sim = np.abs(frame.astype(np.float64) - si) <= tol_frac * si
    lab, n = ndimage.label(sim); comp = lab[sy, sx]
    return (lab == comp) if comp else None


def _moments_mask(frame, mask):
    """θ (principal axis, mod π), |o| (anisotropy), θ_barrel (centroid→farthest-mass, full 2π) on a support mask."""
    ys, xs = np.where(mask); w = frame[ys, xs].astype(np.float64)
    if w.sum() < 1e-6 or len(xs) < 4:
        return None
    w = w / w.sum(); mx = (w * xs).sum(); my = (w * ys).sum()
    dx, dy = xs - mx, ys - my
    m20 = (w * dx * dx).sum(); m02 = (w * dy * dy).sum(); m11 = (w * dx * dy).sum(); tr = m20 + m02 + 1e-6
    o = np.array([(m20 - m02) / tr, 2 * m11 / tr]); theta = 0.5 * np.arctan2(o[1], o[0])
    r = np.hypot(dx, dy); wr = w * r
    fx = (wr * xs).sum() / (wr.sum() + 1e-9); fy = (wr * ys).sum() / (wr.sum() + 1e-9)
    theta_b = np.arctan2(fy - my, fx - mx)
    return float(theta), float(np.linalg.norm(o)), float(theta_b)


def _old_read(f2, t, cx, cy):
    """build-4 read for comparison: moment support = the frame-diff motion bbox."""
    R = 1.6 * TANK / W * RES; bb = _mask_bbox(f2, t, cx, cy, R)
    if bb is None:
        return None
    ccx, ccy, Rb = bb; Hh, Ww = f2[t].shape
    x0, x1 = max(0, int(ccx - Rb)), min(Ww, int(ccx + Rb) + 1); y0, y1 = max(0, int(ccy - Rb)), min(Hh, int(ccy + Rb) + 1)
    sub = f2[t][y0:y1, x0:x1].astype(np.float64)
    if sub.sum() < 1e-6 or min(sub.shape) < 3:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum(); mx = (w * xs).sum(); my = (w * ys).sum()
    m20 = (w * (xs - mx) ** 2).sum(); m02 = (w * (ys - my) ** 2).sum(); m11 = (w * (xs - mx) * (ys - my)).sum(); tr = m20 + m02 + 1e-6
    o = np.array([(m20 - m02) / tr, 2 * m11 / tr]); return float(0.5 * np.arctan2(o[1], o[0])), float(np.linalg.norm(o))


def _cerr(est, true, mod):
    return float(np.abs((est - true + mod / 2) % mod - mod / 2))


def step0a(n_eps=12, base=4000):
    rec = {k: {"straight": [], "turn": []} for k in ["old_o", "new_o", "old_err", "mom_err", "bar_err"]}
    for ep in range(n_eps):
        f84, tanks, head, acts, shells = ce.episode(base + ep, decorrelate=True, max_steps=160)
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(base + ep); r = Renderer(g, RES, RES, grayscale=True)
        gray = []
        for a in acts:
            gray.append(r.render().copy()); g.step(int(a))
        gray = np.array(gray); dth = np.abs(np.concatenate([[0], np.diff(np.unwrap(head[:, 0]))]))
        for t in range(1, len(gray)):
            seg = "turn" if dth[t] > 0.05 else "straight"
            cx, cy = tanks[t, 0, 0] / W * RES, tanks[t, 0, 1] / H * RES
            old = _old_read(gray, t, cx, cy)
            if old is not None:
                rec["old_o"][seg].append(old[1]); rec["old_err"][seg].append(_cerr(old[0], 0.5 * 0 + (head[t, 0] % np.pi), np.pi) if False else _cerr(old[0], head[t, 0], np.pi))
            mask = proto_mask(gray[t], cx, cy)
            if mask is None:
                continue
            mo = _moments_mask(gray[t], mask)
            if mo is None:
                continue
            th, mag, thb = mo
            rec["new_o"][seg].append(mag)
            rec["mom_err"][seg].append(_cerr(th, head[t, 0], np.pi))         # axis, mod 180
            rec["bar_err"][seg].append(_cerr(thb, head[t, 0], 2 * np.pi))    # barrel, full 360
    def md(v):
        return float(np.median(v)) if v else float("nan")
    L = ["=" * 92, "BUILD-5 STEP 0a — orientation window fix (proto-object region-grow vs build-4 motion-bbox)",
         "decorrelated; player tank; split by STRAIGHT vs TURNING; θ error in degrees, |o|=anisotropy/confidence",
         "-" * 92,
         f"  {'read':<26}{'|o| straight':>14}{'|o| turn':>10}{'θerr straight':>15}{'θerr turn':>12}"]
    L.append(f"  {'build-4 (motion bbox)':<26}{md(rec['old_o']['straight']):>14.3f}{md(rec['old_o']['turn']):>10.3f}"
             f"{np.degrees(md(rec['old_err']['straight'])):>14.0f}°{np.degrees(md(rec['old_err']['turn'])):>11.0f}°")
    L.append(f"  {'proto-obj moments(mod180)':<26}{md(rec['new_o']['straight']):>14.3f}{md(rec['new_o']['turn']):>10.3f}"
             f"{np.degrees(md(rec['mom_err']['straight'])):>14.0f}°{np.degrees(md(rec['mom_err']['turn'])):>11.0f}°")
    L.append(f"  {'proto-obj barrel(360)':<26}{'—':>14}{'—':>10}"
             f"{np.degrees(md(rec['bar_err']['straight'])):>14.0f}°{np.degrees(md(rec['bar_err']['turn'])):>11.0f}°")
    # gate (corrected): est-θ must TRACK true-θ on straight phases without degrading vs turning — the substantive
    # "no collapse" criterion (|o| magnitude is secondary; the θ error is what the predictor consumes).
    bar_s, bar_t = np.degrees(md(rec["bar_err"]["straight"])), np.degrees(md(rec["bar_err"]["turn"]))
    mom_s = np.degrees(md(rec["mom_err"]["straight"])); old_s = np.degrees(md(rec["old_err"]["straight"]))
    best_s = min(bar_s, mom_s); tracks = best_s < 20 and best_s <= bar_t + 8
    L.append("-" * 92)
    L.append(f"  GATE: proto-object θ tracks on STRAIGHT at {best_s:.0f}° (build-4 motion-bbox {old_s:.0f}°); "
             f"barrel-vec {bar_s:.0f}°/{bar_t:.0f}° straight/turn (sign-resolved) ⇒ "
             f"{'PASS (no collapse) → agency isolation' if tracks else 'window fix insufficient → 0b'}")
    L.append("=" * 92)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2", "results") if False else \
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_agency_floor.npz"), step0a=json.dumps(
        {k: {s: md(rec[k][s]) for s in ("straight", "turn")} for k in rec}), report="\n".join(L))
    print("saved results/combat_agency_floor.npz")


def _theta_series(gray, pos_sim, which="moments"):
    """per-frame θ on the proto-object window: 'moments' = principal axis (mod π, FLIP-FREE — best for per-step
    Δθ), 'barrel' = barrel-vector (full 2π but 360° sign-FLIPS frame-to-frame → bad for Δθ)."""
    th = np.full(len(gray), np.nan)
    for t in range(len(gray)):
        m = proto_mask(gray[t], pos_sim[t, 0] / W * RES, pos_sim[t, 1] / H * RES)
        if m is None:
            continue
        mo = _moments_mask(gray[t], m)
        if mo is not None:
            th[t] = mo[0] if which == "moments" else mo[2]
    return th


def _wcorr(dth, sgn, N):
    pair = ~np.isnan(dth); d = np.where(pair, dth, 0.0)
    k = np.ones(N); sw = np.convolve(d * pair, k, "same"); aw = np.convolve(sgn * pair, k, "same")
    m = pair & (np.abs(aw) > 0)
    return float(np.corrcoef(sw[m], aw[m])[0, 1]) if m.sum() > 5 else float("nan")


def step1_ceiling(n_eps=14, base=4200):
    """per-STEP action→Δθ under ORACLE routing (we use the true player slot) on the CLEAN barrel-vec read —
    the learnable ceiling. Rotation frames vs all; per-step vs windowed (the +0.55 that misled build-2)."""
    from sim import LEFT, RIGHT
    all_dth, all_sgn, all_rot = [], [], []
    for ep in range(n_eps):
        f84, tanks, head, acts, shells = ce.episode(base + ep, decorrelate=True, max_steps=160)
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(base + ep); r = Renderer(g, RES, RES, grayscale=True)
        gray = []
        for a in acts:
            gray.append(r.render().copy()); g.step(int(a))
        gray = np.array(gray); th = _theta_series(gray, tanks[:, 0], "moments")    # flip-free moments axis
        dth = np.concatenate([[np.nan], (np.diff(th) + np.pi / 2) % np.pi - np.pi / 2])  # mod-π wrapped Δθ
        sgn = np.array([{LEFT: -1, RIGHT: 1}.get(int(a), 0) for a in acts], float)
        rot = np.isin(acts, [LEFT, RIGHT])
        all_dth.append(dth); all_sgn.append(sgn); all_rot.append(rot)
    D = np.concatenate(all_dth); S = np.concatenate(all_sgn); Rm = np.concatenate(all_rot)
    # ALIGN: action[t] causes θ[t+1]−θ[t]; dth[t]=θ[t]−θ[t-1] ⇒ shift action by +1 to pair with the Δθ it caused
    Sa = np.concatenate([s[:-1] for s in all_sgn]) if False else None
    Dn = np.concatenate([d[1:] for d in all_dth]); Sn = np.concatenate([s[:-1] for s in all_sgn])
    Rn = np.concatenate([r[:-1] for r in all_rot])
    ok = ~np.isnan(Dn)
    ps_all = float(np.corrcoef(Dn[ok], Sn[ok])[0, 1]) if ok.sum() > 5 else np.nan
    rok = ok & Rn
    ps_rot = float(np.corrcoef(Dn[rok], Sn[rok])[0, 1]) if rok.sum() > 5 else np.nan
    # per-step SNR: |Δθ| on TURN frames (signal) vs STRAIGHT frames (read jitter floor) — the decisive diagnostic
    turn_mag = float(np.degrees(np.median(np.abs(Dn[rok])))) if rok.sum() > 5 else np.nan
    sok = ok & ~Rn; straight_mag = float(np.degrees(np.median(np.abs(Dn[sok])))) if sok.sum() > 5 else np.nan
    win = np.nanmean([_wcorr(d, s, 15) for d, s in zip(all_dth, all_sgn)])
    L = ["=" * 92, "BUILD-5 STEP 1 — per-STEP action→Δθ ceiling (oracle routing, clean barrel-vec read; aligned)", "-" * 92,
         f"  per-step corr(Δθ, rotate-action):  ALL frames {ps_all:+.2f}  |  ROTATION frames {ps_rot:+.2f}",
         f"  per-step |Δθ|: TURN frames {turn_mag:.1f}° (signal=turn_step~11°)  vs  STRAIGHT {straight_mag:.1f}° "
         f"(read jitter floor) — SNR {turn_mag/max(straight_mag,1e-3):.2f}×",
         f"  windowed (N=15) corr: {win:+.2f}   (build-2 reported +0.55 windowed — per-step is the learnable signal)",
         "-" * 92]
    if ps_rot >= 0.3:
        L.append(f"  CEILING: per-step rotation signal {ps_rot:+.2f} ≥ 0.30 ⇒ signal IS learnable. Floor is NOT "
                 f"observability ⇒ next lever = ORACLE-ROUTED retrain (Step 2: was it the 66% routing dilution?).")
    else:
        L.append(f"  CEILING: per-step rotation signal {ps_rot:+.2f} < 0.30 ⇒ genuine per-step observability floor "
                 f"even with the clean window ⇒ licensed lever = raise per-step signal (bigger sprite / faster turn).")
    L.append("=" * 92)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    np.savez(os.path.join(rd, "combat_agency_floor_step1.npz"), ps_all=ps_all, ps_rot=ps_rot, windowed=win,
             report="\n".join(L))
    print("saved results/combat_agency_floor_step1.npz")


def _nan_unwrap(th):
    """unwrap a 2π series with NaN gaps (fill gaps by carry, unwrap, restore NaN)."""
    out = th.copy(); good = ~np.isnan(out)
    if good.sum() < 2:
        return out
    idx = np.where(good)[0]; filled = np.interp(np.arange(len(out)), idx, out[idx])
    uw = np.unwrap(filled); uw[~good] = np.nan; return uw


def proto_ori(f2, pos_sim):
    """orientation tensor o=[m20−m02,2m11]/(m20+m02) on the PROTO-OBJECT window (the build-5 fix) — per frame."""
    o = np.zeros((len(f2), 2))
    for t in range(len(f2)):
        m = proto_mask(f2[t], pos_sim[t, 0] / W * RES, pos_sim[t, 1] / H * RES)
        if m is None:
            continue
        mo = _moments_mask(f2[t], m)
        if mo is not None:
            th, mag, _ = mo; o[t] = [mag * np.cos(2 * th), mag * np.sin(2 * th)]
    return o


def step2_oracle(steps=1800, base=0, n_eps=46):
    """retrain the pose-state model with the CLEAN proto-object orientation read + ORACLE routing (action → true
    player slot, eval-only), then the agency gate. Distinguishes routing-dilution from a training problem."""
    import time
    from torch.utils.data import Dataset, DataLoader
    import torch
    import portability.combat_orientation_state as cos
    from portability.combat_redundancy import _render2x
    from portability.combat_core import STACK as ST, STRIDE as SR, NSTEPS as NS, NUM_SLOTS as KS, N_DYNAMIC as ND
    from sim import NOOP
    dev = cos.get_device(); seed = cos.cc._seed(dev)              # fused seed (patched on import)
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "entity_jepa_combat_oracle.pt")

    class OracleDS(Dataset):
        def __init__(self):
            self.frames, self.sp, self.acts, self.route, self.ori, self.index = [], [], [], [], [], []
            for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_eps, base, decorrelate=True)):
                if len(f) < ST + NS * SR + 2:
                    continue
                fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, ND); f2 = _render2x(base + ep, a)
                ori = np.stack([proto_ori(f2, cos._sim(sp[:, s])) for s in range(ND)], 1).astype(np.float32)  # (T,ND,2)
                tn = np.stack([tanks[:, :, 0] / W * 2 - 1, tanks[:, :, 1] / H * 2 - 1], -1)
                route = np.zeros((len(f), KS), np.float32)
                for t in range(len(f)):
                    ds = [np.linalg.norm(sp[t, s] - tn[t, 0]) for s in range(ND)]; route[t, int(np.argmin(ds))] = 1.0
                i0 = len(self.frames); self.frames.append(f); self.sp.append(sp); self.acts.append(a)
                self.route.append(route); self.ori.append(ori)
                for t in range(ST, len(f) - 1 - NS * SR):
                    self.index.append((i0, t))

        def __len__(self):
            return len(self.index)

        def _st(self, ep, end):
            ff = self.frames[ep]; idx = [max(0, end - (ST - 1 - k) * SR) for k in range(ST)]
            return ff[idx].astype(np.float32) / 255.0

        def __getitem__(self, i):
            ep, t = self.index[i]
            obs = np.stack([self._st(ep, t + j * SR) for j in range(NS + 1)])
            pos = np.stack([self.sp[ep][t + j * SR] for j in range(NS + 1)])
            a = self.acts[ep]; act = np.array([a[min(t + j * SR, len(a) - 1)] for j in range(NS)], np.int64)
            phi = np.stack([np.linalg.norm(self.sp[ep][t + (j + 1) * SR] - self.sp[ep][t + j * SR], axis=-1) for j in range(NS)], 0)
            rt = np.stack([self.route[ep][min(t + j * SR, len(self.route[ep]) - 1)] for j in range(NS + 1)])
            ori = np.stack([self.ori[ep][min(t + j * SR, len(self.ori[ep]) - 1)] for j in range(NS + 1)])
            return (torch.from_numpy(obs).float(), torch.from_numpy(pos).float(), torch.from_numpy(act),
                    torch.from_numpy(phi).float(), torch.from_numpy(rt).float(), torch.from_numpy(ori).float())

    ds = OracleDS(); print(f"oracle dataset: {len(ds)} windows (proto-object ori + oracle routing)", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = cos._model(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            log = cos._step_ori(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk)
            if it % 300 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, OUT); print(f"saved {OUT}", flush=True)
    step2_gate(OUT)


@__import__("torch").no_grad()
def step2_gate(ckpt, base=0):
    import torch
    import portability.combat_orientation_state as cos
    from portability.combat_redundancy import _render2x
    from portability.combat_core import STACK as ST, STRIDE as SR, N_DYNAMIC as ND, NUM_SLOTS as KS
    from sim import NOOP
    dev = cos.get_device(); seed = cos.cc._seed(dev)
    m = cos._model(dev); m.load_state_dict(torch.load(ckpt, map_location=dev)["model"]); m.eval()
    Za, Oa = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, base + 5000, decorrelate=True)):
        if len(f) < ST + 3:
            continue
        fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, ND); f2 = _render2x(base + 5000 + ep, a)
        ori = np.stack([proto_ori(f2, cos._sim(sp[:, s])) for s in range(ND)], 1)
        tn = np.stack([tanks[:, :, 0] / W * 2 - 1, tanks[:, :, 1] / H * 2 - 1], -1)
        for t in range(ST, len(f) - 1):
            stk = np.stack([fr[max(0, t - (ST - 1 - k) * SR)] for k in range(ST)])
            z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                            ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy()
            ps = int(np.argmin([np.linalg.norm(sp[t, s] - tn[t, 0]) for s in range(ND)]))
            Za.append(z[ps]); Oa.append(ori[min(t + 1, len(ori) - 1), ps])
    Za = np.array(Za); Oa = np.array(Oa)
    oro = np.linalg.lstsq(np.hstack([Za, np.ones((len(Za), 1))]), Oa, rcond=None)[0]
    et, en = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(14, base + 6000, decorrelate=True)):
        if len(f) < ST + 4:
            continue
        fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, ND); f2 = _render2x(base + 6000 + ep, a)
        ori = np.stack([proto_ori(f2, cos._sim(sp[:, s])) for s in range(ND)], 1)
        tn = np.stack([tanks[:, :, 0] / W * 2 - 1, tanks[:, :, 1] / H * 2 - 1], -1)
        Z = []
        for t in range(ST, len(f) - 1):
            stk = np.stack([fr[max(0, t - (ST - 1 - k) * SR)] for k in range(ST)])
            Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                     ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy())
        Z = np.array(Z); idx = list(range(ST, len(f) - 1))
        for j in range(1, len(Z) - 1):
            ti = idx[j]; ps = int(np.argmin([np.linalg.norm(sp[ti, s] - tn[ti, 0]) for s in range(ND)]))
            r = np.zeros((1, KS), np.float32); r[0, ps] = 1.0; rt = torch.from_numpy(r).to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([int(a[min(ti, len(a) - 1)])]).to(dev), route=rt)[0].cpu().numpy()
            zn = Z[j] + m.predictor(win, torch.tensor([NOOP]).to(dev), route=rt)[0].cpu().numpy()
            on = ori[min(ti + 1, len(ori) - 1), ps]; dec = lambda z: np.concatenate([z, [1.0]]) @ oro
            et.append(np.linalg.norm(dec(zt[ps]) - on)); en.append(np.linalg.norm(dec(zn[ps]) - on))
    ot, onp = float(np.median(et)), float(np.median(en)); uses = ot < onp - 0.02
    L = ["=" * 92, "BUILD-5 STEP 2 — oracle-routed retrain on the CLEAN proto-object orientation read", "-" * 92,
         f"  orientation-prediction err (oracle player slot): TRUE-action {ot:.3f} | NOOP {onp:.3f}",
         f"  VERDICT: {'PASS — true-action beats NOOP ⇒ agency IS learnable with the clean window+oracle routing; build-4 failure was the BROKEN WINDOW, not observability. Combat fix = proto-object read + stronger belief.' if uses else 'true≈NOOP even oracle-routed+clean read ⇒ training-redundancy problem (Step 3: onset-weighting)'}",
         "=" * 92]
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    np.savez(os.path.join(rd, "combat_agency_floor_step2.npz"), o_true=ot, o_noop=onp, uses=uses, report="\n".join(L))
    print("saved results/combat_agency_floor_step2.npz")


if __name__ == "__main__":
    import sys as _s
    if "--gate-only" in _s.argv:
        step2_gate(os.path.join(os.path.dirname(os.path.abspath(__file__)), "entity_jepa_combat_oracle.pt"))
    elif "--step2" in _s.argv:
        step2_oracle()
    else:
        step0a(); step1_ceiling()
