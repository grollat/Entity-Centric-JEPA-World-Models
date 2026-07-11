"""
Adaptive-vision rung 1 — CORE MECHANISM PROBE (cheapest, non-trained). Validates the principle the whole rung
rests on: binding SEPARATION is governed by read RF vs entity SPACING. A slot's read = [seed position ‖ conv
patch at that position]; reading a DEEP layer (large RF) at entity A straddles a nearby entity B, so the slot
decodes B's position too (entangled); a SHALLOW layer (small RF) excludes B → separated. If this holds, the
per-slot layer should be chosen so RF < spacing (ℓ_sep) — and the full Stage-A rule + gates are worth building.

Encoder layers (from the actual stack) and their receptive fields (84-input-space px):
  φ1 20×20 RF 8   ·   φ2 9×9 RF 20   ·   φ3 7×7 RF 36
Geometry is OBSERVED at deployment (keypoints/heatmap); this probe uses true positions only to SCORE.

    python -m portability.adaptive_layer --probe
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from sim import Renderer
from sim.scales import ScalesCore

W, H = 200.0, 240.0
RF = {"phi1": 8.0, "phi2": 20.0, "phi3": 36.0}
BASE = os.path.join(_PHASE1, "jepa", "entity_jepa_phaseB1_motion.pt")
STACK, STRIDE = 4, 3


def _maps(m, x):
    """φ1,φ2,φ3 feature maps from the frozen CNN stack."""
    h1 = m.cnn.conv[0:2](x); h2 = m.cnn.conv[2:4](h1); h3 = m.cnn.conv[4:6](h2)
    return {"phi1": h1, "phi2": h2, "phi3": h3}


def _patch(fmap, pos):
    """3×3 bilinear patch of fmap (B,C,h,w) at pos (B,K,2) in [-1,1] → (B,K,9C)."""
    d = 0.12
    offs = torch.tensor([[dx, dy] for dy in (-d, 0, d) for dx in (-d, 0, d)], device=pos.device, dtype=pos.dtype)
    grid = pos[:, :, None, :] + offs[None, None]
    out = torch.nn.functional.grid_sample(fmap, grid, mode="bilinear", align_corners=True)  # (B,C,K,9)
    B, C, K, P = out.shape
    return out.permute(0, 2, 3, 1).reshape(B, K, P * C)


BIG, SMALL = 48.0, 8.0          # entity extents in SIM units → ~20px and ~3.3px in the 84 input space


def _draw(items):
    """items: [(x, y, size_sim, val)] → an 84×84 frame in [0,1]. Direct drawing for the ablation probe."""
    img = np.zeros((84, 84), np.float32)
    for x, y, sz, val in items:
        x0 = int(round((x - sz / 2) / W * 84)); x1 = int(round((x + sz / 2) / W * 84))
        y0 = int(round((y - sz / 2) / H * 84)); y1 = int(round((y + sz / 2) / H * 84))
        x0, x1 = max(0, x0), min(84, max(x0 + 1, x1)); y0, y1 = max(0, y0), min(84, max(y0 + 1, y1))
        img[y0:y1, x0:x1] = val / 255.0
    return img


@torch.no_grad()
def probe(n=1500, seed=0):
    """ABLATION straddle: how much does the OTHER entity change THIS entity's patch (with vs without it).
    Confound-free — no readout, no spacing-conditioning. straddle(ℓ) = ‖patch_both − patch_solo‖ / ‖patch_solo‖."""
    dev = get_device()
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=2, motion_content=True).to(dev)
    m.load_state_dict(torch.load(BASE, map_location=dev)["model"], strict=False); m.eval()
    rng = np.random.default_rng(seed)
    rows = {ℓ: {} for ℓ in RF}        # straddle samples per layer per spacing bin
    bins = [("near", 0, 12), ("≈RF8", 12, 22), ("≈RF20", 22, 38), ("≈RF36", 38, 55), ("far", 55, 1e9)]
    def pn(p):
        return torch.tensor([[[p[0] / W * 2 - 1, p[1] / H * 2 - 1]]], dtype=torch.float32, device=dev)
    def maps_of(items):
        f = _draw(items); x = torch.from_numpy(np.stack([f] * STACK)).float()[None].to(dev); return _maps(m, x)
    for _ in range(n):
        bp = np.array([rng.uniform(BIG, W - BIG), rng.uniform(BIG, H - BIG)])
        sp = np.array([rng.uniform(SMALL, W - SMALL), rng.uniform(SMALL, H - SMALL)])
        sp84 = (sp - bp) / np.array([W, H]) * 84.0; spacing = float(np.linalg.norm(sp84))
        bn = next((nm for nm, lo, hi in bins if lo <= spacing < hi), None)
        both = maps_of([(bp[0], bp[1], BIG, 200), (sp[0], sp[1], SMALL, 255)])
        bsolo = maps_of([(bp[0], bp[1], BIG, 200)]); ssolo = maps_of([(sp[0], sp[1], SMALL, 255)])
        for ℓ in RF:
            pb = _patch(both[ℓ], pn(bp))[0, 0].cpu().numpy(); pbs = _patch(bsolo[ℓ], pn(bp))[0, 0].cpu().numpy()
            ps = _patch(both[ℓ], pn(sp))[0, 0].cpu().numpy(); pss = _patch(ssolo[ℓ], pn(sp))[0, 0].cpu().numpy()
            stb = np.linalg.norm(pb - pbs) / (np.linalg.norm(pbs) + 1e-6)     # small contaminates big's read
            sts = np.linalg.norm(ps - pss) / (np.linalg.norm(pss) + 1e-6)     # big contaminates small's read
            rows[ℓ].setdefault(bn, []).append(0.5 * (stb + sts))
    print("=" * 84); print(f"ADAPTIVE-LAYER core probe (ablation straddle) — {n} random decorrelated layouts; "
                            f"entities ~20px(big)/~3px(small) in 84-space.")
    print("  straddle = relative change in an entity's patch when the OTHER entity is added (high = RF straddles it)")
    print(f"  {'spacing(84px)':<14}{'n':>5}   " + "".join(f"{ℓ}(RF{int(RF[ℓ])})".rjust(13) for ℓ in RF))
    for nm, lo, hi in bins:
        ns = [len(rows[ℓ].get(nm, [])) for ℓ in RF]
        if max(ns) < 20:
            continue
        cells = "".join(f"{np.median(rows[ℓ][nm]):>13.2f}" for ℓ in RF)
        print(f"  {nm:<14}{max(ns):>5}   {cells}")
    print("  (per row: the deepest layer whose straddle is still LOW = deepest SEPARABLE = ℓ_sep;")
    print("   each layer's straddle should rise once spacing drops below its RF.)")
    np.savez(os.path.join(_PHASE1.replace("phase1", "phase2"), "results", "adaptive_layer.npz"),
             straddle={ℓ: {nm: np.array(v) for nm, v in rows[ℓ].items()} for ℓ in RF})
    print("=" * 84)


# ============================ STAGE A — rule-based per-slot layer selection + gates ============================
import torch.nn.functional as F
from jepa.transporter import Transporter, spatial_softmax
from sim import GAMES, NOOP, FIRE, UP, DOWN
from sim.scales import ScalesCore

RF_LIST = [("phi1", 8.0), ("phi2", 20.0), ("phi3", 36.0)]
ALPHA = 0.5
SC_TRANSP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_scales.pt")
BRK_TRANSP = os.path.join(_PHASE1, "jepa", "transporter.pt")


def _r2(X, y):
    A = np.hstack([X, np.ones((len(X), 1))]); c = np.linalg.lstsq(A, y, rcond=None)[0]
    return max(0.0, 1 - ((A @ c - y) ** 2).sum() / (((y - y.mean(0)) ** 2).sum() + 1e-9))


def _draw_wh(items):
    """items: [(x,y,w,h,val)] sim units → 84×84 frame in [0,1]."""
    img = np.zeros((84, 84), np.float32)
    for x, y, w, h, val in items:
        x0 = int(round((x - w / 2) / W * 84)); x1 = int(round((x + w / 2) / W * 84))
        y0 = int(round((y - h / 2) / H * 84)); y1 = int(round((y + h / 2) / H * 84))
        x0, x1 = max(0, x0), min(84, max(x0 + 1, x1)); y0, y1 = max(0, y0), min(84, max(y0 + 1, y1))
        img[y0:y1, x0:x1] = val / 255.0
    return img


def _footprint(frame, p_sim, win=22):
    """s_k: OBSERVED crude extent = spatial std (84-px) of intensity in a window around p. Scales with the
    entity (unlike heatmap spread). Computed on the SOLO render so the neighbour can't contaminate it."""
    px, py = p_sim[0] / W * 84, p_sim[1] / H * 84
    x0, x1 = max(0, int(px - win)), min(84, int(px + win)); y0, y1 = max(0, int(py - win)), min(84, int(py + win))
    sub = frame[y0:y1, x0:x1]
    if sub.sum() < 1e-6:
        return 1.0
    ys, xs = np.mgrid[y0:y1, x0:x1]; wts = sub / sub.sum()
    cx = (wts * xs).sum(); cy = (wts * ys).sum()
    return float(np.sqrt((wts * ((xs - cx) ** 2 + (ys - cy) ** 2)).sum()) + 1e-6)


def _rule2(delta84, s84):
    """ℓ_local = shallowest (φ1, general); ℓ_content = DEEPEST SEPARABLE (RF+s < Δ). floor if even φ1 fails."""
    content = None
    for nm, rf in RF_LIST:
        if rf + s84 < delta84:
            content = nm
    floor = content is None
    return "phi1", (content or "phi1"), floor


@torch.no_grad()
def _straddle(m, both, solo, p_sim, layer, dev):
    """confound-free binding metric: relative change in the patch@p at `layer` when the neighbour is ADDED."""
    pn = np.array([[p_sim[0] / W * 2 - 1, p_sim[1] / H * 2 - 1]], np.float32)
    pos = torch.from_numpy(pn).float()[None].to(dev)
    def patch(items):
        x = torch.from_numpy(np.stack([_draw_wh(items)] * STACK)).float()[None].to(dev)
        return _patch(_maps(m, x)[layer], pos)[0, 0].cpu().numpy()
    pb, ps = patch(both), patch(solo)
    return float(np.linalg.norm(pb - ps) / (np.linalg.norm(ps) + 1e-6))


def _place(rng, szA, szB, target84):
    """two entities (sizes szA,szB sim) with 84-px spacing ≈ target84, random positions in-bounds."""
    for _ in range(200):
        a = np.array([rng.uniform(szA, W - szA), rng.uniform(szA, H - szA)])
        th = rng.uniform(0, 2 * np.pi); off84 = target84 * np.array([np.cos(th), np.sin(th)])
        b = a + off84 * np.array([W / 84, H / 84])
        if szB <= b[0] <= W - szB and szB <= b[1] <= H - szB:
            return a, b
    return a, np.clip(b, [szB, szB], [W - szB, H - szB])


def _gate(m, dev, label, A, B, spacings, pick, n=80):
    """A,B = (name,w,h) specs. pick(Δ84, s_self, s_neighbour)->(content_layer, floor). Returns per-entity
    straddle at fixed-φ3 vs adaptive ℓ_content + selections."""
    rng = np.random.default_rng(0); rows = []
    for tg in spacings:
        accA = {"con": [], "fix": [], "adp": [], "floor": 0, "n": 0}
        accB = {"con": [], "fix": [], "adp": [], "floor": 0, "n": 0}
        for _ in range(n):
            pa, pb = _place(rng, max(A[1], A[2]) / 2, max(B[1], B[2]) / 2, tg)
            both = [(pa[0], pa[1], A[1], A[2], 200), (pb[0], pb[1], B[1], B[2], 255)]
            soloA = [both[0]]; soloB = [both[1]]
            sA = _footprint(_draw_wh(soloA), pa); sB = _footprint(_draw_wh(soloB), pb)
            d84 = np.linalg.norm((pa - pb) / np.array([W, H]) * 84.0)
            for acc, p, s_self, s_nb, solo in [(accA, pa, sA, sB, soloA), (accB, pb, sB, sA, soloB)]:
                con, floor = pick(d84, s_self, s_nb)
                acc["floor"] += floor; acc["con"].append(con); acc["n"] += 1
                acc["fix"].append(_straddle(m, both, solo, p, "phi3", dev))          # fixed deep read = φ3
                acc["adp"].append(_straddle(m, both, solo, p, con, dev))             # adaptive deepest-separable
        rows.append((tg, accA, accB))
    return rows


def _calibrate(m, dev, tau=0.1):
    """Calibrate separability from the ablation probe: straddle(ℓ; Δ, s_neighbour) over a grid, then
    separable(ℓ,Δ,s_nb) = [straddle_hat < τ]. No s_self; s_nb = neighbour footprint (84-px)."""
    rng = np.random.default_rng(0)
    DELTAS = np.array([10., 16., 22., 28., 34., 42., 52., 64.])
    NB = [6., 14., 26., 40., 56.]                                   # neighbour SIM sizes
    nb_fp = []; grid = {ℓ: np.zeros((len(DELTAS), len(NB))) for ℓ in RF}
    for j, sb in enumerate(NB):
        fp = []
        for i, d in enumerate(DELTAS):
            st = {ℓ: [] for ℓ in RF}
            for _ in range(24):
                pa, pb = _place(rng, 3.0, sb / 2, d)                # self = a 6px point; neighbour size sb
                both = [(pa[0], pa[1], 6, 6, 255), (pb[0], pb[1], sb, sb, 200)]; solo = [both[0]]
                fp.append(_footprint(_draw_wh([both[1]]), pb))
                for ℓ in RF:
                    st[ℓ].append(_straddle(m, both, solo, pa, ℓ, dev))
            for ℓ in RF:
                grid[ℓ][i, j] = np.median(st[ℓ])
        nb_fp.append(np.median(fp))
    nb_fp = np.array(nb_fp)

    def separable(ℓ, delta, s_nb):
        i = int(np.argmin(np.abs(DELTAS - delta))); j = int(np.argmin(np.abs(nb_fp - s_nb)))
        return grid[ℓ][i, j] < tau
    return grid, separable, DELTAS, nb_fp


def _rule3(delta84, s_nb, separable):
    content = None
    for nm, _ in RF_LIST:
        if separable(nm, delta84, s_nb):
            content = nm
    return (content or "phi1"), (content is None)


def stage_a_fix():
    dev = get_device()
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=2, motion_content=True).to(dev)
    m.load_state_dict(torch.load(BASE, map_location=dev)["model"], strict=False); m.eval()
    grid, separable, DELTAS, NBFP = _calibrate(m, dev)
    pick = lambda d, ss, sn: _rule3(d, sn, separable)               # neighbour-extent, calibrated
    print("=" * 90); print("ADAPTIVE-LAYER — Part 1: separability CALIBRATED from the straddle probe (no s_self)")
    print("  calibrated boundary T_ℓ(s_nb) = min spacing(84px) with straddle<0.1, per layer × neighbour footprint:")
    print(f"  {'neighbour fp':<14}" + "".join(f"{ℓ}".rjust(9) for ℓ in RF))
    for j, fp in enumerate(NBFP):
        Tl = []
        for ℓ in RF:
            ok = DELTAS[grid[ℓ][:, j] < 0.1]; Tl.append(f"{ok.min():.0f}" if len(ok) else ">64")
        print(f"  fp≈{fp:4.1f}px     " + "".join(t.rjust(9) for t in Tl))
    out = {}
    print("\n## GATE 1 — Breakout geometry (Δ≈38.7): paddle should now select φ3 (clean), ball φ3")
    r1 = _gate(m, dev, "bk", ("paddle", 32, 7), ("ball", 6, 6), [38.7], pick)
    _, aA, aB = r1[0]
    from collections import Counter
    for nm, acc in [("paddle", aA), ("ball", aB)]:
        print(f"  {nm:7s}: content {dict(Counter(acc['con']))}  straddle fixed-φ3 {np.median(acc['fix']):.2f} adaptive {np.median(acc['adp']):.2f}")
    out["gate1"] = dict(paddle=dict(Counter(aA["con"])), ball=dict(Counter(aB["con"])))
    print("\n## GATE 2 — ADAPTS (big~20px + small~3px); straddle fixed-φ3 → adaptive (content)")
    r2 = _gate(m, dev, "sc", ("big", 48, 48), ("small", 8, 8), [25, 35, 45, 60], pick)
    g2 = []
    for tg, aBig, aSm in r2:
        cb = max(set(aBig["con"]), key=aBig["con"].count); cs = max(set(aSm["con"]), key=aSm["con"].count)
        bf, ba = np.median(aBig["fix"]), np.median(aBig["adp"]); sf, sa = np.median(aSm["fix"]), np.median(aSm["adp"])
        flr = (aSm["floor"]) / aSm["n"]
        print("  Δ=%-5d big %.2f->%.2f (%s)   small %.2f->%.2f (%s) floor %.0f%%" % (tg, bf, ba, cb, sf, sa, cs, 100 * flr))
        g2.append((tg, float(bf), float(ba), cb, float(sf), float(sa), cs))
    out["gate2"] = g2
    print("\n## GATE 3 — FLOOR on genuine density (known geometry)")
    r3 = _gate(m, dev, "dn", ("big", 24, 24), ("small", 8, 8), [8, 14, 22], pick); g3 = []
    for tg, aBig, aSm in r3:
        fr = (aBig["floor"] + aSm["floor"]) / (aBig["n"] + aSm["n"]); print("  Δ=%-4d floor-flag %.0f%%" % (tg, 100 * fr)); g3.append((tg, fr))
    out["gate3"] = g3
    print("=" * 90)
    np.savez(os.path.join(_PHASE1.replace("phase1", "phase2"), "results", "adaptive_layer_fix.npz"),
             grid={ℓ: grid[ℓ] for ℓ in RF}, deltas=DELTAS, nb_fp=NBFP, rec=str(out))


def stage_a():
    dev = get_device()
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=2, motion_content=True).to(dev)
    m.load_state_dict(torch.load(BASE, map_location=dev)["model"], strict=False); m.eval()
    print("=" * 90); print("ADAPTIVE-LAYER STAGE A (revised) — known geometry + ablation-straddle; rule:")
    print("  ℓ_local=φ1 ; ℓ_content = DEEPEST SEPARABLE (RF+s<Δ) ; floor if even φ1 fails (RF8+s≥Δ)")
    out = {}
    # GATE 1 — re-derive the hand choice at Breakout geometry (ball small + paddle wide, Δ≈38.7)
    print("\n## GATE 1 — SELECTION at Breakout geometry (Δ≈38.7): rule should pick φ1 + deep(φ3) where it clears")
    pick2 = lambda d, ss, sn: _rule2(d, ss)[1:]                     # v1 rule (self-extent) for reference
    r1 = _gate(m, dev, "bk", ("paddle", 32, 7), ("ball", 6, 6), [38.7], pick2)
    _, aA, aB = r1[0]
    from collections import Counter
    for nm, acc in [("paddle", aA), ("ball", aB)]:
        print(f"  {nm:7s}: content-layer {dict(Counter(acc['con']))}  straddle fixed-φ3 {np.median(acc['fix']):.2f} "
              f"vs adaptive {np.median(acc['adp']):.2f}")
    out["gate1"] = dict(paddle=dict(Counter(aA["con"])), ball=dict(Counter(aB["con"])))
    # GATE 2 — adapts across scales (big + small) where fixed φ3 over-reads
    print("\n## GATE 2 — ADAPTS across scales (big~20px + small~3px); straddle fixed-φ3 vs adaptive per entity")
    print(f"  {'spacing84':<10}{'big: fixφ3→adp (content)':<34}{'small: fixφ3→adp (content)'}")
    r2 = _gate(m, dev, "sc", ("big", 48, 48), ("small", 8, 8), [25, 35, 45, 60], pick2)
    g2 = []
    for tg, aBig, aSm in r2:
        cb = max(set(aBig["con"]), key=aBig["con"].count); cs = max(set(aSm["con"]), key=aSm["con"].count)
        bf, ba = np.median(aBig["fix"]), np.median(aBig["adp"]); sf, sa = np.median(aSm["fix"]), np.median(aSm["adp"])
        print("  %-10d%-34s%s" % (tg, "%.2f->%.2f (%s)" % (bf, ba, cb), "%.2f->%.2f (%s)" % (sf, sa, cs)))
        g2.append((tg, float(bf), float(ba), cb, float(sf), float(sa), cs))
    out["gate2"] = g2
    # GATE 3 — floor flag on a genuinely dense layout (known geometry)
    print("\n## GATE 3 — FLOOR flag on genuine density (Δ small, known geometry)")
    r3 = _gate(m, dev, "dense", ("big", 24, 24), ("small", 8, 8), [8, 14, 22], pick2)
    g3 = []
    for tg, aBig, aSm in r3:
        fr = (aBig["floor"] + aSm["floor"]) / (aBig["n"] + aSm["n"])
        print(f"  spacing84={tg:<4} floor-flag rate {fr:.0%}")
        g3.append((tg, fr))
    out["gate3"] = g3
    print("=" * 90)
    np.savez(os.path.join(_PHASE1.replace("phase1", "phase2"), "results", "adaptive_layer_stageA.npz"), rec=str(out))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true"); ap.add_argument("--stagea", action="store_true")
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    if a.probe:
        probe()
    if a.stagea:
        stage_a()
    if a.fix:
        stage_a_fix()
