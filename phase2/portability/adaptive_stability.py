"""
Hard-selection STABILITY — does the rule's non-differentiable content-layer flip bite? Per game × variant,
over real trajectories with OBSERVED geometry (keypoints): flip-rate, jitter@flip (decoded-position jump at
flips vs non-flips — the prediction-relevant discontinuity, via per-layer position readouts), and decoded
rollout error vs the fixed baseline. Decides whether Stage B (soft blend) is motivated, hysteresis suffices,
or the worry doesn't materialize. Uses the Part-1 CALIBRATED rule (neighbour-extent, no s_self).

    python -m portability.adaptive_stability
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from jepa.transporter import Transporter
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from sim.scales import ScalesCore
from portability.adaptive_layer import _maps, _patch, _footprint, _calibrate, _rule3, RF_LIST, BASE, STACK, W, H

HERE = os.path.dirname(os.path.abspath(__file__))
GCFG = {"breakout": (os.path.join(_PHASE1, "jepa", "transporter.pt"), ["ball", "paddle"], 4),
        "pong": (os.path.join(HERE, "transporter_pong.pt"), ["ball", "paddle", "opponent"], 4),
        "scales": (os.path.join(HERE, "transporter_scales.pt"), ["big", "small"], 4)}


def _traj(game, n_eps=10, n=60):
    Cls = ScalesCore if game == "scales" else GAMES[game]
    out = []
    for s in range(n_eps):
        g = Cls(); g.reset(100 + s); r = Renderer(g, 84, 84, grayscale=True); rng = np.random.default_rng(s)
        names = [e.name for e in g.info()["entities"]]
        ent_names = [nm for nm in GCFG[game][1] if nm in names]
        fr, tru = [], []
        for t in range(n):
            fr.append(r.render().astype(np.float32) / 255.0)
            em = {e.name: e for e in g.info()["entities"]}
            tru.append([[em[nm].x, em[nm].y] for nm in ent_names])
            g.step(int(rng.choice([NOOP, FIRE, UP, DOWN, LEFT, RIGHT])))
        out.append((np.array(fr), np.array(tru, np.float32), ent_names))
    return out


@torch.no_grad()
def _kp(net, frames, dev):
    x = torch.from_numpy(frames).float()[:, None].to(dev)
    return torch.cat([net.keypoints(x[i:i + 256]) for i in range(0, len(x), 256)]).cpu().numpy()


@torch.no_grad()
def _patches_at(m, frames, kpe, dev):
    """φ1/φ2/φ3 3×3 patches at entity keypoints kpe (T,E,2)[-1,1] → {layer:(T,E,9C)}."""
    keys = [ℓ for ℓ, _ in RF_LIST]
    acc = {ℓ: [] for ℓ in keys}
    for i in range(0, len(frames), 128):
        stk = np.stack([frames[i:i + 128]] * STACK, 1)
        mp = _maps(m, torch.from_numpy(stk).float().to(dev))
        pos = torch.from_numpy(kpe[i:i + 128]).float().to(dev)
        for ℓ in keys:
            acc[ℓ].append(_patch(mp[ℓ], pos).cpu().numpy())
    return {ℓ: np.concatenate(acc[ℓ]) for ℓ in keys}


def _fit(X, Y):
    A = np.hstack([X, np.ones((len(X), 1))]); return np.linalg.lstsq(A, Y, rcond=None)[0]


def _apply(c, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ c


def run():
    dev = get_device()
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=2, motion_content=True).to(dev)
    m.load_state_dict(torch.load(BASE, map_location=dev)["model"], strict=False); m.eval()
    _, separable, _, _ = _calibrate(m, dev)
    layer_names = [ℓ for ℓ, _ in RF_LIST]
    table = {}
    for game, (tck, _en, _k) in GCFG.items():
        sd = torch.load(tck, map_location=dev); net = Transporter(K=sd["K"]).to(dev)
        net.load_state_dict(sd["model"]); net.eval()
        eps = _traj(game)
        # per episode: entity keypoints, patches, geometry; pool per-layer readouts (slot=[kp, patch_ℓ]→true pos)
        EP = []
        for frames, tru, names in eps:
            kp = _kp(net, frames, dev); K = kp.shape[1]; E = len(names)
            tn = np.stack([tru[:, :, 0] / W * 2 - 1, tru[:, :, 1] / H * 2 - 1], -1)
            ch = [int(np.argmin([np.median(np.linalg.norm(kp[:, k] - tn[:, e], axis=1)) for k in range(K)])) for e in range(E)]
            kpe = np.stack([kp[:, c] for c in ch], 1)                                      # (T,E,2)
            pat = _patches_at(m, frames, kpe, dev)                                          # {ℓ:(T,E,9C)}
            # geometry per entity: Δ = NN keypoint dist (84px); s_B = nearest-neighbour footprint (84px)
            d84 = np.full((len(frames), E), 1e9); sB = np.zeros((len(frames), E))
            for e in range(E):
                for f in range(len(frames)):
                    dists = [np.linalg.norm((kpe[f, e] - kpe[f, o]) * np.array([42., 42.])) for o in range(E) if o != e]
                    nb = int(np.argmin(dists)); o = [oo for oo in range(E) if oo != e][nb]
                    d84[f, e] = min(dists)
                    sB[f, e] = _footprint(frames[f], tru[f, o])
            EP.append(dict(kpe=kpe, pat=pat, tn=tn, d84=d84, sB=sB, E=E))
        # readouts per layer (pooled over all eps/entities)
        RO = {}
        for ℓ in layer_names:
            X = np.concatenate([np.concatenate([np.concatenate([ep["kpe"][:, e], ep["pat"][ℓ][:, e]], 1)
                                                for e in range(ep["E"])]) for ep in EP])
            Y = np.concatenate([np.concatenate([ep["tn"][:, e] for e in range(ep["E"])]) for ep in EP])
            RO[ℓ] = _fit(X, Y)
        # variants
        for variant in ["fixed", "adaptive", "adaptive+hyst"]:
            flips = 0; nfr = 0; jit_flip = []; jit_non = []; err = []
            for ep in EP:
                for e in range(ep["E"]):
                    prev_layer = None; prev_dec = None
                    for f in range(len(ep["kpe"])):
                        if variant == "fixed":
                            lc = "phi3"
                        else:
                            lc, floor = _rule3(ep["d84"][f, e], ep["sB"][f, e], separable)
                            if variant == "adaptive+hyst" and prev_layer is not None and lc != prev_layer:
                                # sticky: keep prev unless prev is no longer separable (hard need to switch)
                                pidx = layer_names.index(prev_layer)
                                if separable(prev_layer, ep["d84"][f, e], ep["sB"][f, e]):
                                    lc = prev_layer
                        X = np.concatenate([ep["kpe"][f, e], ep["pat"][lc][f, e]])[None]
                        dec = _apply(RO[lc], X)[0]
                        err.append(np.linalg.norm((dec - ep["tn"][f, e]) * np.array([W / 2, H / 2])))
                        if prev_dec is not None:
                            j = np.linalg.norm((dec - prev_dec) * np.array([W / 2, H / 2]))
                            flip = (lc != prev_layer)
                            flips += flip; nfr += 1
                            (jit_flip if flip else jit_non).append(j)
                        prev_layer = lc; prev_dec = dec
            table[(game, variant)] = dict(flip=flips / max(1, nfr),
                                          jflip=float(np.median(jit_flip)) if jit_flip else 0.0,
                                          jnon=float(np.median(jit_non)) if jit_non else 0.0,
                                          err=float(np.median(err)))
    # ---- table ----
    print("=" * 96); print("ADAPTIVE HARD-SELECTION STABILITY — observed geometry; decoded-position jitter (px) & error")
    print(f"  {'game':<12}{'variant':<16}{'flip-rate':>10}{'jitter@flip':>13}{'jitter@non':>12}{'err(px)':>10}")
    base_err = {}
    for (game, variant), d in table.items():
        if variant == "fixed":
            base_err[game] = d["err"]
    for (game, variant), d in table.items():
        de = d["err"] - base_err[game]
        print(f"  {game:<12}{variant:<16}{d['flip']:>9.1%}{d['jflip']:>13.1f}{d['jnon']:>12.1f}{d['err']:>8.1f}"
              f"{('  ('+('%+.1f' % de)+' vs fix)') if variant!='fixed' else ''}")
    print("=" * 96)
    np.savez(os.path.join(_PHASE1.replace("phase1", "phase2"), "results", "adaptive_stability.npz"),
             table=json.dumps({f"{g}|{v}": d for (g, v), d in table.items()}))


if __name__ == "__main__":
    run()
