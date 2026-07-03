"""
VALUE-EQUIVALENT, corrected (2026-06-30 audit): the first cut (straight-falling-bomb near-hit) was a CURRENT-STATE
readout — the near-hit is ≈ determined by the present |bomb_x−ship_x| (bomb falls straight), so it tested no
dynamics (AUC flat across horizons; the "global" control was a ship-only strawman).

The corrected task is DYNAMICS-REQUIRING: "does firing NOW hit an alien?" The bullet takes ~flight frames to reach
the formation's row; the formation moves LATERALLY (lockstep) and reverses/steps-down at the edges during that
flight — so present alignment does NOT determine the hit (you must LEAD, and CV-leading breaks at a reversal). The
DECISIVE control is a logistic on the CURRENT decoded state (alien_x−ship_x, alien_y, ship_x, velocities) — the
direct head must BEAT it (not just the ship-only strawman). Beating a current-state+velocity classifier is the only
thing that shows the head uses LEARNED non-CV dynamics. Change-one-variable: ORACLE seed here (isolates "does the
world model beat CV" from perception); perceived-seed is the follow-on.

Label = TRUE outcome of firing now (sim roll → alien_destroyed). Success signature: head BEATS the current-state
classifier, especially on REVERSAL-during-flight frames (where CV-leading fails).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_leadshot.py
"""
from __future__ import annotations
import os, sys, copy
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE
import si_world as w
import si_world_eval as wev
import si_cf_perceived as CF
import si_control as ctrl

dev = wev.dev


def _pos2(ship, alien):
    pos = np.zeros((w.NS, 2), np.float32); pres = np.zeros(w.NS, np.float32)
    pos[0] = [ship[0] / 84 * 2 - 1, ship[1] / 84 * 2 - 1]; pres[0] = 1.0
    pos[3] = [alien[0] / 84 * 2 - 1, alien[1] / 84 * 2 - 1]; pres[3] = 1.0    # alien in an alien-role slot (3)
    return pos, pres


def fire_hits(g0):
    """TRUE label: deepcopy, force FIRE now, roll until the bullet resolves → did it destroy an alien?"""
    g = copy.deepcopy(g0); g.cfg = copy.copy(g.cfg)
    info, _, done = g.step(FIRE)
    for _ in range(40):
        if "alien_destroyed" in info["events"]:
            return 1
        if g.bullet is None or done:
            break
        info, _, done = g.step(NOOP)
    return 0


def reverses_during_flight(g0, flight=30):
    """does the formation REVERSE direction within the bullet's flight? (the non-CV event CV-leading breaks on.)"""
    g = copy.deepcopy(g0); g.cfg = copy.copy(g.cfg); d0 = g.dir
    for _ in range(flight):
        g.step(NOOP)
        if g.dir != d0:
            return 1
    return 0


@torch.no_grad()
def gen(n_eps=50, base=70000):
    m = wev._load(); R = CF.fit_readout(m); data = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        grays = []; prevcol = None
        for t in range(2400):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            al = [e for e in g.info()["entities"] if e.name == "alien"]
            if al and g.bullet is None and len(grays) > w.STACK:
                tgt = min(al, key=lambda e: abs(e.x - g.px))             # the alien a shot would approach
                ax, ay = tgt.x / g.width * 84, tgt.y / g.height * 84; sx = g.px / g.width * 84; sy = g.cfg.ship_y / g.height * 84
                n = int(g.alive.sum()); depl = 1 - n / (g.cfg.rows * g.cfg.cols)
                avx = g.cfg.base_speed * (1 + g.cfg.speedup * depl) * g.dir   # formation lateral velocity (84/3-frame)
                pos, pres = _pos2((sx, sy), (ax, ay))
                z = CF._bind(m, CF._stack(grays, len(grays) - 1), pos, pres)[0].cpu().numpy()
                feat = [(ax - sx) / 84, ay / 84, sx / 84, avx / 5, abs(ax - sx) / 84]   # CURRENT-state control features
                data.append(dict(zs=z[0], za=z[3], feat=np.array(feat, np.float32),
                                 y=fire_hits(g), rev=reverses_during_flight(g)))
            g.step(int(ctrl.optimistic_action(g) if rng.random() > 0.3 else rng.integers(g.cfg.num_actions)))
            if g.done or len(data) >= 6000:
                break
        if len(data) >= 6000:
            break
    y = np.array([d["y"] for d in data])
    print(f"gen: {len(data)} fire-decisions, hit-rate {y.mean():.2f}, reversal-during-flight {np.mean([d['rev'] for d in data]):.2f}", flush=True)
    return data


class MLP(nn.Module):
    def __init__(self, cin, hid=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(cin, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _train(m, X, y, epochs=150, lr=1e-3):
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4); bce = nn.BCEWithLogitsLoss()
    X = torch.tensor(X).to(dev); y = torch.tensor(y.astype(np.float32)).to(dev); n = len(X); idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 2048):
            b = idx[i:i + 2048]; opt.zero_grad(); loss = bce(m(X[b]), y[b]); loss.backward(); opt.step()
    return m


def run():
    tr = gen(50, 70000); te = gen(20, 90000)
    Zh = np.array([np.concatenate([d["zs"], d["za"]]) for d in tr]); ytr = np.array([d["y"] for d in tr])
    head = _train(MLP(64).to(dev), Zh, ytr)                                # head: world-model slot latents
    Xtr = np.array([d["feat"] for d in tr])
    lin = LogisticRegression(max_iter=2000).fit(Xtr, ytr)                  # LINEAR current-state control
    mlp = _train(MLP(Xtr.shape[1]).to(dev), Xtr, ytr)                      # NON-LINEAR (CV-capable) current-state control
    head.eval(); mlp.eval(); torch.set_grad_enabled(False)
    Zte = torch.tensor(np.array([np.concatenate([d["zs"], d["za"]]) for d in te], np.float32)).to(dev)
    Xte = np.array([d["feat"] for d in te], np.float32); yt = np.array([d["y"] for d in te]); rev = np.array([d["rev"] for d in te])
    hp = torch.sigmoid(head(Zte)).cpu().numpy()
    lp = lin.predict_proba(Xte)[:, 1]; mp = torch.sigmoid(mlp(torch.tensor(Xte).to(dev))).cpu().numpy()

    def a(p, mask):
        yy = yt[mask]; return roc_auc_score(yy, p[mask]) if 0 < yy.sum() < len(yy) else float("nan")
    print("\n=== leading-shot AUC: head (slot latents) vs LINEAR ctrl vs MLP ctrl (CV-capable, same features) ===")
    print(f"  {'frames':>18} {'head':>6} {'lin-ctrl':>9} {'mlp-ctrl':>9}")
    for lbl, mask in [("ALL", np.ones(len(yt), bool)), ("REVERSAL-in-flight", rev > 0.5), ("no-reversal", rev < 0.5)]:
        print(f"  {lbl:>18} {a(hp, mask):>6.3f} {a(lp, mask):>8.3f} {a(mp, mask):>8.3f}   (n={int(mask.sum())})")
    print("\nVALUE-EQUIVALENCE = head beats even the MLP control (CV-capable), ESPECIALLY on reversal frames where")
    print("CV breaks. If head ≈ MLP-ctrl everywhere, the slot latent carries nothing beyond position+velocity.")


if __name__ == "__main__":
    run()
