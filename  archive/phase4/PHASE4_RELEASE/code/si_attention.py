"""
PHASE 4 Stage 3 — LEARNED goal-directed attention (M4), replacing the game-specific geometric fovea rule.

The fovea must be chosen by a LEARNED policy keyed on the OBJECTIVE, not a hand-coded "nearest-column / nearest-
bomb" rule (which is SI-specific scaffolding). Mechanism: a win-probability value V(s) with a learned ATTENTION
bottleneck over candidate entities. The attention is trained ONLY by the value objective (win/lose) — so it learns
which entities matter for the outcome. The FOVEA is then read off the attention: the highest-attention alien is the
shoot target, the highest-attention bomb is the threat. No geometric targeting rule anywhere; the only game-specific
bit is the action mapping (shoot↑ / dodge), which the spec permits (actions + sim are game-specific).

Candidate features are GENERAL entity attributes (position, velocity, coarse type) — not targeting rules. V also
reads a coarse FIELD gist (formation distance-to-bottom / extent / depletion) — the "how dangerous" signal.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_attention.py            # train V + gates
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_attention.py bench      # controller w/ learned fovea
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_control as ctrl
from field_precheck import dodge_policy

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "si_attnvalue.pt")
MAXC = 32                                                       # candidate budget (≤24 aliens + bombs + ship)
FDIM, GDIM = 7, 6


def featurize(g):
    """candidate entities → general features [x,y,vx,vy, is_alien,is_bomb,is_ship] + their (x,y,name)."""
    c = g.cfg; n = int(g.alive.sum()); tot = c.rows * c.cols
    avx = c.base_speed * (1 + c.speedup * (1 - n / tot)) * g.dir  # formation velocity (a general entity property)
    feats, meta = [], []
    for e in g.info()["entities"]:
        if e.name == "alien":
            vx, vy, ty = avx, 0.0, (1, 0, 0)
        elif e.name == "bomb":
            vx, vy, ty = 0.0, c.bomb_speed, (0, 1, 0)
        elif e.name == "ship":
            vx, vy, ty = 0.0, 0.0, (0, 0, 1)
        else:
            continue                                            # bullet: not a fovea candidate
        feats.append([e.x / c.width * 2 - 1, e.y / c.height * 2 - 1, vx / 5.0, vy / 5.0, *ty]); meta.append((e.x, e.y, e.name))
    return np.array(feats, np.float32).reshape(-1, FDIM), meta


def gist(g):
    """coarse FIELD gist — formation danger summary (occupancy stats, not per-alien) + clock."""
    c = g.cfg; al = [e for e in g.info()["entities"] if e.name == "alien"]; tot = c.rows * c.cols
    if al:
        ys = [e.y for e in al]; xs = [e.x for e in al]
        dtb = max(ys) / c.ship_y; ext = (max(xs) - min(xs)) / c.width; mny = float(np.mean(ys)) / c.height
    else:
        dtb = ext = mny = 0.0
    return np.array([dtb, len(al) / tot, ext, mny, 1 - len(al) / tot, min(g.steps / c.max_steps, 1.0)], np.float32)


class AttnValue(nn.Module):
    def __init__(self, fdim=FDIM, gdim=GDIM, d=64, heads=4):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(fdim, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(heads, d) * 0.1)      # learned objective queries (the "what to attend")
        self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.d = d; self.heads = heads
        self.head = nn.Sequential(nn.Linear(heads * d + gdim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, feats, mask, g, return_attn=False):
        h = self.embed(feats); k = self.k(h); v = self.v(h)     # (B,M,d)
        att = torch.einsum("hd,bmd->bhm", self.q, k) / (self.d ** 0.5)
        att = att.masked_fill(~mask[:, None, :], -1e9); w = torch.softmax(att, -1)   # (B,heads,M)
        pooled = torch.einsum("bhm,bmd->bhd", w, v).reshape(feats.shape[0], -1)
        out = self.head(torch.cat([pooled, g], -1)).squeeze(-1)
        return (out, w) if return_attn else out


def _pad(feats):
    m = feats.shape[0]; F_ = np.zeros((MAXC, FDIM), np.float32); mask = np.zeros(MAXC, bool)
    k = min(m, MAXC); F_[:k] = feats[:k]; mask[:k] = True
    return F_, mask


def gen(n_eps=80, base=30000):
    """exploratory episodes so V sees WINS and LOSSES — mix of policies (competent / random / no-dodge / dodge-only)."""
    pols = ["opt", "rand", "nododge", "dodgeonly"]; data = []
    for ep in range(n_eps):
        pol = pols[ep % len(pols)]; g = GAMES["space_invaders"](); g.reset(base + ep)
        rng = np.random.default_rng(base + ep); rows = []
        for t in range(2400):
            f, meta = featurize(g); Fp, mask = _pad(f); rows.append((Fp, mask, gist(g)))
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice([LEFT, RIGHT, FIRE, NOOP]))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            _, _, done = g.step(int(a))
            if done:
                break
        Y = 1.0 if g.alive.sum() == 0 else 0.0
        data.append(dict(rows=rows, Y=Y))
    wins = sum(d["Y"] for d in data)
    print(f"data: {len(data)} eps ({wins:.0f} win / {len(data)-wins:.0f} lose), {sum(len(d['rows']) for d in data)} states", flush=True)
    return data


def _tensors(data):
    Fs, Ms, Gs, Ys = [], [], [], []
    for d in data:
        for (Fp, mask, gi) in d["rows"]:
            Fs.append(Fp); Ms.append(mask); Gs.append(gi); Ys.append(d["Y"])
    return (torch.tensor(np.array(Fs)).to(dev), torch.tensor(np.array(Ms)).to(dev),
            torch.tensor(np.array(Gs)).to(dev), torch.tensor(np.array(Ys, np.float32)).to(dev))


def train_mc(data, m=None, epochs=40, lr=1e-3):
    if m is None:
        m = AttnValue().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4); bce = nn.BCEWithLogitsLoss()
    Fs, Ms, Gs, Ys = _tensors(data); n = len(Fs); idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]; opt.zero_grad(); loss = bce(m(Fs[b], Ms[b], Gs[b]), Ys[b]); loss.backward(); opt.step()
    return m


def train_td(data, m, n=8, epochs=30, lr=5e-4):
    """n-step TD with STOP-GRAD bootstrap (mandatory) — sharpens V (and its attention) near pivotal events; the
    value drop right before a bomb hit is LOCAL, so TD tightens the threat attention MC dilutes over the episode."""
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4); bce = nn.BCEWithLogitsLoss()
    Ft, Mt, Gt, Fn, Mn, Gn, term, Yt = [], [], [], [], [], [], [], []
    for d in data:
        rows = d["rows"]; L = len(rows); Y = d["Y"]
        for t in range(L):
            tn = t + n; Ft.append(rows[t][0]); Mt.append(rows[t][1]); Gt.append(rows[t][2]); Yt.append(Y)
            r = rows[min(tn, L - 1)]; Fn.append(r[0]); Mn.append(r[1]); Gn.append(r[2]); term.append(1.0 if tn >= L else 0.0)
    def T(a):
        arr = np.array(a)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        return torch.tensor(arr).to(dev)
    Ft, Mt, Gt, Fn, Mn, Gn = T(Ft), T(Mt), T(Gt), T(Fn), T(Mn), T(Gn)
    term = T(term).float(); Yt = T(Yt).float(); nN = len(Ft); idx = np.arange(nN)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, nN, 4096):
            b = idx[i:i + 4096]
            with torch.no_grad():
                y = term[b] * Yt[b] + (1 - term[b]) * torch.sigmoid(m(Fn[b], Mn[b], Gn[b]))   # stop-grad target
            opt.zero_grad(); loss = bce(m(Ft[b], Mt[b], Gt[b]), y); loss.backward(); opt.step()
    return m


@torch.no_grad()
def gate(m, data):
    Fs, Ms, Gs, Ys = _tensors(data); V = torch.sigmoid(m(Fs, Ms, Gs)).cpu().numpy(); Y = Ys.cpu().numpy()
    auc = roc_auc_score(Y, V); std = float(V.std())
    print(f"  GATE: AUC {auc:.2f}  std(V) {std:.2f}  mean {V.mean():.2f}  (win-rate {Y.mean():.2f})")
    return auc, std


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        import si_attn_bench; si_attn_bench.run()
    else:
        tr = gen(80, 30000); te = gen(24, 50000)
        m = train_mc(tr); print("MC  test ", end=""); gate(m, te)
        m = train_td(tr, m); print("MC→TD test", end=""); gate(m, te)
        torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT}")
