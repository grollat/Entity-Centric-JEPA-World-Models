"""
The controller's learning machinery: a multi-channel reward-decomposition VALUE net + a horizon-truncated AWR
POLICY. Both are game-agnostic and state-width-agnostic (they infer `sdim` from the data) — so they train on the
39-d perceived vector OR, as deployed here, the world-model bound-slot LATENT (ns·d).

  MultiChannel : shared trunk -> N per-channel value heads + learnable reward centroids (k-means++ seeded).
  train_value  : fit centroids (ρ-weighted) + heads to per-channel γ-truncated returns.
  Policy       : MLP state -> action logits.
  train_policy : advantage-weighted imitation (AWR) of the demonstrated actions.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from core.game import FIRE
from utils.device import get_device
from planner.heuristics import ADAPT

dev = get_device()
N = 4                # reward channels / value heads / centroids
GAMMA = 0.97         # per-channel discount
TAU = 0.5            # centroid soft-assignment temperature
HP, HT = 15, 6       # default progress / threat horizons (measure_hp overrides Hp from data)
SDIM = 39            # default state width (overridden per-data: 39 perceived OR ns·d latent)


class MultiChannel(nn.Module):
    """Multi-channel value net: shared MLP trunk → n per-channel value heads, plus learnable reward centroids `mu`."""
    def __init__(self, sdim=SDIM, n=N, h=128):
        super().__init__(); self.trunk = nn.Sequential(nn.Linear(sdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.vhat = nn.Linear(h, n); self.mu = nn.Parameter(torch.zeros(n))

    def forward(self, s):
        return self.mu, self.vhat(self.trunk(s))

    def kmpp(self, rs, rng):
        """k-means++ init of `mu` from a 1-D pool of rewards (in-place)."""
        rs = np.asarray(rs, np.float32); c = [float(rng.choice(rs))]
        for _ in range(len(self.mu) - 1):
            d = np.min(np.stack([(rs - q) ** 2 for q in c]), 0); s = d.sum()
            c.append(float(rng.choice(rs, p=d / s)) if s > 0 else float(rng.choice(rs)))
        with torch.no_grad():
            self.mu.copy_(torch.tensor(c))


def _trunc(c, Hv):
    """Per-channel γ-discounted horizon-TRUNCATED return: sum_{k<Hv[i]} GAMMA**k · c[t+k,i]. c[T,n], Hv[n] -> [T,n]."""
    T, n = c.shape; G = np.zeros((T, n))
    for i in range(n):
        acc = np.zeros(T)
        for k in range(int(Hv[i])):
            idx = np.arange(T) + k; acc += (GAMMA ** k) * np.where(idx < T, c[np.minimum(idx, T - 1), i], 0.0)
        G[:, i] = acc
    return G


def measure_hp(game, tr):
    """MEASURED progress horizon = median frames from a FIRE to the +reward it causes (per-game, not hand-set).
    Returns (Hp, Ht≈Hp//3); (8,4) for FIRE-less paddle games."""
    A = ADAPT[game]
    if FIRE not in A["acts"]:
        return 8, 4
    fi = A["acts"].index(FIRE); delays = []
    for e in tr:
        fires = np.where(e["a"] == fi)[0]; pos = np.where(e["r"] > 1e-6)[0]
        for t in fires:
            nxt = pos[pos >= t]
            if len(nxt) and nxt[0] - t < 40:
                delays.append(int(nxt[0] - t))
    Hp = int(np.median(delays)) if delays else 12
    return max(4, Hp), max(3, Hp // 3)


def train_value(eps, Hp, Ht, seed=0, epochs=60):
    """Train the MultiChannel value: k-means++ seed centroids on nonzero rewards, per-channel horizons (Hp for
    positive centroids, Ht for negative), then fit centroids (ρ-weighted) + heads to truncated returns G.
    Returns (m, Hv)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    m = MultiChannel(sdim=eps[0]["s"].shape[-1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    S = torch.tensor(np.concatenate([e["s"] for e in eps])).to(dev); Rnp = np.concatenate([e["r"] for e in eps]); R = torch.tensor(Rnp).to(dev)
    nz = Rnp[np.abs(Rnp) > 1e-6]; m.kmpp(nz if len(nz) else Rnp, rng)
    Hv = np.where(m.mu.detach().cpu().numpy() > 0, Hp, Ht).astype(np.float32)
    bounds = np.cumsum([0] + [len(e["r"]) for e in eps]); ev = (R.abs() > 1e-6).float(); n = len(S)
    for ep in range(epochs):
        with torch.no_grad():
            rho = torch.softmax(-(R[:, None] - m.mu[None]) ** 2 / TAU, 1); c = (rho * R[:, None]).cpu().numpy()
            G = torch.tensor(np.concatenate([_trunc(c[bounds[i]:bounds[i + 1]], Hv) for i in range(len(eps))]), dtype=torch.float32).to(dev)
        idx = np.arange(n); np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]; mu, vh = m(S[b]); wb = ev[b]
            loss = (wb * (rho[b] * (R[b][:, None] - mu[None]) ** 2).sum(1)).sum() / wb.sum().clamp(min=1) + ((vh - G[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m, Hv


class Policy(nn.Module):
    """Feed-forward action-logit policy: two hidden ReLU layers, state → per-action logits."""
    def __init__(self, na, sdim=SDIM, h=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(sdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, na))

    def forward(self, s):
        return self.net(s)


def train_policy(m, eps, na, Hv, seed=0, beta=0.5, epochs=120):
    """Horizon-AWR: advantage = truncated ρ-return − value; weight ∝ exp(adv/beta) (clipped), debiased by action
    frequency; then weighted-imitate the demonstrated actions. Returns the Policy in eval() mode."""
    np.random.seed(seed); torch.manual_seed(seed)
    S, A, ADV = [], [], []
    for e in eps:
        s = torch.from_numpy(e["s"]).to(dev)
        with torch.no_grad():
            _, V = m(s); V = V.cpu().numpy()
        r = e["r"]; rho = torch.softmax(-(torch.from_numpy(r).to(dev)[:, None] - m.mu.detach()[None]) ** 2 / TAU, 1).cpu().numpy()
        G = _trunc(rho * r[:, None], Hv); ADV.append((G - V).sum(1)); S.append(e["s"]); A.append(e["a"])
    S = torch.tensor(np.concatenate(S)).to(dev); A = np.concatenate(A); adv = np.concatenate(ADV)
    a = (adv - adv.mean()) / (adv.std() + 1e-6); w = np.clip(np.exp(a / beta), 0, 20)
    freq = np.bincount(A, minlength=na) / len(A); w = w / (freq[A] + 1e-3); w = w / w.mean()
    Wt = torch.tensor(w, dtype=torch.float32).to(dev); Act = torch.tensor(A, dtype=torch.long).to(dev)
    pol = Policy(na, sdim=eps[0]["s"].shape[-1]).to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4); idx = np.arange(len(S))
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; lp = F.log_softmax(pol(S[b]), -1)
            loss = -(Wt[b] * lp[torch.arange(len(b)), Act[b]]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return pol.eval()
