"""
A2 — the NESTED sub-goal value (artificial basal ganglia), extending the multi-channel value.
OUTER = reward-type channels (kept: NR.MultiChannel's μ). INNER = discovered sub-goal prototypes per channel, each
emitting a POTENTIAL Φ(s)=exp(−‖s−c‖²/σ²). Potential-based shaping r=γΦ(s')−Φ(s) (policy-invariant → densifies
credit, cannot bias strategy) gives the value a dense per-frame signal. Optional model-based predictive credit +
WTA selector. Flags let each rung be toggled; sub_goals OFF ⇒ the flat NR value (bit-identical), a clean ablation.
No hand constants: k swept (silhouette), σ measured (median pairwise), sub-goal horizons = the measured channel horizons.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nonreg_allgames as NR
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

GAMMA, TAU, dev = NR.GAMMA, NR.TAU, NR.dev


def _best_k(X, kmax=6):
    if len(X) < 20:
        return 1
    best, bk = 0.15, 1
    for k in range(2, min(kmax, len(X) // 5) + 1):
        lab = KMeans(k, n_init=5, random_state=0).fit_predict(X)
        s = silhouette_score(X, lab) if len(set(lab)) > 1 else -1
        if s > best:
            best, bk = s, k
    return bk


def discover(eps, Hp, Ht):
    """DISCOVER sub-goal prototypes: cluster pre-±reward states per channel. Returns (P (M,sdim), σ, chan_sign (M,))."""
    P, chan, Hs = [], [], []
    for sgn, H in ((+1.0, Hp), (-1.0, Ht)):
        xs = []
        for e in eps:
            r = e["r"]; ev = np.where((r > 0) if sgn > 0 else (r < 0))[0]
            for t in ev:
                xs.append(e["s"][max(0, t - H):t])
        if not xs:
            continue
        X = np.concatenate(xs); k = _best_k(X)
        if k < 1:
            continue
        km = KMeans(max(k, 1), n_init=8, random_state=0).fit(X)
        P.append(km.cluster_centers_.astype(np.float32)); chan += [sgn] * km.n_clusters; Hs += [H] * km.n_clusters
    P = np.concatenate(P) if P else np.zeros((0, eps[0]["s"].shape[1]), np.float32)
    # measured bandwidth σ = median pairwise distance among a sample of all pre-event states
    alls = np.concatenate([e["s"] for e in eps]); idx = np.random.default_rng(0).choice(len(alls), min(len(alls), 500), replace=False)
    Y = alls[idx]; D = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1)); sigma = float(np.median(D[D > 0]))
    return P, sigma, np.array(chan, np.float32), np.array(Hs, np.float32)


CORR_CUT = 0.3                                                    # weak-correlation convention (asserted; pong≈0.6–0.9 vs combat≈0 → any cut in [0.2,0.5] gives the same split, not tuned)


@torch.no_grad()
def recruit(eps, m_flat, P, sigma):
    """STEP 2 — NECESSITY GATE: recruit a sub-goal (milestone) ONLY if the flat value is BLIND to approaching it — i.e.
    the flat V does not track the sub-goal potential Φ_j (the value cannot make progress toward that reward via its own
    signal). Recruit prototype j iff |corr(V, Φ_j)| < CORR_CUT. Dense games whose flat value tracks reward-approach →
    high corr → 0 recruited → inert. A collapsed flat value (Combat) tracks nothing → ~0 corr → recruit. No forward
    model needed; the cut is the weak-correlation convention (the pong↔combat separation is large, so it is robust)."""
    if len(P) == 0:
        return np.zeros(0, int), {"recruited": 0, "corr": []}
    S = np.concatenate([e["s"] for e in eps])
    idx = np.random.default_rng(0).choice(len(S), min(len(S), 8000), replace=False); Ss = S[idx]
    St = torch.tensor(Ss).float().to(dev); V = m_flat(St)[1].sum(1).cpu().numpy()
    keep = []; corrs = []
    for j in range(len(P)):
        phi = np.exp(-((Ss - P[j]) ** 2).sum(-1) / sigma ** 2)
        c = abs(float(np.corrcoef(V, phi)[0, 1])) if phi.std() > 1e-9 and V.std() > 1e-9 else 0.0
        corrs.append(round(c, 2))
        if c < CORR_CUT:
            keep.append(j)
    return np.array(keep, int), {"recruited": len(keep), "corr": corrs}


class NestedValue(nn.Module):
    """N terminal reward channels (μ, k-means on reward magnitudes) + M sub-goal channels (potential returns)."""
    def __init__(self, sdim, nterm, P, sigma):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(sdim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.M = len(P); self.nterm = nterm
        self.vhat = nn.Linear(128, nterm + self.M)
        self.mu = nn.Parameter(torch.zeros(nterm))
        self.register_buffer("P", torch.tensor(P) if self.M else torch.zeros(0, sdim))
        self.sigma = float(sigma)

    def phi(self, s):
        if self.M == 0:
            return s.new_zeros(len(s), 0)
        d2 = ((s[:, None, :] - self.P[None]) ** 2).sum(-1)
        return torch.exp(-d2 / (self.sigma ** 2))

    def forward(self, s):
        vh = self.vhat(self.trunk(s))
        return self.mu, vh[:, :self.nterm], vh[:, self.nterm:]                    # μ, terminal V, sub-goal V

    def kmpp(self, rs, rng):
        rs = np.asarray(rs, np.float32); c = [float(rng.choice(rs))]
        for _ in range(self.nterm - 1):
            d = np.min(np.stack([(rs - q) ** 2 for q in c]), 0); ss = d.sum()
            c.append(float(rng.choice(rs, p=d / ss)) if ss > 0 else float(rng.choice(rs)))
        with torch.no_grad():
            self.mu.copy_(torch.tensor(c))


class ForwardModel(nn.Module):
    """small learned dynamics s,a→Δs (rung 3): lets the sub-goal credit look ahead K steps, so a maneuver gets credit
    for HEADING toward a sub-goal before the milestone is reached (enables non-monotonic plans: break off → close)."""
    def __init__(self, sdim, na):
        super().__init__(); self.na = na
        self.net = nn.Sequential(nn.Linear(sdim + na, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, sdim))

    def forward(self, s, a_onehot):
        return s + self.net(torch.cat([s, a_onehot], -1))


def train_forward(eps, na, seed=0, epochs=40):
    torch.manual_seed(seed)
    Sl, Al, Nl = [], [], []
    for e in eps:
        s = e["s"]; a = e["a"]
        Sl.append(s[:-1]); Al.append(a[:-1]); Nl.append(s[1:])
    S = torch.tensor(np.concatenate(Sl)).to(dev); N = torch.tensor(np.concatenate(Nl)).to(dev)
    A = torch.tensor(np.eye(na, dtype=np.float32)[np.concatenate(Al)]).to(dev)
    fm = ForwardModel(S.shape[1], na).to(dev); opt = torch.optim.Adam(fm.parameters(), 1e-3); idx = np.arange(len(S))
    for _ in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; loss = ((fm(S[b], A[b]) - N[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return fm.eval()


@torch.no_grad()
def predictive_returns(m, fm, eps_s, eps_a, na, Hs, K=None):
    """rung 3: from each state, roll the forward model K steps under the recorded actions; the sub-goal return is the
    BEST discounted potential reached along the model rollout (credit for heading toward the sub-goal). K = max sub-goal
    horizon (measured). Returns (T, M)."""
    K = int(max(Hs)) if K is None else K
    s = torch.tensor(eps_s).to(dev); T = len(s); M = m.M
    Phi = [m.phi(s).cpu().numpy()]                                # k=0
    cur = s.clone()
    for k in range(1, K + 1):
        aidx = np.array([eps_a[min(t + k - 1, len(eps_a) - 1)] for t in range(T)])
        cur = fm(cur, torch.tensor(np.eye(na, dtype=np.float32)[aidx]).to(dev))
        Phi.append(m.phi(cur).cpu().numpy())
    Phi = np.stack(Phi, 0)                                        # (K+1, T, M)
    disc = (GAMMA ** np.arange(K + 1))[:, None, None]
    return (disc * Phi).max(0) - Phi[0]                          # best reachable potential − current (credit to head there)


def _shaping_returns(Phi_ep, Hs):
    """potential-based shaping return per sub-goal over its horizon: telescopes to γ^H Φ(t+H) − Φ(t) (dense)."""
    T, M = Phi_ep.shape; G = np.zeros((T, M))
    for j in range(M):
        H = int(Hs[j]); phi = Phi_ep[:, j]
        for t in range(T):
            hi = min(t + H, T - 1); G[t, j] = (GAMMA ** (hi - t)) * phi[hi] - phi[t]
    return G


def _subgoal_returns(m, eps, bounds, Hs, na, predictive, fm):
    """per-state sub-goal return targets: potential-shaping (dense, retrospective) or, if predictive, the
    forward-model K-step best-reachable-potential (credit for HEADING toward a sub-goal)."""
    if not m.M:
        return np.zeros((bounds[-1], 0))
    if predictive and fm is not None:
        return np.concatenate([predictive_returns(m, fm, eps[i]["s"], eps[i]["a"], na, Hs) for i in range(len(eps))])
    S = torch.tensor(np.concatenate([e["s"] for e in eps])).to(dev)
    with torch.no_grad():
        Phi_all = m.phi(S).cpu().numpy()
    return np.concatenate([_shaping_returns(Phi_all[bounds[i]:bounds[i + 1]], Hs) for i in range(len(eps))])


def train_nested(eps, P, sigma, chan, Hs, Hp, Ht, seed=0, epochs=60, shaping=True, predictive=False, fm=None, na=6):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    m = NestedValue(eps[0]["s"].shape[1], NR.N, P if shaping else np.zeros((0, eps[0]["s"].shape[1]), np.float32), sigma).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    S = torch.tensor(np.concatenate([e["s"] for e in eps])).to(dev); Rnp = np.concatenate([e["r"] for e in eps]); R = torch.tensor(Rnp).to(dev)
    nz = Rnp[np.abs(Rnp) > 1e-6]; m.kmpp(nz if len(nz) else Rnp, rng)
    Hv = np.where(m.mu.detach().cpu().numpy() > 0, Hp, Ht).astype(np.float32)
    bounds = np.cumsum([0] + [len(e["r"]) for e in eps]); ev = (R.abs() > 1e-6).float(); n = len(S)
    Gsub = torch.tensor(_subgoal_returns(m, eps, bounds, Hs, na, predictive, fm), dtype=torch.float32).to(dev)
    for epc in range(epochs):
        with torch.no_grad():
            rho = torch.softmax(-(R[:, None] - m.mu[None]) ** 2 / TAU, 1); c = (rho * R[:, None]).cpu().numpy()
            Gt = torch.tensor(np.concatenate([NR._trunc(c[bounds[i]:bounds[i + 1]], Hv) for i in range(len(eps))]), dtype=torch.float32).to(dev)
        idx = np.arange(n); np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]; mu, vt, vs = m(S[b]); wb = ev[b]
            loss = (wb * (rho[b] * (R[b][:, None] - mu[None]) ** 2).sum(1)).sum() / wb.sum().clamp(min=1) + ((vt - Gt[b]) ** 2).mean()
            if m.M:
                loss = loss + ((vs - Gsub[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m, Hv, Hs


@torch.no_grad()
def value_std(m, eps):
    S = torch.tensor(np.concatenate([e["s"] for e in eps[:12]])).to(dev)
    _, vt, vs = m(S); allv = torch.cat([vt, vs], 1)
    return float(allv.std(0).mean())


def train_policy_nested(m, eps, na, Hv, Hs, seed=0, beta=0.5, epochs=120, wta=False, predictive=False, fm=None):
    """AWR on the COMBINED advantage (terminal channels + sub-goal channels). wta=True conditions the policy on the
    winner-take-all active sub-goal (argmax sub-goal advantage) appended as a one-hot to the state. predictive=True
    uses the forward-model K-step sub-goal return."""
    np.random.seed(seed); torch.manual_seed(seed)
    S, A, ADV, WTA = [], [], [], []
    for e in eps:
        s = torch.from_numpy(e["s"]).to(dev)
        with torch.no_grad():
            _, Vt, Vs = m(s); Vt = Vt.cpu().numpy(); Vs = Vs.cpu().numpy(); Phi = m.phi(s).cpu().numpy()
        r = e["r"]; rho = torch.softmax(-(torch.from_numpy(r).to(dev)[:, None] - m.mu.detach()[None]) ** 2 / TAU, 1).cpu().numpy()
        Gt = NR._trunc(rho * r[:, None], Hv); adv_t = (Gt - Vt).sum(1)
        if m.M:
            # GENUINE potential-based shaping on the ADVANTAGE (policy-invariant): F(s,s') = γΦ(s')−Φ(s), summed over
            # sub-goals. NOT the value-head residual (G_sub−V_sub), which injected fit-noise and regressed pong. This
            # telescopes → cannot change the optimal policy; it only densifies the demonstrated-action advantage.
            Fsh = np.zeros((len(r), m.M)); Fsh[:-1] = GAMMA * Phi[1:] - Phi[:-1]; Fsh[-1] = -Phi[-1]
            adv = adv_t + Fsh.sum(1); WTA.append(np.argmax(Phi, 1))
        else:
            adv = adv_t; WTA.append(np.zeros(len(r), int))
        ADV.append(adv); S.append(e["s"]); A.append(e["a"])
    S = np.concatenate(S); A = np.concatenate(A); adv = np.concatenate(ADV); wt = np.concatenate(WTA)
    Xtra = np.eye(max(m.M, 1), dtype=np.float32)[wt] if (wta and m.M) else np.zeros((len(S), 0), np.float32)
    Sx = torch.tensor(np.concatenate([S, Xtra], 1)).to(dev)
    a = (adv - adv.mean()) / (adv.std() + 1e-6); w = np.clip(np.exp(a / beta), 0, 20)
    freq = np.bincount(A, minlength=na) / len(A); w = w / (freq[A] + 1e-3); w = w / w.mean()
    Wt = torch.tensor(w, dtype=torch.float32).to(dev); Act = torch.tensor(A, dtype=torch.long).to(dev)
    pol = NR.Policy(na, sdim=Sx.shape[1]).to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4); idx = np.arange(len(Sx))
    for epc in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(Sx), 4096):
            b = idx[i:i + 4096]; lp = F.log_softmax(pol(Sx[b]), -1)
            loss = -(Wt[b] * lp[torch.arange(len(b)), Act[b]]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    pol.eval(); pol._wta = bool(wta and m.M); pol._M = m.M
    return pol
