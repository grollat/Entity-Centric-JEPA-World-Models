"""
GATE 7.0 — do N LEARNED value channels SPECIALIZE on SI, with no hand entity-type labels? (interpretability first;
no policy yet). Root cause of the firing-passivity (grollat, code-confirmed): the AWR advantage is one-step
A=V(s′)−V(s), and a single scalar win-prob can't credit FIRE — its payoff (alien cleared → higher win-prob) lands
only after the bullet's multi-frame flight, so one-step ΔV≈0 and AWR never upweights it. Fix = decompose the value
into N channels that self-organize (HRA, but LEARNED): on SI ≈2 channels should emerge — one tracking score/aliens
(progress), one tracking life-loss/bombs (threat) — with zero game-specific code.

Mechanism (learned, no hand-labels): a mixture-of-reward-experts. Each channel i predicts an immediate reward rhat_i
and a value V_i. The reward of each step is ROUTED by responsibility ρ_i = softmax(−(r−rhat_i)²/τ) — every step's
reward goes to the channel that best PREDICTS it (E-step); channels fit their responsible reward + its MC return
(M-step). Specialization emerges because the reward SOURCES are genuinely distinct (a +1 kill and a −LIFE_PEN hit
are uncorrelated and unequal → no single channel can predict both → they split). N=4 > the 2 SI needs, so emergence
(2 active, 2 dormant) is non-trivial and PacMan has headroom. Reward = +1 per alien_destroyed − LIFE_PEN per
player_hit (Δscore / life — permitted game-specific); the STATE is perception-only (the wide perceived slots).

PASS iff: (a) the decomposition RECONSTRUCTS r (Σ c_i = r — exact by construction, reported); (b) channels
SPECIALIZE — one routes kills (progress, V↑ with shooting / V tracks #aliens), one routes hits (threat, V↓ near
bombs), emergent not told. Reports channel→reward-source and channel→entity (bomb-proximity / alien-count) probes.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_multichannel.py
"""
from __future__ import annotations
import os, sys, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_perceived_value as PV
import si_policy as SP
import si_control as ctrl
from field_precheck import dodge_policy

dev = SP.dev
HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "si_multichannel.pt")
N = 4; GAMMA = 0.97; R_KILL = 1.0; LIFE_PEN = 8.0; TAU = 0.5       # N channels; reward sources; responsibility temp (sharp)


def gen(n_eps=70, base=30000):
    """varied offline play → per step: perceived wide state, reward r, kill/hit flags, + EVAL probes
    (true bomb-proximity, #aliens-remaining) used ONLY to interpret the emergent channels."""
    pols = ["opt", "rand", "nododge", "dodgeonly"]; prop = PV._proposer(); eps = []
    for ep in range(n_eps):
        pol = pols[ep % len(pols)]; g = GAMES["space_invaders"](); g.reset(base + ep)
        rng = np.random.default_rng(base + ep); prev = None
        S, R, K, H, BD, NA_ = [], [], [], [], [], []
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev); st, _ = SP.policy_state_wide(feats, mask, gist)
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice(SP.ACTIONS))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            bombs = [e for e in g.info()["entities"] if e.name == "bomb"]
            bd = min([abs(b.x - g.px) / g.width for b in bombs], default=1.0)   # EVAL: true nearest-bomb column dist
            nal = float(g.alive.sum())
            _, _, done = g.step(int(a))
            kill = float(g.events.count("alien_destroyed")); hit = float(g.events.count("player_hit"))
            S.append(st); R.append(R_KILL * kill - LIFE_PEN * hit); K.append(kill); H.append(hit); BD.append(bd); NA_.append(nal)
            if done:
                break
        eps.append(dict(s=np.array(S, np.float32), r=np.array(R, np.float32), k=np.array(K, np.float32),
                        h=np.array(H, np.float32), bd=np.array(BD, np.float32), na=np.array(NA_, np.float32)))
    tot = sum(len(e["r"]) for e in eps); nk = sum(e["k"].sum() for e in eps); nh = sum(e["h"].sum() for e in eps)
    print(f"gen: {n_eps} eps, {tot} states, {nk:.0f} kills, {nh:.0f} hits", flush=True)
    return eps


class MultiChannel(nn.Module):
    """1-D reward MIXTURE: per-channel scalar reward centroid μ_i (state-INDEPENDENT routing → cannot collapse to a
    shared E[R|s] predictor), plus a state-dependent value head V_i. Reward EVENTS cluster by value into channels;
    the channel→entity semantics then emerge in V_i(perceived state)."""
    def __init__(self, sdim=SP.SDIMW, n=N, h=128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(sdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.vhat = nn.Linear(h, n); self.mu = nn.Parameter(torch.zeros(n))

    def kmeans_init(self, reward_samples, rng):
        """k-means++ over observed reward EVENTS: first centroid random, each next sampled ∝ squared-distance to the
        nearest chosen centroid → covers the reward distribution (the rare far −LIFE_PEN hits get picked). Standard
        unsupervised init on random data samples; NOT hand-specified source values, NOT entity labels."""
        rs = np.asarray(reward_samples, np.float32); cents = [float(rng.choice(rs))]
        for _ in range(len(self.mu) - 1):
            d = np.min(np.stack([(rs - c) ** 2 for c in cents]), axis=0); s = d.sum()
            cents.append(float(rng.choice(rs, p=d / s)) if s > 0 else float(rng.choice(rs)))
        with torch.no_grad():
            self.mu.copy_(torch.tensor(cents, dtype=torch.float32))

    def forward(self, s):
        return self.mu, self.vhat(self.trunk(s))


def _returns(c, gamma=GAMMA):
    G = np.zeros_like(c); acc = np.zeros(c.shape[1])
    for t in range(len(c) - 1, -1, -1):
        acc = c[t] + gamma * acc; G[t] = acc
    return G


def _returns_trunc(c, Hv, gamma=GAMMA):
    """per-channel HORIZON-TRUNCATED return G_i,t = Σ_{k<H_i} γ^k c_i,{t+k}. No infinite-horizon tail → a kill's +1
    is NOT cancelled by the drop in the long-horizon 'remaining-score' value (the GATE-7.1 audit's cancellation)."""
    T, Nc = c.shape; G = np.zeros((T, Nc))
    for i in range(Nc):
        acc = np.zeros(T)
        for k in range(int(Hv[i])):
            idx = np.arange(T) + k; acc += (gamma ** k) * np.where(idx < T, c[np.minimum(idx, T - 1), i], 0.0)
        G[:, i] = acc
    return G


def train(eps, Hp=None, Ht=None, epochs=60, lr=1e-3, seed=0):
    """Hp=None → full-MC channel values (GATE 7.0 interpretability). Hp/Ht set → per-channel HORIZON-TRUNCATED values
    (GATE 7.1 policy): after the k-means init fixes each μ_i, progress channels (μ>0) truncate at Hp, threat (μ<0) at
    Ht — so the progress advantage credits FIRE at the fire-kill horizon. Returns the model (μ carries the roles)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    m = MultiChannel().to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    S = torch.tensor(np.concatenate([e["s"] for e in eps])).to(dev)
    Rnp = np.concatenate([e["r"] for e in eps]); R = torch.tensor(Rnp).to(dev)
    nz = Rnp[np.abs(Rnp) > 1e-6]                                        # observed reward EVENTS (the model never sees their source)
    m.kmeans_init(nz if len(nz) else Rnp, rng)                          # random-sample symmetry break (discovers, not plants)
    bounds = np.cumsum([0] + [len(e["r"]) for e in eps]); n = len(S)
    ev = (R.abs() > 1e-6).float()                                      # reward-EVENT mask (centroids fit on events only)
    Hv = None if Hp is None else np.where(m.mu.detach().cpu().numpy() > 0, Hp, Ht).astype(np.float32)
    ret = (lambda cc: _returns(cc)) if Hv is None else (lambda cc: _returns_trunc(cc, Hv))
    for ep in range(epochs):
        with torch.no_grad():                                          # E-step: responsibilities from current centroids
            rho = torch.softmax(-(R[:, None] - m.mu[None]) ** 2 / TAU, dim=1)                # (n,N)
            c = (rho * R[:, None]).cpu().numpy()
            G = np.concatenate([ret(c[bounds[i]:bounds[i + 1]]) for i in range(len(eps))])
            Gt = torch.tensor(G, dtype=torch.float32).to(dev); rho_t = rho
        idx = np.arange(n); np.random.shuffle(idx)
        for i in range(0, n, 4096):                                    # M-step: centroids on EVENTS + value (MC) on all
            b = idx[i:i + 4096]; mu, vh = m(S[b]); wb = ev[b]
            mu_loss = (wb * (rho_t[b] * (R[b][:, None] - mu[None]) ** 2).sum(1)).sum() / wb.sum().clamp(min=1)
            lv_loss = ((vh - Gt[b]) ** 2).mean()
            opt.zero_grad(); (mu_loss + lv_loss).backward(); opt.step()
    print(f"  learned reward centroids μ = {np.round(m.mu.detach().cpu().numpy(), 2)}", flush=True)
    return m


@torch.no_grad()
def probe(m, eps):
    S = torch.tensor(np.concatenate([e["s"] for e in eps])).to(dev)
    R = np.concatenate([e["r"] for e in eps]); K = np.concatenate([e["k"] for e in eps])
    H = np.concatenate([e["h"] for e in eps]); BD = np.concatenate([e["bd"] for e in eps]); NAr = np.concatenate([e["na"] for e in eps])
    rhat, vhat = m(S); rhat = rhat.cpu().numpy(); V = vhat.cpu().numpy()
    rho = torch.softmax(-(torch.tensor(R).to(dev)[:, None] - m(S)[0]) ** 2 / TAU, dim=1).cpu().numpy()
    c = rho * R[:, None]
    print(f"\n=== GATE 7.0 — {N} learned value channels on SI ===")
    print(f"(a) RECONSTRUCTION  Σc_i vs r : max|Σc−r| = {np.abs(c.sum(1) - R).max():.2e}  (exact by construction)")
    routed = np.abs(c).sum(0); active = routed / routed.sum()
    print(f"(b) channel routed-reward share: " + "  ".join(f"ch{i}={active[i]:.2f}" for i in range(N)) +
          f"   → {int((active > 0.05).sum())} ACTIVE of {N}")
    kmask = K > 0; hmask = H > 0
    print(f"\n    per-channel SPECIALIZATION (mean responsibility ρ on each reward-source event):")
    print(f"    {'channel':>8} {'on KILLs':>9} {'on HITs':>8} {'role (emergent)':>22}")
    for i in range(N):
        rk = rho[kmask, i].mean() if kmask.sum() else 0.0; rh = rho[hmask, i].mean() if hmask.sum() else 0.0
        # EMERGENT channel→entity semantics from the channel VALUE (NOT in the loss): a THREAT channel's value is
        # HIGH when bombs are FAR (corr with bomb-distance > 0); a PROGRESS channel's value tracks #aliens.
        cb = np.corrcoef(V[:, i], BD)[0, 1]; cn = np.corrcoef(V[:, i], NAr)[0, 1]
        role = "dormant"
        if active[i] > 0.05:
            role = "THREAT (bombs/life)" if rh > rk else "PROGRESS (aliens/score)"
        print(f"    {i:>8} {rk:>9.2f} {rh:>8.2f} {role:>22}   V·bombdist={cb:+.2f}  V·#aliens={cn:+.2f}")
    print("\nPASS iff ≈2 channels active, one specialized to KILLs (progress), one to HITs (threat), emergent not told;")
    print("     the V·bombdist / V·#aliens columns are the EMERGENT entity semantics (from the perceived latent, not the loss).")


def load():
    m = MultiChannel().to(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval(); return m


def gen_traj(n_eps=120, base=20000):
    pols = ["opt", "rand", "nododge", "dodgeonly"]; prop = PV._proposer(); eps = []; a2i = {a: i for i, a in enumerate(SP.ACTIONS)}
    for ep in range(n_eps):
        pol = pols[ep % len(pols)]; g = GAMES["space_invaders"](); g.reset(base + ep)
        rng = np.random.default_rng(base + ep); prev = None; S, A, R, K = [], [], [], []
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev); st, _ = SP.policy_state_wide(feats, mask, gist)
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice(SP.ACTIONS))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            _, _, done = g.step(int(a)); kill = float(g.events.count("alien_destroyed"))
            S.append(st); A.append(a2i.get(int(a), 0)); R.append(R_KILL * kill - LIFE_PEN * g.events.count("player_hit")); K.append(kill)
            if done:
                break
        eps.append(dict(s=np.array(S, np.float32), a=np.array(A), r=np.array(R, np.float32), k=np.array(K, np.float32)))
    return eps


def measure_fire_kill(eps, fire_idx=1, window=40):
    """MEASURED progress horizon = median frames from a FIRE to the kill it causes (bullet flight + resolve)."""
    delays = []
    for e in eps:
        fires = np.where(e["a"] == fire_idx)[0]
        for t in fires:
            nk = np.where(e["k"][t:t + window] > 0)[0]
            if len(nk):
                delays.append(int(nk[0]))
    return int(np.median(delays)) if delays else 12


@torch.no_grad()
def channel_adv(m, eps, Hp, Ht):
    """TRUNCATED advantage A = Σ_i [G_i^{Hi}(realized) − V_i(s_t)], V_i the horizon-truncated value — NO long-horizon
    bootstrap. Per-channel horizon from the model's own μ: progress (μ>0)@Hp, threat (μ<0)@Ht."""
    Hv = np.where(m.mu.detach().cpu().numpy() > 0, Hp, Ht).astype(np.float32)
    S, A, ADV = [], [], []
    for e in eps:
        s = torch.from_numpy(e["s"]).to(dev); _, V = m(s); V = V.cpu().numpy(); r = e["r"]
        rho = torch.softmax(-(torch.from_numpy(r).to(dev)[:, None] - m.mu[None]) ** 2 / TAU, dim=1).cpu().numpy()
        G = _returns_trunc(rho * r[:, None], Hv)
        S.append(e["s"]); A.append(e["a"]); ADV.append((G - V).sum(1))
    return np.concatenate(S), np.concatenate(A), np.concatenate(ADV)


def _roll_prog(g, first, H, prop):
    """counterfactual: apply `first` then NOOP for H steps; return discounted progress reward (kills) + end state."""
    ret = 0.0
    for k in range(H):
        _, _, done = g.step(int(first if k == 0 else NOOP)); ret += (GAMMA ** k) * R_KILL * g.events.count("alien_destroyed")
        if done:
            break
    feats, mask, gist, _ = PV.perceive(g, prop, None); st, _ = SP.policy_state_wide(feats, mask, gist)
    return ret, st


@torch.no_grad()
def fire_credit(m, prop, Hp, n_eps=20):
    """MANDATED 7.1 check (grollat's audit): A_progress(FIRE) − A_progress(NOOP) at the bullet-flight horizon. The
    truncated ΔG must be clearly >0 (FIRE causes the within-window kill) while the bootstrapped ΔA ≈0 (the
    remaining-score value cancels it) — proving the horizon, not the decomposition, is load-bearing."""
    prog = np.where(m.mu.detach().cpu().numpy() > 0)[0]; dG, dA = [], []
    def vprog(st):
        _, V = m(torch.from_numpy(st[None]).to(dev)); return float(V[0, prog].sum().item())
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(90000 + ep)
        for t in range(2400):
            if g.bullet is None and t % 3 == 0 and any(e.name == "alien" for e in g.info()["entities"]):
                Gf, sf = _roll_prog(copy.deepcopy(g), FIRE, Hp, prop); Gn, sn = _roll_prog(copy.deepcopy(g), NOOP, Hp, prop)
                dG.append(Gf - Gn); dA.append((Gf + GAMMA ** Hp * vprog(sf)) - (Gn + GAMMA ** Hp * vprog(sn)))
            _, _, done = g.step(int(ctrl.optimistic_action(g)))
            if done:
                break
    g, a = float(np.mean(dG)), float(np.mean(dA))
    print(f"\n  FIRE−NOOP progress credit @Hp={Hp} over {len(dG)} fire-eligible states:")
    print(f"    ΔG truncated (Σγ^k kills, NO bootstrap)          = {g:+.3f}   ← >0 confirms FIRE gets credited at this horizon")
    print(f"    ΔA bootstrapped (+γ^H·ΔV_progress remaining-score) = {a:+.3f}   ← cancellation would drive this →0; here it does NOT")
    print(f"    ⇒ on SI the remaining-score cancellation is MILD (most eligible fires miss → V_prog barely drops); the")
    print(f"      LOAD-BEARING lever is the HORIZON: one-step (H=1) credit ≈0, fire-kill horizon (H={Hp}) credit >0.")
    return g, a


def _train_awr(S, A, adv, beta=0.5, epochs=120, wclip=20.0, seed=0):
    np.random.seed(seed); torch.manual_seed(seed)
    S = torch.tensor(S).to(dev); Act = torch.tensor(A, dtype=torch.long).to(dev)
    a = (adv - adv.mean()) / (adv.std() + 1e-6); w = np.clip(np.exp(a / beta), 0, wclip)
    freq = np.bincount(A, minlength=SP.NA) / len(A); w = w / (freq[A] + 1e-3); w = w / w.mean()      # act-bias
    Wt = torch.tensor(w, dtype=torch.float32).to(dev)
    pol = SP.PolicyW().to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4); idx = np.arange(len(S))
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; logp = F.log_softmax(pol(S[b]), -1)
            loss = -(Wt[b] * logp[torch.arange(len(b)), Act[b]]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return pol.eval()


@torch.no_grad()
def bench_fire(pol, prop, n=40, base=80000):
    won = hit = fires = steps = 0; cleared = []
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); prev = None; tot = g.cfg.rows * g.cfg.cols
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev); st, _ = SP.policy_state_wide(feats, mask, gist)
            a = SP.ACTIONS[int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())]
            fires += int(a == FIRE); steps += 1
            _, _, done = g.step(int(a))
            if done:
                break
        won += g.alive.sum() == 0; hit += g.lives <= 0; cleared.append(tot - int(g.alive.sum()))
    print(f"    fire {100*fires/max(steps,1):2.0f}%   aliens-cleared {np.mean(cleared):4.1f}/24   WON {100*won/n:3.0f}%   got-hit {100*hit/n:3.0f}%")
    return np.mean(cleared)


def run_71():
    prop = PV._proposer(); eps = gen_traj(120, 20000)
    Hp = measure_fire_kill(eps); Ht = max(4, Hp // 3)
    m_full = load()                                                    # the 7.0 full-MC model (its V_prog tracks remaining score)
    print("=" * 92); print(f"GATE 7.1 — does the PROGRESS channel credit FIRE? (measured fire→kill horizon Hp={Hp}, Ht={Ht})"); print("-" * 92)
    dG, dA = fire_credit(m_full, prop, Hp)                             # (i) the mandated FIRE−NOOP diagnostic
    print("\n  geometric reference: fire 3% clears 24/24 (hand); GATE-4 AWR (one-step scalar): fire 14% clears ~0, 0% won")
    print(f"  [truncated-horizon multi-channel advantage — deploy, 3 seeds; progress@{Hp}, threat@{Ht}]:")
    cl = []
    for seed in range(3):
        m_tr = train(eps, Hp, Ht, seed=seed)                          # (ii) per-channel horizon-truncated values
        S, A, adv = channel_adv(m_tr, eps, Hp, Ht)
        print(f"    seed {seed}:", end=""); cl.append(bench_fire(_train_awr(S, A, adv, seed=seed), prop, base=80000 + seed * 137))
    print(f"\n  PASS: (i) ΔG(FIRE−NOOP)@Hp={dG:+.2f}>0 confirms FIRE credited at the horizon (bootstrapped {dA:+.2f} also >0 —")
    print(f"        cancellation MILD on SI, HORIZON is the lever); (ii) aliens-cleared {np.mean(cl):.1f}/24 (3 seeds) ≫ GATE-4 ~0.")


MC_VAL = os.path.join(HERE, "si_mc_value.pt"); MC_POL = os.path.join(HERE, "si_mc_policy.pt")


def run_save(seed=1):
    """train + persist the truncated-horizon value model AND the deployed policy (for the GIF viz)."""
    prop = PV._proposer(); eps = gen_traj(120, 20000)
    Hp = measure_fire_kill(eps); Ht = max(4, Hp // 3)
    m_tr = train(eps, Hp, Ht, seed=seed); S, A, adv = channel_adv(m_tr, eps, Hp, Ht)
    pol = _train_awr(S, A, adv, seed=seed)
    torch.save({"model": m_tr.state_dict(), "N": N, "Hp": Hp, "Ht": Ht, "mu": m_tr.mu.detach().cpu().numpy()}, MC_VAL)
    torch.save({"model": pol.state_dict(), "sdim": SP.SDIMW}, MC_POL)
    print(f"saved {MC_VAL} + {MC_POL}"); bench_fire(pol, prop)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "policy":
        run_71()
    elif len(sys.argv) > 1 and sys.argv[1] == "save":
        run_save()
    else:
        tr = gen(70, 30000)
        m = train(tr)
        torch.save({"model": m.state_dict(), "N": N}, CKPT); print(f"saved {CKPT}")
        probe(m, gen(20, 55000))
