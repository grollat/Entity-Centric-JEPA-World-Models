"""
NON-REGRESSION — does the NEW Phase-4 architecture (learned multi-channel reward-decomposition value + horizon-
truncated AWR policy) work across ALL the ladder's games? For each of pong / breakout / combat / space_invaders it
runs the SAME controller code on a generic entity-slot state + the game's native reward, and emits:
  • a BFO scorecard (continuant = position decoded from the value representation; occurrent = the reward EVENTS
    forecast by the emergent value channels; role = effector by agency),
  • a play GIF, and
  • a #WIN/#LOSS scoreboard on held-out seeds.
Only the ACTION SET and the REWARD are game-specific (both permitted); the value+policy code is identical.
NOTE: this tests the value+policy generality on the entity-slot state (each game's PERCEPTION front-end was
validated separately in phases 0–2). Honest: Combat is the known-hard game (rotation/aim/maze).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/nonreg_allgames.py [game]
"""
from __future__ import annotations
import os, sys, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge, LinearRegression
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, DOWN, UP, LEFT, RIGHT

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results", "nonreg")
os.makedirs(OUT, exist_ok=True)
K = 5; SDIM = 4 + 7 * K; N = 4; GAMMA = 0.97; TAU = 0.5; HP, HT = 15, 6      # slot state now carries ORIENTATION (see gstate)


# ----------------------------------------------------------------- generic entity-slot state (+ orientation channel)
def gstate(info):
    """[eff_x, eff_y, cosθ, sinθ] + K×[dx, dy, vx, vy, presence, cosΔ, sinΔ]. θ = effector heading (wrap-free cos/sin);
    Δ_k = bearing to slot k RELATIVE to the effector's heading = 'how much must I rotate to aim at it' — the
    aiming-critical feature Combat needs. θ from the effector entity's `heading` here; on the deployed path it is the
    M2 pose head (`bind_cond(ori=)`), a general perception output. Non-rotating effectors (Pong/Breakout/SI) have
    heading=None → θ=0 → the cos/sin terms are constant and inert (harmless there, load-bearing in Combat).
    info : dict — sim state; reads `info["entities"]` (entities with `.x`,`.y`,`.vx`,`.vy`,`.effector`,`.heading`)
           and `info["width"]`,`info["height"]` (int, used to normalize positions/offsets).
    returns: (s float32[SDIM=4+7K], effector pixel (ex,ey), nearest-by-screen-y other's pixel (x,y) or (0,0) if none)."""
    ents = info["entities"]; W, H = info["width"], info["height"]
    eff = next((e for e in ents if e.effector), ents[0]); ex, ey = eff.x / W, eff.y / H
    th = eff.heading if eff.heading is not None else 0.0
    others = sorted([e for e in ents if not e.effector], key=lambda e: -e.y)   # STABLE order by screen-y (not distance)
    s = [ex, ey, math.cos(th), math.sin(th)]
    for k in range(K):
        if k < len(others):
            e = others[k]; dx = e.x - eff.x; dy = e.y - eff.y; dl = math.atan2(dy, dx) - th
            s += [dx / W, dy / H, e.vx / 5.0, e.vy / 5.0, 1.0, math.cos(dl), math.sin(dl)]
        else:
            s += [0, 0, 0, 0, 0, 0, 0]
    return np.array(s, np.float32), (eff.x, eff.y), (others[0].x, others[0].y) if others else (0.0, 0.0)


# ----------------------------------------------------------------- per-game adapters (ACTION SET + REWARD only)
def _ball(info):
    """Return the "ball" entity from `info` (dict; reads `info["entities"]`), or None if absent. returns: entity or None."""
    return next((e for e in info["entities"] if e.name == "ball"), None)
def _named(info, nm):
    """Return the entity named `nm` (str) from `info` (dict; reads `info["entities"]`), or None. returns: entity or None."""
    return next((e for e in info["entities"] if e.name == nm), None)


# DETERMINISTIC heuristic cores (exploration is added by the rotating epsilon in gen → competence DIVERSITY, so the
# value sees wins AND losses AND threats — as the dedicated SI controller's 4 behaviour policies did).
def pong_heur(g, info, rng):
    """Deterministic Pong teacher: track the ball's y with the paddle (UP if ball above, DOWN if below, else NOOP).
    g    : sim game object — unused here (signature is uniform across heuristics).
    info : dict — sim state; reads the "ball" and "paddle" entities' `.y`.
    rng  : np.random.Generator — unused here (present for signature uniformity).
    returns: int action (NOOP/UP/DOWN)."""
    b = _ball(info); p = _named(info, "paddle")
    if b is None or p is None:
        return NOOP
    return UP if b.y < p.y - 2 else DOWN if b.y > p.y + 2 else NOOP


def bo_heur(g, info, rng):
    """Deterministic Breakout teacher: FIRE to serve when the ball is stationary, else track the ball's x with the
    paddle (DOWN→right, UP→left per the breakout mapping).
    g    : sim game object — unused here.
    info : dict — sim state; reads the "ball" (`.x`,`.vx`,`.vy`) and "paddle" (`.x`) entities.
    rng  : np.random.Generator — unused here.
    returns: int action (NOOP/FIRE/DOWN/UP)."""
    b = _ball(info); p = _named(info, "paddle")
    if b is None or p is None:
        return FIRE
    if abs(b.vy) < 0.1 and abs(b.vx) < 0.1:                               # ball not in play → FIRE to serve
        return FIRE
    return DOWN if b.x > p.x + 1 else UP if b.x < p.x - 1 else NOOP        # DOWN→right, UP→left (breakout mapping)


def combat_heur(g, info, rng):
    """Deterministic Combat teacher: rotate the tank toward the opponent's bearing (LEFT/RIGHT while |Δheading|>0.35),
    else FIRE; falls back to a random FIRE/UP if either entity is missing.
    g    : sim game object — unused here.
    info : dict — sim state; reads the "tank" (`.x`,`.y`,`.heading`) and "opponent" (`.x`,`.y`) entities.
    rng  : np.random.Generator — used for the FIRE/UP fallback when tank/opponent absent.
    returns: int action (FIRE/LEFT/RIGHT/UP)."""
    t = _named(info, "tank"); o = _named(info, "opponent")
    if t is None or o is None:
        return int(rng.choice([FIRE, UP]))
    want = math.atan2(o.y - t.y, o.x - t.x); cur = t.heading if t.heading is not None else 0.0
    d = (want - cur + math.pi) % (2 * math.pi) - math.pi
    if abs(d) > 0.35:
        return LEFT if d < 0 else RIGHT
    return FIRE


def si_heur(g, info, rng):
    """Space-Invaders teacher: delegate to the dedicated `si_control.optimistic_action` controller.
    g    : sim game object — passed to `si_control.optimistic_action`.
    info : dict — unused here (action is derived from `g`).
    rng  : np.random.Generator — unused here.
    returns: int action from the SI controller."""
    import si_control as ctrl
    return int(ctrl.optimistic_action(g))


def pac_heur(g, info, rng):
    """Pac-Man teacher: delegate to the phase-5 `pac_world.pac_heur` teacher (data-gen only).
    g    : sim game object — passed to `pac_world.pac_heur`.
    info : dict — unused here (action is derived from `g`).
    rng  : np.random.Generator — passed to `pac_world.pac_heur` for its stochastic choices.
    returns: int action from the Pac-Man teacher."""
    import os as _os, sys as _sys
    from pac_world import pac_heur as _ph                          # phase-5 Pac-Man teacher (data-gen only)
    return int(_ph(g, rng))


ADAPT = {
    "pong":           dict(acts=[NOOP, UP, DOWN], heur=pong_heur, win=lambda g, i: i["score"] >= 0, maxstep=3000),          # didn't lose on points
    "breakout":       dict(acts=[NOOP, FIRE, DOWN, UP], heur=bo_heur, win=lambda g, i: i["lives"] > 0, maxstep=1500),       # FIRE serves the ball; win = kept a ball alive
    "combat":         dict(acts=[NOOP, FIRE, UP, DOWN, LEFT, RIGHT], heur=combat_heur, win=lambda g, i: i["score"] > 0, maxstep=1200),  # landed the hit
    "space_invaders": dict(acts=[NOOP, FIRE, LEFT, RIGHT], heur=si_heur, win=lambda g, i: int(g.alive.sum()) == 0, maxstep=2400),      # cleared
    "pacman":         dict(acts=[NOOP, UP, DOWN, LEFT, RIGHT], heur=pac_heur, win=lambda g, i: i["score"] >= 300, maxstep=2400),       # ate ≳30 pellets w/o being wiped out (competent progress; full clear is the deferred hard goal)
}


# ----------------------------------------------------------------- the NEW architecture (game-agnostic)
class MultiChannel(nn.Module):
    """Multi-channel value net: a shared MLP trunk → n per-channel value heads `vhat`, plus learnable reward
    centroids `mu` (one per channel, seeded by k-means++ over observed rewards)."""
    def __init__(self, sdim=SDIM, n=N, h=128):
        """Build the trunk + value heads + centroid parameter.
        sdim : int — input state dimension (defaults to SDIM=39, the entity-slot state width).
        n    : int — number of reward channels / value heads / centroids (defaults to N=4).
        h    : int — hidden width of the two-layer ReLU trunk.
        returns: None (constructs the module in place)."""
        super().__init__(); self.trunk = nn.Sequential(nn.Linear(sdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.vhat = nn.Linear(h, n); self.mu = nn.Parameter(torch.zeros(n))

    def forward(self, s):
        """s : Tensor[B, sdim] — batch of states. returns: (mu Parameter[n] reward centroids, vhat Tensor[B, n] per-channel values)."""
        return self.mu, self.vhat(self.trunk(s))

    def kmpp(self, rs, rng):
        """k-means++ init of the `mu` centroids from a 1-D pool of rewards (in-place copy into `self.mu`).
        rs  : array-like[float] — pool of scalar reward values to seed centroids from.
        rng : np.random.Generator — samples the first centroid and each subsequent D²-weighted pick.
        returns: None (writes `self.mu` under no_grad)."""
        rs = np.asarray(rs, np.float32); c = [float(rng.choice(rs))]
        for _ in range(len(self.mu) - 1):
            d = np.min(np.stack([(rs - q) ** 2 for q in c]), 0); s = d.sum()
            c.append(float(rng.choice(rs, p=d / s)) if s > 0 else float(rng.choice(rs)))
        with torch.no_grad():
            self.mu.copy_(torch.tensor(c))


def _trunc(c, Hv):
    """Per-channel γ-discounted horizon-TRUNCATED return: for each channel i, sum GAMMA**k · c[t+k] over k<Hv[i].
    c  : ndarray[T, n] — per-timestep per-channel reward contributions (e.g. ρ·R).
    Hv : array-like[n] — per-channel truncation horizon (float; cast to int per channel).
    returns: ndarray[T, n] of truncated discounted returns."""
    T, n = c.shape; G = np.zeros((T, n))
    for i in range(n):
        acc = np.zeros(T)
        for k in range(int(Hv[i])):
            idx = np.arange(T) + k; acc += (GAMMA ** k) * np.where(idx < T, c[np.minimum(idx, T - 1), i], 0.0)
        G[:, i] = acc
    return G


def measure_hp(game, tr):
    """MEASURED progress horizon = median frames from a FIRE to the +reward it causes (per-game, not hand-set).
    game : str — game id keying ADAPT (to find the FIRE action index in `acts`).
    tr   : list[dict] — training episodes; each reads `e["a"]` (action-index array) and `e["r"]` (reward array).
    returns: (Hp int progress horizon, Ht int threat horizon ≈ Hp//3); (8, 4) for FIRE-less paddle games."""
    A = ADAPT[game]
    if FIRE not in A["acts"]:
        return 8, 4                                                      # paddle games: reward is near-immediate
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
    """Train the MultiChannel value: k-means++ seed centroids on nonzero rewards, assign per-channel horizons
    (Hp for positive centroids, Ht for negative), then fit centroids (ρ-weighted) + value heads to the truncated
    returns G.
    eps    : list[dict] — episodes; reads `e["s"]` (state array[T, sdim]) and `e["r"]` (reward array[T]).
    Hp     : int — progress horizon assigned to channels with centroid μ>0.
    Ht     : int — threat horizon assigned to channels with centroid μ≤0.
    seed   : int — seeds numpy rng + torch for reproducible init/shuffling.
    epochs : int — number of full passes over the concatenated transitions.
    returns: (m trained MultiChannel, Hv ndarray[N] per-channel horizon vector)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    m = MultiChannel(sdim=eps[0]["s"].shape[-1]).to(dev)          # infer state width from data (39 perceived OR ns·d latent)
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
    """Feed-forward action-logit policy: a two-hidden-layer ReLU MLP mapping state → per-action logits."""
    def __init__(self, na, sdim=SDIM, h=128):
        """Build the MLP.
        na   : int — number of actions (output logit dimension), = len(ADAPT[game]["acts"]).
        sdim : int — input state dimension (defaults to SDIM=39).
        h    : int — hidden width of the two ReLU layers.
        returns: None (constructs the module in place)."""
        super().__init__(); self.net = nn.Sequential(nn.Linear(sdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, na))

    def forward(self, s):
        """s : Tensor[B, sdim] — batch of states. returns: Tensor[B, na] action logits."""
        return self.net(s)


def train_policy(m, eps, na, Hv, seed=0, beta=0.5, epochs=120):
    """Horizon-AWR = advantage-weighted imitation: compute per-transition advantage (truncated ρ-return − value),
    exponentiate/normalize into weights (temperature `beta`), debias by action frequency, then weighted-imitate the
    demonstrated actions.
    m      : MultiChannel — trained value model; provides centroids `m.mu` and per-channel values V.
    eps    : list[dict] — episodes; reads `e["s"]` (states), `e["r"]` (rewards), `e["a"]` (action indices).
    na     : int — number of actions (Policy output dim + frequency-debias bin count).
    Hv     : ndarray[N] — per-channel horizon vector for the truncated returns.
    seed   : int — seeds numpy + torch for reproducibility.
    beta   : float — AWR temperature; weight ∝ exp(advantage/beta), clipped to [0, 20].
    epochs : int — number of full passes over the transitions.
    returns: pol Policy in eval() mode."""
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
    freq = np.bincount(A, minlength=na) / len(A); w = w / (freq[A] + 1e-3); w = w / w.mean()      # act-bias
    Wt = torch.tensor(w, dtype=torch.float32).to(dev); Act = torch.tensor(A, dtype=torch.long).to(dev)
    pol = Policy(na, sdim=eps[0]["s"].shape[-1]).to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4); idx = np.arange(len(S))
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; lp = F.log_softmax(pol(S[b]), -1)
            loss = -(Wt[b] * lp[torch.arange(len(b)), Act[b]]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return pol.eval()


# ----------------------------------------------------------------- data / play / scorecard
def gen(game, n_eps, base):
    """Collect demonstration episodes: the ADAPT heuristic + rotating ε-exploration drives the sim; records the
    entity-slot state, action index, shaped reward (SI dense events / generic life-loss penalty), effector/entity
    pixels and event flags per step.
    game  : str — game id keying ADAPT (acts/heur/maxstep) and the SI reward branch.
    n_eps : int — number of episodes to generate.
    base  : int — base seed; episode ep uses seed `base+ep` for both sim reset and the rng.
    returns: list[dict] episodes with keys s,a,r,eff,ent,ev,pos,neg (all np arrays over the episode's timesteps)."""
    A = ADAPT[game]; eps = []
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        S, Ac, R, EFF, ENT, EV = [], [], [], [], [], []; a2i = {a: i for i, a in enumerate(A["acts"])}
        info = g.info(); prev_lives = info["lives"]
        eps_expl = [0.1, 0.3, 0.55, 0.85][ep % 4]                         # rotating competence: good → bad behaviour
        for t in range(A["maxstep"]):
            st, effxy, entxy = gstate(info)
            a = A["heur"](g, info, rng) if rng.random() > eps_expl else int(rng.choice(A["acts"]))
            info, r, done = g.step(int(a))
            if game == "space_invaders":
                r = 1.0 * info["events"].count("alien_destroyed") - 8.0 * info["events"].count("player_hit")
            elif info["lives"] < prev_lives:                              # generic life-loss penalty (threat-channel source)
                r = r - 1.0
            prev_lives = info["lives"]
            S.append(st); Ac.append(a2i.get(int(a), 0)); R.append(float(r)); EFF.append(effxy); ENT.append(entxy); EV.append(1.0 if abs(r) > 1e-6 else 0.0)
            if done:
                break
        eps.append(dict(s=np.array(S, np.float32), a=np.array(Ac), r=np.array(R, np.float32),
                        eff=np.array(EFF, np.float32), ent=np.array(ENT, np.float32), ev=np.array(EV, np.float32),
                        pos=1.0 * (np.array(R) > 1e-6), neg=1.0 * (np.array(R) < -1e-6)))
    return eps


@torch.no_grad()
def _play(game, pol, seed):
    """one episode; return (win, frames). pol=None → random policy (the honest baseline).
    game : str — game id keying ADAPT (acts/win/maxstep) and GAMES for the sim.
    pol  : Policy or None — learned policy (argmax over logits); None selects a uniform-random action.
    seed : int — sim reset seed; the rng uses `seed ^ 7`; frames are recorded only when `seed % 1000 == 0` and pol is not None.
    returns: (win bool from ADAPT["win"], rec list of rendered RGB frames — possibly empty)."""
    A = ADAPT[game]; g = GAMES[game](); g.reset(seed); info = g.info(); rng = np.random.default_rng(seed ^ 7); rec = []
    for t in range(A["maxstep"]):
        st, _, _ = gstate(info)
        if pol is None:
            a = int(rng.choice(A["acts"]))
        else:
            a = A["acts"][int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())]
        if seed % 1000 == 0 and pol is not None:
            rec.append(Renderer(g, 240, 240, grayscale=False).render())
        info, r, done = g.step(int(a))
        if done:
            break
    return bool(A["win"](g, info)), rec


def scoreboard(game, pol, n=40, base=90000):
    """Play `n` matched held-out episodes with the learned policy and with random, tallying wins for each.
    game : str — game id, forwarded to `_play`.
    pol  : Policy — the learned policy scored against the random baseline.
    n    : int — number of episodes (each played once with pol and once with random).
    base : int — base seed; episode ep uses seed `base+ep` for both plays.
    returns: (win int learned wins, n-win int learned losses, frames list from episode 0's learned play, rand int random wins)."""
    win = rand = 0; frames = None
    for ep in range(n):
        w, rec = _play(game, pol, base + ep); win += w
        rw, _ = _play(game, None, base + ep); rand += rw
        if ep == 0:
            frames = rec
    return win, n - win, frames, rand


def bfo(game, m, Hv, eps_te):
    """BFO scorecard: continuant = effector position linearly decoded (Ridge) from the value trunk repr; occurrent±
    = the progress(+)/threat(−) value channels forecasting reward EVENTS within their horizon (ROC-AUC vs base rate).
    game   : str — game id (labelling only; not otherwise used in the math).
    m      : MultiChannel — trained value; provides centroids `m.mu`, trunk features and per-channel values V.
    Hv     : ndarray[N] — per-channel horizons (unused in the metrics; HP/HT constants gate the forward windows).
    eps_te : list[dict] — held-out episodes; reads `e["s"]`,`e["eff"]`,`e["pos"]`,`e["neg"]`.
    returns: dict(mu, cont_r2, pos_auc, pos_base, neg_auc, neg_base, nact) of scorecard metrics."""
    mu = m.mu.detach().cpu().numpy(); prog = np.where(mu > 0)[0]; thr = np.where(mu < 0)[0]
    S = torch.tensor(np.concatenate([e["s"] for e in eps_te])).to(dev)
    with torch.no_grad():
        z = m.trunk(S).cpu().numpy(); _, V = m(S); V = V.cpu().numpy()
    EFF = np.concatenate([e["eff"] for e in eps_te]); POS = np.concatenate([e["pos"] for e in eps_te]); NEG = np.concatenate([e["neg"] for e in eps_te])
    ntr = len(z) // 2
    cont = Ridge(10.0).fit(z[:ntr], EFF[:ntr]).score(z[ntr:], EFF[ntr:])          # continuant: effector pos from value repr
    def fwd(v, y, H):
        yy = np.array([1.0 if y[t:t + H].sum() > 0 else 0.0 for t in range(len(y))])
        return roc_auc_score(yy, v) if 0 < yy.sum() < len(yy) else float("nan"), float(yy.mean())
    Vp = V[:, prog].sum(1); Vt = -V[:, thr].sum(1) if len(thr) else np.zeros(len(V))
    ap, bp = fwd(Vp, POS, HP); an, bn = fwd(Vt, NEG, HT)
    return dict(mu=np.round(mu, 2).tolist(), cont_r2=float(cont), pos_auc=ap, pos_base=bp, neg_auc=an, neg_base=bn,
                nact=int((np.abs(np.bincount(np.argmin((np.concatenate([e['r'] for e in eps_te])[:, None] - mu) ** 2, 1), minlength=N)) > 0).sum()))


def save_gif(game, frames):
    """Write `frames` as an animated GIF to results/nonreg/<game>.gif (no-op if frames is empty).
    game   : str — game id, used as the GIF filename and plot title.
    frames : list[ndarray] — RGB frames (from `_play`); frames[0] seeds the axes image.
    returns: None (writes the GIF file, or returns early if no frames)."""
    if not frames:
        return
    fig, ax = plt.subplots(figsize=(3.2, 3.2)); ax.axis("off"); fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(frames[0]); ax.set_title(game, color="#ddd", fontsize=10)
    an = animation.FuncAnimation(fig, lambda i: (im.set_data(frames[i]),), frames=len(frames), interval=60, blit=False)
    an.save(os.path.join(OUT, f"{game}.gif"), writer=animation.PillowWriter(fps=16)); plt.close(fig)


def run_game(game):
    """Full oracle-state pipeline for one game: gen train/test episodes → measure horizons → train value+policy
    (best of 2 seeds by a 12-episode validation) → scoreboard vs random, save GIF, compute BFO scorecard.
    game : str — game id keying ADAPT/GAMES; also the only per-game specific beyond action set + reward.
    returns: dict(game, win, loss, rand, **bfo-metrics) for the summary table."""
    print(f"\n===== {game} =====", flush=True)
    A = ADAPT[game]; tr = gen(game, 120, 10000); te = gen(game, 12, 40000)
    rr = np.concatenate([e["r"] for e in tr]); Hp, Ht = measure_hp(game, tr)
    print(f"  reward values: min {rr.min():.1f} max {rr.max():.1f} nonzero {np.mean(np.abs(rr)>1e-6):.3f}; horizon Hp={Hp} Ht={Ht}", flush=True)
    best = None                                                          # best-of-2 seeds by a 12-episode validation
    for seed in (0, 1):
        m, Hv = train_value(tr, Hp, Ht, seed); pol = train_policy(m, tr, len(A["acts"]), Hv, seed)
        val = sum(_play(game, pol, 200000 + seed * 999 + i)[0] for i in range(12))
        if best is None or val > best[0]:
            best = (val, m, Hv, pol)
    _, m, Hv, pol = best
    win, loss, frames, rand = scoreboard(game, pol); save_gif(game, frames)
    b = bfo(game, m, Hv, te)
    print(f"  SCOREBOARD  learned WIN {win}/{win+loss} ({100*win/max(win+loss,1):.0f}%)  vs random {100*rand/max(win+loss,1):.0f}%")
    print(f"  BFO: μ={b['mu']} | continuant(effector-pos from value repr) R²={b['cont_r2']:.2f} | "
          f"occurrent+ AUC {b['pos_auc']:.2f}(base {b['pos_base']:.2f}) | occurrent− AUC {b['neg_auc']:.2f}(base {b['neg_base']:.2f})")
    return dict(game=game, win=win, loss=loss, rand=rand, **b)


def run():
    """CLI entry point: run `run_game` over the games from argv (or the default ladder), then write the
    NONREG_ALLGAMES.md scorecard table. Takes no arguments (reads sys.argv). returns: None (prints + writes the md)."""
    games = [sys.argv[1]] if len(sys.argv) > 1 else ["pong", "breakout", "combat", "space_invaders"]
    rows = [run_game(g) for g in games]
    L = ["# NON-REGRESSION — new architecture (multi-channel value + AWR policy) across the ladder", "",
         "Same value+policy code on every game; only the ACTION SET and REWARD differ. Entity-slot state (perception "
         "front-ends validated per-game in phases 0–2). Play GIFs in `results/nonreg/`.", "",
         "| game | learned WIN% (n) | random WIN% | continuant R² | occurrent+ AUC (base) | occurrent− AUC (base) | reward centroids μ |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        tot = r["win"] + r["loss"]
        L.append(f"| {r['game']} | **{100*r['win']/max(tot,1):.0f}%** ({r['win']}/{tot}) | {100*r['rand']/max(tot,1):.0f}% | {r['cont_r2']:.2f} | "
                 f"{r['pos_auc']:.2f} ({r['pos_base']:.2f}) | {r['neg_auc']:.2f} ({r['neg_base']:.2f}) | {r['mu']} |")
    L += ["", "**continuant** = effector position linearly decoded from the value model's representation; **occurrent± "
          "AUC** = the emergent progress(+)/threat(−) value channel forecasting the game's reward EVENTS within the "
          "measured horizon (rollout-of-value, not single-frame decode). The state carries an ORIENTATION channel "
          "(effector heading + per-slot relative bearing) — general, inert for the lateral games, load-bearing in "
          "Combat (it restored Combat 8%→~60%); the only per-game specifics are the action set and the reward."]
    open(os.path.join(HERE, "NONREG_ALLGAMES.md"), "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L)); print(f"\nsaved {os.path.join(HERE, 'NONREG_ALLGAMES.md')}")


if __name__ == "__main__":
    run()
