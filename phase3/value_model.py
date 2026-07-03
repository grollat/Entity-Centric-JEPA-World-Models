"""
Steps 1–2 — value head V_θ(W_t)=σ(logit) on the FROZEN slot-state latent, trained by Monte-Carlo regression to
the terminal outcome Y (BCE, fully detached target → collapse-proof floor, no bootstrap). Pong de-risk first.
State = the k=2 latent window W_t=(z_{t-1},z_t). SPEC-LITERAL latent-only state (score is NOT an input — so Gate 3
is a real test: V must locate pivotal moments from entity dynamics, not read a score counter). If latent-only is
insufficient (the missing-score-context case the spec anticipates), we add [score,time] as a documented variant.

    python value_model.py            # Pong MC + Gates 1–3
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P1); sys.path.insert(0, _P2); sys.path.insert(0, _P0)
from sklearn.metrics import roc_auc_score
from sim import PongCore, PongConfig, Renderer
from sim.core import NOOP, UP, DOWN
from gate1 import _pong_model, dev
STACK, STRIDE = 4, 3
PVCFG = dict(ball_speed=6.0, paddle_h=16.0); PNOISE = 0.32              # balanced + short (Gate-0 tuned)
K = 2                                                                    # Markov window (Step 0)


def _stack(grays, t):
    return np.stack([grays[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])


@torch.no_grad()
def gen_pong(m, seed, to=3, max_steps=900):
    g = PongCore(PongConfig(**PVCFG)); g.reset(seed); rng = np.random.default_rng(seed)
    grays = []; pos = []; sc = []
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        P = np.array([[g.bx, g.by], [g.my_x, g.my_y], [g.opp_x, g.opp_y]], np.float32)
        pos.append(np.stack([P[:, 0] / g.width * 2 - 1, P[:, 1] / g.height * 2 - 1], -1))
        sc.append((g.score_me, g.score_opp))
        a = (UP if g.by < g.my_y else DOWN) if rng.random() > PNOISE else int(rng.choice([NOOP, UP, DOWN]))
        _, _, done = g.step(a)
        if done or max(g.score_me, g.score_opp) >= to:
            break
    sc.append((g.score_me, g.score_opp))
    sm, so = g.score_me, g.score_opp
    if sm == so:
        return None                                                    # draw → excluded
    Z = []
    for t in range(STACK, len(grays)):
        stk = torch.from_numpy(_stack(grays, t)).float()[None].to(dev)
        Z.append(m.bind_cond(stk, torch.from_numpy(pos[t][None]).float().to(dev))[0].cpu().numpy().reshape(-1))
    Z = np.array(Z, np.float32); sc = np.array(sc[STACK:STACK + len(Z) + 1])
    sd = (sc[:, 0] - sc[:, 1]).astype(np.float32)                      # score-diff per frame (EVAL ONLY)
    # pivotal events (EVAL ONLY): a score change (point); valence = +1 my point / -1 opp point; lead change
    events = []; evval = []
    for t in range(1, len(sd)):
        if sd[t] != sd[t - 1]:
            events.append(t); evval.append(int(np.sign(sd[t] - sd[t - 1])))
    leadchg = [t for t in range(1, len(sd)) if np.sign(sd[t]) != np.sign(sd[t - 1]) and np.sign(sd[t]) != 0]
    return dict(Z=Z, Y=int(sm > so), sd=sd[:len(Z)], events=events, evval=evval, lead=leadchg, n=len(Z))


def make_states(e, ctx=False):
    """k-window states W_t = concat(z_{t-K+1..t}); aligned so W[i] ↔ frame t=i+K-1. If ctx, append the missing
    game-state context [score_diff/3, t/T] — the spec's fix for an insufficient (missing-context) state."""
    Z = e["Z"]; W = np.array([np.concatenate([Z[i - j] for j in range(K)][::-1]) for i in range(K - 1, len(Z))], np.float32)
    if ctx:
        n = len(W); sdn = (e["sd"][K - 1:] / 3.0)[:n, None]; tn = (np.arange(n) / max(n - 1, 1))[:, None]
        W = np.concatenate([W, sdn.astype(np.float32), tn.astype(np.float32)], 1)
    return W


class VHead(nn.Module):
    def __init__(self, d_in, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, w):
        return self.net(w).squeeze(-1)


def train_mc(train, d_in, ctx=False, epochs=60, lr=1e-3):
    V = VHead(d_in).to(dev); opt = torch.optim.Adam(V.parameters(), lr=lr, weight_decay=1e-4)
    Ws = [torch.from_numpy(make_states(e, ctx)).to(dev) for e in train]
    Ys = [torch.full((len(w),), float(e["Y"]), device=dev) for w, e in zip(Ws, train)]
    Wcat = torch.cat(Ws); Ycat = torch.cat(Ys); bce = nn.BCEWithLogitsLoss()
    n = len(Wcat); idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]
            opt.zero_grad(); loss = bce(V(Wcat[b]), Ycat[b]); loss.backward(); opt.step()
    return V


def train_td(train, d_in, ctx=False, n=1, epochs=80, lr=1e-3):
    """n-step TD: y_t = Y if W_{t+n} past terminal else V_θ̄(W_{t+n}) (θ̄ = STOP-GRAD, mandatory — the un-detached
    (V(W_{t+n})−V(W_t))² collapses to a constant). On-policy → stable. n>1 propagates the terminal Y back faster
    over long episodes (the spec's TD(λ)/n-step remedy). Gradient flows ONLY through V(W_t)."""
    V = VHead(d_in).to(dev); opt = torch.optim.Adam(V.parameters(), lr=lr, weight_decay=1e-4); bce = nn.BCEWithLogitsLoss()
    Wt, Wn, term, Yt = [], [], [], []
    for e in train:
        W = make_states(e, ctx)
        for t in range(len(W)):
            tn = t + n; Wt.append(W[t]); Yt.append(float(e["Y"]))
            if tn >= len(W):
                Wn.append(W[-1]); term.append(1.0)                      # bootstrap past terminal → true Y
            else:
                Wn.append(W[tn]); term.append(0.0)
    Wt = torch.tensor(np.array(Wt)).to(dev); Wn = torch.tensor(np.array(Wn)).to(dev)
    term = torch.tensor(term).to(dev); Yt = torch.tensor(Yt).to(dev); n = len(Wt); idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]
            with torch.no_grad():                                       # TARGET fully detached (the stop-grad)
                y = term[b] * Yt[b] + (1 - term[b]) * torch.sigmoid(V(Wn[b]))
            opt.zero_grad(); loss = bce(V(Wt[b]), y); loss.backward(); opt.step()
    return V


@torch.no_grad()
def evalV(V, eps, ctx=False):
    out = []
    for e in eps:
        W = torch.from_numpy(make_states(e, ctx)).to(dev)
        v = torch.sigmoid(V(W)).cpu().numpy()
        out.append(dict(v=v, Y=e["Y"], sd=e["sd"][K - 1:], events=[t - (K - 1) for t in e["events"] if t >= K - 1],
                        evval=[e["evval"][i] for i, t in enumerate(e["events"]) if t >= K - 1],
                        lead=[t - (K - 1) for t in e["lead"] if t >= K - 1], margin=abs(e["sd"][-1])))
    return out


def gate1(ev):
    V = np.concatenate([e["v"] for e in ev]); Y = np.concatenate([np.full(len(e["v"]), e["Y"]) for e in ev])
    auc = roc_auc_score(Y, V); base = Y.mean()
    # matched game-time AUC (clock-confound guard): bin by normalized time, AUC of winners-vs-losers within bin
    tnorm = np.concatenate([np.linspace(0, 1, len(e["v"])) for e in ev]); mt = []
    for lo in np.linspace(0, 0.8, 5):
        msk = (tnorm >= lo) & (tnorm < lo + 0.2)
        if len(np.unique(Y[msk])) == 2:
            mt.append(roc_auc_score(Y[msk], V[msk]))
    # decisive vs close sharpening: |V_end − V_start| larger in decisive games?
    sharp = {"decisive": [], "close": []}
    for e in ev:
        s = abs(e["v"][-1] - e["v"][0])
        sharp["decisive" if e["margin"] >= 2 else "close"].append(s)
    print(f"  GATE 1: AUC {auc:.3f} vs base-rate {base:.2f}  (matched-time AUC {np.mean(mt):.3f})")
    print(f"          sharpening |ΔV|: decisive {np.mean(sharp['decisive']):.3f} vs close {np.mean(sharp['close']):.3f}")
    return auc, base, np.mean(mt)


def gate2(ev):
    V = np.concatenate([e["v"] for e in ev]); print(f"  GATE 2: std(V) = {V.std():.3f}  (collapse if ≈0)")
    return V.std()


def gate3(ev, topfrac=0.1, w=3):
    prec = rec = rprec = 0.0; nrec = 0; npred = 0; rng = np.random.default_rng(0)
    rp = []
    for e in ev:
        v = e["v"]
        if len(v) < 6 or not e["events"]:
            continue
        d = np.abs(np.diff(v)); k = max(1, int(topfrac * len(d)))
        top = set(np.argsort(d)[-k:]); evt = e["events"]
        hit = sum(any(abs(t - et) <= w for et in evt) for t in top)
        prec += hit; npred += len(top)
        rec += sum(any(abs(et - t) <= w for t in top) for et in evt); nrec += len(evt)
        rnd = rng.choice(len(d), k, replace=False)
        rp.append(sum(any(abs(t - et) <= w for et in evt) for t in rnd) / max(len(rnd), 1))
    P = prec / max(npred, 1); R = rec / max(nrec, 1); RB = np.mean(rp)
    print(f"  GATE 3: top-|δ| precision {P:.2f} / recall {R:.2f} vs random-baseline precision {RB:.2f}  (±{w} frames)")
    return P, R, RB


def run(n_train=80, n_test=40):
    m = _pong_model()
    print("generating Pong data (true-position-bound latents)...", flush=True)
    train = [d for d in (gen_pong(m, 60000 + i) for i in range(n_train)) if d]
    test = [d for d in (gen_pong(m, 80000 + i) for i in range(n_test)) if d]
    dz = K * train[0]["Z"].shape[1]
    print(f"  train {len(train)} eps, test {len(test)} eps, d_z {dz}, win-rate {np.mean([e['Y'] for e in train]):.2f}")
    for ctx, name in [(False, "latent-only state (k=2) — spec-literal, missing score"),
                      (True, "latent + [score-diff, time] — missing-context FIX")]:
        d_in = dz + (2 if ctx else 0)
        runs = [(lambda tr, d, c: train_mc(tr, d, c), "MC"),
                (lambda tr, d, c: train_td(tr, d, c, n=1), "TD(0)+stopgrad"),
                (lambda tr, d, c: train_td(tr, d, c, n=16), "TD(16-step)+stopgrad")]
        for trainer, tag in runs:
            V = trainer(train, d_in, ctx); ev = evalV(V, test, ctx)
            print("=" * 72); print(f"PONG {tag} — {name}"); print("-" * 72)
            gate1(ev); gate2(ev); gate3(ev)
    print("=" * 72)


if __name__ == "__main__":
    run()
