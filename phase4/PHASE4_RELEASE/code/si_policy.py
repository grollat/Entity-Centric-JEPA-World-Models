"""
PHASE 4 — GATE 4 (AWR policy, action inferred from V) + GATE 5 (grep-clean bench). Closes SI for Section 1.

Removes the LAST hand-coded scaffolds from the SI controller — the ANALYTIC LEADING INTERCEPT and the hand
dodge/fire logic in `si_attn_bench.learned_action` / `si_control.optimistic_action` — and replaces them with a
LEARNED, PERCEPTION-ONLY policy whose action is inferred from the value model:

  • STATE (perception-only): from `si_perceived_value.perceive` (proposer detections: jittery pos + perceived
    velocity-by-association + appearance; perceptual field gist). The fovea = the perceived VALUE-ATTENTION's
    top-attended detections (trained on win/lose), split into a TARGET slot and a THREAT slot by PERCEIVED
    descent (vy) — no g.info, no oracle types. The agent's own ship = the lowest persistent detection.
  • CRITIC: the perceived MC V(s) (AUC 0.91; `si_perceived_value.pt`). TD collapses on perceived — keep MC.
  • ADVANTAGE: A(s,a) = V(s') − V(s), the one-step change in perceived WIN-PROBABILITY for the logged action
    (dense per-step credit straight from the value model; r=0 non-terminal, terminal = win − V). "Action
    inferred from V" literally = upweight actions that RAISE V.
  • POLICY: π(a|s) by advantage-weighted regression, w ∝ exp(Â/β), NO deadband/laziness term. The Phase-3 trap
    (argmax-V-over-rollout froze and lost 0) is avoided: AWR is optimistic/act-biased — NOOP in danger DROPS V
    (downweighted), a kill/dodge RAISES V (upweighted), so acting is what the value rewards.

PERCEPTION-ONLY: the deployed `policy_action` + `policy_state` + `perceive` read only the sensory frame and
proposer outputs (+ the proprioceptive clock). FORBIDDEN and absent on this path: g.info()/true positions,
sim-config (base_speed/speedup/dir/bomb_speed), shoot_target/dodge_target, the analytic intercept (tx+vx·flight),
analytic TTI. (Behaviour policy for offline data-gen may be anything — only the value/policy INPUT must be
perceived.) GATE 5 greps the deployed path for these tokens.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_policy.py            # train AWR policy
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_policy.py bench      # validate acts/leads/plays + grep
"""
from __future__ import annotations
import os, sys, re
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
import si_attention as A
import si_control as ctrl
from field_precheck import dodge_policy

dev = A.dev
HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "si_policy.pt")
ACTIONS = [NOOP, FIRE, LEFT, RIGHT]; NA = 4
SDIM = 2 + 5 + 5 + PV.GDIM                                      # ship(x,y) + target(dx,y,vx,vy,pres) + threat(...) + gist


# ---------------------------------------------------------------- critic (perceived MC V) + its attention
def load_critic():
    d = torch.load(PV.CKPT, map_location=dev)
    m = A.AttnValue(fdim=PV.FDIM, gdim=PV.GDIM).to(dev); m.load_state_dict(d["model"]); m.eval(); return m


@torch.no_grad()
def critic_V_attn(crit, feats, mask, gist):
    Ft = torch.from_numpy(feats[None]).float().to(dev)
    Mt = torch.from_numpy(mask[None]).to(dev); Gt = torch.from_numpy(gist[None]).float().to(dev)
    out, w = crit(Ft, Mt, Gt, return_attn=True)
    return torch.sigmoid(out)[0].item(), w[0].sum(0).cpu().numpy()      # V, per-candidate attention mass


# ---------------------------------------------------------------- perception-only state extraction
def policy_state(feats, mask, gist, attn):
    """3 foveated slots from PERCEPTION: ship = lowest persistent detection; target/threat = the two top
    VALUE-ATTENDED non-ship detections, routed by PERCEIVED descent (threat = more-descending vy). Returns the
    fixed state vector and aux=(ship_x, target_x, target_vx, target_pres) for the leading metric."""
    idx = np.where(mask)[0]
    aux = (0.0, 0.0, 0.0, 0.0)
    if len(idx) == 0:
        return np.zeros(SDIM, np.float32), aux
    kp = feats[:, :2]; vel = feats[:, 2:4]                              # perceived position, perceived velocity
    ship = idx[int(np.argmax(kp[idx, 1]))]                             # lowest on screen (max y) = own ship
    sx, sy = kp[ship]
    rest = [i for i in idx if i != ship]
    tgt = thr = None
    if rest:
        rest.sort(key=lambda i: -attn[i]); top = rest[:2]              # the two top VALUE-ATTENDED non-ship detections
        desc = [i for i in top if vel[i, 1] > 0]                       # PERCEIVED descenders → threat-like (bombs fall)
        lat = [i for i in top if vel[i, 1] <= 0]                       # lateral/static → target-like (aliens slide)
        thr = max(desc, key=lambda i: vel[i, 1]) if desc else None     # most-descending = the threat
        tgt = max(lat, key=lambda i: attn[i]) if lat else None         # top-attended lateral = the target

    def slot(i):
        if i is None:
            return [0, 0, 0, 0, 0]
        return [kp[i, 0] - sx, kp[i, 1], vel[i, 0], vel[i, 1], 1.0]    # x RELATIVE to ship (alignment signal)
    st = np.array([sx, sy, *slot(tgt), *slot(thr), *gist], np.float32)
    if tgt is not None:
        aux = (float(sx), float(kp[tgt, 0]), float(vel[tgt, 0]), 1.0)
    return st, aux


# ---------------------------------------------------------------- AWR policy
class Policy(nn.Module):
    def __init__(self, sdim=SDIM, hid=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sdim, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, NA))

    def forward(self, s):
        return self.net(s)


# ---------------------------------------------------------------- offline data (perceived state, action, ΔV advantage)
def gen(n_eps=120, base=30000):
    pols = ["opt", "rand", "nododge", "dodgeonly"]; prop = PV._proposer(); crit = load_critic(); data = []
    a2i = {a: i for i, a in enumerate(ACTIONS)}
    for ep in range(n_eps):
        pol = pols[ep % len(pols)]; g = GAMES["space_invaders"](); g.reset(base + ep)
        rng = np.random.default_rng(base + ep); prev = None; rows = []
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev)
            V, attn = critic_V_attn(crit, feats, mask, gist)
            st, _ = policy_state(feats, mask, gist, attn)
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice(ACTIONS))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            rows.append([st, a2i.get(int(a), 0), V])
            _, _, done = g.step(int(a))
            if done:
                break
        Y = 1.0 if g.alive.sum() == 0 else 0.0
        for t in range(len(rows)):                                     # A_t = V(s_{t+1}) − V(s_t); terminal = Y − V
            Vn = rows[t + 1][2] if t + 1 < len(rows) else Y
            rows[t].append(Vn - rows[t][2])
        data.extend(rows)
    adv = np.array([r[3] for r in data]); acts = np.array([r[1] for r in data])
    print(f"data: {n_eps} eps, {len(data)} states, adv μ={adv.mean():+.3f} σ={adv.std():.3f}; "
          f"behaviour action mix " + " ".join(f"{['NOOP','FIRE','L','R'][i]}={np.mean(acts==i):.2f}" for i in range(NA)), flush=True)
    return data


def train_awr(data, beta=0.5, epochs=120, lr=1e-3, wclip=20.0):
    S = torch.tensor(np.array([r[0] for r in data], np.float32)).to(dev)
    Ac = torch.tensor(np.array([r[1] for r in data]), dtype=torch.long).to(dev)
    adv = np.array([r[3] for r in data], np.float32); adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    Wt = torch.tensor(np.clip(np.exp(adv / beta), 0, wclip), dtype=torch.float32).to(dev)   # AWR weights
    pol = Policy().to(dev); opt = torch.optim.Adam(pol.parameters(), lr=lr, weight_decay=1e-4)
    n = len(S); idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]; logp = F.log_softmax(pol(S[b]), -1)
            loss = -(Wt[b] * logp[torch.arange(len(b)), Ac[b]]).mean()      # advantage-weighted regression, NO deadband
            opt.zero_grad(); loss.backward(); opt.step()
    return pol


# ---------------------------------------------------------------- deployed perception-only policy
# ---------------------------------------------------------------- DIAGNOSTIC: is the 3-slot perceived state SUFFICIENT?
# Behaviour-clone the OPTIMISTIC teacher on the SAME perceived state. BC plays ⇒ state OK, AWR credit is the weak link;
# BC also dies ⇒ the fovea/state can't surface the lethal bomb (representation is the wall, not the policy objective).
def gen_bc(n_eps=40, base=60000):
    prop = PV._proposer(); crit = load_critic(); data = []; a2i = {a: i for i, a in enumerate(ACTIONS)}
    thr_present = thr_match = thr_tot = 0
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); prev = None
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev)
            _, attn = critic_V_attn(crit, feats, mask, gist)
            st, _ = policy_state(feats, mask, gist, attn)
            a = ctrl.optimistic_action(g)                              # teacher (oracle) — BC target only
            data.append((st, a2i.get(int(a), 0)))
            # fovea audit: does the perceived THREAT slot coincide with an actually-lethal bomb?
            bombs = [e for e in g.info()["entities"] if e.name == "bomb"]
            if bombs:
                thr_tot += 1
                if st[7 + 4] > 0:                                      # threat-slot pres flag (idx: 2+5 + 4)
                    thr_present += 1
            _, _, done = g.step(int(a))
            if done:
                break
    print(f"BC data: {len(data)} states; threat-slot present on {100*thr_present/max(thr_tot,1):.0f}% of bomb-frames", flush=True)
    return data


def train_bc(data, epochs=60, lr=1e-3):
    S = torch.tensor(np.array([r[0] for r in data], np.float32)).to(dev)
    Ac = torch.tensor(np.array([r[1] for r in data]), dtype=torch.long).to(dev)
    pol = Policy().to(dev); opt = torch.optim.Adam(pol.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss(); n = len(S); idx = np.arange(n)
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 4096):
            b = idx[i:i + 4096]; opt.zero_grad(); loss = ce(pol(S[b]), Ac[b]); loss.backward(); opt.step()
    return pol


def run_diag():
    crit = load_critic(); prop = PV._proposer()
    pol = train_bc(gen_bc(40, 60000))
    print("\n=== DIAGNOSTIC: behaviour-clone optimistic on the perceived 3-slot state (is the STATE sufficient?) ===")
    b = bench(pol, crit, prop, "learned", n=40)
    print(f"  → BC-of-optimistic on perceived state: WON {100*b['won']:.0f}%, got-hit {100*b['hit']:.0f}%")
    print("  BC plays ⇒ state sufficient, AWR advantage is the weak link.  BC dies ⇒ fovea/state can't surface the threat.")


# ---------------------------------------------------------------- WIDE state (fix: top-K raw perceived slots, no hand split)
KW = 6; SDIMW = 2 + KW * 5 + PV.GDIM                               # ship(x,y) + K×[dx,y,vx,vy,pres] + gist


def policy_state_wide(feats, mask, gist):
    """Drop the descent-routing + top-2-attention bottleneck that lost the bomb (22% / 39%). Give the policy the
    top-K perceived non-ship detections RAW, ordered by screen-y (lowest = most imminent; a stable perception-only
    SORT, not a threat-selection rule) and let it learn dodge+aim end-to-end. No critic/attention on this path."""
    idx = np.where(mask)[0]; aux = (0.0, 0.0, 0.0, 0.0)
    if len(idx) == 0:
        return np.zeros(SDIMW, np.float32), aux
    kp = feats[:, :2]; vel = feats[:, 2:4]
    ship = idx[int(np.argmax(kp[idx, 1]))]; sx, sy = kp[ship]
    rest = sorted([i for i in idx if i != ship], key=lambda i: -kp[i, 1])    # lowest (nearest the ship) first
    slots = []
    for k in range(KW):
        if k < len(rest):
            i = rest[k]; slots += [kp[i, 0] - sx, kp[i, 1], vel[i, 0], vel[i, 1], 1.0]
        else:
            slots += [0, 0, 0, 0, 0]
    st = np.array([sx, sy, *slots, *gist], np.float32)
    up = [i for i in rest if kp[i, 1] < sy - 0.1]                            # an upper detection (alien) for the lead metric
    if up:
        i = min(up, key=lambda i: abs(kp[i, 0] - sx)); aux = (float(sx), float(kp[i, 0]), float(vel[i, 0]), 1.0)
    return st, aux


def loose_teacher(g):
    """A LOW-PRECISION, perception-MATCHED teacher: dodge any bomb in a GENEROUS column band, fire on GENEROUS
    alignment — no 5px intercept, no exact TTI. If BC of THIS plays from the perceived state, a competent perceived
    policy EXISTS (the sharp optimistic teacher was just unclonable from perception); if it dies too, the perceived
    state is genuinely too coarse for SI dodging. (Teacher reads true state — it is only a BC target, never deployed.)"""
    cfg = g.cfg; px = g.px
    near = [b for b in g.info()["entities"] if b.name == "bomb" and b.y > cfg.ship_y * 0.35 and abs(b.x - px) < cfg.ship_w * 1.5]
    if near:
        b = min(near, key=lambda e: abs(e.y - cfg.ship_y))
        if b.x >= px and px - cfg.ship_speed > cfg.ship_w / 2:
            return LEFT
        if b.x < px and px + cfg.ship_speed < cfg.width - cfg.ship_w / 2:
            return RIGHT
        return LEFT if px > cfg.width / 2 else RIGHT
    al = [e for e in g.info()["entities"] if e.name == "alien"]
    if not al:
        return NOOP
    tgt = min(al, key=lambda e: abs(e.x - px))
    if abs(tgt.x - px) < cfg.ship_w:                                # GENEROUS alignment (≈ship width, not 5px)
        return FIRE if g.bullet is None else NOOP
    return RIGHT if tgt.x > px else LEFT


def gen_bc_wide(n_eps=40, base=60000, teacher=None):
    teacher = teacher or ctrl.optimistic_action
    prop = PV._proposer(); data = []; a2i = {a: i for i, a in enumerate(ACTIONS)}
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); prev = None
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev)
            st, _ = policy_state_wide(feats, mask, gist)
            a = int(teacher(g)); data.append((st, a2i.get(a, 0)))
            _, _, done = g.step(a)
            if done:
                break
    print(f"BC-wide data: {len(data)} states (state dim {SDIMW})", flush=True)
    return data


class PolicyW(nn.Module):
    def __init__(self, sdim=SDIMW, hid=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(sdim, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, NA))

    def forward(self, s):
        return self.net(s)


@torch.no_grad()
def bench_wide(pol, prop, n=40, base=80000):
    won = got_hit = fires = moves = steps = 0; leads = []
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); prev = None
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev)
            st, aux = policy_state_wide(feats, mask, gist)
            a = ACTIONS[int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())]
            if a == FIRE and aux[3] > 0:
                leads.append((aux[0] - aux[1], aux[2]))
            fires += int(a == FIRE); moves += int(a in (LEFT, RIGHT)); steps += 1
            _, _, done = g.step(int(a))
            if done:
                break
        won += g.alive.sum() == 0; got_hit += g.lives <= 0
    print(f"  WIDE-BC : WON {100*won/n:3.0f}% ({won}/{n})  fire {100*fires/max(steps,1):2.0f}%  move {100*moves/max(steps,1):2.0f}%  got-hit {100*got_hit/n:3.0f}%")
    if leads:
        L = np.array(leads); mv = np.abs(L[:, 1]) > 1e-4
        sign = float(np.mean(np.sign(L[mv, 0]) == np.sign(L[mv, 1]))) if mv.sum() else float("nan")
        print(f"            LEADING: sign-match {100*sign:.0f}% over {len(L)} fires")
    return won / n


def run_diagwide():
    prop = PV._proposer()
    data = gen_bc_wide(40, 60000)
    S = torch.tensor(np.array([r[0] for r in data], np.float32)).to(dev)
    Ac = torch.tensor(np.array([r[1] for r in data]), dtype=torch.long).to(dev)
    pol = PolicyW().to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4); ce = nn.CrossEntropyLoss()
    idx = np.arange(len(S))
    for ep in range(60):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; opt.zero_grad(); ce(pol(S[b]), Ac[b]).backward(); opt.step()
    pol.eval()
    print("\n=== DIAGNOSTIC 2: BC-of-optimistic on the WIDE perceived state (does removing the hand-split fix dodging?) ===")
    bench_wide(pol, prop, n=40)
    print("  plays ⇒ the lossy hand target/threat split was the wall; wide learned state is the fix → run AWR on it.")


def run_diagloose():
    prop = PV._proposer()
    # (i) does the LOOSE teacher itself play (oracle)? — else BC of it is meaningless
    lw = 0
    for ep in range(40):
        g = GAMES["space_invaders"](); g.reset(80000 + ep)
        for t in range(2400):
            _, _, done = g.step(int(loose_teacher(g)))
            if done:
                break
        lw += g.alive.sum() == 0
    print(f"\n(i) LOOSE teacher itself (oracle, true state): WON {100*lw/40:.0f}%", flush=True)
    # (ii) BC of the loose teacher on the PERCEIVED wide state
    data = gen_bc_wide(40, 60000, teacher=loose_teacher)
    S = torch.tensor(np.array([r[0] for r in data], np.float32)).to(dev)
    Ac = torch.tensor(np.array([r[1] for r in data]), dtype=torch.long).to(dev)
    pol = PolicyW().to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4); ce = nn.CrossEntropyLoss()
    idx = np.arange(len(S))
    for ep in range(60):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; opt.zero_grad(); ce(pol(S[b]), Ac[b]).backward(); opt.step()
    pol.eval()
    print("(ii) BC-of-LOOSE on the perceived wide state:")
    bench_wide(pol, prop, n=40)
    print("  loose teacher plays AND BC-of-loose plays ⇒ a competent perceived policy EXISTS (sharp teacher was the wall).")
    print("  BC-of-loose dies ⇒ perceived state genuinely too coarse for SI dodging (perception-only ceiling < geometric).")


def gen_awr_wide(n_eps=120, base=30000):
    """AWR data on the WIDE perceived state: (state, behaviour action, V) → advantage A=V(s′)−V(s)."""
    pols = ["opt", "rand", "nododge", "dodgeonly"]; prop = PV._proposer(); crit = load_critic(); data = []
    a2i = {a: i for i, a in enumerate(ACTIONS)}
    for ep in range(n_eps):
        pol = pols[ep % len(pols)]; g = GAMES["space_invaders"](); g.reset(base + ep)
        rng = np.random.default_rng(base + ep); prev = None; rows = []
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev)
            V, _ = critic_V_attn(crit, feats, mask, gist); st, _ = policy_state_wide(feats, mask, gist)
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice(ACTIONS))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            rows.append([st, a2i.get(int(a), 0), V])
            _, _, done = g.step(int(a))
            if done:
                break
        Y = 1.0 if g.alive.sum() == 0 else 0.0
        for t in range(len(rows)):
            rows[t].append((rows[t + 1][2] if t + 1 < len(rows) else Y) - rows[t][2])
        data.extend(rows)
    print(f"AWR-wide data: {len(data)} states", flush=True)
    return data


def train_awr_bal(data, beta=0.5, balance=True, epochs=120, lr=1e-3, wclip=20.0):
    """AWR with ACT-BIAS: divide the advantage weight by the behaviour action frequency → removes the lazy NOOP prior
    (regress π toward exp(A/β) not μ(a)·exp(A/β)). This is the spec's optimistic/no-laziness, and it fixes the
    NOOP-collapse that the class-balance probe exposed."""
    S = torch.tensor(np.array([r[0] for r in data], np.float32)).to(dev)
    Ac = np.array([r[1] for r in data]); adv = np.array([r[3] for r in data], np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    w = np.clip(np.exp(adv / beta), 0, wclip)
    if balance:
        freq = np.bincount(Ac, minlength=NA) / len(Ac); inv = 1.0 / (freq[Ac] + 1e-3); w = w * inv / inv.mean()
    Wt = torch.tensor(w, dtype=torch.float32).to(dev); Act = torch.tensor(Ac, dtype=torch.long).to(dev)
    pol = PolicyW().to(dev); opt = torch.optim.Adam(pol.parameters(), lr=lr, weight_decay=1e-4); idx = np.arange(len(S))
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(S), 4096):
            b = idx[i:i + 4096]; logp = F.log_softmax(pol(S[b]), -1)
            loss = -(Wt[b] * logp[torch.arange(len(b)), Act[b]]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return pol


def run_awr2():
    prop = PV._proposer(); data = gen_awr_wide(120, 30000)
    print("=" * 92); print("GATE 4 (retry) — AWR action-from-V on WIDE perceived state, ACT-BIASED (no NOOP collapse)"); print("-" * 92)
    for tag, bal in [("plain AWR", False), ("act-biased AWR", True)]:
        pol = train_awr_bal(data, balance=bal); pol.eval()
        print(f"  [{tag}] DEPLOY:", end=" "); b = bench_wide(pol, prop, n=40)
        if bal:
            torch.save({"model": pol.state_dict(), "sdim": SDIMW}, os.path.join(HERE, "si_policy_wide.pt"))
    print("  → action inferred from V (ΔV advantage); act-bias removes the lazy NOOP prior the imbalance probe exposed.")


def run_learnability():
    """Is the failure PERCEPTION (state can't predict the action) or LEARNING (it can fit but doesn't, e.g. class
    collapse / covariate shift)? Train BC-of-loose on the perceived wide state; report the teacher's action mix, the
    TRAIN-SET per-class recall (can it fit?), class-balanced retrain, and the deployed mix + win-rate."""
    prop = PV._proposer(); data = gen_bc_wide(40, 60000, teacher=loose_teacher)
    S = torch.tensor(np.array([r[0] for r in data], np.float32)).to(dev)
    Ac = torch.tensor(np.array([r[1] for r in data]), dtype=torch.long).to(dev)
    dist = np.bincount(Ac.cpu().numpy(), minlength=NA) / len(Ac)
    nm = ["NOOP", "FIRE", "L", "R"]
    print("\n=== LEARNABILITY: is it perception or the policy not learning action values? ===")
    print("  teacher (loose) action mix: " + "  ".join(f"{nm[i]}={dist[i]:.2f}" for i in range(NA)))
    for tag, wt in [("plain CE", None), ("class-balanced CE", torch.tensor(1.0 / (dist + 1e-3), dtype=torch.float32).to(dev))]:
        pol = PolicyW().to(dev); opt = torch.optim.Adam(pol.parameters(), 1e-3, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss(weight=wt); idx = np.arange(len(S))
        for ep in range(80):
            np.random.shuffle(idx)
            for i in range(0, len(S), 4096):
                b = idx[i:i + 4096]; opt.zero_grad(); ce(pol(S[b]), Ac[b]).backward(); opt.step()
        pol.eval()
        with torch.no_grad():
            pred = torch.argmax(pol(S), -1)
        rec = [float(((pred == c) & (Ac == c)).sum() / max((Ac == c).sum().item(), 1)) for c in range(NA)]
        pdist = np.bincount(pred.cpu().numpy(), minlength=NA) / len(pred)
        print(f"\n  [{tag}] TRAIN per-class recall: " + "  ".join(f"{nm[i]}={rec[i]:.2f}" for i in range(NA)))
        print(f"  [{tag}] TRAIN predicted mix : " + "  ".join(f"{nm[i]}={pdist[i]:.2f}" for i in range(NA)))
        print(f"  [{tag}] DEPLOY:", end=" "); bench_wide(pol, prop, n=30)
    print("\n  high TRAIN recall on FIRE/L/R ⇒ state IS predictive → failure is LEARNING/deployment, not perception.")
    print("  low TRAIN recall even balanced ⇒ the perceived state can't resolve the action → perception/state.")


def probe_threat_funnel(n_eps=30, base=61000):
    """Where does the lethal bomb fall out of the THREAT slot? Funnel over bomb-frames: detected by proposer →
    perceived-descending (vy>0) → kept by the top-2 VALUE-ATTENTION cut. Pinpoints the minimal fix."""
    prop = PV._proposer(); crit = load_critic()
    tot = det = desc = top2 = 0
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); prev = None
        for t in range(2400):
            feats, mask, gist, prev = PV.perceive(g, prop, prev)
            _, attn = critic_V_attn(crit, feats, mask, gist)
            bombs = [e for e in g.info()["entities"] if e.name == "bomb"]
            lethal = [b for b in bombs if abs(b.x - g.px) < g.cfg.ship_w / 2 + 6 and b.y > g.cfg.ship_y * 0.4]  # near-column, descended
            if lethal:
                tot += 1; b = min(lethal, key=lambda e: abs(e.y - g.cfg.ship_y))
                bx, by = b.x / g.width * 84, b.y / g.height * 84
                kp = feats[:, :2]; vel = feats[:, 2:4]; idx = np.where(mask)[0]
                d = np.array([np.hypot((kp[i, 0] + 1) / 2 * 84 - bx, (kp[i, 1] + 1) / 2 * 84 - by) if i in idx else 1e9 for i in range(len(kp))])
                j = int(np.argmin(d))
                if d[j] < 8:
                    det += 1
                    if vel[j, 1] > 0:
                        desc += 1
                    rank = sorted([i for i in idx if i != idx[int(np.argmax(kp[idx, 1]))]], key=lambda i: -attn[i])
                    if j in rank[:2]:
                        top2 += 1
            _, _, done = g.step(int(ctrl.optimistic_action(g)))
            if done:
                break
    print(f"\n=== THREAT funnel over {tot} lethal-bomb frames (where does the bomb leave the threat slot?) ===")
    print(f"  proposer-detected : {100*det/max(tot,1):3.0f}%")
    print(f"  …& perceived-descending (vy>0): {100*desc/max(tot,1):3.0f}%   (descent-routing survival)")
    print(f"  …& kept by top-2 value-attention: {100*top2/max(tot,1):3.0f}%   (the attention bottleneck)")
    print("  the stage with the big drop = the minimal fix.")


@torch.no_grad()
def policy_action(pol, crit, prop, g, prev):
    feats, mask, gist, prev = PV.perceive(g, prop, prev)               # PERCEPTION ONLY (sensory frame → proposer)
    V, attn = critic_V_attn(crit, feats, mask, gist)
    st, aux = policy_state(feats, mask, gist, attn)
    a = int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())   # action inferred from the V-trained policy
    return ACTIONS[a], prev, aux


# ---------------------------------------------------------------- validation: acts / leads-emergent / plays
def bench(pol, crit, prop, policy_name, n=40, base=80000):
    won = got_hit = fires = moves = steps = kills0 = 0; leads = []
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        prev = None; n_al = int(g.alive.sum())
        for t in range(2400):
            if policy_name == "learned":
                a, prev, aux = policy_action(pol, crit, prop, g, prev)
                if a == FIRE and aux[3] > 0:                            # leading: ship offset vs target, signed by its perceived vx
                    leads.append((aux[0] - aux[1], aux[2]))             # (ship_x − target_x, target_vx) in [-1,1] units
            elif policy_name == "geometric":
                a = ctrl.optimistic_action(g)
            elif policy_name == "random":
                a = int(rng.choice(ACTIONS))
            fires += int(a == FIRE); moves += int(a in (LEFT, RIGHT)); steps += 1
            _, _, done = g.step(int(a))
            if done:
                break
        won += g.alive.sum() == 0; got_hit += g.lives <= 0
    out = dict(won=won / n, fire=fires / max(steps, 1), move=moves / max(steps, 1), hit=got_hit / n)
    print(f"  {policy_name:9s}: WON {100*out['won']:3.0f}% ({won}/{n})  fire {100*out['fire']:2.0f}%  move {100*out['move']:2.0f}%  got-hit {100*out['hit']:3.0f}%")
    if leads:
        L = np.array(leads); corr = float(np.corrcoef(L[:, 0], L[:, 1])[0, 1]) if L[:, 1].std() > 1e-6 else float("nan")
        mv = np.abs(L[:, 1]) > 1e-4                                     # only fires where the target is perceptibly moving
        sign = float(np.mean(np.sign(L[mv, 0]) == np.sign(L[mv, 1]))) if mv.sum() else float("nan")
        out["lead_corr"] = corr; out["lead_sign"] = sign; out["n_fire"] = len(L)
        print(f"             LEADING (emergent): corr(ship−target, target_vx) = {corr:+.2f}, "
              f"sign-match {100*sign:.0f}% over {len(L)} fires  (>0 ⇒ aims AHEAD in the motion direction)")
    return out


# ---------------------------------------------------------------- GATE 5 grep-clean proof
FORBIDDEN = [r"\.info\(", r"base_speed", r"speedup", r"bomb_speed", r"\.dir\b",
             r"shoot_target", r"dodge_target", r"intercept", r"flight"]   # oracle state / sim-dynamics / analytic targeting


def grep_clean():
    """(a) the deployed policy+attention path contains none of the forbidden oracle/sim-config/analytic tokens.
    Uses inspect.getsource for the EXACT body of each deployed function (no fragile regex span); strips the leading
    docstring so the audit reads executable code, not the prose that names the forbidden tokens to ban them."""
    import inspect
    def code_only(fn):
        src = inspect.getsource(fn)
        return re.sub(r'^\s*(?:"""|\'\'\')(?:.|\n)*?(?:"""|\'\'\')', "", src, count=1)   # drop the docstring
    bodies = "".join(code_only(fn) for fn in (policy_action, policy_state, critic_V_attn, PV.perceive))
    print("\n=== GATE 5(a) grep-clean (deployed policy_action/policy_state/critic_attn + perceive) ===")
    clean = True
    for pat in FORBIDDEN:
        hits = re.findall(pat, bodies)
        if hits:
            clean = False; print(f"  ✗ {pat:14s} found {len(hits)}×")
    # the proprioceptive clock (g.steps / g.cfg.max_steps) is the one cfg read in perceive — flag it honestly
    nclock = len(re.findall(r"cfg\.max_steps", bodies))                 # the one permitted cfg read = proprioceptive clock
    print(f"  {'CLEAN ✓' if clean else 'NOT clean ✗'} of: g.info / base_speed / speedup / bomb_speed / dir / "
          f"shoot_target / dodge_target / intercept / flight")
    print(f"  permitted-exception: g.cfg.max_steps ×{nclock} = the proprioceptive CLOCK (episode-length normalizer in")
    print("    perceive's gist), NOT a dynamics param; the only cfg read. No analytic intercept/TTI/sim-velocity on the path.")
    return clean


def run_bench():
    crit = load_critic(); prop = PV._proposer()
    pol = Policy().to(dev); pol.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); pol.eval()
    print("=" * 92); print("GATE 4/5 — fully-learned PERCEPTION-ONLY SI controller (action inferred from V)"); print("-" * 92)
    print("references: geometric (hand intercept+dodge) = ceiling; random/dodge = floor")
    rb = bench(None, crit, prop, "random", n=40)
    gb = bench(None, crit, prop, "geometric", n=40)
    lb = bench(pol, crit, prop, "learned", n=40)
    clean = grep_clean()
    print("\n=== VERDICT (GATE 4 PASS iff all three) ===")
    acts = lb["fire"] > 0.02 and lb["move"] > 0.05
    leads = lb.get("lead_sign", 0) > 0.5 and lb.get("lead_corr", -1) > 0.05
    plays = lb["won"] > max(rb["won"], 0.07)
    print(f"  (a) ACTS (not vmpc-freeze): fire {100*lb['fire']:.0f}% move {100*lb['move']:.0f}%  → {'PASS' if acts else 'FAIL'}")
    print(f"  (b) LEADING emergent (no analytic intercept): sign {100*lb.get('lead_sign',0):.0f}% corr {lb.get('lead_corr',float('nan')):+.2f}  → {'PASS' if leads else 'FAIL'}")
    print(f"  (c) PLAYS above floor: learned {100*lb['won']:.0f}% vs random {100*rb['won']:.0f}% (geometric {100*gb['won']:.0f}%)  → {'PASS' if plays else 'FAIL'}")
    print(f"  GATE 5 grep-clean: {'PASS' if clean else 'FAIL'}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        run_bench()
    elif len(sys.argv) > 1 and sys.argv[1] == "diag":
        run_diag()
    elif len(sys.argv) > 1 and sys.argv[1] == "diagwide":
        run_diagwide()
    elif len(sys.argv) > 1 and sys.argv[1] == "diagloose":
        run_diagloose()
    elif len(sys.argv) > 1 and sys.argv[1] == "learn":
        run_learnability()
    else:
        tr = gen(120, 30000)
        pol = train_awr(tr)
        torch.save({"model": pol.state_dict(), "sdim": SDIM}, CKPT); print(f"saved {CKPT}")
        run_bench()
