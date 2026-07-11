"""Controller that PLANS ON THE WORLD-MODEL LATENT — the architecture's actual thesis.

Unlike `perceived_controller` (which feeds the value/policy a 39-d HAND-BUILT vector), this feeds them the EntityJEPA
BOUND SLOT LATENTS: perceive → seed → BIND (world model) → flatten slot latents (ns·d) → multi-channel value + AWR.
The unified world model `wm_unified.pt` is the binder; it is now ON the deployed control path, not just eval. g.info
is read only by the eval-only win() scorer. Compare WIN% to perceived_controller to test whether the low-dimensional
latent is a usable planning representation (the whole point of the world model).

    PYTORCH_ENABLE_MPS_FALLBACK=1 ../../.venv/bin/python latent_controller.py [game ...]
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
import numpy as np, torch
from planner import value_policy as VP
from planner.heuristics import ADAPT
from world_model import world_model as WM
import config as C
import perceptor.perceive as P
from perceptor.seed import perceived_seed, _effector_channel, _mover_channels
from world_model.world_model import _ori_read, _bind_field
from games import GAMES
from core.render import Renderer
from utils.softcolor import render_soft
from utils.m1 import chan as _chan
from config import MAXSTEP, reward as _reward

dev = VP.dev
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")  # model/results/


def load_wm():
    """Load the unified world model (wm_unified.pt, NS=12) — the binder that turns perceived seeds into slot latents.
    returns: EntityJEPA in eval mode on `dev`."""
    WM.UNIFIED = True
    m = WM._model("pong", dev)                                   # NS uniform (12); any game key builds the same model
    m.load_state_dict(torch.load(WM.CKPT("pong"), map_location=dev)["model"]); m.eval()
    return m


@torch.no_grad()
def latent_states(game, wm, m1_stack, actions):
    """OFFLINE: perceive → seed (perceived_seed) → BIND every frame → flatten to the LATENT state (T, ns·d).
    game : str.  wm : EntityJEPA binder.  m1_stack : ndarray (T,4,84,84) M1 frames.  actions : (T,) local action idx
    (for the agency effector latch — binding itself ignores actions).  returns: ndarray (T, ns·d) float32 latent states."""
    ns = C.NS[game]
    POS, PRES, _ = perceived_seed(game, m1_stack, actions, dev, ns)                 # (T,ns,2)[-1,1], (T,ns)
    ORI = np.array([_ori_read(np.asarray(m1_stack[t, 0], np.float32), POS[t]) for t in range(len(m1_stack))], np.float32)
    S = []
    for i in range(0, len(m1_stack), 128):                                       # chunked bind (memory)
        sl = slice(i, i + 128)
        z = _bind_field(wm, torch.from_numpy(m1_stack[sl]).float().to(dev),
                        torch.from_numpy(POS[sl]).float().to(dev), torch.from_numpy(ORI[sl]).float().to(dev),
                        torch.from_numpy(PRES[sl]).float().to(dev))              # (b,ns,d)
        S.append(z.reshape(z.shape[0], -1).cpu().numpy())
    return np.concatenate(S).astype(np.float32)                                  # (T, ns·d)


class LatentState:
    """ONLINE latent state for deployed play: buffer frames, latch effector+mover channels (agency, after warmup),
    build the per-frame perceived seed, and BIND it → the flattened slot latent the policy consumes."""
    def __init__(self, game, wm, na, warmup=30):
        """game : str.  wm : EntityJEPA binder.  na : action-space size (for the agency one-hot).  warmup : frames
        buffered before the effector/mover channels are latched."""
        self.game = game; self.wm = wm; self.na = na; self.warmup = warmup; self.ns = C.NS[game]
        self.kbuf = []; self.abuf = []; self.pbuf = []; self.eff = None; self.mc = None

    @torch.no_grad()
    def step(self, m1, prev_action):
        """m1 : ndarray (4,84,84) current M1 frame.  prev_action : int local action index taken last step.
        returns: ndarray (ns·d,) float32 — the bound slot latents, flattened (the planning state)."""
        kp, pres, _ = P.detect(self.game, m1, dev); px = (kp + 1) / 2 * 84
        self.kbuf.append(px); self.abuf.append(int(prev_action)); self.pbuf.append(pres)
        if self.eff is None and len(self.kbuf) >= self.warmup:                   # latch agency effector + mover channels
            self.eff = _effector_channel(np.array(self.kbuf), self.abuf, self.na)
            self.mc = _mover_channels(np.array(self.kbuf), np.array(self.pbuf), self.eff, self.ns - 1)
        ec = self.eff if self.eff is not None else int(np.argmax(pres))          # pre-latch fallback
        mc = self.mc if self.mc is not None else _mover_channels(px, pres, ec, self.ns - 1)
        POS = np.zeros((self.ns, 2), np.float32); PRES = np.zeros(self.ns, np.float32)
        POS[0] = kp[ec]; PRES[0] = 1.0
        for j, c in enumerate(mc):
            if pres[c] > 0.5:
                POS[1 + j] = kp[c]; PRES[1 + j] = 1.0
        ORI = _ori_read(np.asarray(m1[0], np.float32), POS)
        z = _bind_field(self.wm, torch.from_numpy(m1[None]).float().to(dev), torch.from_numpy(POS[None]).float().to(dev),
                        torch.from_numpy(ORI[None]).float().to(dev), torch.from_numpy(PRES[None]).float().to(dev))
        return z.reshape(-1).cpu().numpy().astype(np.float32)


def gen(game, wm, n_eps, base):
    """teacher-driven demonstration data; the learned state is the LATENT (bound slot latents), not the perceived vector.
    game : str.  wm : binder.  n_eps : demonstration episodes.  base : seed base.
    returns: list[dict] with s (T,ns·d latent), a (local action idx), r, ev/pos/neg reward masks."""
    A = ADAPT[game]; ms = MAXSTEP[game]; a2i = {a: i for i, a in enumerate(A["acts"])}; eps = []
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        info = g.info(); prev_lives = info["lives"]; eps_expl = [0.1, 0.3, 0.55, 0.85][ep % 4]
        M1, ACT, R = [], [], []; Lprev = None
        for t in range(ms):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev); M1.append(m1)
            a = A["heur"](g, info, rng) if rng.random() > eps_expl else int(rng.choice(A["acts"]))
            info, r, done = g.step(int(a)); r = _reward(game, info, r, prev_lives); prev_lives = info["lives"]
            ACT.append(a2i.get(int(a), 0)); R.append(float(r))
            if done:
                break
        S = latent_states(game, wm, np.array(M1, np.float32), ACT); R = np.array(R, np.float32)
        eps.append(dict(s=S, a=np.array(ACT), r=R, ev=1.0 * (np.abs(R) > 1e-6), pos=1.0 * (R > 1e-6), neg=1.0 * (R < -1e-6)))
    return eps


@torch.no_grad()
def play(game, wm, pol, seed):
    """DEPLOYED: action ← policy on the LATENT state. pol=None → random. g.info only in the win() scorer.
    returns: bool win per ADAPT["win"]."""
    A = ADAPT[game]; ms = MAXSTEP[game]; g = GAMES[game](); g.reset(seed); info = g.info()
    rng = np.random.default_rng(seed ^ 7); ls = LatentState(game, wm, len(A["acts"])); Lprev = None; prev_i = 0
    for t in range(ms):
        m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
        st = ls.step(m1, prev_i)
        ai = int(rng.integers(len(A["acts"]))) if pol is None else int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())
        info, r, done = g.step(int(A["acts"][ai])); prev_i = ai
        if done:
            break
    return bool(A["win"](g, info))


def scoreboard(game, wm, pol, n=24, base=90000):
    """Play `n` matched episodes with pol and with random; returns (wins, losses, random_wins)."""
    win = rand = 0
    for ep in range(n):
        win += play(game, wm, pol, base + ep); rand += play(game, wm, None, base + ep)
    return win, n - win, rand


def run_game(game, wm, n_score=24):
    """Full LATENT-controller pipeline for one game: gen demonstrations → learn value+AWR on the LATENT state (best of
    2 seeds) → scoreboard vs random. returns dict(game, win, loss, rand)."""
    print(f"\n===== {game} (LATENT controller — plans on world-model latent) =====", flush=True); t0 = time.time()
    A = ADAPT[game]; tr = gen(game, wm, 48, 10000)
    rr = np.concatenate([e["r"] for e in tr]); Hp, Ht = VP.measure_hp(game, tr)
    print(f"  latent state dim {tr[0]['s'].shape[-1]}; reward nonzero {np.mean(np.abs(rr)>1e-6):.3f}; Hp={Hp} Ht={Ht} ({time.time()-t0:.0f}s data)", flush=True)
    best = None
    for seed in (0, 1):
        m, Hv = VP.train_value(tr, Hp, Ht, seed); pol = VP.train_policy(m, tr, len(A["acts"]), Hv, seed)
        val = sum(play(game, wm, pol, 200000 + seed * 999 + i) for i in range(10))
        if best is None or val > best[0]:
            best = (val, pol)
    _, pol = best
    win, loss, rand = scoreboard(game, wm, pol, n=n_score)
    print(f"  SCOREBOARD  LATENT WIN {win}/{win+loss} ({100*win/max(win+loss,1):.0f}%)  vs random {100*rand/max(win+loss,1):.0f}%  ({time.time()-t0:.0f}s)", flush=True)
    return dict(game=game, win=win, loss=loss, rand=rand)


def run(games):
    """Run the LATENT controller over `games`, write results/LATENT_CONTROLLER.md."""
    wm = load_wm(); rows = [run_game(g, wm) for g in games]
    L = ["# LATENT controller — value/policy plan on the world-model bound slot latents (not the perceived vector)", "",
         "| game | LATENT win% | random win% | n |", "|---|---|---|---|"]
    for r in rows:
        tot = r["win"] + r["loss"]
        L.append(f"| {r['game']} | {100*r['win']/max(tot,1):.0f}% | {100*r['rand']/max(tot,1):.0f}% | {tot} |")
    os.makedirs(RESULTS, exist_ok=True)
    open(os.path.join(RESULTS, "LATENT_CONTROLLER.md"), "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:] if len(sys.argv) > 1 else list(WM.GAMES5))
