"""
FA — the ONE world model, config-driven. Same code for every game; per-game specifics come only from `config.py`
(sim, action set, reward). FULLY SELF-SUPERVISED: the binder slot positions are seeded from the PROPOSER
(`perceived_seed`: agency effector + salient movers), NOT the oracle `config.role_slots`. Training uses RANDOM
data-gen — the whole training path is `g.info`-free (would run with g.info() deleted); `g.info` survives only in the
eval-only continuant scorer. EntityJEPA binder + relational predictor + validated motion-weighted recon + VICReg.
Replaces the forked `phase4/si_world.py` and `phase5/pac_world.py` (one code path — the anti-fork rule).

The explicit FIELD/occupancy module (🟢, residual_field) and the fix for Pac-Man's easy-dynamics latent COLLAPSE
are a SEPARATE, carefully-validated FA.3 addition — NOT baked into the FA.2 no-regression path (`_mover_mask` below
is scaffolding for that, currently unused; a hard mover-mask collapses the black-background games).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/world_model.py train <game>
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/world_model.py eval  <game>
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # src/ is the single self-contained root
from world_model.jepa import EntityJEPA
from games import GAMES
from core.render import Renderer
from utils.device import get_device, covariance_loss
import config as C
from planner import heuristics as NR                                   # data-gen behaviour heuristics (DATA ONLY, not model path)
from utils.softcolor import render_soft                              # RGB (soft-colour) render — the proposer's input
from utils.m1 import chan as _chan                               # RGB → M1 4-ch [L, RG, BY, magno] (the P1 module)
from utils.moments import moments as _moments                                    # M2 pose read: 2nd-moment orientation (θ, elongation)
from perceptor.seed import perceived_seed                     # SELF-SUPERVISED slot seed from the proposer (replaces the oracle role_slots)


def _ori_read(L, posn, R=5):
    """M2 per-slot orientation tensor o=[cos2θ, sin2θ]·(e−1) from the shape-moment read of the L channel at each slot.
    Isotropic entity (e≈1) → o≈0 (inert on axis-aligned games); a rotating tank → a real heading axis.

    L    : np.ndarray (H,W) float — the L (luminance) M1 channel of one frame; shape read via L.shape.
    posn : np.ndarray (ns,2) float in [-1,1] — per-slot normalized (nx,ny) positions where the moment is read.
    R    : int — half-window radius (px) of the 2nd-moment patch handed to _moments around each slot centre.
    returns: np.ndarray (ns,2) float32 — per-slot orientation [cos2θ,sin2θ]·(e−1); 0 where the moment read fails."""
    H, W = L.shape; o = np.zeros((len(posn), 2), np.float32)
    for k, (nx, ny) in enumerate(posn):
        cx, cy = (nx + 1) / 2 * W, (ny + 1) / 2 * H; mm = _moments(L, cx, cy, R)
        if mm is not None:
            th, e = mm; a = float(np.clip(e - 1.0, 0.0, 4.0))    # CAP elongation: a degenerate (near-1px) PERCEIVED
            o[k] = [np.cos(2 * th) * a, np.sin(2 * th) * a]      # effector patch gives e→5e4 → float16 inf → NaN loss;
    return o                                                     # real |ori| p99≈1.77, so 4 keeps all legit signal

HERE = os.path.dirname(os.path.abspath(__file__))
STACK, STRIDE, NSTEPS = 4, 3, 5
M1CH = 4                                                       # M1 channels the binder reads: [L, RG(chroma), BY(chroma), magno(motion)]
FGRID = 6                                                      # W3 dense occupancy field: 6×6 fixed residual readers over the frame
UNIFIED = False                                                # True → one cross-game model (wm_unified.pt) for every game
CKPT = lambda game: os.path.join(os.path.dirname(HERE), "checkpoints", "wm_unified.pt" if UNIFIED else f"wm_{game}.pt")
GAMES5 = ("pong", "breakout", "combat", "space_invaders", "pacman")


def _field_grid():
    """FGRID×FGRID fixed normalized positions in [-1,1] — the DENSE occupancy field readers (game-general): the
    static/dense structure a game carries (bricks, walls, the alien formation, pellets) as OCCUPANCY, not slots.

    (no params.)
    returns: torch.Tensor (FGRID²,2) float — the flattened fixed grid of (x,y) reader positions in [-0.9,0.9]."""
    lin = torch.linspace(-0.9, 0.9, FGRID)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)  # (FGRID², 2)


_FGRID = _field_grid()


def _heur(game):
    """Return the per-game DATA-GEN behaviour heuristic (NOT on the model path — it only drives exploration when
    collecting world-model training episodes, like the sim itself). Phase-4 games come from `NR.ADAPT`; pacman
    from its phase-5 heuristic. Raises KeyError for an unknown game.

    game : str — game name (pong/breakout/combat/space_invaders/pacman); keys NR.ADAPT or selects the pacman heuristic.
    returns: callable(g, info, rng) → action — the per-game exploration heuristic used only for data-gen."""
    if game in NR.ADAPT:
        return NR.ADAPT[game]["heur"]
    if game == "pacman":
        from pac_world import pac_heur                            # pac_world.py is vendored under src/
        return lambda g, info, rng: pac_heur(g, rng)
    raise KeyError(game)


def _behaviour(game):
    """per-game data-gen policy (heuristic + rotating exploration) — NOT on the model path (config-permitted).

    game : str — game name; selects the heuristic (_heur), the action set C.ACTIONS[game] and C.MAXSTEP[game].
    returns: tuple (pol, acts, maxstep) — pol(g, info, rng, eps) is the ε-greedy policy (heuristic vs random action
             with prob eps), acts is the game's action list, maxstep is the per-game episode cap."""
    h = _heur(game); acts = C.ACTIONS[game]
    def pol(g, info, rng, eps):
        return h(g, info, rng) if rng.random() > eps else int(rng.choice(acts))
    return pol, acts, C.MAXSTEP[game]


def episode(game, seed, max_steps=600):
    """FULLY SELF-SUPERVISED episode (no g.info): RANDOM data-gen (the world model needs COVERAGE not competence) →
    M1 [L,RG,BY,magno] → PERCEIVED seed from the proposer (`perceived_seed`: agency effector + salient movers), NOT
    the oracle `role_slots`. M2 orientation is read at the PERCEIVED positions. Would run with g.info() deleted.

    game      : str — game name; selects the sim GAMES[game], slot count C.NS[game] and action set C.ACTIONS[game].
    seed      : int — RNG + g.reset seed; makes the RANDOM rollout deterministic (so eval can replay it).
    max_steps : int — hard cap on episode length (also ends early on `done`).
    returns: tuple (M1, POS, PRES, ACT, ORI) —
             M1   np.ndarray (T,4,84,84) float16 [L,RG,BY,magno] per-frame M1 channels;
             POS  np.ndarray (T,ns,2) float32 in [-1,1] perceived-seed slot positions;
             PRES np.ndarray (T,ns) float32 in {0,1} perceived presence;
             ACT  np.ndarray (T,) int64 action INDEX taken at each step;
             ORI  np.ndarray (T,ns,2) float16 M2 per-slot orientation read at POS."""
    g = GAMES[game](); g.reset(seed); rng = np.random.default_rng(seed); ns = C.NS[game]
    acts = C.ACTIONS[game]
    M1, ACT = [], []; Lprev = None
    for t in range(max_steps):
        ch, Lprev = _chan(render_soft(g, Renderer), Lprev)     # RGB → M1 [L, RG, BY, magno], normalized ~[0,1]
        M1.append(ch.astype(np.float16))
        a = int(rng.choice(acts)); ACT.append(a)               # store the GLOBAL action VALUE (0-5 vocab), shared across games
        _, _, done = g.step(a)
        if done:
            break
    M1 = np.array(M1, np.float16); ACT = np.array(ACT, np.int64)
    POS, PRES, LMASK = perceived_seed(game, np.asarray(M1, np.float32), ACT, get_device(), ns)  # PERCEIVED seed + birth loss-mask
    ORI = np.array([_ori_read(np.asarray(M1[t, 0], np.float32), POS[t]) for t in range(len(M1))], np.float16)
    return M1, POS.astype(np.float32), PRES.astype(np.float32), ACT, ORI, LMASK.astype(np.float32)


class WMData(Dataset):
    """World-model training set: `n_eps` episodes of the game, each stored as (M1 frames, oracle-seed slot positions,
    presence, actions, per-slot orientation). `index` holds every valid (episode, start-t) window of length
    NSTEPS·STRIDE. `__getitem__` returns one strided window for the binder+predictor."""
    def __init__(self, game, n_eps=60, base=40000):
        """Collect `n_eps` episodes and build the strided-window index.

        game  : str | tuple[str] — a single game name, OR a tuple of games to MIX into one cross-game dataset
                (each game contributes n_eps episodes; NS is uniform so their windows share shape and interleave).
        n_eps : int — number of episodes to generate PER GAME (episodes shorter than STACK+NSTEPS·STRIDE+2 skipped).
        base  : int — seed base; game gi episode ep uses seed base + 100000*gi + ep (disjoint, deterministic)."""
        games = [game] if isinstance(game, str) else list(game)
        self.game = games[0] if len(games) == 1 else "unified"
        self.frames, self.pos, self.pres, self.acts, self.ori, self.lmask, self.index = [], [], [], [], [], [], []
        for gi, gname in enumerate(games):
            for ep in range(n_eps):
                f, pos, pres, a, ori, lmask = episode(gname, base + 100000 * gi + ep)
                if len(f) < STACK + NSTEPS * STRIDE + 2:
                    continue
                ei = len(self.frames); self.frames.append(f); self.pos.append(pos); self.pres.append(pres)
                self.acts.append(a); self.ori.append(ori); self.lmask.append(lmask)
                for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                    self.index.append((ei, t))
        ns0 = C.NS[games[0]]
        av = np.mean([p.mean() * ns0 for p in self.pres]) if self.pres else 0
        print(f"[{self.game}] WM dataset: {len(self.index)} windows / {len(self.frames)} eps / {len(games)} games | mean movers {av:.1f}/{ns0}", flush=True)

    def __len__(self):
        """Number of strided training windows (length of self.index). returns: int."""
        return len(self.index)

    def __getitem__(self, i):
        """Return one strided (NSTEPS+1)-step window for the binder+predictor.

        i : int — index into self.index; selects the (episode, start-t) pair.
        returns: tuple of torch tensors (obs, pos, pres, act, ori, lmask) —
                 obs  (NSTEPS+1,4,84,84) float M1 channels per timestep;
                 pos  (NSTEPS+1,ns,2) float slot positions in [-1,1];
                 pres (NSTEPS+1,ns) float presence in {0,1};
                 act  (NSTEPS,) int64 action index per transition;
                 ori  (NSTEPS+1,ns,2) float M2 per-slot orientation;
                 lmask (NSTEPS+1,ns) float prediction-loss mask (0 in a birth window, else 1)."""
        ep, t = self.index[i]; f = self.frames[ep]; T = len(f)          # f = (T,4,84,84) M1 channels
        idx = [min(t + j * STRIDE, T - 1) for j in range(NSTEPS + 1)]
        obs = f[idx].astype(np.float32)                                 # (NSTEPS+1, 4, 84, 84) — M1 per timestep
        a = self.acts[ep]; act = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
        ori = self.ori[ep][idx].astype(np.float32)                      # (NSTEPS+1, NS, 2) — M2 per-slot orientation
        return (torch.from_numpy(obs).float(), torch.from_numpy(self.pos[ep][idx]).float(),
                torch.from_numpy(self.pres[ep][idx]).float(), torch.from_numpy(act), torch.from_numpy(ori).float(),
                torch.from_numpy(self.lmask[ep][idx]).float())


def _model(game, dev):
    """Build the full unified world model for `game`: EntityJEPA binder over M1 [L,RG,BY,magno] (P1) + M2 efference
    `ori_head` + variable-count `e_∅`, plus the W3 field module (per-slot `ResidualCoupling` + the dense occupancy
    grid `field_grid_proj`, both zero-init ⇒ no-op at start). `num_slots` and the seed come from `config`; motion is
    the magno channel so `motion_content=False`.

    game : str — game name; sets num_slots=C.NS[game] and n_dynamic=C.NS[game] (the variable-count movers).
    dev  : torch device str ("mps"/"cuda"/"cpu") — where the model and its field modules are placed.
    returns: EntityJEPA — the assembled model with `.field` (ResidualCoupling) and `.field_grid_proj` attached."""
    m = EntityJEPA(num_slots=C.NS[game], d_slot=32, num_actions=6, in_frames=M1CH, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=C.NS[game], motion_content=False,
                   variable_count=True, ori_head=True).to(dev)
    from world_model.field import ResidualCoupling
    m.field = ResidualCoupling(d=32).to(dev)                   # W3 field module: zero-init occupancy coupling (no-op at start)
    # DENSE occupancy field: read the conv1 residual over the FGRID² fixed grid → a global occupancy summary injected
    # into every slot (zero-init ⇒ no-op at start; inert on empty backgrounds; carries bricks/walls/aliens/pellets).
    m.field_grid_proj = torch.nn.Sequential(
        torch.nn.Linear(FGRID * FGRID * 32, 128), torch.nn.ReLU(), torch.nn.Linear(128, 32)).to(dev)
    torch.nn.init.zeros_(m.field_grid_proj[-1].weight); torch.nn.init.zeros_(m.field_grid_proj[-1].bias)
    return m


def _mover_mask(obs):
    """FIELD MODULE (standing infra): the mover region = motion ∪ brightness. The slot recon is restricted here, so a
    dense STATIC field is carried as occupancy and the slots bind movers (not the field-average). motion = |Δframe|
    over the stack; brightness = the bright movers (val↑) vs the dimmer field. Inert on black backgrounds (mask≈frame).

    obs : torch.Tensor (B,STACK,84,84) float — one M1 channel across the STACK frames of a window (per-frame maps).
    returns: torch.Tensor (B,84,84) float in [0,1] — the 1px-dilated mover mask (motion>0.06 ∪ bright>0.75)."""
    x = obs                                                    # (B,STACK,84,84)
    motion = (x[:, 1:] - x[:, :-1]).abs().amax(1)              # (B,84,84) any motion across the stack
    bright = x[:, -1]                                          # current frame brightness
    m = ((motion > 0.06) | (bright > 0.75)).float()
    # dilate 1px so the whole mover blob + its just-vacated cell are covered
    m = F.max_pool2d(m[:, None], 3, 1, 1)[:, 0]
    return m.clamp(0, 1)


def _bind_field(m, obs_i, pos_i, ori_i, pres_i):
    """FULL bind: M1-channel position read + M2 orientation (ori into the slot state) + W3 field-module coupling
    (read the conv1 occupancy residual at each slot, inject; zero-init ⇒ no-op at start, learns occupancy). The
    field injection is masked to PRESENT slots so e_∅ absent-slots stay the learned empty constant.

    m     : EntityJEPA — the world model (uses m.bind_cond, m.cnn, m.cond_init, m.field, m.field_grid_proj).
    obs_i : torch.Tensor (B,4,84,84) float — M1 [L,RG,BY,magno] channels at one timestep.
    pos_i : torch.Tensor (B,K,2) float in [-1,1] — per-slot seed positions to read/bind at.
    ori_i : torch.Tensor (B,K,2) float — per-slot M2 orientation folded into the slot state.
    pres_i: torch.Tensor (B,K) float in {0,1} — per-slot presence; gates the field injection to present slots.
    returns: torch.Tensor (B,K,d) float — bound slot latents with local+global occupancy injected (present slots only)."""
    z = m.bind_cond(obs_i, pos_i, ori=ori_i, present=pres_i)
    early, _ = m.cnn.forward_maps(obs_i)                       # conv1 residual (B,32,20,20) = the occupancy field
    slot_pos = m.cond_init(pos_i)[1]                           # normalized read positions (B,K,2)
    inj = m.field.inj(m.field.read(early, slot_pos))          # (B,K,d) per-slot local occupancy injection
    B = obs_i.shape[0]
    grid = _FGRID.to(early.device)[None].expand(B, -1, -1)     # (B,FGRID²,2) dense field readers
    gread = m.field.read(early, grid).reshape(B, -1)           # (B,FGRID²·32) global occupancy pattern
    ginj = m.field_grid_proj(gread)[:, None, :]                # (B,1,d) zero-init global-occupancy summary → every slot
    pm = (pres_i[..., None] > 0.5).to(z.dtype)
    return z + (inj + ginj) * pm


def _step(m, opt, obs, pos, pres, act, ori, lk, lmask=None):
    """One optimizer step over a batch of windows. Binds every timestep (M1 + M2 + field), rolls the relational
    predictor forward and accumulates the INVARIANCE (align) loss against the next bound slots (σ-normalized,
    present-masked), a magno-weighted M1 RECON on the seed frame, VICReg variance+covariance on present slots, and
    the M2 EFFERENCE loss (predicted effector Δo vs the pixel Δo). `lk` = loss weights. Returns a scalar log dict.

    m    : EntityJEPA — the world model (binder, predictor, decoder, ori_head; parameters get updated).
    opt  : torch.optim.Optimizer — the Adam optimizer stepped on the summed loss.
    obs  : torch.Tensor (B,NSTEPS+1,4,84,84) float — M1 channels per timestep of the window.
    pos  : torch.Tensor (B,NSTEPS+1,ns,2) float in [-1,1] — per-slot seed positions per timestep.
    pres : torch.Tensor (B,NSTEPS+1,ns) float in {0,1} — per-slot presence per timestep (masks align/recon/var/ori).
    act  : torch.Tensor (B,NSTEPS) int64 — action index per transition, fed to the predictor and ori_head.
    ori  : torch.Tensor (B,NSTEPS+1,ns,2) float — M2 per-slot orientation per timestep (efference target/input).
    lk   : dict[str,float] — loss weights lam_inv/lam_recon/lam_var/lam_cov/lam_ori + gamma (VICReg margin) + motion_weight.
    returns: dict[str,float] — scalar logs {loss, align, recon, ori, std (mean present-slot std)}."""
    Lp1 = obs.shape[1]
    if lmask is None:
        lmask = torch.ones_like(pres)                         # default: no birth-masking (back-compat)
    z = [_bind_field(m, obs[:, i], pos[:, i], ori[:, i], pres[:, i]) for i in range(Lp1)]
    d = z[0].shape[-1]; pm = pres[:, 0] > 0.5
    allz = torch.stack(z, 1).detach(); sig = (allz[:, 1:] - allz[:, :-1]).reshape(-1, d).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], present=pres[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(-1)
        w_i = pres[:, i] * lmask[:, i]                         # BIRTH-MASK: skip the align loss where the slot's track was just (re)born
        align = align + (a_i * w_i).sum(); wsum = wsum + w_i.sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0)
    # recon on the M1 channels, magno-weighted (channel 3 = motion → movers dominate; the static field down-weighted).
    tgt = obs[:, 0]; pred = m.decoder(z[0])[0]                 # (B,4,84,84) M1 target / prediction
    w = 1.0 + lk["motion_weight"] * tgt[:, 3:4]
    recon = (w * (pred - tgt) ** 2).mean()
    # M2 EFFERENCE loss: the ori_head predicts Δo of the effector (slot 0) from the action; supervise vs the pixel Δo.
    route = pres.new_zeros(pres.shape[0], m.K); route[:, 0] = 1.0     # effector = slot 0 (action-driven turn)
    dpred = m.predict_ori(ori[:, 0], act[:, 0], route=route)                  # (B,K,2) CV + action residual
    dtrue = ori[:, 1] - ori[:, 0]                                             # pixel Δo target
    om = (pres[:, 0] * pres[:, 1])[..., None]
    ori_l = ((dpred - dtrue) ** 2 * om).sum() / om.sum().clamp_min(1.0)
    pool = z[0][pm]
    var = F.relu(lk["gamma"] - pool.std(0)).mean() if pool.shape[0] > 1 else obs.new_zeros(())
    cov = covariance_loss(pool) if pool.shape[0] > 1 else obs.new_zeros(())
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var
             + lk["lam_cov"] * cov + lk["lam_ori"] * ori_l)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "recon": recon.item(), "ori": ori_l.item(),
            "std": float(pool.std(0).mean()) if pool.shape[0] > 1 else 0.0}


def train(game, steps=2500):
    """Train the unified world model on `game` for `steps` optimizer steps and save `wm_<game>.pt`. `lk` are the
    validated loss weights (lam_inv/recon/var/cov + motion_weight + lam_ori). Same recipe for every game.

    game  : str — game name; builds the dataset, model and checkpoint path CKPT(game).
    steps : int — number of optimizer steps to run (loops the DataLoader until reached).
    returns: EntityJEPA — the trained model (also saved to disk as wm_<game>.pt)."""
    dev = get_device(); ds = WMData(game); dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    m = _model(game, dev); opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., gamma=1., motion_weight=500., lam_ori=5.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, pr, a, ori, lm in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), pr.to(dev), a.to(dev), ori.to(dev), lk, lmask=lm.to(dev))
            if it % 200 == 0:
                print(f"  [{game}] step {it} loss {log['loss']:.1f} align {log['align']:.2f} recon {log['recon']:.3f} "
                      f"ori {log['ori']:.3f} slot-std {log['std']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict(), "game": game, "NS": C.NS[game]}, CKPT(game))
    print(f"  [{game}] saved {CKPT(game)} ({time.time()-t0:.0f}s)", flush=True); return m


def train_unified(steps=6000, n_eps=40, games=GAMES5):
    """Train ONE cross-game world model on all `games` MIXED (NS=12, 6-action vocab, K=16 perceived seed) and save
    `wm_unified.pt`. Same architecture/recipe as `train`, but the dataset interleaves every game so a single set of
    weights must model pong AND breakout AND combat AND space_invaders AND pacman.

    steps : int — optimizer steps (default 6000 — more than per-game since the model fits 5 games at once).
    n_eps : int — episodes PER GAME collected into the mixed dataset.
    games : tuple[str] — the games to mix (default all 5).
    returns: EntityJEPA — the trained cross-game model (also saved to wm_unified.pt via UNIFIED CKPT)."""
    global UNIFIED; UNIFIED = True
    dev = get_device(); ds = WMData(tuple(games), n_eps=n_eps); dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    m = _model(games[0], dev); opt = torch.optim.Adam(m.parameters(), lr=3e-4)   # games[0] only sets NS(=12, uniform)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., gamma=1., motion_weight=500., lam_ori=5.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, pr, a, ori, lm in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), pr.to(dev), a.to(dev), ori.to(dev), lk, lmask=lm.to(dev))
            if it % 200 == 0:
                print(f"  [unified] step {it} loss {log['loss']:.1f} align {log['align']:.2f} recon {log['recon']:.3f} "
                      f"ori {log['ori']:.3f} slot-std {log['std']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict(), "game": "unified", "NS": C.NS[games[0]]}, CKPT("unified"))
    print(f"  [unified] saved {CKPT('unified')} ({time.time()-t0:.0f}s)", flush=True); return m


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"; game = sys.argv[2] if len(sys.argv) > 2 else "pacman"
    if mode == "eval":
        import world_model_eval; world_model_eval.run(game)
    else:
        train(game)
    print("done")
