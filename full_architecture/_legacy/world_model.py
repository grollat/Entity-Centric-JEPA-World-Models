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
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2"),
          os.path.join(_ROOT, "phase4"), os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)
from jepa.models import EntityJEPA
from simulator import GAMES, Renderer
import portability.combat_orientation_state as cos
import config as C
import nonreg_allgames as NR                                   # data-gen behaviour heuristics (DATA ONLY, not model path)
from softcolor import render_soft                              # RGB (soft-colour) render — the proposer's input
from train_proposer import _chan                               # RGB → M1 4-ch [L, RG, BY, magno] (the P1 module)
from foveal import _moments                                    # M2 pose read: 2nd-moment orientation (θ, elongation)
from perceived_state import perceived_seed                     # SELF-SUPERVISED slot seed from the proposer (replaces the oracle role_slots)


def _ori_read(L, posn, R=5):
    """M2 per-slot orientation tensor o=[cos2θ, sin2θ]·(e−1) from the shape-moment read of the L channel at each slot.
    Isotropic entity (e≈1) → o≈0 (inert on axis-aligned games); a rotating tank → a real heading axis."""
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
CKPT = lambda game: os.path.join(HERE, f"wm_{game}.pt")


def _field_grid():
    """FGRID×FGRID fixed normalized positions in [-1,1] — the DENSE occupancy field readers (game-general): the
    static/dense structure a game carries (bricks, walls, the alien formation, pellets) as OCCUPANCY, not slots."""
    lin = torch.linspace(-0.9, 0.9, FGRID)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)  # (FGRID², 2)


_FGRID = _field_grid()


def _heur(game):
    """Return the per-game DATA-GEN behaviour heuristic (NOT on the model path — it only drives exploration when
    collecting world-model training episodes, like the sim itself). Phase-4 games come from `NR.ADAPT`; pacman
    from its phase-5 heuristic. Raises KeyError for an unknown game."""
    if game in NR.ADAPT:
        return NR.ADAPT[game]["heur"]
    if game == "pacman":
        sys.path.insert(0, os.path.join(_ROOT, "phase5")); from pac_world import pac_heur
        return lambda g, info, rng: pac_heur(g, rng)
    raise KeyError(game)


def _behaviour(game):
    """per-game data-gen policy (heuristic + rotating exploration) — NOT on the model path (config-permitted)."""
    h = _heur(game); acts = C.ACTIONS[game]
    def pol(g, info, rng, eps):
        return h(g, info, rng) if rng.random() > eps else int(rng.choice(acts))
    return pol, acts, C.MAXSTEP[game]


def episode(game, seed, max_steps=600):
    """FULLY SELF-SUPERVISED episode (no g.info): RANDOM data-gen (the world model needs COVERAGE not competence) →
    M1 [L,RG,BY,magno] → PERCEIVED seed from the proposer (`perceived_seed`: agency effector + salient movers), NOT
    the oracle `role_slots`. M2 orientation is read at the PERCEIVED positions. Would run with g.info() deleted."""
    g = GAMES[game](); g.reset(seed); rng = np.random.default_rng(seed); ns = C.NS[game]
    acts = C.ACTIONS[game]; a2i = {a: i for i, a in enumerate(acts)}
    M1, ACT = [], []; Lprev = None
    for t in range(max_steps):
        ch, Lprev = _chan(render_soft(g, Renderer), Lprev)     # RGB → M1 [L, RG, BY, magno], normalized ~[0,1]
        M1.append(ch.astype(np.float16))
        a = int(rng.choice(acts)); ACT.append(a2i[a])          # RANDOM exploration; store the ACTION INDEX (agency + predictor)
        _, _, done = g.step(a)
        if done:
            break
    M1 = np.array(M1, np.float16); ACT = np.array(ACT, np.int64)
    POS, PRES = perceived_seed(game, np.asarray(M1, np.float32), ACT, cos.get_device(), ns)   # PERCEIVED seed (no oracle)
    ORI = np.array([_ori_read(np.asarray(M1[t, 0], np.float32), POS[t]) for t in range(len(M1))], np.float16)
    return M1, POS.astype(np.float32), PRES.astype(np.float32), ACT, ORI


class WMData(Dataset):
    """World-model training set: `n_eps` episodes of the game, each stored as (M1 frames, oracle-seed slot positions,
    presence, actions, per-slot orientation). `index` holds every valid (episode, start-t) window of length
    NSTEPS·STRIDE. `__getitem__` returns one strided window for the binder+predictor."""
    def __init__(self, game, n_eps=60, base=40000):
        self.game = game; self.frames, self.pos, self.pres, self.acts, self.ori, self.index = [], [], [], [], [], []
        for ep in range(n_eps):
            f, pos, pres, a, ori = episode(game, base + ep)
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            ei = len(self.frames); self.frames.append(f); self.pos.append(pos); self.pres.append(pres)
            self.acts.append(a); self.ori.append(ori)
            for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                self.index.append((ei, t))
        av = np.mean([p.mean() * C.NS[game] for p in self.pres]) if self.pres else 0
        print(f"[{game}] WM dataset: {len(self.index)} windows / {len(self.frames)} eps | mean movers {av:.1f}/{C.NS[game]}", flush=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep, t = self.index[i]; f = self.frames[ep]; T = len(f)          # f = (T,4,84,84) M1 channels
        idx = [min(t + j * STRIDE, T - 1) for j in range(NSTEPS + 1)]
        obs = f[idx].astype(np.float32)                                 # (NSTEPS+1, 4, 84, 84) — M1 per timestep
        a = self.acts[ep]; act = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
        ori = self.ori[ep][idx].astype(np.float32)                      # (NSTEPS+1, NS, 2) — M2 per-slot orientation
        return (torch.from_numpy(obs).float(), torch.from_numpy(self.pos[ep][idx]).float(),
                torch.from_numpy(self.pres[ep][idx]).float(), torch.from_numpy(act), torch.from_numpy(ori).float())


def _model(game, dev):
    """Build the full unified world model for `game`: EntityJEPA binder over M1 [L,RG,BY,magno] (P1) + M2 efference
    `ori_head` + variable-count `e_∅`, plus the W3 field module (per-slot `ResidualCoupling` + the dense occupancy
    grid `field_grid_proj`, both zero-init ⇒ no-op at start). `num_slots` and the seed come from `config`; motion is
    the magno channel so `motion_content=False`."""
    m = EntityJEPA(num_slots=C.NS[game], d_slot=32, num_actions=6, in_frames=M1CH, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=C.NS[game], motion_content=False,
                   variable_count=True, ori_head=True).to(dev)
    from jepa.residual_field import ResidualCoupling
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
    over the stack; brightness = the bright movers (val↑) vs the dimmer field. Inert on black backgrounds (mask≈frame)."""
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
    field injection is masked to PRESENT slots so e_∅ absent-slots stay the learned empty constant."""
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


def _step(m, opt, obs, pos, pres, act, ori, lk):
    """One optimizer step over a batch of windows. Binds every timestep (M1 + M2 + field), rolls the relational
    predictor forward and accumulates the INVARIANCE (align) loss against the next bound slots (σ-normalized,
    present-masked), a magno-weighted M1 RECON on the seed frame, VICReg variance+covariance on present slots, and
    the M2 EFFERENCE loss (predicted effector Δo vs the pixel Δo). `lk` = loss weights. Returns a scalar log dict."""
    Lp1 = obs.shape[1]
    z = [_bind_field(m, obs[:, i], pos[:, i], ori[:, i], pres[:, i]) for i in range(Lp1)]
    d = z[0].shape[-1]; pm = pres[:, 0] > 0.5
    allz = torch.stack(z, 1).detach(); sig = (allz[:, 1:] - allz[:, :-1]).reshape(-1, d).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], present=pres[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(-1)
        align = align + (a_i * pres[:, i]).sum(); wsum = wsum + pres[:, i].sum(); win = [win[1], zhat]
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
    cov = cos.covariance_loss(pool) if pool.shape[0] > 1 else obs.new_zeros(())
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var
             + lk["lam_cov"] * cov + lk["lam_ori"] * ori_l)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "recon": recon.item(), "ori": ori_l.item(),
            "std": float(pool.std(0).mean()) if pool.shape[0] > 1 else 0.0}


def train(game, steps=2500):
    """Train the unified world model on `game` for `steps` optimizer steps and save `wm_<game>.pt`. `lk` are the
    validated loss weights (lam_inv/recon/var/cov + motion_weight + lam_ori). Same recipe for every game."""
    dev = cos.get_device(); ds = WMData(game); dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    m = _model(game, dev); opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., gamma=1., motion_weight=500., lam_ori=5.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, pr, a, ori in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), pr.to(dev), a.to(dev), ori.to(dev), lk)
            if it % 200 == 0:
                print(f"  [{game}] step {it} loss {log['loss']:.1f} align {log['align']:.2f} recon {log['recon']:.3f} "
                      f"ori {log['ori']:.3f} slot-std {log['std']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict(), "game": game, "NS": C.NS[game]}, CKPT(game))
    print(f"  [{game}] saved {CKPT(game)} ({time.time()-t0:.0f}s)", flush=True); return m


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"; game = sys.argv[2] if len(sys.argv) > 2 else "pacman"
    if mode == "eval":
        import world_model_eval; world_model_eval.run(game)
    else:
        train(game)
    print("done")
