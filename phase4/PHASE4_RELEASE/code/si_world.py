"""
PHASE 4 Stage 2 — Part C: the SI world model over the foveal hybrid (combat_vc_ori recipe, ori head stripped).

Foveated slots (objective roles, NOT identities — the foveal hybrid): ship(effector) + nearest-incoming-bomb +
bullet + the 4 lowest/front aliens (the targets). Bound from true role positions (oracle binding for training;
perception validated separately in Stage 1 + the focus-recovery gate). Trained with the combat_vc_ori loss:
stop-grad slot-JEPA align (masked, present-weighted) + motion-weighted recon + VICReg var/cov. variable_count
handles present/absent roles (learned e_∅). Axis-aligned ⇒ ori_head OFF. Zero game-specific code on the model path.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_world.py          # train + save
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_world.py eval     # rollout-vs-CV per slot type
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
for p in (_P0, _P1, _P2, os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)
from jepa.models import EntityJEPA
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
import portability.combat_orientation_state as cos
from field_precheck import dodge_policy
from foveal_precheck import dodge_target

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "entity_jepa_si.pt")
STACK, STRIDE, NSTEPS, NUM_ACTIONS = 4, 3, 5, 6
NS = 7                                   # ship, nearest-bomb, bullet, + 4 lowest aliens (foveated roles)
NAMES = ["ship", "bomb", "bullet", "alien", "alien", "alien", "alien"]


def _slots(g):
    """foveated-role slots → (pos[NS,2] in [-1,1], present[NS]). Roles, not identities (the foveal hybrid)."""
    W, H = g.width, g.height; pos = np.zeros((NS, 2), np.float32); pres = np.zeros(NS, np.float32)
    pos[0] = [g.px, g.cfg.ship_y]; pres[0] = 1.0                          # ship (effector)
    dt = dodge_target(g)
    if dt is not None:
        pos[1] = [dt.x, dt.y]; pres[1] = 1.0                             # nearest incoming bomb
    if g.bullet is not None:
        pos[2] = [g.bullet[0], g.bullet[1]]; pres[2] = 1.0              # the bullet
    al = sorted([(e.x, e.y) for e in g.info()["entities"] if e.name == "alien"], key=lambda p: -p[1])[:4]
    for j, (ax, ay) in enumerate(al):
        pos[3 + j] = [ax, ay]; pres[3 + j] = 1.0                        # the 4 lowest (front) aliens = the targets
    posn = np.stack([pos[:, 0] / W * 2 - 1, pos[:, 1] / H * 2 - 1], -1).astype(np.float32)
    return posn, pres


def episode(seed, max_steps=600):
    g = GAMES["space_invaders"](); g.reset(seed); r = Renderer(g, 84, 84, grayscale=True)
    rng = np.random.default_rng(seed); frames, POS, PRES, acts = [], [], [], []
    for t in range(max_steps):
        frames.append(r.render().copy()); p, pr = _slots(g); POS.append(p); PRES.append(pr)
        a = dodge_policy(g) if rng.random() > 0.15 else int(rng.choice([LEFT, RIGHT, FIRE, NOOP]))  # play + explore
        acts.append(int(a)); _, _, done = g.step(int(a))
        if done:
            break
    return (np.array(frames, np.uint8), np.array(POS, np.float32), np.array(PRES, np.float32), np.array(acts, np.int64))


class SIDataset(Dataset):
    def __init__(self, n_eps=60, base=40000):
        self.frames, self.pos, self.pres, self.acts, self.index = [], [], [], [], []
        for ep in range(n_eps):
            f, pos, pres, a = episode(base + ep)
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            ei = len(self.frames); self.frames.append(f); self.pos.append(pos); self.pres.append(pres); self.acts.append(a)
            for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                self.index.append((ei, t))
        av = np.mean([p.mean() * NS for p in self.pres])
        print(f"SI world dataset: {len(self.index)} windows over {len(self.frames)} eps | mean movers {av:.1f}/{NS}", flush=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep, t = self.index[i]; f = self.frames[ep]; fr = f.astype(np.float32) / 255.0
        obs = np.stack([np.stack([fr[max(0, t + j * STRIDE - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
                        for j in range(NSTEPS + 1)])
        idx = [min(t + j * STRIDE, len(f) - 1) for j in range(NSTEPS + 1)]
        a = self.acts[ep]; act = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
        return (torch.from_numpy(obs).float(), torch.from_numpy(self.pos[ep][idx]).float(),
                torch.from_numpy(self.pres[ep][idx]).float(), torch.from_numpy(act))


def _model(dev):
    return EntityJEPA(num_slots=NS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=NS, motion_content=True,
                      variable_count=True, ori_head=False).to(dev)


def _step(m, opt, obs, pos, pres, act, lk):
    Lp1 = obs.shape[1]
    z = [m.bind_cond(obs[:, i], pos[:, i], present=pres[:, i]) for i in range(Lp1)]
    d = z[0].shape[-1]; pm = pres[:, 0] > 0.5
    allz = torch.stack(z, 1).detach(); sig = (allz[:, 1:] - allz[:, :-1]).reshape(-1, d).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):                                              # masked, present-weighted slot-JEPA align
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], present=pres[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(-1)            # stop-grad target
        align = align + (a_i * pres[:, i]).sum(); wsum = wsum + pres[:, i].sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    pool = z[0][pm]
    var = F.relu(lk["gamma"] - pool.std(0)).mean() if pool.shape[0] > 1 else obs.new_zeros(())
    cov = cos.covariance_loss(pool) if pool.shape[0] > 1 else obs.new_zeros(())
    total = lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item()}


def train(steps=2500):
    dev = cos.get_device(); ds = SIDataset(); dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    m = _model(dev); opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, pr, a in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), pr.to(dev), a.to(dev), lk)
            if it % 200 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT} ({time.time()-t0:.0f}s)", flush=True)
    return m


if __name__ == "__main__":
    dev = cos.get_device()
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        import si_world_eval
        si_world_eval.run()
    else:
        train()
    print("done")
