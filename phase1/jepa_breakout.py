"""
JEPA-on-Breakout: a from-scratch starter kit for learning to train a JEPA.

Focus = Step 1 (a non-collapsing encoder + action-conditioned predictor) and
Step 2 (a linear probe that recovers ball position == empirical linear identifiability).

Stack: Python + PyTorch + Gymnasium/ALE.
The model code (Encoder, Predictor, VICReg) runs with NO gym installed, so you can
smoke-test it immediately. Data collection is guarded behind a gym import.

Run a smoke test (no gym needed):   python jepa_breakout.py --smoke
Collect data + train (needs gym):   python jepa_breakout.py --train
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 1. ENCODER  (pixels -> latent).  Classic "Nature DQN" conv stack.
#    Input is a stack of 4 grayscale 84x84 frames so velocity is observable.
# ----------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, latent_dim=128, in_frames=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_frames, 32, kernel_size=8, stride=4), nn.ReLU(),  # 84 -> 20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),         # 20 -> 9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),         # 9  -> 7
        )
        self.fc = nn.Linear(64 * 7 * 7, latent_dim)  # 3136 -> latent_dim

    def forward(self, x):                # x: (B, 4, 84, 84) in [0,1]
        h = self.conv(x)
        h = h.flatten(start_dim=1)
        return self.fc(h)                # (B, latent_dim)


# ----------------------------------------------------------------------------
# 2. PREDICTOR  (latent, action) -> next latent.  This is the dynamics model.
#    Start with 1-step; extend to (z, action_sequence) -> next latents later.
# ----------------------------------------------------------------------------
class Predictor(nn.Module):
    def __init__(self, latent_dim=128, num_actions=4, hidden=256):
        super().__init__()
        self.act_emb = nn.Embedding(num_actions, latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z, a):             # z: (B, D)   a: (B,) long
        za = torch.cat([z, self.act_emb(a)], dim=-1)
        return self.mlp(za)              # predicted next latent (B, D)


# ----------------------------------------------------------------------------
# 3. VICReg loss  =  invariance + variance + covariance.
#    - invariance : predictor output should match the (stop-grad) next latent.
#    - variance   : THE anti-collapse term. Forces each dim's std >= gamma.
#    - covariance : decorrelates dims so they don't all encode the same thing.
#    Watch the variance term: if embeddings collapse, this is what fights it.
# ----------------------------------------------------------------------------
def variance_loss(z, gamma=1.0, eps=1e-4):
    std = torch.sqrt(z.var(dim=0) + eps)          # std per dimension, over the batch
    return torch.mean(F.relu(gamma - std))        # hinge: penalize std below gamma

def covariance_loss(z):
    B, D = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (B - 1)                      # (D, D)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag ** 2).sum() / D

def vicreg_loss(pred, target_next, z_online,
                lam_inv=25.0, lam_var=25.0, lam_cov=1.0):
    inv = F.mse_loss(pred, target_next.detach())   # stop-grad on the target branch
    var = variance_loss(z_online)
    cov = covariance_loss(z_online)
    total = lam_inv * inv + lam_var * var + lam_cov * cov
    return total, {"inv": inv.item(), "var": var.item(), "cov": cov.item()}


# ----------------------------------------------------------------------------
# 4. ONE TRAINING STEP
# ----------------------------------------------------------------------------
def train_step(encoder, predictor, opt, obs, act, next_obs):
    z_t = encoder(obs)                   # online embedding (gets gradient)
    pred = predictor(z_t, act)           # predicted next latent
    with torch.no_grad():
        z_tp1 = encoder(next_obs)        # target (kept stop-grad inside vicreg)
    loss, parts = vicreg_loss(pred, z_tp1, z_t)
    opt.zero_grad(); loss.backward(); opt.step()
    # collapse diagnostic: mean per-dim std of the online embeddings
    parts["emb_std"] = z_t.detach().std(dim=0).mean().item()
    parts["loss"] = loss.item()
    return parts


# ----------------------------------------------------------------------------
# 5. DATA COLLECTION  (random policy -> broad dynamics coverage). Needs gym.
#    pip install "gymnasium[atari]" ale-py autorom  &&  AutoROM --accept-license
# ----------------------------------------------------------------------------
def collect_data(num_episodes=20, max_steps=2000):
    import gymnasium as gym
    import ale_py  # noqa: F401  (registers ALE envs)
    env = gym.make("ALE/Breakout-v5", frameskip=1)
    env = gym.wrappers.AtariPreprocessing(env, grayscale_obs=True, scale_obs=True)
    env = gym.wrappers.FrameStackObservation(env, 4)   # obs -> (4, 84, 84) float32

    obs_buf, act_buf, next_buf = [], [], []
    for ep in range(num_episodes):
        obs, _ = env.reset()
        for _ in range(max_steps):
            a = env.action_space.sample()              # random policy
            next_obs, _, term, trunc, _ = env.step(a)
            obs_buf.append(np.asarray(obs, dtype=np.float32))
            act_buf.append(a)
            next_buf.append(np.asarray(next_obs, dtype=np.float32))
            obs = next_obs
            if term or trunc:
                break
    env.close()
    return (np.stack(obs_buf), np.array(act_buf, dtype=np.int64), np.stack(next_buf))


def train(num_episodes=20, latent_dim=128, batch_size=256, steps=5000, lr=3e-4):
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()  # Apple Silicon GPU
              else "cpu")
    print(f"collecting {num_episodes} episodes of random play...")
    obs, act, next_obs = collect_data(num_episodes)
    n = len(act)
    print(f"collected {n} transitions; training on {device}")

    obs_t = torch.from_numpy(obs)
    act_t = torch.from_numpy(act)
    next_t = torch.from_numpy(next_obs)

    num_actions = int(act.max()) + 1
    encoder = Encoder(latent_dim).to(device)
    predictor = Predictor(latent_dim, num_actions).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=lr)

    for step in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        parts = train_step(
            encoder, predictor, opt,
            obs_t[idx].to(device), act_t[idx].to(device), next_t[idx].to(device),
        )
        if step % 250 == 0:
            print(f"step {step:5d} | loss {parts['loss']:.3f} | inv {parts['inv']:.3f} "
                  f"| var {parts['var']:.3f} | emb_std {parts['emb_std']:.4f}")
            # emb_std crashing toward 0 == COLLAPSE. It should stay near gamma (1.0).

    torch.save({"encoder": encoder.state_dict(),
                "predictor": predictor.state_dict()}, "jepa_breakout.pt")
    print("saved jepa_breakout.pt")
    # NEXT (Step 2): freeze encoder, fit LinearRegression from encoder(obs) -> ball (x,y).
    # Get ground-truth ball (x,y) from the ALE RAM or simple CV on the frame.
    # If a LINEAR probe recovers the ball well, you've shown linear identifiability.


# ----------------------------------------------------------------------------
# Smoke test: validates the model core with random tensors, no gym required.
# ----------------------------------------------------------------------------
def smoke():
    enc = Encoder(latent_dim=128)
    pred = Predictor(latent_dim=128, num_actions=4)
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=3e-4)
    obs = torch.rand(8, 4, 84, 84)
    nxt = torch.rand(8, 4, 84, 84)
    act = torch.randint(0, 4, (8,))
    parts = train_step(enc, pred, opt, obs, act, nxt)
    z = enc(obs)
    assert z.shape == (8, 128), z.shape
    assert pred(z, act).shape == (8, 128)
    print("smoke OK:", {k: round(v, 4) for k, v in parts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--episodes", type=int, default=20)
    args = p.parse_args()
    if args.train:
        train(num_episodes=args.episodes)
    else:
        smoke()
