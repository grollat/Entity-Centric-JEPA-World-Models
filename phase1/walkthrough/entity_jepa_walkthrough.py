"""
================================================================================
ENTITY-CENTRIC JEPA — THE WHOLE ARCHITECTURE IN ONE READABLE FILE
================================================================================
A self-contained, heavily-commented reproduction of the live model so you can read
the entire pipeline top-to-bottom. The module definitions here are FAITHFUL copies
of the real ones (matching parameter names), so the actual trained checkpoints load
into them — and `python -m walkthrough.entity_jepa_walkthrough` runs a real frame
end-to-end and prints the data flow at every stage.

The real code is spread across jepa/{models,transporter,transporter_seed,
residual_field,gen2_geometric_read}.py — this file inlines the inference path of all
of it. It is a READING AID, not the training code (training/loss/decoder are omitted).

--------------------------------------------------------------------------------
THE PIPELINE (what the model does to one observation)
--------------------------------------------------------------------------------

   pixels                4 stacked 84x84 grayscale frames        (1, 4, 84, 84)
     │                   (the ONLY thing the model observes)
     ▼
   [1] CNN ENCODER       Nature-DQN conv stack. We tap two maps:
     │                     conv1: (1,32,20,20)  receptive field 8px  ← FINE, for binding
     │                     conv3: (1,64, 7, 7)  receptive field 36px ← deep content
     ▼
   [2] ENTITY SEED       WHERE are the entities? Two regimes:
     │                     • scaffold (training): true (x,y) from the sim   [privileged]
     │                     • DEPLOYED (rung-1 done): pixels-only Transporter keypoints
     │                   → positions (1, 2, 2)  = [[ball_x,ball_y],[paddle_x,paddle_y]] in [-1,1]
     ▼
   [3] CONDITIONAL       Each of 5 slots is SEEDED at a position and reads conv features
       BINDER            sampled AT that position (a 3x3 local patch of conv1 + a 3x3 patch
     │                   of a motion-conv on frame-diffs). No cross-attention competition —
     │                   the position-indexed local read (RF 8px < 37px entity spacing) is
     │                   what makes slot k cleanly "the ball" / "the paddle".
     ▼                   → slots z (1, 5, 32)   slot0=ball, slot1=paddle, slots2-4=static
   [4] RELATIONAL        Given a WINDOW of two consecutive slot-sets [z_{t-1}, z_t] and the
       PREDICTOR         action, self-attention over the 5 slots + per-slot MLP predicts the
     │   (FROZEN)        next-state increment. Residual: z_next = z_t + predictor(...).
     ▼                   → predicted next slots (1, 5, 32)
   [5] FIELD COUPLING    The non-entity mutable state (bricks) as a dense RESIDUAL of the
       (GEN2, partial)   conv map after the entities are masked out. The ball slot reads a
                         continuous 3x3 neighborhood of that residual → a correction that
                         makes a present brick REVERSE the ball (the bounce). [bounce works;
                         write-back + learned routing still open — see §5]

--------------------------------------------------------------------------------
SCAFFOLD STATUS (what is pixels-only vs still privileged), as of this file
--------------------------------------------------------------------------------
  ✓ binding from pixels-only keypoints (rung 1 DONE): seed + readout de-privileged
  ◑ field as a grid-free residual (rung 2): bounce coupling banked; write/routing open
  ✗ still privileged: initial occupancy grid at rollout start (rung 2), L_occ training
                      target (rung 4) — both flagged, not on the deployed inference path
================================================================================
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# the demo (§7) reuses the repo's data helpers + a position read-out; the MODEL classes
# below are fully self-contained.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

W, H = 200.0, 240.0          # sim world size; frames are an 84x84 render of this
STACK = 4                    # frames stacked per observation
BALL_SLOT, PADDLE_SLOT = 0, 1


# ==============================================================================
# [1]  CNN ENCODER  — turns pixels into feature maps. NOT the entity producer.
# ==============================================================================
class CNNEncoder(nn.Module):
    """Standard Nature-DQN conv stack. The trick is `forward_maps`: we don't just
    take the final 7x7 map — we also tap conv1 (20x20), whose receptive field is
    only 8px. Two entities are ~37px apart, so an 8px RF means a feature sampled at
    the ball's location sees ONLY the ball — that locality is what lets each slot
    bind to one object instead of smearing across the scene."""
    def __init__(self, in_frames=4, feat_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_frames, 32, 8, stride=4), nn.ReLU(),   # 84 -> 20  (conv1, RF 8px)
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),          # 20 -> 9   (conv2)
            nn.Conv2d(64, feat_dim, 3, stride=1), nn.ReLU(),    # 9  -> 7   (conv3, RF 36px)
        )

    def forward_maps(self, x):                # x: (B,4,84,84)
        h1 = self.conv[0:2](x)                # conv1+relu -> (B,32,20,20)  FINE / local
        h2 = self.conv[2:4](h1)               # conv2+relu
        h3 = self.conv[4:6](h2)               # conv3+relu -> (B,64,7,7)    deep / content
        return h1, h3


# ==============================================================================
# [3a] CONDITIONAL SLOT INITIALIZER — turns seed positions into slot seeds.
# ==============================================================================
class ConditionalInit(nn.Module):
    """Given the positions of the n_dynamic moving entities (ball, paddle), produce:
      • a per-slot seed vector (dynamic slots = MLP(position)+type; static slots = type)
      • a per-slot position used to address the conv map (statics get learned positions)
    The point: every slot has a POSITION, so binding is 'read the features here', not a
    global attention competition. This is the SAVi-style conditional seeding."""
    def __init__(self, num_slots=5, dim=32, n_dynamic=2):
        super().__init__()
        self.n_dynamic = n_dynamic
        self.coord_mlp = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.type_emb = nn.Parameter(torch.randn(num_slots, dim) * 0.02)        # one learned id per slot
        self.static_pos = nn.Parameter(torch.randn(num_slots - n_dynamic, 2) * 0.3)  # where statics read

    def forward(self, positions):             # positions: (B, n_dynamic, 2) in [-1,1]
        B = positions.shape[0]
        dyn = self.coord_mlp(positions) + self.type_emb[:self.n_dynamic][None]   # (B,n_dyn,d)
        static = self.type_emb[self.n_dynamic:][None].expand(B, -1, -1)          # (B,K-n_dyn,d)
        seed = torch.cat([dyn, static], dim=1)                                   # (B,K,d)
        slot_pos = torch.cat([positions, self.static_pos[None].expand(B, -1, -1).clamp(-1, 1)], 1)
        return seed, slot_pos                                                    # (B,K,d), (B,K,2)


# ==============================================================================
# [4]  RELATIONAL PREDICTOR — the dynamics. Self-attention over slots + MLP.
# ==============================================================================
class RelationalLayer(nn.Module):
    """One transformer-ish block over the SET of slots: each slot attends to the
    others (so the ball can 'see' the paddle/walls) then a per-slot MLP. This is
    where interactions (a bounce coordinating ball & paddle) are modeled."""
    def __init__(self, dim, heads=4, mlp_hidden=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, dim))

    def forward(self, slots):
        h = self.norm1(slots)
        a, _ = self.attn(h, h, h, need_weights=False)
        slots = slots + a
        return slots + self.mlp(self.norm2(slots))


class RelationalPredictor(nn.Module):
    """Predicts the next-state INCREMENT from a window of `window` past slot-sets.
    window=2 so velocity (which lives in the difference between consecutive slots)
    is visible. The action embedding is added to the effector (paddle) slot; the
    relational attention propagates its effect to the others. out_proj is zero-init,
    so at start the prediction is 0 and `z_next = z_t + predictor(...)` = identity."""
    def __init__(self, dim, num_actions=4, heads=4, layers=2, window=2):
        super().__init__()
        self.window = window
        self.act_emb = nn.Embedding(num_actions, dim)
        self.in_proj = nn.Linear(dim * window, dim) if window > 1 else None
        self.layers = nn.ModuleList([RelationalLayer(dim, heads) for _ in range(layers)])
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, slots, action, effector_slot=PADDLE_SLOT):
        # slots: (B,window,K,d). Concatenate the window per slot, project to d.
        B, Wn, K, d = slots.shape
        h = self.in_proj(slots.permute(0, 2, 1, 3).reshape(B, K, Wn * d))
        a = self.act_emb(action)                              # (B,d)
        add = torch.zeros_like(h); add[:, effector_slot] = a  # action -> paddle slot only
        h = h + add
        for layer in self.layers:
            h = layer(h)
        return self.out_proj(h)                               # predicted increment (B,K,d)


# ==============================================================================
# [4b]  THE MODEL — encoder + conditional binder + relational predictor.
#       (binder/decoder from training are omitted; loaded with strict=False.)
# ==============================================================================
class EntityJEPA(nn.Module):
    def __init__(self, num_slots=5, d_slot=32, in_frames=4, n_dynamic=2):
        super().__init__()
        self.K, self.d, self.n_dynamic = num_slots, d_slot, n_dynamic
        self.cnn = CNNEncoder(in_frames, feat_dim=64)
        self.cond_init = ConditionalInit(num_slots, d_slot, n_dynamic)
        # motion-content read: a small conv on frame-DIFFERENCES gives per-slot velocity
        # info (the ball moves -> the diff lights up where it is).
        self.motion_conv = nn.Sequential(nn.Conv2d(in_frames - 1, 16, 8, stride=4), nn.ReLU())
        # project the sampled patches (9*32 conv1 shape + 9*16 motion) down to a slot vector
        self.slot_proj = nn.Sequential(nn.Linear(9 * 32 + 9 * 16, d_slot), nn.ReLU(),
                                       nn.Linear(d_slot, d_slot))
        self.predictor = RelationalPredictor(d_slot, window=2)

    @staticmethod
    def _sample_patch(fmap, pos, delta=0.1):
        """Bilinearly sample a 3x3 patch of fmap (B,C,H,W) around each slot position
        pos (B,K,2 in [-1,1]) -> (B,K,9*C). The 3x3 gives local GEOMETRY (which side
        a feature is on), not just a point."""
        offs = torch.tensor([[dx, dy] for dy in (-delta, 0.0, delta)
                             for dx in (-delta, 0.0, delta)], device=pos.device)  # (9,2)
        grid = pos[:, :, None, :] + offs[None, None]          # (B,K,9,2)
        out = F.grid_sample(fmap, grid, mode="bilinear", align_corners=True)      # (B,C,K,9)
        B, C, K, P = out.shape
        return out.permute(0, 2, 3, 1).reshape(B, K, P * C)   # (B,K,9*C)

    def bind_cond(self, obs, positions):
        """THE BINDER. obs (B,4,84,84) + entity positions (B,2,2) -> slots (B,5,32).
        Each slot reads conv features sampled AT its seeded position; no competition,
        no smearing. This is the step that makes the latent ENTITY-CENTRIC."""
        seed, slot_pos = self.cond_init(positions)            # seed (B,5,32), slot_pos (B,5,2)
        early, _ = self.cnn.forward_maps(obs)                 # conv1 (B,32,20,20)
        motion = self.motion_conv(obs[:, 1:] - obs[:, :-1])   # (B,16,20,20) frame-diff velocity
        patch = self._sample_patch(early, slot_pos)           # (B,5, 9*32) shape/extent
        mot = self._sample_patch(motion, slot_pos)            # (B,5, 9*16) velocity
        return seed + self.slot_proj(torch.cat([patch, mot], -1))   # (B,5,32)

    def predict(self, z_prev, z_cur, action):
        """One dynamics step (residual): next = z_cur + predictor([z_prev, z_cur])."""
        win = torch.stack([z_prev, z_cur], 1)                 # (B,2,K,d)
        return z_cur + self.predictor(win, action)


# ==============================================================================
# [2]  PIXELS-ONLY ENTITY SEED  (rung-1 result) — replaces the true (x,y) scaffold.
# ==============================================================================
# Two pieces: a Transporter network that emits K keypoints from a single frame, and
# a thin wrapper that picks WHICH keypoints are the ball/paddle (appearance-free) and
# calibrates their coordinates to the binder's convention — all from pixels.
def _spatial_softmax(maps):                   # (B,K,h,w) -> (B,K,2) expected location in [-1,1]
    B, K, h, w = maps.shape
    p = F.softmax(maps.reshape(B, K, -1), -1).reshape(B, K, h, w)
    xs = torch.linspace(-1, 1, w, device=maps.device); ys = torch.linspace(-1, 1, h, device=maps.device)
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


def _trunk(out):                              # the conv trunk Transporter uses twice
    return nn.Sequential(
        nn.Conv2d(1, 32, 7, 1, 3), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),   # 84 -> 42
        nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, out, 3, 2, 1), nn.BatchNorm2d(out), nn.ReLU(), # 42 -> 21
    )


class Transporter(nn.Module):
    """Unsupervised keypoints (Kulkarni 2019), trained on frame pairs by feature
    'transport' reconstruction (no position labels). At inference we only use
    `keypoints`: a feature trunk -> K heatmaps -> spatial-softmax -> K (x,y)."""
    def __init__(self, K=6, C=128):
        super().__init__()
        self.K = K
        self.feat = _trunk(C)
        self.kpt_trunk = _trunk(C)
        self.kpt_head = nn.Conv2d(C, K, 1)
        self.refine = nn.Sequential(           # decoder (training only; present so the ckpt loads)
            nn.Conv2d(C, C, 3, 1, 1), nn.BatchNorm2d(C), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(C, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 1, 1))

    def keypoints(self, x):                    # x (B,1,84,84) -> (B,K,2) in [-1,1]
        return _spatial_softmax(self.kpt_head(self.kpt_trunk(x)))


class TransporterSeed:
    """Picks which two keypoint channels are the ball & paddle WITHOUT appearance
    rules, and maps their coords into the binder's convention — pixels only.
      • paddle = the channel whose horizontal motion correlates with the AGENT's
        actions (the effector criterion). ball = the largest 2D-mover among the rest.
      • these channel choices are stable across a whole episode (the keypoint
        detectors are consistent), so identity is assigned once then just tracked.
    Output `seed_positions` is a drop-in for the true-(x,y) seed `bind_cond` expects."""
    def __init__(self, dev, ckpt="jepa/transporter.pt"):
        sd = torch.load(ckpt, map_location=dev)
        self.net = Transporter(K=sd["K"]).to(dev); self.net.load_state_dict(sd["model"]); self.net.eval()
        self.dev = dev

    @torch.no_grad()
    def keypoints(self, frames):               # frames (T,84,84) in [0,1] -> (T,K,2)
        x = torch.from_numpy(frames.astype(np.float32))[:, None].to(self.dev)
        return self.net.keypoints(x).cpu().numpy()

    def assign_identity(self, kp, actions):
        # paddle: x-motion correlates with LEFT/RIGHT actions; ball: biggest 2D mover.
        from breakout_sim.core import LEFT, RIGHT
        dx = np.diff(kp[:, :, 0], axis=0)
        act = np.array([(-1.0 if a == LEFT else 1.0 if a == RIGHT else 0.0) for a in actions[:len(dx)]])
        resp = [abs(np.corrcoef(dx[:, c], act)[0, 1]) if dx[:, c].std() > 1e-6 else 0 for c in range(kp.shape[1])]
        motion = np.mean(np.linalg.norm(np.diff(kp, axis=0), axis=-1), axis=0)
        paddle = int(np.argmax(resp)); ball = int(np.argmax([motion[c] if c != paddle else -1 for c in range(len(motion))]))
        return ball, paddle

    @torch.no_grad()
    def seed_positions(self, frames, actions):  # -> (T,2,2) [[ball],[paddle]] in [-1,1], pixels only
        kp = self.keypoints(frames)
        b, p = self.assign_identity(kp, np.asarray(actions))
        # keypoint coords ([-1,1] over the frame) already ≈ the binder convention; a
        # small calibration would refine, omitted here for readability.
        return np.stack([kp[:, b], kp[:, p]], 1)


# ==============================================================================
# [5]  GEN2 FIELD COUPLING  — the non-entity mutable state as a RESIDUAL.
# ==============================================================================
# The bricks are NOT slots (too many, and slots tile space). Instead: take the conv
# feature map, MASK OUT the entity neighborhoods, and what's left (the "residual") is
# the dense non-entity scene. The ball slot reads a continuous 3x3 neighborhood of
# that residual; a present brick there produces a correction that REVERSES the ball.
#   STATUS: the bounce (environment->entity) is banked (present-bounce 0.88, beating
#   the hand-grid baseline). NOT done: the write-back (ball erases brick) and LEARNED
#   routing (which slot queries the field — currently pinned to the ball slot).
APERTURE = 2.0 / 20.0                          # one conv1 cell, in normalized coords
_OFF3 = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.float32)   # (9,2)


def residual_field(early, ent_norm, rad=0):
    """early (B,32,20,20) conv1; ent_norm (B,E,2) entity positions -> zero their
    neighborhoods. The remainder is the dense non-entity (brick) scene."""
    res = early.clone(); _, _, h, w = early.shape
    gx = ((ent_norm[..., 0] + 1) / 2 * (w - 1)).round().long().clamp(0, w - 1)
    gy = ((ent_norm[..., 1] + 1) / 2 * (h - 1)).round().long().clamp(0, h - 1)
    for bnum in range(res.shape[0]):
        for e in range(ent_norm.shape[1]):
            res[bnum, :, max(0, gy[bnum, e] - rad):gy[bnum, e] + rad + 1,
                          max(0, gx[bnum, e] - rad):gx[bnum, e] + rad + 1] = 0.0
    return res


def read_neighborhood(res, center, a=APERTURE):
    """Continuous 3x3 read of the residual around `center` (B,2) -> (B,9,32). The 3x3
    carries GEOMETRY (which side the brick is on) — a single point loses bounce
    direction, which was the bug the diagnostic found."""
    off = torch.from_numpy(_OFF3).to(res.device) * a
    grid = (center[:, None, :] + off[None])[:, :, None, :]
    return F.grid_sample(res, grid, align_corners=False, padding_mode="zeros")[..., 0].permute(0, 2, 1)


class GeomCoupling(nn.Module):
    """The small NEW trained part of GEN2 (everything else frozen). Reads the 3x3
    residual neighborhood at the ball and emits a zero-init correction injected into
    the ball slot -> the frozen predictor turns it into a bounce. `write` is the
    (still-open) entity->environment head."""
    def __init__(self, d, cres=32, npts=9):
        super().__init__()
        self.inj = nn.Sequential(nn.Linear(d + npts * cres, 128), nn.ReLU(), nn.Linear(128, d))
        self.write = nn.Sequential(nn.Linear(npts * cres, 64), nn.ReLU(), nn.Linear(64, 1))

    def correction(self, z_ball, read9):       # (B,d), (B,9,32) -> (B,d)
        return self.inj(torch.cat([z_ball, read9.reshape(read9.shape[0], -1)], -1))


# ==============================================================================
# [7]  RUNNABLE DEMO — load the real checkpoints, run one frame end-to-end.
# ==============================================================================
@torch.no_grad()
def main(episode="data/records/tracking-0.npz"):
    from jepa.data import load_records, _replay_single_frames
    from jepa.phaseb_rollout import fit_ball_readout
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {dev}\n")

    # --- load the model and pour the real trained weights into our readable classes ---
    m = EntityJEPA().to(dev)
    sd = torch.load("jepa/entity_jepa_phaseB1_motion.pt", map_location=dev)["model"]
    missing, unexpected = m.load_state_dict(sd, strict=False)   # binder/decoder = unexpected (training-only)
    m.eval()
    print(f"[load] EntityJEPA: loaded real weights (ignored {len(unexpected)} training-only tensors)")
    seedmod = TransporterSeed(dev)
    print("[load] TransporterSeed: pixels-only keypoint seed")
    gc = GeomCoupling(m.d).to(dev)
    gc.load_state_dict(torch.load("jepa/gen2_geom_coupling.pt", map_location=dev)["gc"]); gc.eval()
    print("[load] GeomCoupling: GEN2 residual-field coupling\n")

    # a position read-out so we can print 'the model sees the ball at (x,y)'
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 10), dev, 3)

    # --- grab a real observation (4-frame stack at an in-play tick) ---
    from breakout_sim.record import EpisodeRecord
    rec = EpisodeRecord.load(episode) if os.path.isfile(episode) else load_records(episode, 1)[0]
    f, s = _replay_single_frames(rec)                          # f: (T+1,84,84) uint8
    fr = f.astype(np.float32) / 255.0
    t = next(i for i in range(STACK * 3, len(s) - 4) if s[i]["launched"])
    obs = torch.from_numpy(fr[[t - 9, t - 6, t - 3, t]])[None].to(dev)     # (1,4,84,84)
    obs_prev = torch.from_numpy(fr[[t - 12, t - 9, t - 6, t - 3]])[None].to(dev)
    print(f"[1] PIXELS           obs {tuple(obs.shape)}  (4 stacked frames at tick {t})")

    # --- [1] encoder ---
    early, deep = m.cnn.forward_maps(obs)
    print(f"[1] CNN ENCODER      conv1 {tuple(early.shape)} (RF 8px, local)  conv3 {tuple(deep.shape)} (deep)")

    # --- [2] pixels-only seed ---
    seed_all = seedmod.seed_positions(fr, np.asarray(rec.actions))          # (T,2,2)
    pos = torch.from_numpy(seed_all[t].astype(np.float32))[None].to(dev)    # (1,2,2)
    pos_prev = torch.from_numpy(seed_all[t - 3].astype(np.float32))[None].to(dev)
    bx_s, by_s = (pos[0, 0, 0].item() + 1) / 2 * W, (pos[0, 0, 1].item() + 1) / 2 * H
    print(f"[2] ENTITY SEED      pixels-only Transporter -> positions {tuple(pos.shape)}")
    print(f"                     ball keypoint ≈ ({bx_s:5.1f},{by_s:5.1f})   true ball ({s[t]['ball']['x']:5.1f},{s[t]['ball']['y']:5.1f})")

    # --- [3] bind ---
    z = m.bind_cond(obs, pos)                                  # (1,5,32)
    z_prev = m.bind_cond(obs_prev, pos_prev)
    bx_d, by_d = Rball(z[:, BALL_SLOT].cpu().numpy())[0]
    print(f"[3] CONDITIONAL BIND slots z {tuple(z.shape)}  (slot0=ball, slot1=paddle, 2-4=static)")
    print(f"                     ball decoded FROM slot0 ≈ ({bx_d:5.1f},{by_d:5.1f})  → the latent is entity-centric")

    # --- [4] predict next state ---
    act = torch.zeros(1, dtype=torch.long, device=dev)         # NOOP
    z_next = m.predict(z_prev, z, act)                         # (1,5,32)
    bx_n, by_n = Rball(z_next[:, BALL_SLOT].cpu().numpy())[0]
    print(f"[4] PREDICTOR        next slots {tuple(z_next.shape)}  ball→({bx_n:5.1f},{by_n:5.1f})  (one step ahead)")

    # --- [5] field coupling (bounce) ---
    res = residual_field(early, pos, rad=0)                    # mask entities -> dense brick residual
    read9 = read_neighborhood(res, pos[:, BALL_SLOT])         # (1,9,32) 3x3 around the ball
    corr = gc.correction(z[:, BALL_SLOT], read9)              # bounce correction
    z_b = z.clone(); z_b[:, BALL_SLOT] = z_b[:, BALL_SLOT] + corr
    z_next_b = m.predict(z_prev, z_b, act)
    by_bounce = Rball(z_next_b[:, BALL_SLOT].cpu().numpy())[0][1]
    print(f"[5] FIELD COUPLING   residual {tuple(res.shape)} → 3x3 read {tuple(read9.shape)} → ball correction ‖{corr.norm().item():.2f}‖")
    print(f"                     predicted ball-y  no-field {by_n:5.1f}  vs  with-field {by_bounce:5.1f}  (Δ from the brick)")
    print("\ndone — every stage above ran on real weights + a real frame.")


if __name__ == "__main__":
    main()
