"""
Entity-Centric JEPA — model components (spec §2-§3).

  pixels (B,4,84,84)
    -> CNN feature map (B,C,7,7)                       [§3.2  not the entity producer]
    -> Binder: Slot Attention -> set {e_1..e_K} (B,K,d) [§3.3  entities emerge HERE]
    -> action attached to slots                          [§3.4  effector binding]
    -> Relational predictor: self-attn over slots + MLP  [§3.5  the dynamics]
    -> predicted next slots (B,K,d)

Trained (watch) by aligning predicted next slots to the stop-grad binder of the
next frame, with VICReg variance/covariance on the online slots to prevent
collapse (§3.6). No pixel decoder — everything in latent space.

Design choices made here (spec §8 open decisions):
  * Binder = Slot Attention with **learned** initial slots (one per index), not
    random — this gives temporal slot-identity consistency, so predicted slot k
    aligns to target slot k without Hungarian matching (SAVi-style, §3.3 gotcha).
  * Action injection = broadcast a learned action embedding to every slot before
    the predictor; the relational attention learns to route it to the paddle
    slot. (Cleaner than hand-assigning the effector when slots are emergent.)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# CNN feature extractor (Nature-DQN stack). NOT the entity producer.
# ---------------------------------------------------------------------------
class CNNEncoder(nn.Module):
    def __init__(self, in_frames: int = 4, feat_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_frames, 32, 8, stride=4), nn.ReLU(),  # 84 -> 20
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),         # 20 -> 9
            nn.Conv2d(64, feat_dim, 3, stride=1), nn.ReLU(),   # 9  -> 7
        )
        self.feat_dim = feat_dim
        self.grid = 7

    def forward(self, x):                       # (B,4,84,84)
        h = self.conv(x)                        # (B,C,7,7)
        B, C, H, W = h.shape
        return h.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, N=49, C)

    def forward_maps(self, x):
        """Return (early, deep) maps for position-indexed binding.
        early = post-conv1: (B,32,20,20), receptive field 8px (< the 37px
        inter-entity spacing -> entities separable). deep = post-conv3:
        (B,64,7,7), content (RF 36px)."""
        h1 = self.conv[0:2](x)                  # conv1 + relu -> (B,32,20,20)
        h2 = self.conv[2:4](h1)                 # conv2 + relu
        h3 = self.conv[4:6](h2)                 # conv3 + relu -> (B,64,7,7)
        return h1, h3


def _build_pos_emb(grid: int, dim: int) -> torch.Tensor:
    """Fixed 2D coordinate features (4 channels) -> projected later."""
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, grid),
                            torch.linspace(-1, 1, grid), indexing="ij")
    pos = torch.stack([xs, ys, -xs, -ys], dim=-1).reshape(grid * grid, 4)
    return pos  # (N,4)


# ---------------------------------------------------------------------------
# Binder: Slot Attention (Locatello 2020) with learned initial slots.
# ---------------------------------------------------------------------------
class SlotAttention(nn.Module):
    def __init__(self, num_slots: int, dim: int, feat_dim: int,
                 iters: int = 3, hidden: int = 128, grid: int = 7):
        super().__init__()
        self.K = num_slots
        self.d = dim
        self.iters = iters
        self.scale = dim ** -0.5

        # Learned per-index initial slots -> temporal consistency (slot k = same entity).
        self.slots_init = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)

        # Input projection: feature + positional embedding.
        pos4 = _build_pos_emb(grid, dim)
        self.register_buffer("pos", pos4)
        self.register_buffer("grid_coords", pos4[:, :2].clone())   # (N,2) cell coords in [-1,1]
        self.in_proj = nn.Linear(feat_dim, dim)
        self.pos_proj = nn.Linear(4, dim)
        self.norm_in = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                nn.Linear(hidden, dim))

    def forward(self, feats, init_slots=None, slot_pos=None, tau=None):  # feats: (B,N,feat_dim)
        B, N, _ = feats.shape
        inp = self.in_proj(feats) + self.pos_proj(self.pos)[None]
        inp = self.norm_in(inp)
        k = self.to_k(inp)
        v = self.to_v(inp)

        # init_slots (B,K,d): conditional seeding (SAVi conditional mode). When
        # given, the slot QUERIES are input-dependent (seeded from entity
        # positions) — which breaks the constant-attention collapse that
        # variance regularization can't escape (gradient-dead at the fixed point).
        slots = (init_slots if init_slots is not None
                 else self.slots_init.expand(B, -1, -1)).contiguous()
        # Locality knob tau (with per-slot positions slot_pos (B,K,2)): a Gaussian
        # spatial prior on the attention so each slot reads features NEAR its
        # position. tau->0 = hard local read (one slot per object, no smearing);
        # moderate tau = soft Gaussian local; tau->inf = the global corrector that
        # smeared. The whole B1->B2->C scaffold relaxation is sweeping this dial.
        spatial_bias = None
        if slot_pos is not None and tau is not None:
            d2 = ((slot_pos[:, :, None, :] - self.grid_coords[None, None, :, :]) ** 2).sum(-1)
            spatial_bias = -d2 / (2 * tau * tau)             # (B,K,N)
        attn = None
        for _ in range(self.iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))            # (B,K,d)
            dots = torch.einsum("bkd,bnd->bkn", q, k) * self.scale
            if spatial_bias is not None:
                dots = dots + spatial_bias
            attn = dots.softmax(dim=1)                       # SOFTMAX OVER SLOTS = competition
            attn = attn + 1e-8
            attn_w = attn / attn.sum(dim=-1, keepdim=True)    # weighted mean over inputs
            updates = torch.einsum("bkn,bnd->bkd", attn_w, v)
            slots = self.gru(updates.reshape(-1, self.d),
                             slots_prev.reshape(-1, self.d)).reshape(B, self.K, self.d)
            slots = slots + self.ff(self.norm_pre_ff(slots))
        return slots, attn                                   # (B,K,d), (B,K,N)


# ---------------------------------------------------------------------------
# Conditional slot initializer (SAVi conditional mode) — TRAINING SCAFFOLD.
# Seeds the dynamic slots (ball, paddle) from the sim's TRUE positions so each
# slot's query is input-dependent by construction. Static slots (bricks,
# boundary, spare) are learned. Removed in Phase C (the emergence test).
# True positions are a scaffold/eval signal, never a model OBSERVATION.
# ---------------------------------------------------------------------------
class ConditionalInit(nn.Module):
    def __init__(self, num_slots: int, dim: int, n_dynamic: int = 2):
        super().__init__()
        self.K = num_slots
        self.n_dynamic = n_dynamic
        self.coord_mlp = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.type_emb = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        # learned positions for the static slots (bricks/boundary/spare) so they
        # also read locally — every slot has a position for the spatial prior.
        self.static_pos = nn.Parameter(torch.randn(num_slots - n_dynamic, 2) * 0.3)

    def forward(self, positions):           # positions: (B, n_dynamic, 2) in [-1,1]
        B = positions.shape[0]
        dyn = self.coord_mlp(positions) + self.type_emb[:self.n_dynamic][None]  # (B,n_dyn,d)
        static = self.type_emb[self.n_dynamic:][None].expand(B, -1, -1)         # (B,K-n_dyn,d)
        seed = torch.cat([dyn, static], dim=1)                                   # (B,K,d)
        static_p = self.static_pos[None].expand(B, -1, -1)                       # (B,K-n_dyn,2)
        slot_pos = torch.cat([positions, static_p.clamp(-1, 1)], dim=1)          # (B,K,2)
        return seed, slot_pos


# ---------------------------------------------------------------------------
# Relational dynamics predictor: self-attention over slots + per-slot MLP.
# ---------------------------------------------------------------------------
class RelationalLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_hidden: int = 128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_hidden), nn.ReLU(),
                                 nn.Linear(mlp_hidden, dim))

    def forward(self, slots, need_weights=False, key_padding_mask=None):
        h = self.norm1(slots)
        a, w = self.attn(h, h, h, need_weights=need_weights,
                         average_attn_weights=False, key_padding_mask=key_padding_mask)
        slots = slots + a
        slots = slots + self.mlp(self.norm2(slots))
        return slots, w


class VelocitySeed(nn.Module):
    """Initialize the explicit velocity state from the (scaffold) tracked velocity
    of the dynamic entities — NOT from slot-differencing, which would reintroduce
    the differentiation noise at the seed. Static slots seed to ~0 velocity."""
    def __init__(self, num_slots: int, dim: int, n_dynamic: int = 2):
        super().__init__()
        self.n_dynamic = num_slots if n_dynamic > num_slots else n_dynamic
        self.vel_mlp = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim))
        # zero-init output: v0=0 at init (x stays put — stable against the tiny slot
        # increment scale); the re-grounding term then trains vel_mlp to map the
        # tracked 2D velocity onto the encoder-slot velocity scale.
        nn.init.zeros_(self.vel_mlp[-1].weight); nn.init.zeros_(self.vel_mlp[-1].bias)
        self.static_v = nn.Parameter(torch.zeros(num_slots - n_dynamic, dim))

    def forward(self, vseed):                  # vseed: (B, n_dynamic, 2)
        B = vseed.shape[0]
        dyn = self.vel_mlp(vseed)              # (B, n_dyn, d)
        static = self.static_v[None].expand(B, -1, -1)
        return torch.cat([dyn, static], dim=1)


class SecondOrderPredictor(nn.Module):
    """Carry velocity as EXPLICIT slot state and integrate, instead of re-reading
    velocity from the slot difference each step (which amplifies noise: predicted
    slots stay on-manifold but their *difference* — the velocity — rots, measured
    0.98->0.53). Relational net predicts ACCELERATION Δv from [x ‖ v]; integrate
    v<-v+Δv, x<-x+v. The bounce reflection now acts on the carried v via Δv."""
    def __init__(self, dim: int, num_actions: int = 4, heads: int = 4, layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(2 * dim, dim)         # [x ‖ v] -> dim
        self.act_emb = nn.Embedding(num_actions, dim)
        self.layers = nn.ModuleList([RelationalLayer(dim, heads) for _ in range(layers)])
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)  # Δv≈0 at init

    def forward(self, x, v, action, effector_slot=None):
        h = self.in_proj(torch.cat([x, v], dim=-1))
        a = self.act_emb(action)
        if effector_slot is None:
            h = h + a[:, None, :]
        else:
            add = torch.zeros_like(h); add[:, effector_slot] = a; h = h + add
        for layer in self.layers:
            h, _ = layer(h)
        return self.out_proj(h)                         # acceleration Δv


class RelationalPredictor(nn.Module):
    """Predict next slots from a WINDOW of `window` past slot-sets (>=2 so that
    velocity — which lives in the slot *difference* — is accessible to the
    predictor; a 1-step window makes identity-prediction optimal and invites
    temporal laziness). window=1 reduces to the original single-step predictor.
    """
    def __init__(self, dim: int, num_actions: int = 4, heads: int = 4,
                 layers: int = 2, window: int = 1, cv_baseline: bool = False):
        super().__init__()
        self.window = window
        # CV-baseline (build-8): hard-bake constant-velocity into the predictor — return cv + residual where
        # cv = z_t − z_{t-1}, residual = the network output (zero-init ⇒ starts at CV). The predictor then only
        # has to learn the DEVIATION from CV, so smooth frames are free (target residual≈0) and the action-onset
        # weighting can be aggressive without harming them. Orientation stays IN the slot (relational) ⇒ the MHSA
        # can express self-caused (action) AND world-caused (contact/torque) rotation without an "action-only"
        # assumption. Off by default ⇒ existing models/checkpoints bit-identical (phase-1 safe).
        self.cv_baseline = bool(cv_baseline and window > 1)
        self.act_emb = nn.Embedding(num_actions, dim)
        self.in_proj = nn.Linear(dim * window, dim) if window > 1 else None
        self.layers = nn.ModuleList([RelationalLayer(dim, heads) for _ in range(layers)])
        # Zero-init output projection: predictor starts at 0 so a RESIDUAL wrapper
        # (zhat = z_cur + predictor) begins at identity — keeps whitened align O(1)
        # at init instead of exploding when the increment scale is tiny.
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)

    def forward(self, slots, action, return_attn=False, effector_slot=None, route=None, present=None):
        # slots: (B,K,d) for window==1, else (B,window,K,d).
        # present (B,K) in {0,1}: variable-count mask (build-10). Absent slots can't be attended to
        # (key-padding mask) and get a ZEROED increment (they stay at their e_∅ value). None ⇒ identity path
        # (phase-1 bit-identical). Combat always has ≥1 present slot, so no fully-masked attention row.
        kpm = None
        if present is not None:
            m = present < 0.5                                # (B,K) True = absent → masked key
            kpm = m if bool(m.any()) else None
        if self.window > 1:
            B, W, K, d = slots.shape
            x = slots.permute(0, 2, 1, 3).reshape(B, K, W * d)   # concat window per slot
            h = self.in_proj(x)
        else:
            h = slots
        a = self.act_emb(action)                        # (B,d)
        if route is not None:
            # SOFT belief-routing: inject the action into each slot in proportion to P(slot=player)
            # (efference copy by belief). One-hot route ≡ effector_slot (strict generalization); a flat route
            # at a crossing spreads the action ⇒ bounded mis-routing. The ONLY perm-symmetry-breaking term.
            h = h + route[..., None] * a[:, None, :]     # (B,K,1)*(B,1,d)
        elif effector_slot is None:
            h = h + a[:, None, :]                        # broadcast (unassigned slots)
        else:
            # action attaches to the EFFECTOR (paddle) slot only — coordination
            # with other entities emerges via the relational attention.
            add = torch.zeros_like(h); add[:, effector_slot] = a
            h = h + add
        attns = []
        for layer in self.layers:
            h, w = layer(h, need_weights=return_attn, key_padding_mask=kpm)
            if return_attn:
                attns.append(w)
        h = self.out_proj(h)
        if self.cv_baseline:                                 # return cv + residual (build-8); residual=h (zero-init)
            h = (slots[:, -1] - slots[:, -2]) + h            # cv = z_t − z_{t-1}
        if present is not None:                              # absent slots get a zero increment ⇒ stay inert (e_∅)
            h = h * present[..., None]
        return (h, attns) if return_attn else h


# ---------------------------------------------------------------------------
# Spatial-broadcast decoder (Slot Attention, Locatello 2020) — TRAINING ONLY.
# Each slot is broadcast over the full 84x84 grid + coords, decoded to its own
# image + alpha; alpha is softmaxed over slots and the slots are composited.
# Reconstructs the FULL 4-frame stack (out_ch = in_frames) so a slot must encode
# where the ball was across all four frames -> velocity is forced into the slot.
# Dropped at deployment, so the dynamics/policy stay purely latent (thesis holds).
# ---------------------------------------------------------------------------
class SpatialBroadcastDecoder(nn.Module):
    def __init__(self, d_slot: int, out_ch: int = 4, hidden: int = 48, size: int = 84):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, size),
                                torch.linspace(-1, 1, size), indexing="ij")
        self.register_buffer("grid", torch.stack([xs, ys], 0)[None])  # (1,2,H,W)
        self.size = size
        self.out_ch = out_ch
        self.net = nn.Sequential(
            nn.Conv2d(d_slot + 2, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden, out_ch + 1, 1),
        )

    def forward(self, slots):                     # slots (B,K,d)
        B, K, d = slots.shape
        s = slots.reshape(B * K, d, 1, 1).expand(-1, -1, self.size, self.size)
        g = self.grid.expand(B * K, -1, -1, -1)
        out = self.net(torch.cat([s, g], 1))      # (B*K, out_ch+1, H, W)
        out = out.reshape(B, K, self.out_ch + 1, self.size, self.size)
        rec, alpha = out[:, :, :self.out_ch], out[:, :, self.out_ch:]
        masks = torch.softmax(alpha, dim=1)       # compete over slots per pixel
        recon = (rec * masks).sum(1)              # (B, out_ch, H, W)
        return recon, masks                       # masks (B,K,1,H,W)


def motion_weighted_recon_loss(recon, target, motion_weight: float = 20.0, eps=1e-6):
    """Weighted MSE over the 4-stack, upweighting pixels that CHANGE across the
    stack. The ball is the thing that moves, so this stops the static brick wall
    from dominating and forces a slot onto the ball."""
    diff = (target[:, 1:] - target[:, :-1]).abs().sum(1, keepdim=True)  # (B,1,H,W)
    m = diff / (diff.amax(dim=(2, 3), keepdim=True) + eps)               # per-image norm
    w = 1.0 + motion_weight * m
    err = (recon - target) ** 2
    return (w * err).sum() / w.expand_as(err).sum()


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class EntityJEPA(nn.Module):
    def __init__(self, num_slots: int = 5, d_slot: int = 32, num_actions: int = 4,
                 slot_iters: int = 3, heads: int = 4, pred_layers: int = 2,
                 in_frames: int = 4, use_decoder: bool = False, pred_window: int = 1,
                 conditional: bool = False, n_dynamic: int = 2, locality_tau: float = 0.15,
                 motion_content: bool = False, second_order: bool = False,
                 direct_velocity: bool = False, ori_head: bool = False, cv_baseline: bool = False,
                 ori_subchannel: bool = False, variable_count: bool = False):
        super().__init__()
        self.K = num_slots
        self.d = d_slot
        self.pred_window = pred_window
        self.locality_tau = locality_tau    # spatial-prior width (B1 hard ~0.15 -> C global)
        self.second_order = second_order
        self.n_dynamic = n_dynamic
        self.cnn = CNNEncoder(in_frames, feat_dim=64)
        self.binder = SlotAttention(num_slots, d_slot, feat_dim=64,
                                    iters=slot_iters, grid=self.cnn.grid)
        self.predictor = RelationalPredictor(d_slot, num_actions, heads, pred_layers,
                                             window=pred_window, cv_baseline=cv_baseline)
        if second_order:
            self.so_predictor = SecondOrderPredictor(d_slot, num_actions, heads, pred_layers)
            self.vel_seed = VelocitySeed(num_slots, d_slot, n_dynamic)
        # G0: linear head making the predicted INCREMENT velocity-readable — supervised
        # against the blob-track 2D velocity (dense target). Velocity stops being a
        # fragile difference of nearly-equal slots; it's a directly-supervised output.
        self.direct_velocity = direct_velocity
        if direct_velocity:
            self.vel_head = nn.Linear(d_slot, 2)
        # Training-only reconstruction head (not used by bind/forward/probe).
        self.decoder = SpatialBroadcastDecoder(d_slot, out_ch=in_frames) if use_decoder else None
        # Phase-B conditional-slot scaffold (training only).
        self.cond_init = ConditionalInit(num_slots, d_slot, n_dynamic) if conditional else None
        # Position-indexed binder. Default: conv1 (local, RF 8px) + conv3 (deep).
        # motion_content: richer per-frame velocity via a 3x3 conv1 PATCH (shape/
        # extent) ‖ a 3x3 patch of a motion conv on frame-diffs (velocity) — both
        # conv1-local (RF 8) so specialization stays clean, dropping the deep conv3
        # read that caused the off-diagonal creep. Keeps ball-slot velocity sharp
        # under autoregression (the measured limiter).
        self.motion_content = conditional and motion_content
        if self.motion_content:
            self.motion_conv = nn.Sequential(nn.Conv2d(in_frames - 1, 16, 8, stride=4), nn.ReLU())
            self.slot_proj = nn.Sequential(nn.Linear(9 * 32 + 9 * 16, d_slot), nn.ReLU(),
                                           nn.Linear(d_slot, d_slot))
        elif conditional:
            self.slot_proj = nn.Sequential(nn.Linear(32 + 64, d_slot), nn.ReLU(),
                                           nn.Linear(d_slot, d_slot))
        # POSE-AWARE state (build-4): an optional per-slot orientation tensor o=[m20-m02, 2*m11] (∝
        # [cos2θ,sin2θ]·anisotropy, read from foveated motion-masked pixels) is mapped into the slot and ADDED.
        # Only used when bind_cond gets ori≠None (Combat); absent for axis-aligned games (ori=None ⇒ path
        # unchanged, base model loads via strict=False — never called). Game-general (generic moment tensor).
        if conditional:
            self.ori_mlp = nn.Sequential(nn.Linear(2, d_slot), nn.ReLU(), nn.Linear(d_slot, d_slot))
        # DEDICATED orientation SUB-CHANNEL (build-9): instead of ADDING ori_mlp(o) (entangled across all d dims —
        # which forced Δo to be read by differencing a noisy slot→o readout, build-8's low-SNR failure), reserve
        # the LAST 2 slot dims as the orientation channel = the o-tensor itself. The head OWNS these dims (writes
        # the integrated o each step); the relational predictor READS them (so it can couple heading→position) but
        # does NOT write them (masked in the train/rollout loop). Orientation is then read DIRECTLY (no readout).
        # Off by default ⇒ existing models bit-identical; uses ori_mlp path when False.
        self.ori_subchannel = bool(ori_subchannel and conditional)
        # VARIABLE-COUNT (build-10): a learned EMPTY-slot embedding e_∅. The MOT supplies a present mask; absent
        # slots are set to e_∅ (a known constant, not stale binder output) and masked in attention + losses. Off by
        # default ⇒ no new param ⇒ existing checkpoints bit-identical (phase-1 safe).
        self.empty_emb = nn.Parameter(torch.randn(d_slot) * 0.02) if variable_count else None
        # (build-11 presence_head REMOVED 2026-06-21: a bolted-on MLP(slot) existence classifier was strictly
        # dominated by reading presence from the decoder's competitive softmax masks — slot disappearance is a
        # RESULT of the slot-attention competition, not a separate head. See jepa-methodological-lessons.)
        # DIRECT orientation-increment head (build-7): a β-sweep proved a single onset-weighted predictor loss
        # cannot serve smooth Δo-extrapolation AND action-driven turn ONSETS at once (no β beats CV on both, on
        # 0/4 seed bands). So decouple: the relational predictor keeps smooth extrapolation; this head predicts
        # Δo directly from [o_cur ‖ action_emb]. Since o = NORM_A·[cos2θ,sin2θ], a heading change δθ rotates o by
        # 2δθ ⇒ Δo = (R(2δθ)−I)·o_cur, an ACTION-conditioned linear map on o_cur — exactly what's hard to read
        # from near-zero pre-onset dynamics but trivial from the action. Off by default (ori_head=False) so every
        # existing model/checkpoint is structurally identical (phase-1 bit-identical regression safe); only the
        # build-7 combat variant opts in. Game-general: no-orientation games have o≈0 ⇒ zero-init head emits ~0.
        self.has_ori_head = bool(ori_head and conditional)
        if self.has_ori_head:
            self.ori_act_emb = nn.Embedding(num_actions, d_slot)
            # input = [o_cur(2) ‖ Δo_prev(2)=CV term ‖ route-gated action_emb(d)]; output = RESIDUAL on top of CV.
            # Zero-init ⇒ starts at Δo = CV (identity-velocity): smooth rotation is free, the head only has to LEARN
            # the action-driven CORRECTION that CV cannot make at a turn onset (where Δo_prev≈0 / points wrong).
            self.ori_predictor = nn.Sequential(nn.Linear(d_slot + 4, d_slot), nn.ReLU(), nn.Linear(d_slot, 2))
            nn.init.zeros_(self.ori_predictor[-1].weight); nn.init.zeros_(self.ori_predictor[-1].bias)  # start at residual=0

    def bind(self, obs, return_attn=False):
        feats = self.cnn(obs)
        slots, attn = self.binder(feats)
        return (slots, attn) if return_attn else slots

    @staticmethod
    def _sample_at(fmap, pos):
        """Bilinear-sample fmap (B,C,H,W) at pos (B,K,2) in [-1,1] -> (B,K,C).
        pos are detached coordinate ADDRESSES (not parameters)."""
        grid = pos[:, :, None, :]                       # (B,K,1,2) (x,y)
        out = F.grid_sample(fmap, grid, mode="bilinear", align_corners=True)
        return out.squeeze(-1).permute(0, 2, 1)         # (B,K,C)

    @staticmethod
    def _sample_patch(fmap, pos, delta=0.1):
        """Sample a 3x3 patch of fmap around each slot position -> (B,K,9*C)."""
        offs = torch.tensor([[dx, dy] for dy in (-delta, 0.0, delta)
                             for dx in (-delta, 0.0, delta)], device=pos.device)  # (9,2)
        grid = pos[:, :, None, :] + offs[None, None, :, :]      # (B,K,9,2)
        out = F.grid_sample(fmap, grid, mode="bilinear", align_corners=True)  # (B,C,K,9)
        B, C, K, P = out.shape
        return out.permute(0, 2, 3, 1).reshape(B, K, P * C)    # (B,K,9*C)

    def bind_cond(self, obs, positions, ori=None, return_attn=False, present=None):
        """Position-indexed conditional bind: each slot reads features sampled AT
        its seeded position, plus the seed. No cross-attention -> no smearing.
        ori (B, n_dynamic, 2): optional pixel-read orientation tensor injected into the slot state."""
        seed, slot_pos = self.cond_init(positions)
        if self.motion_content:
            early, _ = self.cnn.forward_maps(obs)               # conv1 (B,32,20,20)
            motion = self.motion_conv(obs[:, 1:] - obs[:, :-1])  # frame-diff motion (B,16,20,20)
            patch = self._sample_patch(early, slot_pos)        # (B,K,9*32) shape/extent
            mot = self._sample_patch(motion, slot_pos)         # (B,K,9*16) velocity
            out = seed + self.slot_proj(torch.cat([patch, mot], -1))
        else:
            early, deep = self.cnn.forward_maps(obs)
            shallow = self._sample_at(early, slot_pos)
            content = self._sample_at(deep, slot_pos)
            out = seed + self.slot_proj(torch.cat([shallow, content], -1))
        if ori is not None:                                    # pose into the slot STATE (build-4)
            B = ori.shape[0]
            if self.ori_subchannel:                            # build-9: write o into the reserved last-2 dims
                out = self.write_ori(out, ori)
            else:
                opad = torch.cat([ori, ori.new_zeros(B, self.K - self.n_dynamic, ori.shape[-1])], dim=1)  # (B,K,2)
                out = out + self.ori_mlp(opad)
        if present is not None and self.empty_emb is not None:    # absent slots → learned e_∅ (build-10)
            out = torch.where(present[..., None] > 0.5, out, self.empty_emb.to(out.dtype))
        return (out, None) if return_attn else out

    def write_ori(self, slots, ori):
        """build-9 sub-channel: REPLACE the last dd dims of the first n_dynamic slots with the o-tensor `ori`
        (B,n_dynamic,dd), differentiably (no in-place). The head owns these dims; everything else is untouched."""
        dd = ori.shape[-1]; nd = self.n_dynamic
        mask = slots.new_ones(slots.shape); mask[:, :nd, -dd:] = 0.0          # zero the channel on dynamic slots
        opad = slots.new_zeros(slots.shape); opad[:, :nd, -dd:] = ori         # set it to ori
        return slots * mask + opad

    def read_ori(self, slots):
        """read the orientation sub-channel directly (build-9): the last n_dynamic·dd dims ARE the o-tensors."""
        return slots[:, :self.n_dynamic, -2:]

    def predict_ori(self, ori_cur, action, route=None, do_prev=None):
        """Predicted orientation INCREMENT Δo (B,K,2) = CV(Δo_prev) + action-driven RESIDUAL — the build-7 head.
        ori_cur (B,K,2): pixel-read orientation tensor at t (NOT decoded from slots → stays pixels-only, so it
        generalizes to live capture). do_prev (B,K,2): the previous pixel Δo (the constant-velocity term); None⇒0.
        action (B,). route (B,K): P(slot=player); gates the action so only the effector slot gets an action-driven
        turn (other slots see a zero action ⇒ residual≈0 ⇒ they fall back to CV — the honest baseline, since we
        cannot predict the opponent's own rotation from OUR action). Returns Δo to add to o_cur."""
        K = route.shape[1] if route is not None else ori_cur.shape[1]

        def _padK(x):
            return x if x.shape[1] >= K else torch.cat([x, x.new_zeros(x.shape[0], K - x.shape[1], x.shape[-1])], dim=1)
        ori_cur = _padK(ori_cur)                                           # pad n_dynamic→K (non-dynamic slots: o=0)
        dop = _padK(do_prev) if do_prev is not None else ori_cur.new_zeros(ori_cur.shape)   # CV term (B,K,2)
        a = self.ori_act_emb(action)                                       # (B,d)
        if route is not None:
            ag = route[..., None] * a[:, None, :]                          # (B,K,d) action → player slot
        else:
            ag = a[:, None, :].expand(-1, K, -1)                           # (B,K,d)
        resid = self.ori_predictor(torch.cat([ori_cur, dop, ag], dim=-1))  # (B,K,2) action-driven correction
        return dop + resid                                                 # CV + residual

    def forward(self, obs, action):
        slots = self.bind(obs)                 # online slots z_t (B,K,d)
        pred = self.predictor(slots, action)   # predicted next slots
        return slots, pred

    def roll(self, seed_x, actions, K, vseed=None, effector_slot=None, return_v=False):
        """Unified rollout returning the predicted x-sequence (K+1 slot-sets incl.
        the seed). second_order: carry explicit velocity (seed from vseed), integrate
        v<-v+Δv, x<-x+v. first_order: residual windowed predictor. `seed_x` is a list
        of encoder slot-sets (1 for second-order, pred_window for first-order)."""
        if self.second_order:
            x = seed_x[-1]
            v = self.vel_seed(vseed)
            out = [x]; vs = [v]
            for i in range(K):
                a = actions[i] if torch.is_tensor(actions[i]) else torch.as_tensor(actions[i])
                v = v + self.so_predictor(x, v, a, effector_slot=effector_slot)
                x = x + v
                out.append(x); vs.append(v)
            return (out, vs) if return_v else out
        # first-order residual windowed
        win = self.pred_window
        wl = list(seed_x); out = list(seed_x)
        for i in range(K - win + 1):
            zhat = wl[-1] + self.predictor(torch.stack(wl, 1), actions[win - 1 + i],
                                           effector_slot=effector_slot)
            out.append(zhat); wl = wl[1:] + [zhat]
        return (out, None) if return_v else out


# ---------------------------------------------------------------------------
# VICReg losses (§3.6) — applied per slot (flatten to (B*K, d)).
# ---------------------------------------------------------------------------
def variance_loss(z, gamma=1.0, eps=1e-4):
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.mean(F.relu(gamma - std))


def covariance_loss(z):
    n, d = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / d


def variance_loss_per_slot(z, gamma=1.0, eps=1e-4):
    """Anti-collapse that pooling can't fool. z: (B,K,d). Enforce that each
    (slot, dim) varies ACROSS THE BATCH — i.e. each slot's state actually
    responds to the input — instead of pooling (B*K,d), where fixed between-slot
    offsets satisfy the variance term while every slot is input-constant."""
    std = torch.sqrt(z.var(dim=0) + eps)          # (K,d) std over the batch
    return torch.mean(F.relu(gamma - std))


def within_slot_std(z):
    """Honest collapse metric: mean per-(slot,dim) std over the batch (NOT pooled,
    which between-slot offsets inflate). z: (B,K,d)."""
    return z.std(dim=0).mean().item()


def _standardize(x, eps=1e-3):
    # eps floors the std so a (near-)collapsed signal doesn't produce an exploding
    # / undefined normalization — keeps a live gradient exactly where it's needed.
    return (x - x.mean()) / (x.std() + eps)


def rate_loss(s, phi, eps=1e-3):
    """L_rate: latent-change magnitude tracks scene-motion-rate. s,phi: (N,).
    = 2(1 - corr(s,phi)) up to (floored) standardization."""
    return ((_standardize(s, eps) - _standardize(phi, eps)) ** 2).mean()


def per_dim_corr(a, b, eps=1e-5):
    """Per-dimension Pearson correlation between paired (N,D) tensors -> (D,)."""
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    num = (a * b).mean(0)
    den = a.std(0) * b.std(0) + eps
    return num / den


def auto_loss(dz_t, dz_t1, rho_target):
    """L_auto (spec A.2): per-dim lag-1 autocorr of latent increments must be at
    least as persistent as the real motion (rho_target). Anti-noise: stops the
    latent from satisfying L_rate with white jitter instead of smooth motion."""
    a_j = per_dim_corr(dz_t, dz_t1)
    return F.relu(rho_target - a_j).mean(), a_j.mean().item()


def jepa_loss(pred_slots, target_slots, online_slots,
              lam_inv=25.0, lam_var=25.0, lam_cov=1.0, gamma=1.0):
    """pred vs stop-grad target (alignment) + VICReg on online slots."""
    inv = F.mse_loss(pred_slots, target_slots.detach())   # stop-grad on target branch
    z = online_slots.reshape(-1, online_slots.shape[-1])  # (B*K, d)
    var = variance_loss(z, gamma)
    cov = covariance_loss(z)
    total = lam_inv * inv + lam_var * var + lam_cov * cov
    emb_std = z.detach().std(dim=0).mean().item()
    return total, {"inv": inv.item(), "var": var.item(), "cov": cov.item(),
                   "emb_std": emb_std, "loss": total.item()}
