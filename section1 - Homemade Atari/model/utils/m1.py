"""
M1 — colour opponency (the missing parvo half). RGB → opponent channels
  L  (luminance)      = 0.2126R + 0.7152G + 0.0722B          → MAGNO / motion channel (colour-BLIND, by design)
  RG (red-green)      = R − G
  BY (blue-yellow)    = B − (R+G)/2                            → PARVO / appearance + the `e` embedding
(a fixed efficient-coding / Buchsbaum-Gottschalk opponent basis — the decorrelating axes of natural colour;
optional learned residual later). The biological routing is the whole point: magno reads LUMINANCE ONLY, so an
isoluminant (pure-chroma) object is invisible to motion but visible to the chromatic channel.
"""
from __future__ import annotations
import numpy as np

W709 = np.array([0.2126, 0.7152, 0.0722], np.float32)


def opponent(rgb):
    """RGB uint8 (...,3) → stacked opponent channels (...,3) = [L, RG, BY], float32. L in [0,255]; RG,BY centred.
    rgb : array (...,3) uint8/float — RGB image(s); last axis is the R,G,B triple, any leading batch/spatial dims.
    returns : array (...,3) float32 — [L (Rec.709 luminance), RG = R−G, BY = B−(R+G)/2] stacked on the last axis."""
    f = np.asarray(rgb, np.float32)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    L = R * W709[0] + G * W709[1] + B * W709[2]
    RG = R - G
    BY = B - 0.5 * (R + G)
    return np.stack([L, RG, BY], -1)


def magno(frames):
    """MAGNO motion channel: temporal frame-difference on LUMINANCE only. frames RGB (T,H,W,3) → (T-1,H,W) |ΔL|.
    frames : array (T,H,W,3) uint8/float — T consecutive RGB frames of a clip (time along axis 0).
    returns : array (T-1,H,W) float — absolute luminance difference between adjacent frames |L_t − L_{t-1}|."""
    L = opponent(frames)[..., 0]
    return np.abs(np.diff(L, axis=0))


def parvo(frames):
    """PARVO appearance channel: chromatic magnitude (sqrt(RG²+BY²)) per frame. frames RGB (T,H,W,3) → (T,H,W).
    Spatial (form survives at isoluminance), NOT temporal — colour is a sustained/appearance cue.
    frames : array (T,H,W,3) uint8/float — T RGB frames (time on axis 0); each processed independently, no diff.
    returns : array (T,H,W) float — per-pixel chroma magnitude √(RG²+BY²) of the opponent channels."""
    opp = opponent(frames)
    return np.sqrt(opp[..., 1] ** 2 + opp[..., 2] ** 2)


def parvo_chroma_motion(frames):
    """chromatic temporal change — a moving isoluminant object DOES change the local chroma as it translates;
    used to confirm the object IS detectable by the chromatic pathway when magno is blind. (T-1,H,W).
    frames : array (T,H,W,3) uint8/float — T consecutive RGB frames (time on axis 0).
    returns : array (T-1,H,W) float — L2 norm of the frame-to-frame change in the (RG,BY) chroma pair."""
    opp = opponent(frames)
    return np.linalg.norm(np.diff(opp[..., 1:], axis=0), axis=-1)


def chan(rgb, Lprev):
    """RGB (84,84,3) → (4,84,84) [L, RG, BY, motion] normalized ~[0,1]; also returns this frame's raw L.
    The single M1 builder shared by the proposer input, the world-model binder input, and the perceived seed —
    so those views can never drift apart. rgb: soft-colour render (uint8). Lprev: previous frame's raw luminance
    (0-255) or None (⇒ zero motion channel). returns (ch float32 (4,84,84), L (84,84) raw luminance)."""
    opp = opponent(rgb); L = opp[..., 0]
    motion = np.abs(L - Lprev) if Lprev is not None else np.zeros_like(L)
    ch = np.stack([L / 255.0, (opp[..., 1] + 128) / 256.0, (opp[..., 2] + 128) / 256.0, np.clip(motion / 128.0, 0, 1)])
    return ch.astype(np.float32), L
