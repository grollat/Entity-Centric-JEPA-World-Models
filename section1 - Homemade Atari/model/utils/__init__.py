"""Shared functions for the model: device, M1 channels, soft-colour render, transporter primitives, pose read."""
from .device import get_device, covariance_loss
from .m1 import opponent, chan
from .transporter import spatial_softmax, gaussian_maps
from .moments import moments
from .softcolor import render_soft, GAME_HUES, color_at_luminance

__all__ = ["get_device", "covariance_loss", "opponent", "chan", "spatial_softmax", "gaussian_maps",
           "moments", "render_soft", "GAME_HUES", "color_at_luminance"]
