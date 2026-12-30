"""Utilitaires partagés des réimplémentations."""
import torch.nn as nn
import torch.nn.functional as F

def conv(i, o, k=3, d=1, bias=True):
    return nn.Conv2d(i, o, k, padding=d*(k//2), dilation=d, bias=bias)

def validate_input(y, channels):
    if y.ndim != 4 or y.shape[1] != channels or min(y.shape) < 1:
        raise ValueError(f"Entrée attendue : (N, {channels}, H, W), dimensions positives")
    if not y.is_floating_point():
        raise TypeError("Utiliser un tenseur flottant, image normalisée")

def pad_input(y, multiple, minimum=None):
    """Adaptation commune : réflexion, ou réplication si image trop petite."""
    h, w = y.shape[-2:]
    minimum = minimum or multiple
    ph = max(minimum, ((h + multiple - 1)//multiple)*multiple) - h
    pw = max(minimum, ((w + multiple - 1)//multiple)*multiple) - w
    if not (ph or pw):
        return y
    mode = "reflect" if ph < h and pw < w else "replicate"
    return F.pad(y, (0, pw, 0, ph), mode=mode)
