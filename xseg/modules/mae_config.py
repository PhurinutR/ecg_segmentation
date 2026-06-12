"""Hyperparameters for ECG MAE @ 500 Hz PTB-XL (reconstruction branch, paper-aligned where noted)."""

from __future__ import annotations

from dataclasses import dataclass

import preprocessor as pre


@dataclass
class MAEConfig:
    # Signal / patches: same **sample** patch length as paper (75); more patches for 500 Hz window
    num_leads: int = 12
    patch_size: int = pre.PATCH_SIZE
    num_patches: int = pre.NUM_PATCHES
    signal_length: int = pre.SIGNAL_LENGTH

    # STDM (paper Sec. 4.2)
    p_time: float = 0.5
    p_lead: float = 0.2
    num_visible_leads: int = 4  # k

    # Transformer (paper)
    d_model: int = 256
    n_heads: int = 4
    encoder_layers: int = 10
    decoder_layers: int = 10
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    # Optimization (defaults; training script may override)
    lr: float = 1.5e-4
    weight_decay: float = 0.01
    batch_size: int = 32
