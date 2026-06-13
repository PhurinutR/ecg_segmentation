"""Visibility-restricted encoder attention (CoRe-ECG reconstruction encoder)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mae_config import MAEConfig

class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def build_encoder_attn_bias(v: torch.Tensor) -> torch.Tensor:
    """
    Additive attention bias (B, L, L): visible queries attend to visible keys;
    non-visible queries use identity self-attention row.
    """
    B, L = v.shape
    dtype = torch.float32
    pair_ok = v.unsqueeze(2) & v.unsqueeze(1)
    bias = torch.zeros(B, L, L, device=v.device, dtype=dtype)
    bias.masked_fill_(~pair_ok, -1e4)
    not_q = ~v
    eye = torch.eye(L, device=v.device, dtype=dtype).unsqueeze(0)
    off_diag = torch.full((1, L, L), -1e4, device=v.device, dtype=dtype)
    identity_row = torch.where(eye > 0.5, torch.zeros_like(off_diag), off_diag)
    identity_row = identity_row.expand(B, -1, -1)
    bias = torch.where(not_q.unsqueeze(-1), identity_row, bias)
    return bias

class EncoderAttentionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim**-0.5
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout)

    def forward(self, x: torch.Tensor, v: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        out = self._visibility_attn(x_norm, v, attn_bias)
        x = x + out
        x = x + self.mlp(self.norm2(x))
        x = x * v.unsqueeze(-1).to(x.dtype)
        return x

    def _visibility_attn(
        self, x: torch.Tensor, v: torch.Tensor, attn_bias: torch.Tensor
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.qkv(x).reshape(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, val = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + attn_bias.unsqueeze(1)
        attn = F.softmax(scores, dim=-1)
        attn = attn * v.unsqueeze(1).unsqueeze(-1)
        attn_sum = attn.sum(dim=-1, keepdim=True)
        attn = torch.where(attn_sum > 0, attn / attn_sum.clamp_min(1e-8), attn)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, val).transpose(1, 2).reshape(B, L, D)
        return self.proj(out)

class ECGEncoderBackbone(nn.Module):
    def __init__(self, cfg: MAEConfig):
        super().__init__()
        self.cfg = cfg
        C, N, P = cfg.num_leads, cfg.num_patches, cfg.patch_size
        L, d = C * N, cfg.d_model

        self.patch_embed = nn.Linear(P, d)
        self.pos_embed = nn.Parameter(torch.zeros(1, L, d))
        self.encoder_blocks = nn.ModuleList(
            [EncoderAttentionBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.encoder_layers)]
        )

    def patchify(self, x):
        # x: (B, C, T) -> (B, C, N, P)
        B, C, T = x.shape
        N, P = self.cfg.num_patches, self.cfg.patch_size
        if C != self.cfg.num_leads or T != N * P:
            raise ValueError(f"expected (B,{self.cfg.num_leads},{N*P}), got {tuple(x.shape)}")
        return x.reshape(B, C, N, P)

    def forward(self, x, V=None):
        # V: (B,C,N) bool; if None, use all-visible for downstream tasks
        # For this downstream task, V is always all-visible
        B, C, _ = x.shape
        N, P = self.cfg.num_patches, self.cfg.patch_size
        L = C * N

        patches = self.patchify(x)                # (B,C,N,P)
        flat = patches.reshape(B, L, P)           # (B,L,P)

        if V is None:
            V = torch.ones(B, C, N, dtype=torch.bool, device=x.device)
        v_flat = V.reshape(B, L)

        h = self.patch_embed(flat) + self.pos_embed
        h = h * v_flat.unsqueeze(-1).to(h.dtype)

        attn_bias = build_encoder_attn_bias(v_flat)
        for blk in self.encoder_blocks:
            h = blk(h, v_flat, attn_bias)         # (B,L,d)

        return h, v_flat