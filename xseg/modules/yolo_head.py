"""1D anchor-free YOLO head for ECG wave delineation (P / QRS / T).

The ECG encoder emits one token per (lead, time-patch) -> (B, L=C*N, D).
This head:
  1. pools the C leads into a single per-time-step feature (annotations are
     lead-unified, so the prediction axis is time only),
  2. refines the N time cells with a small temporal-conv neck,
  3. predicts, per time cell, a decoupled (classification, box) pair in the
     modern YOLOv8 anchor-free style:
        - cls : class logits (confidence is folded into the class score,
                no separate objectness branch, as in YOLOv8+),
        - box : two distance distributions (d_left, d_right) from the cell
                center to the wave edges, parameterized as DFL bins.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeadAttentionPool(nn.Module):
    """Collapse the lead axis with a learned softmax attention over leads.

    Input : (B, C, N, D)   C = leads, N = time patches
    Output: (B, N, D)

    Unlike ``nn.Linear(C, 1)`` (which only pools whatever sits in the last
    axis and reuses one scalar weight per lead for every channel), this scores
    each (lead, time) token from its full D-dim content, so the fusion is
    content-adaptive and shape-safe regardless of axis order.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, C, N, D)
        scores = self.score(h)                   # (B, C, N, 1)
        weights = torch.softmax(scores, dim=1)   # normalize over leads
        return (weights * h).sum(dim=1)          # (B, N, D)


class TemporalNeck(nn.Module):
    """Local temporal context over the time-cell axis (YOLO-style neck)."""

    def __init__(self, d_model: int, n_layers: int = 2, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        layers: list[nn.Module] = []
        for _ in range(n_layers):
            layers += [
                nn.Conv1d(d_model, d_model, kernel_size, padding=pad),
                nn.GroupNorm(1, d_model),
                nn.GELU(),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D) -> conv over N -> (B, N, D)
        x = x.transpose(1, 2)        # (B, D, N)
        x = self.net(x)
        return x.transpose(1, 2)     # (B, N, D)


class ECGYOLOHead(nn.Module):
    """Anchor-free 1D detection head over time cells.

    Parameters
    ----------
    d_model : encoder hidden size.
    num_leads : C (used to reshape the flat token axis back to (C, N)).
    num_patches : N time patches from the encoder.
    n_classes : number of wave classes (P, QRS, T -> 3).
    reg_max : DFL bins; box distances are predicted as a distribution over
        ``0..reg_max`` measured in output-*cell* units, then read out by integral.
    cell_upsample : U; upsample the time axis U times after the neck so the
        prediction grid is finer than the 0.15 s patches. This decouples grid
        resolution from patch size and prevents adjacent waves (e.g. P & QRS)
        from colliding into one cell. Output grid = num_patches * U cells,
        stride = patch_size / U samples.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_leads: int = 12,
        num_patches: int = 66,
        n_classes: int = 3,
        reg_max: int = 16,
        neck_layers: int = 2,
        cell_upsample: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_leads = num_leads
        self.num_patches = num_patches
        self.n_classes = n_classes
        self.reg_max = reg_max
        self.cell_upsample = cell_upsample
        self.num_cells = num_patches * cell_upsample

        self.lead_pool = LeadAttentionPool(d_model)
        self.neck = TemporalNeck(d_model, n_layers=neck_layers)

        # Decoupled branches (YOLOv8): separate stems for cls vs box.
        self.cls_branch = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.reg_branch = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())

        self.cls_head = nn.Linear(d_model, n_classes)
        self.box_head = nn.Linear(d_model, 2 * (reg_max + 1))  # left & right dists

        self.register_buffer("project", torch.arange(reg_max + 1, dtype=torch.float32))
        self._init_weights()

    def _init_weights(self) -> None:
        # Bias cls toward "background" so early training is stable (YOLO trick):
        # most cells are negative, so start with low foreground probability.
        nn.init.constant_(self.cls_head.bias, -4.0)

    def stride_samples(self, patch_size: int) -> float:
        """Samples per output cell = patch_size / cell_upsample."""
        return patch_size / self.cell_upsample

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """h: (B, L, D) with L = num_leads * num_patches (lead-major).

        Returns dict (M = num_cells = num_patches * cell_upsample):
            cls        : (B, M, n_classes)        raw logits
            box_logits : (B, M, 2, reg_max+1)     raw DFL logits
            box_dist   : (B, M, 2)                decoded distances (cell units)
        """
        B, L, D = h.shape
        C, N = self.num_leads, self.num_patches
        if L != C * N:
            raise ValueError(f"expected L={C * N} (num_leads*num_patches), got {L}")

        h = h.view(B, C, N, D)          # (B, C, N, D) lead-major
        x = self.lead_pool(h)           # (B, N, D)
        x = self.neck(x)                # (B, N, D)

        if self.cell_upsample > 1:      # refine grid: (B, N, D) -> (B, M, D)
            x = F.interpolate(
                x.transpose(1, 2), size=self.num_cells,
                mode="linear", align_corners=False,
            ).transpose(1, 2)

        M = self.num_cells
        cls = self.cls_head(self.cls_branch(x))            # (B, M, n_classes)
        box_logits = self.box_head(self.reg_branch(x))     # (B, M, 2*(reg_max+1))
        box_logits = box_logits.view(B, M, 2, self.reg_max + 1)
        box_dist = self.dfl_decode(box_logits)             # (B, M, 2)

        return {"cls": cls, "box_logits": box_logits, "box_dist": box_dist}

    def dfl_decode(self, box_logits: torch.Tensor) -> torch.Tensor:
        """Integral over DFL bins -> continuous distances (in cell units)."""
        prob = F.softmax(box_logits, dim=-1)               # (B, M, 2, reg_max+1)
        return (prob * self.project).sum(-1)               # (B, M, 2)
