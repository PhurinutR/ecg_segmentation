"""End-to-end ECG wave-delineation pipeline (MAE encoder + 1D YOLO head).

Task framing
------------
The dataset provides lead-*unified* wave annotations (P / QRS / T) as
``{start_sample, end_sample, label}`` intervals already cropped & rebased into
``[0, signal_length)``. We treat the encoder's N time-patches (optionally
upsampled) as a 1D YOLO grid (one "cell" per step) and detect waves as 1D
"objects" via an anchor-free, decoupled head.

Loss (modern YOLOv8-style, see :class:`YoloSegLoss`)
    L = w_cls * BCE(cls)  +  w_box * (1 - DIoU)  +  w_dfl * DFL
There is no separate objectness branch: confidence is folded into the class
score (background cells get an all-zero class target), exactly as in YOLOv8+.

This module is a library (model + loss + targets + decode + collate).
Run ``python xseg/pipeline.py`` for a shape smoke-test, and ``python train.py``
for actual training.
"""

from __future__ import annotations

import sys
from pathlib import Path

# --- make the flat-style imports in encoder.py / dataset resolve ---
_ROOT = Path(__file__).resolve().parents[1]
_MODULES = _ROOT / "xseg" / "modules"
for _p in (str(_ROOT), str(_MODULES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F

from mae_config import MAEConfig
from encoder import ECGEncoderBackbone
from yolo_head import ECGYOLOHead


# Annotation label (Chinese in source JSON) -> class index.
LABEL_MAP: dict[str, int] = {"P波": 0, "QRS波": 1, "T波": 2}
CLASS_NAMES = ["P", "QRS", "T"]
NUM_CLASSES = len(LABEL_MAP)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class XSegModel(nn.Module):
    """MAE encoder backbone + 1D YOLO delineation head."""

    def __init__(
        self,
        cfg: MAEConfig,
        n_classes: int = NUM_CLASSES,
        reg_max: int = 16,
        cell_upsample: int = 4,
    ):
        super().__init__()
        self.cfg = cfg
        self.encoder = ECGEncoderBackbone(cfg)
        self.head = ECGYOLOHead(
            d_model=cfg.d_model,
            num_leads=cfg.num_leads,
            num_patches=cfg.num_patches,
            n_classes=n_classes,
            reg_max=reg_max,
            cell_upsample=cell_upsample,
        )

    @property
    def stride(self) -> float:
        """Samples per output cell."""
        return self.head.stride_samples(self.cfg.patch_size)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, C, T). Downstream => all patches visible (V=None).
        h, _ = self.encoder(x, V=None)     # (B, L, D)
        return self.head(h)

    def freeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def unfreeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad_(True)
        self.encoder.train()


def load_pretrained_encoder(model: XSegModel, ckpt_path: str, device="cuda") -> None:
    """Load only the encoder weights (patch_embed / pos_embed / encoder_blocks)
    from the MAE checkpoint, dropping the reconstruction decoder."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    enc_sd = {}
    for k, v in sd.items():
        if k.startswith("model.patch_embed."):
            enc_sd[k.replace("model.", "", 1)] = v       # -> patch_embed.*
        elif k == "model.pos_embed":
            enc_sd["pos_embed"] = v
        elif k.startswith("model.encoder_blocks."):
            enc_sd[k.replace("model.", "", 1)] = v       # -> encoder_blocks.*

    missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"missing={missing}, unexpected={unexpected}")


# --------------------------------------------------------------------------- #
# Target assignment  (annotations -> per-cell training targets)
# --------------------------------------------------------------------------- #
def build_targets(
    annotations: list[list[dict]],
    *,
    num_cells: int,
    stride: float,
    n_classes: int,
    reg_max: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert a batch of unified annotations into per-cell targets.

    ``stride`` = samples per output cell (= patch_size / cell_upsample).

    Assignment (FCOS-style, justified by non-overlapping P/QRS/T in time):
        a cell is POSITIVE for a wave if its center sample lies inside the
        wave interval; we additionally force the wave's own center cell to be
        positive so short waves are never dropped.

    Returns (M = num_cells, box in output-CELL units):
        cls_target : (B, M, n_classes)  one-hot, background = zeros
        box_target : (B, M, 2)          (d_left, d_right) distances, cell units
        pos_mask   : (B, M)             bool, positive cells
    """
    B = len(annotations)
    M = num_cells
    cls_t = torch.zeros(B, M, n_classes, device=device)
    box_t = torch.zeros(B, M, 2, device=device)
    pos = torch.zeros(B, M, dtype=torch.bool, device=device)

    # cell center positions, in cell units (cell i center = i + 0.5)
    cell_centers = torch.arange(M, device=device, dtype=torch.float32) + 0.5

    for b, anns in enumerate(annotations):
        for ann in anns:
            cls = LABEL_MAP.get(ann.get("label"))
            if cls is None:
                continue  # ignore non-wave / unknown labels
            s = float(ann["start_sample"]) / stride   # in cell units
            e = float(ann["end_sample"]) / stride
            if e <= s:
                continue

            inside = (cell_centers >= s) & (cell_centers < e)
            # guarantee the wave's center cell (handles sub-cell-width waves)
            mid_cell = max(0, min(M - 1, int((s + e) * 0.5)))
            inside[mid_cell] = True

            idx = inside.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue

            c = cell_centers[idx]
            dl = (c - s).clamp_(0.0, reg_max - 1e-3)
            dr = (e - c).clamp_(0.0, reg_max - 1e-3)

            pos[b, idx] = True
            box_t[b, idx, 0] = dl
            box_t[b, idx, 1] = dr
            cls_t[b, idx, :] = 0.0          # reset (handles rare overlap)
            cls_t[b, idx, cls] = 1.0

    return {"cls_target": cls_t, "box_target": box_t, "pos_mask": pos}


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def diou_loss_1d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1D Distance-IoU loss. pred/target: (..., 2) = (start, end) in cell units."""
    ps, pe = pred[..., 0], pred[..., 1]
    gs, ge = target[..., 0], target[..., 1]

    inter = (torch.min(pe, ge) - torch.max(ps, gs)).clamp_min(0.0)
    union = (pe - ps).clamp_min(0.0) + (ge - gs).clamp_min(0.0) - inter
    iou = inter / union.clamp_min(1e-7)

    enclose = torch.max(pe, ge) - torch.min(ps, gs)
    pc, gc = (ps + pe) * 0.5, (gs + ge) * 0.5
    center_dist = (pc - gc) ** 2
    diou = iou - center_dist / (enclose.clamp_min(1e-7) ** 2)
    return 1.0 - diou


def dfl_loss(box_logits: torch.Tensor, target_dist: torch.Tensor) -> torch.Tensor:
    """Distribution Focal Loss for distances.

    box_logits : (P, 2, reg_max+1)   logits for the two distances of P positives
    target_dist: (P, 2)              continuous distance targets (cell units)
    """
    reg_max = box_logits.shape[-1] - 1
    t = target_dist.clamp(0, reg_max - 1e-3)
    tl = t.floor().long()
    tr = tl + 1
    wl = tr.float() - t
    wr = t - tl.float()

    logits = box_logits.reshape(-1, reg_max + 1)
    tl = tl.reshape(-1)
    tr = tr.reshape(-1)
    wl = wl.reshape(-1)
    wr = wr.reshape(-1)
    loss = (
        F.cross_entropy(logits, tl, reduction="none") * wl
        + F.cross_entropy(logits, tr, reduction="none") * wr
    )
    return loss.mean()


class YoloSegLoss(nn.Module):
    """Multi-component YOLOv8-style loss: BCE(cls) + DIoU(box) + DFL.

    The three components mirror Ultralytics YOLOv8:
      * cls  : binary cross-entropy over every cell/class (background = 0).
      * box  : DIoU regression on the decoded intervals of positive cells.
      * dfl  : distribution focal loss sharpening the DFL bins of positives.
    Default weights follow the YOLOv8 recipe (box dominant, cls/dfl smaller).
    """

    def __init__(self, w_cls: float = 0.5, w_box: float = 7.5, w_dfl: float = 1.5):
        super().__init__()
        self.w_cls, self.w_box, self.w_dfl = w_cls, w_box, w_dfl

    def forward(self, preds: dict, targets: dict) -> tuple[torch.Tensor, dict]:
        cls_logits = preds["cls"]            # (B, M, C)
        box_logits = preds["box_logits"]     # (B, M, 2, reg_max+1)
        box_dist = preds["box_dist"]         # (B, M, 2)

        cls_t = targets["cls_target"]        # (B, M, C)
        box_t = targets["box_target"]        # (B, M, 2)
        pos = targets["pos_mask"]            # (B, M)

        # --- classification over ALL cells (background = all-zeros) ---
        # normalize by #positives (+1) so a sea of easy negatives can't swamp it.
        n_pos = int(pos.sum())
        cls_loss = F.binary_cross_entropy_with_logits(
            cls_logits, cls_t, reduction="sum"
        ) / max(n_pos, 1)

        if n_pos > 0:
            B, M = pos.shape
            cell_centers = (
                torch.arange(M, device=cls_logits.device, dtype=torch.float32) + 0.5
            ).unsqueeze(0).expand(B, -1)       # (B, M)

            c_pos = cell_centers[pos]                       # (P,)
            d_pos = box_dist[pos]                           # (P, 2)
            t_pos = box_t[pos]                              # (P, 2)

            # decode predicted / target intervals (cell units)
            pred_int = torch.stack([c_pos - d_pos[:, 0], c_pos + d_pos[:, 1]], dim=-1)
            tgt_int = torch.stack([c_pos - t_pos[:, 0], c_pos + t_pos[:, 1]], dim=-1)

            box_loss = diou_loss_1d(pred_int, tgt_int).mean()
            dfl = dfl_loss(box_logits[pos], t_pos)
        else:
            box_loss = cls_logits.sum() * 0.0
            dfl = cls_logits.sum() * 0.0

        total = self.w_cls * cls_loss + self.w_box * box_loss + self.w_dfl * dfl
        return total, {
            "total": float(total.detach()),
            "cls": float(cls_loss.detach()),
            "box": float(box_loss.detach()),
            "dfl": float(dfl.detach()),
            "n_pos": n_pos,
        }


# --------------------------------------------------------------------------- #
# Inference decode
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decode_predictions(
    preds: dict,
    *,
    stride: float,
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.4,
) -> list[list[dict]]:
    """Decode head outputs into wave intervals (in SAMPLES) with 1D NMS.

    ``stride`` = samples per output cell (= patch_size / cell_upsample).
    """
    cls_logits = preds["cls"]            # (B, M, C)
    box_dist = preds["box_dist"]         # (B, M, 2)
    B, M, C = cls_logits.shape
    scores_all = cls_logits.sigmoid()
    cell_centers = torch.arange(M, device=cls_logits.device, dtype=torch.float32) + 0.5

    results: list[list[dict]] = []
    for b in range(B):
        scores, classes = scores_all[b].max(dim=-1)      # (M,)
        keep = scores >= conf_thresh
        dets = []
        for i in keep.nonzero(as_tuple=True)[0].tolist():
            c = cell_centers[i]
            s = float((c - box_dist[b, i, 0]) * stride)
            e = float((c + box_dist[b, i, 1]) * stride)
            dets.append({"start": s, "end": e,
                         "score": float(scores[i]), "cls": int(classes[i])})
        results.append(_nms_1d(dets, iou_thresh))
    return results


def _iou_1d(a: dict, b: dict) -> float:
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = (a["end"] - a["start"]) + (b["end"] - b["start"]) - inter
    return inter / union if union > 0 else 0.0


def _nms_1d(dets: list[dict], iou_thresh: float) -> list[dict]:
    dets = sorted(dets, key=lambda d: d["score"], reverse=True)
    kept: list[dict] = []
    for d in dets:
        if all(d["cls"] != k["cls"] or _iou_1d(d, k) < iou_thresh for k in kept):
            kept.append(d)
    return kept


# --------------------------------------------------------------------------- #
# Data plumbing
# --------------------------------------------------------------------------- #
def collate_fn(batch: list[dict]) -> dict:
    """Stack ECGs; keep variable-length annotations as a python list."""
    return {
        "ecg": torch.stack([b["ecg"] for b in batch], dim=0),
        "annotations": [b["annotations"] for b in batch],
        "ecg_id": [b["ecg_id"] for b in batch],
        "normal": torch.tensor([bool(b["normal"]) for b in batch]),
        "mi": torch.tensor([bool(b["mi"]) for b in batch]),
    }


if __name__ == "__main__":
    # Shape smoke-test (no checkpoint / data needed).
    cfg = MAEConfig()
    model = XSegModel(cfg)
    x = torch.randn(2, cfg.num_leads, cfg.signal_length)
    out = model(x)
    print("forward shapes:", {k: tuple(v.shape) for k, v in out.items()})

    fake_anns = [
        [{"start_sample": 205, "end_sample": 265, "label": "P波"},
         {"start_sample": 274, "end_sample": 324, "label": "QRS波"}],
        [{"start_sample": 358, "end_sample": 470, "label": "T波"}],
    ]
    tgt = build_targets(
        fake_anns, num_cells=model.head.num_cells, stride=model.stride,
        n_classes=NUM_CLASSES, reg_max=model.head.reg_max, device=x.device,
    )
    loss, logs = YoloSegLoss()(out, tgt)
    loss.backward()
    print("loss ok:", logs)
    print("decoded:", decode_predictions(out, stride=model.stride)[0][:3])
