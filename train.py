"""Training entry point: ECG wave delineation (MAE encoder + 1D YOLO head).

Fine-tuning schedule
--------------------
1. Phase 1 (epochs < ``--freeze-epochs``): encoder FROZEN, train head only
   (linear-probe) for a stable start from the MAE weights.
2. Phase 2: encoder UNFROZEN, fine-tuned with a smaller LR than the head.

Loss is the multi-component YOLOv8-style ``YoloSegLoss``
(BCE cls + DIoU box + DFL) defined in ``xseg/pipeline.py``.

Monitoring (TensorBoard)
------------------------
Scalars (per-step train loss, per-epoch train/val losses, learning rates) and
prediction figures are written to ``--log-dir``. Launch with::

    tensorboard --logdir runs

Examples
--------
    python train.py
    python train.py --epochs 30 --batch-size 16 --freeze-epochs 3
    python train.py --device cpu --steps-per-epoch 4 --val-steps 2  # quick check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _p in (str(_ROOT), str(_ROOT / "xseg"), str(_ROOT / "xseg" / "modules")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")  # headless: render figures without a display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from mae_config import MAEConfig
from private_dataset import PrivateDataset
from pipeline import (
    XSegModel,
    YoloSegLoss,
    CLASS_NAMES,
    LABEL_MAP,
    NUM_CLASSES,
    build_targets,
    collate_fn,
    decode_predictions,
    load_pretrained_encoder,
)

# Per-class colors (match the source-annotation palette: P / QRS / T).
CLASS_COLORS = {0: "#3B82F6", 1: "#f63b8f", 2: "#d4b106"}


def build_optimizer(model: XSegModel, head_lr: float, enc_lr: float, wd: float):
    """Two param groups so the pretrained encoder fine-tunes at a smaller LR."""
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": head_lr}]
    if enc_params:
        groups.append({"params": enc_params, "lr": enc_lr})
    return torch.optim.AdamW(groups, weight_decay=wd)


def run_epoch(
    model, loader, loss_fn, device, stride, optimizer=None,
    writer=None, global_step=0, max_grad_norm=10.0,
):
    """Run one epoch. Returns (mean-metrics dict, updated global_step).

    When training, per-step losses are logged to ``writer`` under ``train_step/*``.
    """
    is_train = optimizer is not None
    model.train(is_train)
    # keep a frozen encoder in eval mode during the head-only phase
    if is_train and not any(p.requires_grad for p in model.encoder.parameters()):
        model.encoder.eval()

    agg = {"total": 0.0, "cls": 0.0, "box": 0.0, "dfl": 0.0, "n_pos": 0.0}
    n = 0
    torch.set_grad_enabled(is_train)
    for batch in loader:
        x = batch["ecg"].to(device)
        preds = model(x)
        targets = build_targets(
            batch["annotations"],
            num_cells=model.head.num_cells,
            stride=stride,
            n_classes=NUM_CLASSES,
            reg_max=model.head.reg_max,
            device=device,
        )
        loss, logs = loss_fn(preds, targets)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_grad_norm
            )
            optimizer.step()
            global_step += 1
            if writer is not None:
                for k in ("total", "cls", "box", "dfl"):
                    writer.add_scalar(f"train_step/{k}", logs[k], global_step)
                writer.add_scalar("train_step/n_pos", logs["n_pos"], global_step)

        for k in agg:
            agg[k] += logs[k]
        n += 1
    torch.set_grad_enabled(True)
    return {k: v / max(n, 1) for k, v in agg.items()}, global_step


@torch.no_grad()
def make_prediction_figure(
    model, batch, device, stride, *, conf_thresh, iou_thresh,
    max_samples=4, lead_idx=1,
):
    """Plot GT (shaded spans) vs decoded predictions (colored bars) for a batch.

    One subplot per sample, showing a single lead (default II) of the ECG.
    Returns a matplotlib Figure for ``SummaryWriter.add_figure``.
    """
    was_training = model.training
    model.eval()
    x = batch["ecg"].to(device)
    preds = model(x)
    dets = decode_predictions(
        preds, stride=stride, conf_thresh=conf_thresh, iou_thresh=iou_thresh
    )

    n = min(max_samples, x.shape[0])
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.4 * n), squeeze=False)
    for i in range(n):
        ax = axes[i][0]
        sig = x[i, lead_idx].detach().cpu().numpy()
        ax.plot(sig, color="black", linewidth=0.7, zorder=3)
        ax.set_xlim(0, sig.shape[0])
        ymin, ymax = ax.get_ylim()

        # Ground-truth: shaded spans.
        for ann in batch["annotations"][i]:
            cls = LABEL_MAP.get(ann["label"])
            if cls is None:
                continue
            ax.axvspan(ann["start_sample"], ann["end_sample"],
                       color=CLASS_COLORS[cls], alpha=0.18, zorder=1)

        # Predictions: thick colored bars near the top.
        y_pred = ymax - 0.06 * (ymax - ymin)
        for d in dets[i]:
            ax.hlines(y=y_pred, xmin=d["start"], xmax=d["end"],
                      color=CLASS_COLORS[d["cls"]], linewidth=4, zorder=4)
        ax.set_ylabel(str(batch["ecg_id"][i]), fontsize=8)
        ax.tick_params(labelsize=7)

    handles = [Patch(facecolor=CLASS_COLORS[c], alpha=0.3, label=f"{CLASS_NAMES[c]} (GT)")
               for c in range(NUM_CLASSES)]
    handles += [Line2D([0], [0], color=CLASS_COLORS[c], lw=4, label=f"{CLASS_NAMES[c]} (pred)")
                for c in range(NUM_CLASSES)]
    fig.legend(handles=handles, loc="upper center", ncol=NUM_CLASSES * 2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if was_training:
        model.train()
    return fig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="private_ecg_dataset")
    p.add_argument("--ckpt", default="ckpts/mae_ckpt.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--enc-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="train head only (encoder frozen) for this many epochs")
    p.add_argument("--reg-max", type=int, default=16)
    p.add_argument("--cell-upsample", type=int, default=4)
    p.add_argument("--steps-per-epoch", type=int, default=200,
                   help="caps the (randomly-sampled) train set length per epoch")
    p.add_argument("--val-steps", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--save-path", default="ckpts/xseg_yolo.pt")
    p.add_argument("--seed", type=int, default=42)
    # logging / visualization
    p.add_argument("--log-dir", default="runs/xseg",
                   help="TensorBoard log directory")
    p.add_argument("--viz-every", type=int, default=1,
                   help="log prediction figures every N epochs (0 disables)")
    p.add_argument("--viz-samples", type=int, default=4)
    p.add_argument("--ckpt-every", type=int, default=0,
                   help="also save a periodic checkpoint every N epochs (0 disables)")
    p.add_argument("--conf-thresh", type=float, default=0.3)
    p.add_argument("--iou-thresh", type=float, default=0.4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = MAEConfig()

    writer = SummaryWriter(log_dir=args.log_dir)
    print(f"[init] TensorBoard logging -> {args.log_dir}  (tensorboard --logdir {Path(args.log_dir).parent})")

    model = XSegModel(
        cfg, n_classes=NUM_CLASSES, reg_max=args.reg_max, cell_upsample=args.cell_upsample
    ).to(device)
    load_pretrained_encoder(model, args.ckpt, device=device)
    print(f"[init] loaded pretrained encoder <- {args.ckpt}  (device={device})")

    train_ds = PrivateDataset(args.data_root, split="train")
    val_ds = PrivateDataset(args.data_root, split="val")
    # PrivateDataset samples a random record per __getitem__; cap epoch length.
    train_ds._size = min(train_ds._size, args.steps_per_epoch * args.batch_size)
    val_ds._size = min(val_ds._size, args.val_steps * args.batch_size)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=args.num_workers, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    loss_fn = YoloSegLoss().to(device)
    stride = model.stride

    # Fixed batch reused for visualization so figures are comparable across epochs.
    viz_batch = next(iter(val_loader)) if args.viz_every > 0 else None

    # Phase 1: linear-probe (encoder frozen) for stability, then fine-tune.
    model.freeze_encoder()
    optimizer = build_optimizer(model, args.head_lr, args.enc_lr, args.weight_decay)
    print(f"[phase] encoder FROZEN for first {args.freeze_epochs} epoch(s)")

    global_step = 0
    best_val = float("inf")
    for epoch in range(args.epochs):
        if epoch == args.freeze_epochs:
            model.unfreeze_encoder()
            optimizer = build_optimizer(model, args.head_lr, args.enc_lr, args.weight_decay)
            print(f"[phase] encoder UNFROZEN at epoch {epoch} (enc_lr={args.enc_lr})")

        tr, global_step = run_epoch(
            model, train_loader, loss_fn, device, stride, optimizer,
            writer=writer, global_step=global_step,
        )
        va, _ = run_epoch(model, val_loader, loss_fn, device, stride, optimizer=None)

        # --- scalar logging ---
        for k in ("total", "cls", "box", "dfl"):
            writer.add_scalar(f"train/{k}", tr[k], epoch)
            writer.add_scalar(f"val/{k}", va[k], epoch)
        writer.add_scalar("train/n_pos", tr["n_pos"], epoch)
        for gi, group in enumerate(optimizer.param_groups):
            writer.add_scalar(f"lr/group{gi}", group["lr"], epoch)
        writer.add_scalar("phase/encoder_trainable",
                          float(any(p.requires_grad for p in model.encoder.parameters())), epoch)

        print(
            f"[epoch {epoch:02d}] "
            f"train total={tr['total']:.4f} cls={tr['cls']:.4f} box={tr['box']:.4f} dfl={tr['dfl']:.4f} | "
            f"val total={va['total']:.4f} cls={va['cls']:.4f} box={va['box']:.4f} dfl={va['dfl']:.4f}"
        )

        # --- prediction visualization ---
        if viz_batch is not None and epoch % args.viz_every == 0:
            fig = make_prediction_figure(
                model, viz_batch, device, stride,
                conf_thresh=args.conf_thresh, iou_thresh=args.iou_thresh,
                max_samples=args.viz_samples,
            )
            writer.add_figure("val/predictions", fig, epoch)
            plt.close(fig)

        # --- checkpoints ---
        if va["total"] < best_val:
            best_val = va["total"]
            Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": model.state_dict(), "cfg": cfg.__dict__,
                 "epoch": epoch, "val": va, "args": vars(args)},
                args.save_path,
            )
            writer.add_text("checkpoint", f"epoch {epoch}: new best val total={best_val:.4f}", epoch)
            print(f"           ↳ saved best -> {args.save_path} (val total={best_val:.4f})")

        if args.ckpt_every and (epoch + 1) % args.ckpt_every == 0:
            periodic = Path(args.save_path).with_name(
                f"{Path(args.save_path).stem}_epoch{epoch:03d}.pt"
            )
            torch.save(
                {"model": model.state_dict(), "cfg": cfg.__dict__,
                 "epoch": epoch, "val": va, "args": vars(args)},
                periodic,
            )
            print(f"           ↳ saved periodic -> {periodic}")

    writer.close()
    print(f"[done] best val total={best_val:.4f}")


if __name__ == "__main__":
    main()
