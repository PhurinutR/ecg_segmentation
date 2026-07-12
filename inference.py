"""Inference for ECG wave delineation (MAE encoder + 1D YOLO head).

Loads a trained xseg checkpoint and detects P / QRS / T waves in a 12-lead ECG,
using the *same* preprocessing as training (band-pass -> center crop / edge-pad
-> z-score) so predictions line up with the model's training distribution.

Coordinate note
---------------
The model always sees a fixed ``signal_length`` window. Preprocessing returns an
offset ``start`` (negative when the signal was padded). Detections are reported
both in **window** samples (the model's frame, matching rebased GT annotations)
and in **original** samples/seconds of the source recording (``window + start``).

Examples
--------
    python inference.py --json private_ecg_dataset/test/normal/SOME.json
    python inference.py --json SOME.json --plot out.png --json-out dets.json
    python inference.py --json SOME.json --conf-thresh 0.4 --iou-thresh 0.4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _p in (str(_ROOT), str(_ROOT / "xseg"), str(_ROOT / "xseg" / "modules")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import preprocessor as pre
from xseg.modules.mae_config import MAEConfig
from private_dataset import PrivateDataset
from xseg.pipeline import (
    XSegModel,
    NUM_CLASSES,
    CLASS_NAMES,
    LABEL_MAP,
    decode_predictions,
)

# Per-class colors (P / QRS / T), matching the training visualization.
CLASS_COLORS = {0: "#3B82F6", 1: "#f63b8f", 2: "#d4b106"}


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_model(ckpt_path: str, device: str = "cpu") -> tuple[XSegModel, MAEConfig]:
    """Rebuild ``XSegModel`` from a training checkpoint and load its weights."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    cfg_dict = ckpt.get("cfg") or {}
    cfg = MAEConfig(**cfg_dict) if cfg_dict else MAEConfig()

    args = ckpt.get("args") or {}
    reg_max = int(args.get("reg_max", 16))
    cell_upsample = int(args.get("cell_upsample", 4))

    model = XSegModel(
        cfg, n_classes=NUM_CLASSES, reg_max=reg_max, cell_upsample=cell_upsample
    )
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing}, unexpected={unexpected}")

    model.to(device).eval()
    return model, cfg


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_array(
    model: XSegModel,
    cfg: MAEConfig,
    ecg_leads_first: np.ndarray,
    *,
    device: str = "cpu",
    fs: float = pre.DEFAULT_FS,
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.4,
) -> tuple[list[dict], np.ndarray, int]:
    """Run the model on a raw ``(12, T)`` ECG and return decoded wave detections.

    Returns ``(detections, window, start)`` where ``window`` is the preprocessed
    ``(12, signal_length)`` signal actually fed to the model and ``start`` is the
    original-coordinate offset of window index 0.
    """
    x, start, _end = pre.preprocess_ecg(
        ecg_leads_first, fs=fs, training=False, signal_length=cfg.signal_length
    )
    xt = torch.from_numpy(x).unsqueeze(0).to(device)          # (1, 12, L)
    preds = model(xt)
    dets = decode_predictions(
        preds, stride=model.stride, conf_thresh=conf_thresh, iou_thresh=iou_thresh
    )[0]

    enriched: list[dict] = []
    for d in sorted(dets, key=lambda r: r["start"]):
        orig_s, orig_e = d["start"] + start, d["end"] + start
        enriched.append({
            "label": CLASS_NAMES[d["cls"]],
            "cls": d["cls"],
            "score": round(d["score"], 4),
            "win_start": round(d["start"], 1),
            "win_end": round(d["end"], 1),
            "orig_start": round(orig_s, 1),
            "orig_end": round(orig_e, 1),
            "start_time": round(orig_s / fs, 4),
            "end_time": round(orig_e / fs, 4),
        })
    return enriched, x, start


def _ground_truth_window(payload: dict, start: int, signal_length: int) -> list[dict]:
    """Rebase JSON unified annotations into window coords (for optional overlay)."""
    anns = (payload.get("annotations") or {}).get("unified_ann", []) or []
    end = start + signal_length
    out = []
    for a in anns:
        if a["start_sample"] >= start and a["end_sample"] < end:
            out.append({
                "label": a.get("label"),
                "start": a["start_sample"] - start,
                "end": a["end_sample"] - start,
            })
    return out


def predict_file(
    model: XSegModel,
    cfg: MAEConfig,
    json_path: str,
    *,
    device: str = "cpu",
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.4,
) -> tuple[list[dict], np.ndarray, int, dict]:
    """Load a dataset-style JSON record and predict waves on it."""
    payload = PrivateDataset._load_json(Path(json_path))
    ecg = PrivateDataset._extract_ecg_leads_first(payload)
    fs = float(payload.get("frequency") or pre.DEFAULT_FS)
    dets, window, start = predict_array(
        model, cfg, ecg, device=device, fs=fs,
        conf_thresh=conf_thresh, iou_thresh=iou_thresh,
    )
    return dets, window, start, payload


# --------------------------------------------------------------------------- #
# Visualization
# --------------------------------------------------------------------------- #
def plot_prediction(
    window: np.ndarray,
    dets: list[dict],
    *,
    gt: list[dict] | None = None,
    lead_idx: int = 1,
    title: str = "",
    save_path: str | None = None,
):
    """Plot one lead with predicted (bars) and optional GT (shaded) wave spans."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sig = window[lead_idx]
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.plot(sig, color="black", linewidth=0.7, zorder=3)
    ax.set_xlim(0, sig.shape[0])
    ymin, ymax = ax.get_ylim()

    if gt:
        # GT vs prediction comparison: GT as shaded spans, predictions as bars.
        for a in gt:
            cls = LABEL_MAP.get(a["label"])
            if cls is None:
                continue
            ax.axvspan(a["start"], a["end"], color=CLASS_COLORS[cls], alpha=0.18, zorder=1)

        y_pred = ymax - 0.06 * (ymax - ymin)
        for d in dets:
            ax.hlines(y=y_pred, xmin=d["win_start"], xmax=d["win_end"],
                      color=CLASS_COLORS[d["cls"]], linewidth=4, zorder=4)

        handles = [Patch(facecolor=CLASS_COLORS[c], alpha=0.3, label=f"{CLASS_NAMES[c]} (GT)")
                   for c in range(NUM_CLASSES)]
        handles += [Line2D([0], [0], color=CLASS_COLORS[c], lw=4, label=f"{CLASS_NAMES[c]} (pred)")
                    for c in range(NUM_CLASSES)]
    else:
        # Predictions only: render them as shaded spans (axvspan).
        for d in dets:
            ax.axvspan(d["win_start"], d["win_end"],
                       color=CLASS_COLORS[d["cls"]], alpha=0.30, zorder=1)
        handles = [Patch(facecolor=CLASS_COLORS[c], alpha=0.4, label=f"{CLASS_NAMES[c]} (pred)")
                   for c in range(NUM_CLASSES)]

    ax.legend(handles=handles, loc="upper right", ncol=3, fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("window sample")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=130)
        plt.close(fig)
    return fig


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="ckpts/xseg_yolo.pt")
    p.add_argument("--json", required=True, help="path to a dataset-style ECG JSON record")
    p.add_argument("--device", default=None)
    p.add_argument("--conf-thresh", type=float, default=0.3)
    p.add_argument("--iou-thresh", type=float, default=0.4)
    p.add_argument("--plot", default=None, help="save an annotated PNG to this path")
    p.add_argument("--lead", type=int, default=1, help="lead index to plot (default 1 = II)")
    p.add_argument("--json-out", default=None, help="write detections to this JSON file")
    p.add_argument("--show-gt", action="store_true", help="overlay ground-truth spans if present")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


    model, cfg = load_model(args.ckpt, device=device)
    print(f"[init] loaded {args.ckpt} (device={device})")

    dets, window, start, payload = predict_file(
        model, cfg, args.json, device=device,
        conf_thresh=args.conf_thresh, iou_thresh=args.iou_thresh,
    )

    ecg_id = str(payload.get("rid", Path(args.json).stem))
    print(f"[result] {ecg_id}: {len(dets)} wave(s) detected "
          f"(conf>={args.conf_thresh}, iou<{args.iou_thresh})")
    print(f"{'label':>5} {'score':>6} {'win[start,end]':>20} {'time[s]':>18}")
    for d in dets:
        win_str = f"[{d['win_start']:.0f},{d['win_end']:.0f}]"
        time_str = f"[{d['start_time']:.3f},{d['end_time']:.3f}]"
        print(f"{d['label']:>5} {d['score']:>6.3f} {win_str:>20} {time_str:>18}")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"ecg_id": ecg_id, "detections": dets}, f, indent=2, ensure_ascii=False)
        print(f"[saved] detections -> {args.json_out}")

    if args.plot:
        gt = _ground_truth_window(payload, start, cfg.signal_length) if args.show_gt else None
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        plot_prediction(window, dets, gt=gt, lead_idx=args.lead,
                        title=f"{ecg_id}  ({len(dets)} waves)", save_path=args.plot)
        print(f"[saved] plot -> {args.plot}")


if __name__ == "__main__":
    main()
