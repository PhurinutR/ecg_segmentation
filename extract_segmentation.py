"""Batch-extract a preprocessed + segmented ECG dataset from WFDB recordings.

For every WFDB record under ``--files-root`` this runs the same pipeline as
:mod:`external_inference` (canonical lead reorder -> band-pass -> center crop /
edge-pad -> z-score -> MAE+YOLO wave detection) and writes one ``.npy`` per
study to ``--out-root``.

Output array
------------
Shape ``(12 + 3, signal_length)`` float32 (e.g. ``(15, 4950)``):

* channels ``0..11`` : the preprocessed 12-lead ECG window fed to the model
  (identical to what the segmentation pipeline sees, in canonical lead order).
* channel ``12``     : binary mask, 1 where a **P** wave was detected.
* channel ``13``     : binary mask, 1 where a **QRS** complex was detected.
* channel ``14``     : binary mask, 1 where a **T** wave was detected.

All coordinates are in *window* samples, so the masks align 1:1 with the ECG
channels along the time axis.

Layout
------
The patient/study directory structure is mirrored, e.g.::

    files/p1008/p10080640/s41418719/41418719.hea
      ->  segmented_files/p1008/p10080640/s41418719.npy

Examples
--------
    python extract_segmentation.py
    python extract_segmentation.py --files-root mimic-iv/files --out-root mimic-iv/segmented_files
    python extract_segmentation.py --limit 20 --overwrite --batch-size 32
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _p in (str(_ROOT), str(_ROOT / "xseg"), str(_ROOT / "xseg" / "modules")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import preprocessor as pre
from external_inference import load_record
from inference import load_model
from xseg.pipeline import decode_predictions, NUM_CLASSES, CLASS_NAMES


def find_records(files_root: Path) -> list[Path]:
    """Return every WFDB record base path (``.../study/<name>``) under ``files_root``."""
    return [h.with_suffix("") for h in sorted(files_root.rglob("*.hea"))]


def output_path_for(record_base: Path, files_root: Path, out_root: Path) -> Path:
    """Map a record base path to its mirrored ``.npy`` output path.

    ``.../files/p1008/p10080640/s41418719/41418719`` ->
    ``.../segmented_files/p1008/p10080640/s41418719.npy``
    """
    study_dir = record_base.parent
    rel = study_dir.relative_to(files_root)
    return (out_root / rel).with_suffix(".npy")


def dets_to_masks(dets: list[dict], signal_length: int) -> np.ndarray:
    """Build ``(NUM_CLASSES, signal_length)`` binary masks from decoded detections.

    ``dets`` use *window* coordinates (keys ``cls``/``start``/``end``), exactly
    as returned by :func:`xseg.pipeline.decode_predictions`.
    """
    masks = np.zeros((NUM_CLASSES, signal_length), dtype=np.float32)
    for d in dets:
        cls = int(d["cls"])
        if not 0 <= cls < NUM_CLASSES:
            continue
        s = max(0, int(round(d["start"])))
        e = min(signal_length, int(round(d["end"])) + 1)  # inclusive of end sample
        if e > s:
            masks[cls, s:e] = 1.0
    return masks


@torch.no_grad()
def run_batch(
    model,
    windows: list[np.ndarray],
    *,
    stride: float,
    device: torch.device,
    conf_thresh: float,
    iou_thresh: float,
) -> list[list[dict]]:
    """Run the model on a list of preprocessed ``(12, L)`` windows -> per-item dets."""
    xt = torch.from_numpy(np.stack(windows, axis=0)).to(device)  # (B, 12, L)
    preds = model(xt)
    return decode_predictions(
        preds, stride=stride, conf_thresh=conf_thresh, iou_thresh=iou_thresh
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="ckpts/xseg_yolo.pt")
    p.add_argument("--files-root", default="mimic-iv/files",
                   help="root directory holding WFDB records (searched recursively)")
    p.add_argument("--out-root", default="mimic-iv/segmented_files",
                   help="destination root for the .npy dataset")
    p.add_argument("--device", default=None)
    p.add_argument("--conf-thresh", type=float, default=0.3)
    p.add_argument("--iou-thresh", type=float, default=0.4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--overwrite", action="store_true",
                   help="re-extract records whose .npy already exists")
    p.add_argument("--limit", type=int, default=None,
                   help="process at most this many records (for testing)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

    files_root = Path(args.files_root)
    out_root = Path(args.out_root)
    if not files_root.is_dir():
        raise FileNotFoundError(f"--files-root not found: {files_root}")

    model, cfg = load_model(args.ckpt, device=device)
    signal_length = int(cfg.signal_length)
    print(f"[init] loaded {args.ckpt} (device={device}, "
          f"signal_length={signal_length}, classes={CLASS_NAMES})")

    records = find_records(files_root)
    if args.limit is not None:
        records = records[: args.limit]
    print(f"[scan] {len(records)} record(s) under {files_root}")

    # Buffer preprocessed windows so the model runs on batches (GPU/MPS friendly).
    buf_windows: list[np.ndarray] = []
    buf_out: list[Path] = []

    n_done = n_skip = n_fail = 0

    def flush() -> None:
        nonlocal n_done
        if not buf_windows:
            return
        batch_dets = run_batch(
            model, buf_windows, stride=model.stride, device=device,
            conf_thresh=args.conf_thresh, iou_thresh=args.iou_thresh,
        )
        for window, out_path, dets in zip(buf_windows, buf_out, batch_dets):
            masks = dets_to_masks(dets, signal_length)
            arr = np.concatenate([window, masks], axis=0).astype(np.float32)  # (15, L)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, arr)
            n_done += 1
        buf_windows.clear()
        buf_out.clear()

    total = len(records)
    for i, rec in enumerate(records, 1):
        out_path = output_path_for(rec, files_root, out_root)
        if out_path.exists() and not args.overwrite:
            n_skip += 1
            continue
        try:
            ecg, fs, _rid = load_record(str(rec))
            window, _start, _end = pre.preprocess_ecg(
                ecg, fs=fs, training=False, signal_length=signal_length
            )
            if window.shape != (cfg.num_leads, signal_length):
                raise ValueError(f"unexpected window shape {window.shape}")
            buf_windows.append(window)
            buf_out.append(out_path)
        except Exception as exc:  # noqa: BLE001 - keep the batch job going
            n_fail += 1
            print(f"[warn] failed on {rec}: {exc}")
            traceback.print_exc(limit=1)

        if len(buf_windows) >= args.batch_size:
            flush()

        if i % 100 == 0 or i == total:
            print(f"[progress] {i}/{total}  saved={n_done} skipped={n_skip} failed={n_fail}")

    flush()
    print(f"[done] saved={n_done} skipped={n_skip} failed={n_fail} -> {out_root}")


if __name__ == "__main__":
    main()
