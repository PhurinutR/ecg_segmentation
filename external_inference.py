"""Inference for ECG wave delineation on **external WFDB** recordings.

Mirrors :mod:`inference.py` (MAE encoder + 1D YOLO head) but reads a WFDB
record (``.hea`` + ``.dat``) instead of a private-dataset JSON file. WFDB data
carries no ground-truth wave annotations, so this script only reports and plots
model predictions.

Preprocessing is identical to training/JSON inference (band-pass -> center crop
/ edge-pad -> z-score) via :mod:`preprocessor`, so predictions line up with the
model's training distribution.

Lead order
----------
The model expects the canonical 12-lead order
``I, II, III, aVR, aVL, aVF, V1..V6`` (see ``private_dataset.LEAD_ORDER``).
MIMIC-IV WFDB records commonly store leads as
``I, II, III, aVR, aVF, aVL, V1..V6`` (``aVF``/``aVL`` swapped). Leads are
reordered by name so the tensor fed to the model is always canonical.

Coordinate note
---------------
The model sees a fixed ``signal_length`` window. Preprocessing returns an offset
``start`` (negative when the signal was padded). Detections are reported both in
**window** samples (the model's frame) and in **original** samples/seconds of the
source recording (``window + start``).

Examples
--------
    python external_inference.py --record ../mimic-iv/files/p1000/p10000032/s40689238/40689238
    python external_inference.py --record path/to/40689238 --plot out.png --json-out dets.json
    python external_inference.py --record path/to/40689238 --conf-thresh 0.4 --iou-thresh 0.4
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
import wfdb

import preprocessor as pre
from private_dataset import LEAD_ORDER
from inference import (
    CLASS_COLORS,
    load_model,
    predict_array,
    plot_prediction,
)


# --------------------------------------------------------------------------- #
# WFDB loading
# --------------------------------------------------------------------------- #
def _reorder_leads(
    p_signal: np.ndarray, sig_name: list[str]
) -> np.ndarray:
    """Reorder WFDB ``(T, C)`` columns into the canonical model ``LEAD_ORDER``.

    Falls back to the recording's native order (WFDB-first) when the signal
    names don't cover all 12 canonical leads.
    """
    name_to_idx = {name: i for i, name in enumerate(sig_name)}
    if all(lead in name_to_idx for lead in LEAD_ORDER):
        order = [name_to_idx[lead] for lead in LEAD_ORDER]
        return np.ascontiguousarray(p_signal[:, order])
    return p_signal


def _resolve_record_base(record_path: str) -> str:
    """Normalize a user-supplied path to a WFDB record base (no extension).

    Accepts any of:
      * the base name (WFDB convention): ``.../s40689238/40689238``
      * a header/data file:               ``.../40689238.hea`` / ``.dat``
      * a directory containing one record: ``.../s40689238``
    """
    p = Path(record_path)

    # A .hea/.dat (or any) file: strip the extension.
    if p.suffix and p.is_file():
        return str(p.with_suffix(""))

    # A directory: locate the single .hea inside and use its base.
    if p.is_dir():
        heas = sorted(p.glob("*.hea"))
        if not heas:
            raise FileNotFoundError(f"no .hea record found in directory {p}")
        if len(heas) > 1:
            raise ValueError(
                f"{p} contains multiple records ({[h.stem for h in heas]}); "
                "pass the full record base name instead"
            )
        return str(heas[0].with_suffix(""))

    # Already a base name (possibly with a trailing extension that isn't a file).
    if p.suffix in {".hea", ".dat"}:
        return str(p.with_suffix(""))
    return str(p)


def load_record(record_path: str) -> tuple[np.ndarray, float, str]:
    """Read a WFDB record and return ``(ecg_leads_first, fs, record_id)``.

    ``record_path`` may be the record base name (WFDB convention,
    e.g. ``.../s40689238/40689238``), a ``.hea``/``.dat`` file, or a directory
    containing exactly one record. The returned array is ``(12, T)`` float32
    with leads in canonical order.
    """
    base = _resolve_record_base(record_path)
    rec = wfdb.rdrecord(base)
    p_signal = np.asarray(rec.p_signal, dtype=np.float32)  # (T, C)
    if p_signal.ndim != 2:
        raise ValueError(f"expected 2-D WFDB signal, got shape {p_signal.shape}")

    p_signal = _reorder_leads(p_signal, list(rec.sig_name or []))
    ecg = pre.wfdb_to_leads_first(p_signal)                 # (C, T)

    fs = float(rec.fs or pre.DEFAULT_FS)
    record_id = str(getattr(rec, "record_name", None) or Path(base).name)
    return ecg, fs, record_id


def predict_record(
    model,
    cfg,
    record_path: str,
    *,
    device: str = "cpu",
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.4,
) -> tuple[list[dict], np.ndarray, int, str]:
    """Load a WFDB record and predict P / QRS / T waves on it."""
    ecg, fs, record_id = load_record(record_path)
    dets, window, start = predict_array(
        model, cfg, ecg, device=device, fs=fs,
        conf_thresh=conf_thresh, iou_thresh=iou_thresh,
    )
    return dets, window, start, record_id


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="ckpts/xseg_yolo.pt")
    p.add_argument(
        "--record",
        required=True,
        help="WFDB record: base name (.../s40689238/40689238), a .hea/.dat file, "
             "or a directory containing one record",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--conf-thresh", type=float, default=0.3)
    p.add_argument("--iou-thresh", type=float, default=0.4)
    p.add_argument("--plot", default=None, help="save an annotated PNG to this path")
    p.add_argument("--lead", type=int, default=1, help="lead index to plot (default 1 = II)")
    p.add_argument("--json-out", default=None, help="write detections to this JSON file")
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

    model, cfg = load_model(args.ckpt, device=device)
    print(f"[init] loaded {args.ckpt} (device={device})")

    dets, window, start, record_id = predict_record(
        model, cfg, args.record, device=device,
        conf_thresh=args.conf_thresh, iou_thresh=args.iou_thresh,
    )

    print(f"[result] {record_id}: {len(dets)} wave(s) detected "
          f"(conf>={args.conf_thresh}, iou<{args.iou_thresh})")
    print(f"{'label':>5} {'score':>6} {'win[start,end]':>20} {'time[s]':>18}")
    for d in dets:
        win_str = f"[{d['win_start']:.0f},{d['win_end']:.0f}]"
        time_str = f"[{d['start_time']:.3f},{d['end_time']:.3f}]"
        print(f"{d['label']:>5} {d['score']:>6.3f} {win_str:>20} {time_str:>18}")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"ecg_id": record_id, "detections": dets}, f, indent=2, ensure_ascii=False)
        print(f"[saved] detections -> {args.json_out}")

    if args.plot:
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        plot_prediction(window, dets, gt=None, lead_idx=args.lead,
                        title=f"{record_id}  ({len(dets)} waves)", save_path=args.plot)
        print(f"[saved] plot -> {args.plot}")


if __name__ == "__main__":
    main()
