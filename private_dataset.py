"""
Private ECG dataset loader with preprocessing via preprocessor.py.

Reads JSON files from:
``dataset/private/private_ecg_dataset/{train|val|test}/{normal|abnormal}``

Each item returns:
``{ecg: tensor(12, signal_length), ecg_id: str, mi: bool, normal: bool}``
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import preprocessor as pre


LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


class PrivateDataset(Dataset):
    """
    Loads 12-lead ECG from private dataset
    Each item is a preprocessed tensor ``(12, signal_length)`` float32 (use preprocessor.py to preprocess the ecg)
    (default ``signal_length`` = ``NUM_PATCHES * PATCH_SIZE`` from ``preprocessor``, e.g. 66×75 @ 500 Hz).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        signal_length: int = pre.SIGNAL_LENGTH,
        fs: float = pre.DEFAULT_FS,
        rng_seed: int | None = None,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")

        self.root = Path(root)
        self.signal_length = signal_length
        self.fs = fs
        self.split = split
        self.training = split == "train"
        self._rng_base = np.random.default_rng(rng_seed if rng_seed is not None else 42)

        split_root = self.root / split
        normal_dir = split_root / "normal"
        abnormal_dir = split_root / "abnormal"
        if not normal_dir.is_dir():
            raise FileNotFoundError(f"Missing {normal_dir}")
        if not abnormal_dir.is_dir():
            raise FileNotFoundError(f"Missing {abnormal_dir}")

        self._normal_records = sorted(normal_dir.glob("*.json"))
        self._abnormal_records = sorted(abnormal_dir.glob("*.json"))
        self._size = len(self._normal_records) + len(self._abnormal_records)

        if self._size == 0:
            raise RuntimeError(f"No JSON records found under {split_root}")

    def __len__(self) -> int:
        return self._size

    @staticmethod
    def _parse_wave(wave: object) -> np.ndarray:
        if isinstance(wave, list):
            return np.asarray(wave, dtype=np.float32)
        if isinstance(wave, str):
            s = wave.strip()
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            if not s:
                return np.asarray([], dtype=np.float32)
            return np.fromstring(s, sep=",", dtype=np.float32)
        raise ValueError(f"Unsupported wave type: {type(wave).__name__}")

    @staticmethod
    def _extract_ecg_leads_first(payload: dict) -> np.ndarray:
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError("JSON field 'data' must be a list")

        channel_to_wave: dict[str, np.ndarray] = {}
        ordered_waves: list[np.ndarray] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            wave = PrivateDataset._parse_wave(entry.get("wave"))
            channel = entry.get("channel")
            if isinstance(channel, str):
                channel_to_wave[channel] = wave
            ordered_waves.append(wave)

        if all(ch in channel_to_wave for ch in LEAD_ORDER):
            waves = [channel_to_wave[ch] for ch in LEAD_ORDER]
        else:
            waves = ordered_waves

        if not waves:
            raise ValueError("No ECG waves found in JSON 'data'")

        min_len = min(w.shape[0] for w in waves)
        if min_len == 0:
            raise ValueError("At least one ECG lead has empty waveform")
        if any(w.shape[0] != min_len for w in waves):
            # Ensure a rectangular tensor before preprocessing.
            waves = [w[:min_len] for w in waves]

        return np.ascontiguousarray(np.stack(waves, axis=0).astype(np.float32))

    @staticmethod
    def _load_json(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return payload

    def _choose_record_path(self) -> Path:
        pick_normal = bool(self._rng_base.random() < 1.0) # use only normal for this downstream task

        if pick_normal and self._normal_records:
            idx = int(self._rng_base.integers(0, len(self._normal_records)))
            return self._normal_records[idx]
        if (not pick_normal) and self._abnormal_records:
            idx = int(self._rng_base.integers(0, len(self._abnormal_records)))
            return self._abnormal_records[idx]

        # Fallback if one side is empty.
        if self._normal_records:
            idx = int(self._rng_base.integers(0, len(self._normal_records)))
            return self._normal_records[idx]
        idx = int(self._rng_base.integers(0, len(self._abnormal_records)))
        return self._abnormal_records[idx]

    def __getitem__(self, idx: int) -> dict:
        _ = idx  # Sampling is class-balanced random by design (50% normal / 50% abnormal).
        record_path = self._choose_record_path()
        payload = self._load_json(record_path)
        x = self._extract_ecg_leads_first(payload)

        if self.training:
            rng = np.random.default_rng(int(self._rng_base.integers(0, 2**31)) ^ (idx * 100003))
        else:
            rng = np.random.default_rng(0)
        x, start, end = pre.preprocess_ecg(
            x,
            fs=self.fs,
            training=self.training,
            signal_length=self.signal_length,
            rng=rng,
        )

        ecg_id = str(payload.get("rid", record_path.stem))
        mi = bool(payload.get("mi", "mi_data_ann" in record_path.name))
        normal = bool(payload.get("normal", "normal" in record_path.parts))
        annotations = (payload.get("annotations") or {}).get("unified_ann", []) or []
        # keep annotation that is within the start and end
        annotations = [ann for ann in annotations if ann["start_sample"] >= start and ann["end_sample"] < end]
        # rebase the annotation start and end
        annotations = [{"start_sample": ann["start_sample"] - start, "end_sample": ann["end_sample"] - start, "color": ann["color"], "label": ann["label"]} for ann in annotations]

        return {
            "ecg": torch.from_numpy(x),
            "ecg_id": ecg_id,
            "mi": mi,
            "normal": normal,
            "annotations": annotations,
        }


if __name__ == "__main__":
    ds = PrivateDataset(Path("private_ecg_dataset"), split="train")
    print(len(ds))
    for i in range(10):
        item = ds[i]
        print(item["ecg_id"], item["normal"])