"""
UCI-HAR 数据集适配器
Human Activity Recognition Using Smartphones Dataset
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict


class UCIHARAdapter:
    """UCI-HAR dataset adapter."""

    def __init__(self, data_root: str):
        self.data_root = Path(data_root)
        self.dataset_path = self.data_root / "UCI HAR Dataset"
        self.activity_map = {
            1: "WALKING",
            2: "WALKING_UPSTAIRS",
            3: "WALKING_DOWNSTAIRS",
            4: "SITTING",
            5: "STANDING",
            6: "LAYING",
        }

    def load_inertial_signals(self, split: str = "train") -> Dict[str, np.ndarray]:
        signals_path = self.dataset_path / split / "Inertial Signals"
        signal_names = [
            "body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z",
        ]
        signals = {}
        for name in signal_names:
            file_path = signals_path / f"{name}_{split}.txt"
            if file_path.exists():
                signals[name] = np.loadtxt(file_path)
        return signals


UCI_LABELS = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING")
_G_STANDARD = 9.80665


def load_ucihar_split(data_root, preprocess, split, source=True):
    adapter = UCIHARAdapter(str(Path(data_root) / "UCI-HAR"))
    split_dir = adapter.dataset_path / split
    y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=int)
    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=int)
    signals = adapter.load_inertial_signals(split)
    arrays = np.stack([
        signals["total_acc_x"] * _G_STANDARD,
        signals["total_acc_y"] * _G_STANDARD,
        signals["total_acc_z"] * _G_STANDARD,
        signals["body_gyro_x"],
        signals["body_gyro_y"],
        signals["body_gyro_z"],
    ], axis=-1).astype(np.float32)
    win_s = preprocess["window_seconds"]
    stride_s = preprocess["stride_seconds"]
    rows, truth = [], []
    for i, (sid, code) in enumerate(zip(subjects, y)):
        subject_id = f"UCIHAR:{int(sid)}"
        wid = f"uci_{split}_{i:05d}"
        t0 = i * stride_s
        t1 = t0 + win_s
        label = adapter.activity_map[int(code)]
        meta = dict(
            window_id=wid, dataset_id="UCIHAR", subject_id=subject_id,
            original_subject_id=str(int(sid)), position="waist", physical_position="waist",
            recording_id=f"UCIHAR:{split}:{int(sid)}", t_start=t0, t_end=t1,
            previous_id=None, fs_native=50.0, fs_used=50.0, preprocess_id=preprocess["id"],
        )
        if source:
            meta["activity"] = label
        else:
            truth.append(dict(window_id=wid, dataset_id="UCIHAR", domain=subject_id,
                              label=label, eligible=True, exclusion_reason="eligible"))
        rows.append(meta)
    return pd.DataFrame(rows), arrays, pd.DataFrame(truth)
