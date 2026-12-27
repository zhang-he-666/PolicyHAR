"""
PAMAP2 数据集适配器
从原始记录建立可留域的样本目录
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from dataclasses import dataclass
import hashlib


@dataclass
class ChannelMap:
    """通道映射配置"""
    dataset_id: str
    version: str
    timestamp_col: int
    activity_col: int
    hand_imu: Tuple[int, float, bool]
    chest_imu: Tuple[int, float, bool]
    ankle_imu: Tuple[int, float, bool]


PAMAP2_CHANNEL_MAP = ChannelMap(
    dataset_id="PAMAP2",
    version="v2.0-rad-s",
    timestamp_col=0,
    activity_col=1,
    hand_imu=(7, 6.0, True),
    chest_imu=(24, 6.0, True),
    ankle_imu=(41, 6.0, True),
)


PAMAP2_ACTIVITY_MAP = {
    0: ("transient", "未标注/转换"),
    1: ("lying", "躺卧"),
    2: ("sitting", "坐"),
    3: ("standing", "站立"),
    4: ("walking", "行走"),
    5: ("running", "跑步"),
    6: ("cycling", "骑车"),
    7: ("nordic_walking", "北欧式健走"),
    12: ("ascending_stairs", "上楼"),
    13: ("descending_stairs", "下楼"),
    16: ("vacuum_cleaning", "吸尘"),
    17: ("ironing", "熨衣服"),
    24: ("rope_jumping", "跳绳"),
}


def read_recording_vec(
    file_path: Path,
    channel_map: ChannelMap,
    subject_id: str,
    session_id: str = "protocol"
) -> pd.DataFrame:
    """Vectorized reader for PAMAP2 protocol recordings."""
    raw = pd.read_csv(file_path, sep=r"\s+", header=None)
    file_hash = hashlib.md5(file_path.read_bytes()).hexdigest()[:8]
    recording_id = f"{subject_id}_{session_id}_{file_hash}_{channel_map.version}"

    timestamps = raw[channel_map.timestamp_col].values
    activities = raw[channel_map.activity_col].values.astype(int)
    n = len(raw)
    sample_index = np.arange(n)

    frames = []
    for position, (start_col, acc_range, has_gyro) in [
        ("hand", channel_map.hand_imu),
        ("chest", channel_map.chest_imu),
        ("ankle", channel_map.ankle_imu)
    ]:
        specs = [(f"acc_{a}", start_col + i, 1.0, "m/s²") for i, a in enumerate("xyz")]
        if has_gyro:
            specs += [(f"gyro_{a}", start_col + 3 + i, 1.0, "rad/s") for i, a in enumerate("xyz")]
        for channel_name, col, scale, unit in specs:
            values = raw[col].values
            if scale != 1.0:
                values = values * scale
            frames.append(pd.DataFrame({
                "timestamp": timestamps,
                "dataset_id": channel_map.dataset_id,
                "subject_id": subject_id,
                "session_id": session_id,
                "recording_id": recording_id,
                "position": position,
                "channel": channel_name,
                "value": values,
                "unit": unit,
                "activity_id": activities,
                "sample_index": sample_index,
            }))
    return pd.concat(frames, ignore_index=True)
