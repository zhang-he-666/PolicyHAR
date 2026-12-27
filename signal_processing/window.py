"""
预处理与窗口切分
把 IMU 记录变成有物理单位、可回溯的窗口
"""
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from fractions import Fraction
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import hashlib


@dataclass
class Window:
    """窗口数据结构"""
    window_id: str
    data: np.ndarray
    channels: List[str]
    units: List[str]
    t_start: float
    t_end: float
    fs_native: float
    fs_used: float
    recording_id: str
    position: str
    dataset_id: str
    valid_mask: np.ndarray
    previous_id: Optional[str] = None
    spec_hash: str = ""


def segment_record(
    timestamps: np.ndarray,
    values: np.ndarray,
    max_gap_seconds: float = 0.1
) -> List[Tuple[int, int]]:
    """
    将记录按时间断点分段

    Args:
        timestamps: 时间戳数组
        values: 数值数组
        max_gap_seconds: 最大允许缺口（秒）

    Returns:
        段的 (起始索引, 结束索引) 列表
    """
    if len(timestamps) == 0:
        return []

    diffs = np.diff(timestamps)
    if np.any(diffs < 0):
        raise ValueError("timestamps not monotonic")

    median_interval = np.median(diffs[diffs > 0]) if len(diffs) > 0 else 1.0

    gaps = np.where(diffs > max_gap_seconds)[0]

    segments = []
    start = 0

    for gap_idx in gaps:
        end = gap_idx + 1
        if end > start:
            segments.append((start, end))
        start = end

    if start < len(timestamps):
        segments.append((start, len(timestamps)))

    return segments


def resample_segment(
    x: np.ndarray,
    fs_in: float,
    fs_out: float
) -> np.ndarray:
    """
    重采样信号段

    Args:
        x: 输入信号 [T, C]
        fs_in: 输入采样率
        fs_out: 输出采样率

    Returns:
        重采样后的信号
    """
    if x.ndim != 2:
        raise ValueError("expected [time, channel] array")

    if not np.isfinite(x).all():
        raise ValueError("non-finite values in input")

    if np.isclose(fs_in, fs_out):
        return x

    ratio = (Fraction(float(fs_out)) / Fraction(float(fs_in))).limit_denominator(1000)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=0)


def iter_windows(
    x: np.ndarray,
    fs: float,
    window_seconds: float,
    stride_seconds: float,
    t_start: float = 0.0
) -> List[Tuple[float, float, np.ndarray]]:
    """
    将信号段切分为窗口

    Args:
        x: 信号 [T, C]
        fs: 采样率
        window_seconds: 窗口长度（秒）
        stride_seconds: 步长（秒）
        t_start: 起始时间（秒）

    Returns:
        (窗口起始时间, 窗口结束时间, 窗口数据) 列表
    """
    if x.ndim != 2:
        raise ValueError("expected [time, channel] array")

    width = int(round(window_seconds * fs))
    step = int(round(stride_seconds * fs))

    if width < 1 or step < 1:
        raise ValueError("invalid window or stride")

    windows = []
    for start_idx in range(0, len(x) - width + 1, step):
        end_idx = start_idx + width
        t0 = t_start + start_idx / fs
        t1 = t_start + end_idx / fs
        windows.append((t0, t1, x[start_idx:end_idx]))

    return windows


def process_recording(
    df: pd.DataFrame,
    window_seconds: float = 5.0,
    stride_seconds: float = 2.5,
    target_fs: float = 50.0,
    max_gap_seconds: float = 0.1,
    spec_version: str = "strict-window-v2"
) -> List[Window]:
    """
    处理单个录制的单个位置

    Args:
        df: 记录 DataFrame (timestamp, channel, value, unit, ...)
        window_seconds: 窗口长度
        stride_seconds: 步长
        target_fs: 目标采样率
        max_gap_seconds: 最大允许缺口
        spec_version: 处理规范版本

    Returns:
        Window 对象列表
    """
    for key in ("dataset_id","recording_id","position"):
        if key not in df or df[key].nunique() != 1:
            raise ValueError("process one physical recording and position at a time")
    if df.groupby("channel").unit.nunique().gt(1).any():
        raise ValueError("duplicate samples or mixed channel units")
    channel_names = sorted(df["channel"].unique().tolist())
    ch_codes = pd.Categorical(df["channel"], categories=channel_names).codes
    sidx = df["sample_index"].to_numpy()
    ts = df["timestamp"].to_numpy(dtype=float)
    val = df["value"].to_numpy(dtype=float)
    order = np.lexsort((ch_codes, sidx))
    sidx_s, ch_s, ts_s, val_s = sidx[order], ch_codes[order], ts[order], val[order]
    same = sidx_s[1:] == sidx_s[:-1]
    if np.any(same & (ch_s[1:] == ch_s[:-1])):
        raise ValueError("duplicate samples or mixed channel units")
    if np.any(same & (ts_s[1:] != ts_s[:-1])) or not np.isfinite(ts_s).all():
        raise ValueError("timestamps must increase on the original sample timeline")
    starts = np.flatnonzero(np.r_[True, ~same])
    uniq_ts = ts_s[starts]
    if len(uniq_ts) > 1 and np.any(np.diff(uniq_ts) <= 0):
        raise ValueError("timestamps must increase on the original sample timeline")
    all_fin = np.logical_and.reduceat(np.isfinite(val_s), starts)
    if not all_fin.any():
        return []
    keep_groups = np.flatnonzero(all_fin)
    timestamps = uniq_ts[keep_groups]
    values = np.full((len(keep_groups), len(channel_names)), np.nan, dtype=float)
    group_ids = np.cumsum(np.r_[True, ~same]) - 1
    remap = np.full(len(starts), -1, dtype=np.int64)
    remap[keep_groups] = np.arange(len(keep_groups), dtype=np.int64)
    row_idx = remap[group_ids]
    mask = row_idx >= 0
    values[row_idx[mask], ch_s[mask]] = val_s[mask]

    if not len(timestamps):
        return []
    if len(timestamps) > 1:
        fs_native = 1.0 / np.median(np.diff(timestamps))
    else:
        fs_native = target_fs

    segments = segment_record(timestamps, values, max_gap_seconds)

    recording_id = df['recording_id'].iloc[0]
    position = df['position'].iloc[0]
    dataset_id = df['dataset_id'].iloc[0]
    units = df.groupby('channel')['unit'].first().to_dict()
    unit_list = [units.get(ch, "") for ch in channel_names]
    from signal_processing.spec import window_spec
    specification = window_spec(window_seconds, stride_seconds, target_fs, max_gap_seconds,
                                channel_names, units, spec_version)

    all_windows = []
    previous_id = None

    for seg_idx, (start_idx, end_idx) in enumerate(segments):
        seg_times = timestamps[start_idx:end_idx]
        seg_values = values[start_idx:end_idx]

        width = int(round(window_seconds * fs_native))
        step = int(round(stride_seconds * fs_native))
        n_ticks = int(round((seg_times[-1] - seg_times[0]) * fs_native)) + 1
        windows = []
        for offset in range(0, n_ticks - width + 1, step):
            t0 = seg_times[0] + offset / fs_native
            grid = t0 + np.arange(width) / fs_native
            lo, hi = np.searchsorted(seg_times, [t0 - .01 / fs_native, t0 + window_seconds - .01 / fs_native])
            use = slice(lo, hi)
            if hi - lo < 2:
                continue
            raw = np.column_stack([np.interp(grid, seg_times[use], col[use]) for col in seg_values.T])
            data = resample_segment(raw, fs_native, target_fs)[:round(window_seconds * target_fs)]
            windows.append((t0, t0 + window_seconds, data))

        for t0, t1, win_data in windows:
            id_str = f"{dataset_id}_{recording_id}_{position}_{t0:.9f}_{t1:.9f}_{specification['id']}"
            window_id = hashlib.md5(id_str.encode()).hexdigest()[:16]

            valid_mask = np.isfinite(win_data)

            window = Window(
                window_id=window_id,
                data=win_data,
                channels=channel_names,
                units=unit_list,
                t_start=t0,
                t_end=t1,
                fs_native=fs_native,
                fs_used=target_fs,
                recording_id=recording_id,
                position=position,
                dataset_id=dataset_id,
                valid_mask=valid_mask,
                previous_id=previous_id,
                spec_hash=specification["id"]
            )

            all_windows.append(window)
            previous_id = window_id

        previous_id = None

    return all_windows
