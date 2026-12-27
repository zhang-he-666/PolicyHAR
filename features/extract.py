"""
特征提取实现
提取可比较的运动表示
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from scipy import signal as scipy_signal
from .registry import FEATURE_REGISTRY, FeatureFamily, build_registry


def compute_magnitude(acc: np.ndarray) -> np.ndarray:
    """计算加速度模长"""
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("expected [T, 3] array")
    return np.linalg.norm(acc, axis=1)


def magnitude_rms(acc: np.ndarray, fs: float) -> Tuple[Optional[float], str]:
    """加速度模长 RMS"""
    if not np.isfinite(acc).all():
        return None, "invalid_input"

    if len(acc) < 2:
        return None, "insufficient_samples"

    mag = compute_magnitude(acc)
    rms = float(np.sqrt(np.mean(mag**2)))
    return rms, "valid"


def magnitude_mean(acc: np.ndarray, fs: float) -> Tuple[Optional[float], str]:
    """加速度模长均值"""
    if not np.isfinite(acc).all():
        return None, "invalid_input"

    mag = compute_magnitude(acc)
    return float(np.mean(mag)), "valid"


def magnitude_std(acc: np.ndarray, fs: float) -> Tuple[Optional[float], str]:
    """加速度模长标准差"""
    if not np.isfinite(acc).all():
        return None, "invalid_input"

    if len(acc) < 2:
        return None, "insufficient_samples"

    mag = compute_magnitude(acc)
    return float(np.std(mag, ddof=1)), "valid"


def axis_mean(values: np.ndarray, fs: float) -> Tuple[Optional[float], str]:
    """单轴均值"""
    if not np.isfinite(values).all():
        return None, "invalid_input"

    return float(np.mean(values)), "valid"


def magnitude_peak_frequency(acc: np.ndarray, fs: float) -> Tuple[Optional[float], str]:
    """加速度模长主频"""
    if not np.isfinite(acc).all():
        return None, "invalid_input"

    if len(acc) < 4:
        return None, "insufficient_samples"

    mag = compute_magnitude(acc)

    centered = mag - mag.mean()

    if np.ptp(centered) <= 1e-12:
        return None, "constant_signal"

    window = np.hanning(len(mag))
    power = np.abs(np.fft.rfft(centered * window))**2
    freqs = np.fft.rfftfreq(len(mag), d=1/fs)

    if len(power) <= 1:
        return None, "insufficient_frequency_bins"

    peak_idx = 1 + np.argmax(power[1:])
    peak_hz = float(freqs[peak_idx])

    return peak_hz, "valid"


def magnitude_spectral_entropy(acc: np.ndarray, fs: float) -> Tuple[Optional[float], str]:
    """功率谱熵"""
    if not np.isfinite(acc).all():
        return None, "invalid_input"

    if len(acc) < 4:
        return None, "insufficient_samples"

    mag = compute_magnitude(acc)
    centered = mag - mag.mean()

    power = np.abs(np.fft.rfft(centered))**2

    power_sum = power.sum()
    if power_sum <= 1e-12:
        return None, "zero_power"

    prob = power / power_sum

    prob = prob[prob > 1e-12]
    entropy = -np.sum(prob * np.log2(prob))

    max_entropy = np.log2(len(power))
    if max_entropy > 0:
        entropy = entropy / max_entropy

    return float(entropy), "valid"


def autocorr_peak_lag(acc: np.ndarray, fs: float, min_lag_s: float = 0.3, max_lag_s: float = 2.0) -> Tuple[Optional[float], str]:
    """自相关峰时延"""
    if not np.isfinite(acc).all():
        return None, "invalid_input"

    if len(acc) < 10:
        return None, "insufficient_samples"

    mag = compute_magnitude(acc)
    centered = mag - mag.mean()

    if np.std(centered) <= 1e-12:
        return None, "constant_signal"

    autocorr = np.correlate(centered, centered, mode='full')
    autocorr = autocorr[len(autocorr)//2:]

    autocorr = autocorr / autocorr[0]

    min_lag_samples = int(min_lag_s * fs)
    max_lag_samples = int(min(max_lag_s * fs, len(autocorr) - 1))

    if max_lag_samples <= min_lag_samples:
        return None, "search_range_invalid"

    search_region = autocorr[min_lag_samples:max_lag_samples]

    peaks, _ = scipy_signal.find_peaks(search_region, height=0.05, prominence=0.05)

    if len(peaks) == 0:
        return None, "no_peak_found"

    first_peak_idx = peaks[0] + min_lag_samples
    lag_seconds = first_peak_idx / fs

    return float(lag_seconds), "valid"


COMPUTE_FUNCTIONS = {
    "acc_mag.rms.raw": magnitude_rms,
    "acc_mag.mean.raw": magnitude_mean,
    "acc_mag.std.raw": magnitude_std,
    "acc_x.mean": axis_mean,
    "acc_y.mean": axis_mean,
    "acc_z.mean": axis_mean,
    "acc_mag.peak_hz": magnitude_peak_frequency,
    "acc_mag.spectral_entropy": magnitude_spectral_entropy,
    "acc_mag.autocorr_peak_lag": autocorr_peak_lag,
    "gyro_mag.rms.raw": magnitude_rms,
    "gyro_mag.mean.raw": magnitude_mean,
    "gyro_mag.std.raw": magnitude_std,
    "gyro_mag.peak_hz": magnitude_peak_frequency,
    "gyro_mag.spectral_entropy": magnitude_spectral_entropy,
    "gyro_mag.autocorr_peak_lag": autocorr_peak_lag,
}


FEATURE_COLUMNS = ["window_id", "feature_id", "value", "unit", "valid", "reason", "feature_version"]


def extraction_plan(feature_ids=None):
    if not FEATURE_REGISTRY:
        build_registry()
    selected = None if feature_ids is None else set(feature_ids)
    return [spec for fid, spec in FEATURE_REGISTRY.items() if selected is None or fid in selected]


def window_feature_rows(window_data, channels, fs, window_id, plan):
    from .extended import signal_features, dynamic_features, signal_features_many, highpass

    window_data = np.asarray(window_data, dtype=float)
    if window_data.ndim != 2 or window_data.shape[1] != len(channels) or len(set(channels)) != len(channels):
        raise ValueError("window shape or channel identities are invalid")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("sampling rate must be finite and positive")
    by_channel = {ch:window_data[:, i] for i,ch in enumerate(channels)}
    inputs, computed, signals = {}, {}, {}
    acc_triad = ("acc_x", "acc_y", "acc_z")
    dyn_acc = None
    if all(ch in by_channel for ch in acc_triad) and fs > .6 and len(window_data) >= 20:
        triad_arr = np.column_stack([by_channel[ch] for ch in acc_triad])
        if np.isfinite(triad_arr).all():
            try:
                dyn_acc = highpass(triad_arr, fs)
            except (ValueError, FloatingPointError):
                dyn_acc = None
    for spec in plan:
        channels_key = tuple(spec.input_channels)
        if channels_key not in inputs:
            if not all(ch in by_channel for ch in channels_key):
                inputs[channels_key] = None
            elif len(channels_key) == 1:
                inputs[channels_key] = by_channel[channels_key[0]]
            else:
                inputs[channels_key] = np.column_stack([by_channel[ch] for ch in channels_key])
        values = inputs[channels_key]
        key = (channels_key, spec.compute_fn)
        if (spec.compute_fn not in (signal_features, dynamic_features) or key in computed
                or key in signals or values is None or len(values) < spec.min_samples):
            continue
        if not np.isfinite(values).all() or (spec.compute_fn is dynamic_features and fs <= .6):
            computed[key] = {}
            continue
        if spec.compute_fn is dynamic_features:
            if dyn_acc is not None and channels_key == acc_triad:
                values = dyn_acc
            elif dyn_acc is not None and len(channels_key) == 1 and channels_key[0] in acc_triad:
                values = dyn_acc[:, acc_triad.index(channels_key[0])]
            else:
                try:
                    values = highpass(values, fs)
                except (ValueError, FloatingPointError) as exc:
                    computed[key] = {s.feature_id.split(".", 1)[1]: (None, f"error: {exc}")
                                     for s in plan if tuple(s.input_channels) == channels_key and s.compute_fn is dynamic_features}
                    continue
        signals[key] = np.linalg.norm(values, axis=1) if values.ndim == 2 else values
    if signals:
        try:
            computed.update(zip(signals, signal_features_many(np.stack(list(signals.values())), fs)))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass

    for spec in plan:
        channels_key = tuple(spec.input_channels)
        values = inputs[channels_key]
        fn = spec.compute_fn or COMPUTE_FUNCTIONS.get(spec.feature_id)
        value = None
        if values is None:
            status = "missing_channels"
        elif len(channels_key) != 1 and spec.version != "zara-v1" and not (
                len(channels_key) == 3 and all(ch.startswith(("acc_", "gyro_")) for ch in channels_key)):
            status = "unsupported_channel_combination"
        elif fn is None:
            status = "compute_function_not_implemented"
        elif len(values) < spec.min_samples:
            status = "insufficient_samples"
        else:
            try:
                if spec.version == "zara-v1":
                    key = (channels_key, fn)
                    if key not in computed:
                        computed[key] = fn(values, fs)
                    metric = spec.feature_id.split(".", 1)[1]
                    value, status = computed[key].get(metric, (None, "unavailable"))
                else:
                    value, status = fn(values, fs)
            except Exception as exc:
                status = f"error: {exc}"
        valid = status == "valid" and value is not None and np.isfinite(value)
        yield (window_id, spec.feature_id, value, spec.unit, valid, status, spec.version)


def extract_batch_features(windows, channels, fs, window_ids, plan):
    """Vectorized multi-window extraction matching window_feature_rows exactly."""
    from .extended import signal_features, dynamic_features, signal_features_many, highpass, correlation_features
    windows = np.asarray(windows, dtype=float)
    n_win, n_time, n_ch = windows.shape
    if n_win == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    ch_index = {ch: i for i, ch in enumerate(channels)}
    sig_groups = []
    seen_sig = set()
    for spec in plan:
        ck = tuple(spec.input_channels)
        key = (ck, spec.compute_fn)
        if spec.compute_fn in (signal_features, dynamic_features) and key not in seen_sig:
            if all(ch in ch_index for ch in ck):
                seen_sig.add(key)
                sig_groups.append((ck, spec.compute_fn, spec.min_samples))

    batch_computed = {}
    if sig_groups:
        acc_triad = ("acc_x", "acc_y", "acc_z")
        dyn_acc_batch = None
        if all(ch in ch_index for ch in acc_triad) and fs > .6 and n_time >= 20:
            acc_idx = [ch_index[c] for c in acc_triad]
            acc_arr = windows[:, :, acc_idx]
            finite_acc = np.isfinite(acc_arr).all(axis=(1, 2))
            if finite_acc.any():
                dyn_acc_batch = np.full_like(acc_arr, np.nan)
                try:
                    from scipy import signal as sp_sig
                    from .extended import _filter
                    dyn_acc_batch[finite_acc] = sp_sig.sosfiltfilt(_filter(fs, "highpass"), acc_arr[finite_acc], axis=1)
                except (ValueError, FloatingPointError):
                    dyn_acc_batch = None

        stacked_signals = []
        stacked_keys = []
        for ck, fn, min_s in sig_groups:
            if n_time < min_s or (fn is dynamic_features and fs <= .6):
                continue
            idxs = [ch_index[c] for c in ck]
            raw = windows[:, :, idxs[0]] if len(idxs) == 1 else windows[:, :, idxs]
            finite_mask = np.isfinite(raw).all(axis=tuple(range(1, raw.ndim)))
            valid_win = np.flatnonzero(finite_mask)
            if not len(valid_win):
                continue
            sub = raw[valid_win]
            if fn is dynamic_features:
                if dyn_acc_batch is not None and ck == acc_triad:
                    sub = dyn_acc_batch[valid_win]
                elif dyn_acc_batch is not None and len(ck) == 1 and ck[0] in acc_triad:
                    sub = dyn_acc_batch[valid_win, :, acc_triad.index(ck[0])]
                else:
                    try:
                        from scipy import signal as sp_sig
                        from .extended import _filter
                        sub = sp_sig.sosfiltfilt(_filter(fs, "highpass"), sub, axis=1)
                    except (ValueError, FloatingPointError):
                        continue
            sig_2d = np.linalg.norm(sub, axis=2) if sub.ndim == 3 else sub
            stacked_signals.append(sig_2d)
            for wi in valid_win:
                stacked_keys.append((int(wi), ck, fn))

        if stacked_signals:
            try:
                all_sigs = np.vstack(stacked_signals)
                all_res = signal_features_many(all_sigs, fs)
                for k, res in zip(stacked_keys, all_res):
                    batch_computed[k] = res
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                batch_computed = {}

    corr_cache = {}
    has_corr = any(spec.compute_fn is correlation_features for spec in plan)
    if has_corr:
        for wi in range(n_win):
            w = windows[wi]
            if np.isfinite(w).all():
                stds = np.std(w, axis=0)
                if np.all(stds > 1e-12):
                    corr_cache[wi] = np.corrcoef(w.T)

    rows = []
    for wi, wid in enumerate(window_ids):
        w = windows[wi]
        by_channel = {ch: w[:, i] for i, ch in enumerate(channels)}
        inputs = {}
        local_computed = {}
        for spec in plan:
            ck = tuple(spec.input_channels)
            if ck not in inputs:
                if not all(ch in by_channel for ch in ck):
                    inputs[ck] = None
                elif len(ck) == 1:
                    inputs[ck] = by_channel[ck[0]]
                else:
                    inputs[ck] = np.column_stack([by_channel[ch] for ch in ck])
            values = inputs[ck]
            fn = spec.compute_fn or COMPUTE_FUNCTIONS.get(spec.feature_id)
            value = None
            if values is None:
                status = "missing_channels"
            elif len(ck) != 1 and spec.version != "zara-v1" and not (
                    len(ck) == 3 and all(ch.startswith(("acc_", "gyro_")) for ch in ck)):
                status = "unsupported_channel_combination"
            elif fn is None:
                status = "compute_function_not_implemented"
            elif len(values) < spec.min_samples:
                status = "insufficient_samples"
            else:
                try:
                    if spec.version == "zara-v1":
                        if fn is correlation_features and wi in corr_cache and len(ck) == 2:
                            value = float(corr_cache[wi][ch_index[ck[0]], ch_index[ck[1]]])
                            status = "valid"
                        else:
                            bkey = (wi, ck, fn)
                            if bkey in batch_computed:
                                res = batch_computed[bkey]
                            else:
                                lkey = (ck, fn)
                                if lkey not in local_computed:
                                    local_computed[lkey] = fn(values, fs)
                                res = local_computed[lkey]
                            metric = spec.feature_id.split(".", 1)[1]
                            value, status = res.get(metric, (None, "unavailable"))
                    else:
                        value, status = fn(values, fs)
                except Exception as exc:
                    status = f"error: {exc}"
            valid = status == "valid" and value is not None and np.isfinite(value)
            rows.append((wid, spec.feature_id, value, spec.unit, valid, status, spec.version))
    return pd.DataFrame.from_records(rows, columns=FEATURE_COLUMNS)


def _cpu_workers():
    import os
    return max(1, int(os.environ.get("HAR_CPU_WORKERS", str(min(8, os.cpu_count() or 1)))))


def _extract_batch_worker(args):
    batch, arr_slice, feature_ids, channels = args
    plan = extraction_plan(feature_ids)
    if channels is None:
        n_ch = arr_slice.shape[2] if arr_slice.ndim == 3 else 6
        channels = ["acc_x", "acc_y", "acc_z"] if n_ch == 3 else ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
    fs_vals = batch.fs_used.to_numpy()
    if len(batch) > 0 and np.all(fs_vals == fs_vals[0]):
        frame = extract_batch_features(arr_slice, channels, float(fs_vals[0]), batch.window_id.tolist(), plan)
    else:
        rows = (
            row
            for i, (wid, fs) in enumerate(zip(batch.window_id, batch.fs_used))
            for row in window_feature_rows(arr_slice[i], channels, fs, wid, plan)
        )
        frame = pd.DataFrame.from_records(rows, columns=FEATURE_COLUMNS)
    for key in ("dataset_id", "subject_id", "recording_id", "position", "preprocess_id", "activity"):
        if key in batch:
            frame[key] = np.repeat(batch[key].to_numpy(), len(plan))
    return frame


def extract_features(metadata, arrays, feature_ids=None, channels=None):
    from concurrent.futures import ThreadPoolExecutor
    if len(metadata) != len(arrays):
        raise ValueError("window metadata and signals must have equal length")
    chunks = [
        (metadata.iloc[start : start + 128], arrays[start : start + 128], feature_ids, channels)
        for start in range(0, len(metadata), 128)
    ]
    workers = _cpu_workers()
    if workers > 1 and len(metadata) >= 512 and len(chunks) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            frames = list(ex.map(_extract_batch_worker, chunks))
    else:
        frames = [_extract_batch_worker(chunk) for chunk in chunks]
    return pd.concat(frames, ignore_index=True)
