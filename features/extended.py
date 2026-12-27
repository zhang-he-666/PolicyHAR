"""ZARA-inspired physical features with explicit units and unavailable values.

Definitions follow uci_importance.ipynb's time, Welch, STFT, ACF, jerk and
correlation families. Inputs retain physical amplitudes. Frequencies and delays
use the supplied sampling rate. No labels or fitted statistics enter extraction.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy import signal, stats


_trapezoid = getattr(np, "trapezoid", None) or np.trapz

BANDS = {"low": (0., .5), "mid": (.5, 3.), "high": (3., 15.)}
DEFINITIONS = {
    "mean": "arithmetic mean", "median": "50th percentile", "std": "sample standard deviation, ddof=1",
    "variance": "sample variance, ddof=1", "rms": "sqrt(mean(x²))", "peak": "maximum absolute value",
    "ptp": "maximum minus minimum", "iqr": "75th minus 25th percentile",
    "skew": "bias-corrected skewness", "kurtosis": "bias-corrected Pearson kurtosis",
    "slope": "least-squares slope against time in seconds", "zero_cross_rate": "mean-centered sign changes per second",
    "jerk_rms": "RMS of diff(x)*fs", "jerk_peak": "maximum absolute diff(x)*fs",
    "peak_hz": "non-DC Welch PSD maximum", "centroid_hz": "Welch power-weighted frequency",
    "spectral_entropy": "Welch base-2 entropy divided by log2(bin count)",
    "autocorr_peak_lag": "first local ACF maximum in 0.1–2 seconds",
    "stft_energy_mean": "mean across unpadded STFT frames of summed squared magnitude",
    "stft_energy_std": "population std across unpadded STFT frames of summed squared magnitude",
}


def signal_features(values, fs):
    x = np.linalg.norm(values, axis=1) if values.ndim == 2 else values
    x = np.asarray(x, dtype=float)
    if len(x) < 4 or not np.isfinite(x).all():
        return {}
    return signal_features_many(x[None, :], fs)[0]


def signal_features_many(x, fs):
    """Compute independent finite signals of equal length along the last axis."""
    x = np.asarray(x, dtype=float)
    n = x.shape[1]
    mean = x.mean(axis=1)
    centered = x - mean[:, None]
    span = np.ptp(x, axis=1)
    varying = span > 1e-12
    jerk = np.diff(x, axis=1) * fs
    q25, median, q75 = np.percentile(x, [25, 50, 75], axis=1)
    variance = np.var(x, axis=1, ddof=1)
    t = np.arange(n, dtype=float) / fs
    t_c = t - t.mean()
    slope = (centered @ t_c) / float(t_c @ t_c)
    out = dict(mean=mean, median=median, std=np.sqrt(variance), variance=variance,
               rms=np.sqrt(np.mean(x*x, axis=1)), peak=np.max(np.abs(x), axis=1),
               ptp=span, iqr=q75-q25, slope=slope,
               zero_cross_rate=np.sum(centered[:,:-1]*centered[:,1:] < 0, axis=1)/((n-1)/fs),
               jerk_rms=np.sqrt(np.mean(jerk*jerk, axis=1)), jerk_peak=np.max(np.abs(jerk), axis=1))
    available = {}
    for name, fn, kwargs in (("skew", stats.skew, {}), ("kurtosis", stats.kurtosis, {"fisher":False})):
        values = np.zeros(len(x))
        if varying.any():
            values[varying] = fn(x[varying], axis=1, bias=False, **kwargs)
        out[name], available[name] = values, varying

    segment = min(256, n)
    freqs, psd = signal.welch(x, fs=fs, nperseg=segment,
                              nfft=max(256, 2**int(np.ceil(np.log2(segment)))), detrend="constant")
    total = _trapezoid(psd, freqs, axis=1)
    dynamic = varying & (total > 1e-12)
    out["peak_hz"] = freqs[1+np.argmax(psd[:,1:], axis=1)]
    out["centroid_hz"] = np.sum(freqs*psd, axis=1)/np.where(dynamic, psd.sum(axis=1), 1.)
    entropy = np.zeros(len(x))
    if dynamic.any():
        p = psd[dynamic]
        p = p / p.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy[dynamic] = -np.sum(np.where(p > 0, p * np.log2(p), 0.0), axis=1) / np.log2(len(freqs))
    out["spectral_entropy"] = entropy
    for key in ("peak_hz", "centroid_hz", "spectral_entropy"):
        available[key] = dynamic
    for band, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs <= hi)
        resolved = fs/2 >= hi and mask.sum() >= 2
        power = _trapezoid(psd[:,mask], freqs[mask], axis=1) if resolved else np.zeros(len(x))
        key = "band_" + band
        out[key+"_power"] = power
        available[key+"_power"] = np.full(len(x), resolved)
        out[key+"_ratio"] = power/np.where(dynamic, total, 1.)
        available[key+"_ratio"] = dynamic & resolved

    lag = np.zeros(len(x))
    if dynamic.any():
        dyn_idx = np.flatnonzero(dynamic)
        c_dyn = centered[dyn_idx]
        nfft_acf = 1 << (2 * n - 1).bit_length()
        spec_acf = np.fft.rfft(c_dyn, n=nfft_acf, axis=1)
        acf_all = np.fft.irfft(spec_acf.real * spec_acf.real + spec_acf.imag * spec_acf.imag, n=nfft_acf, axis=1)[:, :n]
        lo_lag = max(1, int(np.ceil(0.1 * fs)))
        hi_lag = min(n - 2, int(np.floor(2.0 * fs)))
        if hi_lag >= lo_lag:
            for j, i in enumerate(dyn_idx):
                sub = acf_all[j, lo_lag - 1 : hi_lag + 2]
                peaks, _ = signal.find_peaks(sub)
                if len(peaks):
                    lag[i] = (peaks[0] + lo_lag - 1) / fs
    out["autocorr_peak_lag"], available["autocorr_peak_lag"] = lag, lag > 0
    _, _, spectrum = signal.stft(centered, fs=fs, nperseg=min(128,n), boundary=None, padded=False)
    energies = (np.abs(spectrum)**2).sum(axis=1)
    out["stft_energy_mean"] = energies.mean(axis=1)
    out["stft_energy_std"] = energies.std(axis=1)
    return [{key: (float(values[i]), "valid") if key not in available or available[key][i]
             else (None, "unavailable") for key,values in out.items()} for i in range(len(x))]


def correlation_features(values, fs):
    if not np.isfinite(values).all() or np.any(np.std(values, axis=0) <= 1e-12):
        return {"corr": (None, "constant_or_invalid_channel")}
    return {"corr": (float(np.corrcoef(values.T)[0, 1]), "valid")}


def magnitude_cross_features(values, fs):
    if not np.isfinite(values).all():
        return {}
    acc = np.linalg.norm(values[:, :3], axis=1)
    gyro = np.linalg.norm(values[:, 3:], axis=1)
    corr = correlation_features(np.column_stack([acc,gyro]), fs)["corr"]
    denominator = np.sqrt(np.mean(gyro*gyro))
    ratio = (float(np.sqrt(np.mean(acc*acc)) / denominator), "valid") if denominator > 1e-12 else (None, "zero_gyro_energy")
    return {"magnitude_corr": corr, "intensity_ratio": ratio}


@lru_cache(maxsize=32)
def _filter(fs, kind):
    return signal.butter(3, .3, fs=fs, btype=kind, output="sos")


def highpass(values, fs):
    return signal.sosfiltfilt(_filter(fs, "highpass"), values, axis=0)


def dynamic_features(values, fs):
    if len(values) < 20 or fs <= .6 or not np.isfinite(values).all():
        return {}
    dynamic = highpass(values, fs)
    return signal_features(dynamic, fs)


def gravity_features(values, fs):
    if not np.isfinite(values).all() or len(values) < 20 or fs <= .6:
        return {}
    gravity = signal.sosfiltfilt(_filter(fs, "lowpass"), values, axis=0)
    magnitude = np.linalg.norm(gravity, axis=1)
    if np.any(magnitude <= 1e-12):
        return {}
    angles = np.arccos(np.clip(gravity / magnitude[:, None], -1., 1.))
    return {f"tilt_{axis}_{stat}": (float(fn(angles[:, i])), "valid")
            for i, axis in enumerate("xyz") for stat, fn in (("mean", np.mean), ("std", np.std))}


def register_extended(registry, register, spec_type, family):
    """Build one shared schema for source and query extraction."""
    for sensor, unit in (("acc", "m/s²"), ("gyro", "rad/s"), ("acc_dyn", "m/s²")):
        source = "acc" if sensor == "acc_dyn" else sensor
        triad = [f"{source}_{a}" for a in "xyz"]
        for axis in ("x", "y", "z", "mag"):
            channels = triad if axis == "mag" else [f"{source}_{axis}"]
            prefix = f"{sensor}_{axis}"
            metrics = {"mean": unit, "median": unit, "std": unit, "rms": unit,
                       "peak": unit, "variance": f"({unit})²", "ptp": unit, "iqr": unit, "skew": "dimensionless",
                       "kurtosis": "dimensionless", "slope": unit + "/s",
                       "zero_cross_rate": "1/s", "jerk_rms": unit + "/s", "jerk_peak": unit + "/s",
                       "peak_hz": "Hz", "centroid_hz": "Hz", "spectral_entropy": "dimensionless",
                       "autocorr_peak_lag": "s", "stft_energy_mean": f"({unit})²",
                       "stft_energy_std": f"({unit})²"}
            for band in BANDS:
                metrics[f"band_{band}_power"] = f"({unit})²"
                metrics[f"band_{band}_ratio"] = "dimensionless"
            for metric, metric_unit in metrics.items():
                fid = prefix + "." + metric
                if fid in registry or fid + ".raw" in registry:
                    continue
                spectral = metric.startswith(("band_", "stft_")) or metric in ("peak_hz", "centroid_hz", "spectral_entropy")
                temporal = metric in ("autocorr_peak_lag", "zero_cross_rate", "jerk_rms", "jerk_peak")
                fam = family.FREQUENCY_DOMAIN if spectral else family.TEMPORAL_STRUCTURE if temporal else family.TIME_DOMAIN
                fn = dynamic_features if sensor == "acc_dyn" else signal_features
                definition = DEFINITIONS.get(metric)
                if definition is None:
                    band = metric.split("_")[1]
                    definition = f"mean-centered Welch integrated power in {BANDS[band]} Hz"
                    if metric.endswith("ratio"):
                        definition += " divided by total mean-centered power"
                description = f"{prefix}: {definition}. Welch Hann window, nperseg=min(256,N), nfft>=256; STFT nperseg=min(128,N)"
                if sensor == "acc_dyn":
                    description += ", window-local 0.3 Hz order-3 Butterworth highpass"
                register(spec_type(fid, fam, description, metric_unit,
                                   channels, 20 if sensor == "acc_dyn" else 4, fn, version="zara-v1",
                                   invalid_conditions=["nonfinite or short input", "unresolved frequency band or constant periodic signal"]))
        if sensor == "acc":
            for axis in "xyz":
                for stat in ("mean", "std"):
                    register(spec_type(f"acc.tilt_{axis}_{stat}", family.CROSS_CHANNEL,
                                       f"0.3 Hz window-local gravity tilt {axis} {stat}", "rad", triad, 20,
                                       gravity_features, version="zara-v1", invalid_conditions=["zero gravity estimate"]))
    channels = [f"{s}_{a}" for s in ("acc", "gyro") for a in "xyz"]
    for metric, unit in (("magnitude_corr", "dimensionless"), ("intensity_ratio", "(m/s²)/(rad/s)")):
        register(spec_type("acc_gyro." + metric, family.CROSS_CHANNEL, f"acceleration/gyro magnitude {metric}",
                           unit, channels, 4, magnitude_cross_features, version="zara-v1",
                           invalid_conditions=["constant channel or zero gyro energy"]))
    for a, b in combinations(channels, 2):
        register(spec_type(f"{a}_{b}.corr", family.CROSS_CHANNEL, f"Pearson correlation of {a}, {b}",
                           "dimensionless", [a,b], 4, correlation_features, version="zara-v1",
                           invalid_conditions=["constant or nonfinite channel"]))
