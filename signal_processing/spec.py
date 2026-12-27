"""Identity of the physical window transform shared by construction and inference."""
import hashlib
import json
import math


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def window_spec(window_seconds=5., stride_seconds=2.5, target_fs=50., max_gap_seconds=.1,
                channels=("acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"),
                units=None, version="strict-window-v2"):
    channels = list(channels)
    units = units or {c: "m/s²" if c.startswith("acc_") else "rad/s" for c in channels}
    spec = dict(version=version, window_seconds=float(window_seconds), stride_seconds=float(stride_seconds),
                target_fs=float(target_fs), max_gap_seconds=float(max_gap_seconds), channels=channels,
                units=dict(units), interpolation="within_window_linear", resampling="scipy_resample_poly",
                boundary="half_open_current_window", amplitude="physical_SI")
    spec["id"] = identity(spec)
    validate_spec(spec)
    return spec


def validate_spec(spec):
    required = {"id","version","window_seconds","stride_seconds","target_fs","max_gap_seconds",
                "channels","units","interpolation","resampling","boundary","amplitude"}
    if not required <= spec.keys() or spec["id"] != identity({k:v for k,v in spec.items() if k != "id"}):
        raise ValueError("missing or inconsistent preprocessing identity; rebuild source windows")
    if any(not math.isfinite(spec[k]) or spec[k] <= 0 for k in ("window_seconds","stride_seconds","target_fs")):
        raise ValueError("invalid physical window specification")
    if (not math.isfinite(spec["max_gap_seconds"]) or spec["max_gap_seconds"] < 0 or
            len(set(spec["channels"])) != len(spec["channels"]) or set(spec["channels"]) != set(spec["units"])):
        raise ValueError("invalid channel or interpolation specification")
    supported = dict(interpolation="within_window_linear",resampling="scipy_resample_poly",
                     boundary="half_open_current_window",amplitude="physical_SI")
    if any(spec[k] != v for k,v in supported.items()):
        raise ValueError("unsupported preprocessing implementation")
    for channel in spec["channels"]:
        unit = "m/s²" if channel.startswith("acc_") else "rad/s" if channel.startswith("gyro_") else None
        if spec["units"][channel] != unit:
            raise ValueError("convert physical channels to canonical SI units before window processing")
