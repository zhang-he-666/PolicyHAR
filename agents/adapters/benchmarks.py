"""Adapters for USC-HAD, DSADS, and WISDM cross-person HAR benchmarks.

All loaders convert raw sensor streams to canonical SI units:
  - acc_x, acc_y, acc_z: m/s^2
  - gyro_x, gyro_y, gyro_z: rad/s
matching CHANNEL_ORDER = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z").
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import signal as sp_sig

from signal_processing.spec import validate_spec


USCHAD_ACTIVITY_MAP = {
    1: "walking-forward",
    2: "walking-left",
    3: "walking-right",
    4: "walking-upstairs",
    5: "walking-downstairs",
    6: "run",
    7: "jump",
    8: "sitting",
    9: "standing",
    10: "sleeping",
    11: "elevator-up",
    12: "elevator-down",
}
USCHAD_LABELS = tuple(USCHAD_ACTIVITY_MAP[k] for k in sorted(USCHAD_ACTIVITY_MAP))
USCHAD_NATIVE_FS = 100.0
_G_TO_MS2 = 9.80665
_DEG_TO_RAD = math.pi / 180.0
_USCHAD_FILE_RE = re.compile(r"^a(\d+)t(\d+)\.mat$", re.IGNORECASE)


def _resample_if_needed(arr: np.ndarray, native_fs: float, target_fs: float) -> np.ndarray:
    if abs(native_fs - target_fs) < 1e-6:
        return arr.astype(np.float32, copy=False)
    ratio = Fraction(target_fs / native_fs).limit_denominator(1000)
    return sp_sig.resample_poly(arr, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)


def prepare_uschad(
    data_root: str | Path,
    preprocess: dict,
    subjects: list[str],
    labels: tuple[str, ...] = USCHAD_LABELS,
    source: bool = True,
):
    validate_spec(preprocess)
    target_fs = float(preprocess["target_fs"])
    if target_fs > USCHAD_NATIVE_FS:
        raise ValueError(f"USC-HAD target_fs={target_fs} exceeds native {USCHAD_NATIVE_FS} Hz")
    win_len = int(round(preprocess["window_seconds"] * target_fs))
    step = int(round(preprocess["stride_seconds"] * target_fs))
    allowed = set(labels)

    base = Path(data_root) / "USC-HAD" / "USC-HAD"
    if not base.is_dir():
        raise ValueError(f"missing USC-HAD directory: {base}")

    rows, arrays, truth = [], [], []
    for raw_sid in subjects:
        sid = str(raw_sid).replace("Subject", "").strip()
        sub_dir = base / f"Subject{sid}"
        if not sub_dir.is_dir():
            raise ValueError(f"missing USC-HAD subject directory: {sub_dir}")
        subject_id = f"USCHAD:{sid}"
        kept = 0
        for mat_path in sorted(sub_dir.glob("*.mat")):
            m = _USCHAD_FILE_RE.match(mat_path.name)
            if not m:
                continue
            act_num, trial_num = int(m.group(1)), int(m.group(2))
            label = USCHAD_ACTIVITY_MAP.get(act_num)
            if label not in allowed:
                continue
            mat = sio.loadmat(mat_path)
            raw = np.asarray(mat["sensor_readings"], dtype=np.float64)
            if raw.ndim != 2 or raw.shape[1] < 6 or len(raw) == 0:
                continue
            sig = raw[:, :6].copy()
            sig[:, :3] *= _G_TO_MS2
            sig[:, 3:6] *= _DEG_TO_RAD
            sig = _resample_if_needed(sig, USCHAD_NATIVE_FS, target_fs)
            if len(sig) < win_len:
                continue
            rec_id = f"USCHAD:s{sid}:a{act_num}t{trial_num}"
            for idx, start in enumerate(range(0, len(sig) - win_len + 1, step)):
                w = sig[start : start + win_len]
                if not np.isfinite(w).all():
                    continue
                wid = f"{rec_id}:w{idx:04d}"
                meta = dict(
                    window_id=wid,
                    dataset_id="USCHAD",
                    subject_id=subject_id,
                    recording_id=rec_id,
                    position="hip",
                    fs_native=USCHAD_NATIVE_FS,
                    fs_used=target_fs,
                    preprocess_id=preprocess["id"],
                )
                if source:
                    meta["activity"] = label
                else:
                    truth.append(
                        dict(window_id=wid, dataset_id="USCHAD", domain=subject_id, label=label, eligible=True)
                    )
                rows.append(meta)
                arrays.append(w.astype(np.float32, copy=False))
                kept += 1
        print(f"prepared {subject_id}: {kept} {'source' if source else 'blind'} windows", flush=True)

    if not rows:
        raise ValueError("USC-HAD: no usable windows found")
    return pd.DataFrame(rows), np.stack(arrays), pd.DataFrame(truth)


DSADS_ACTIVITY_MAP = {
    "a01": "sitting",
    "a02": "standing",
    "a03": "lying_on_back",
    "a04": "lying_on_right",
    "a05": "ascending_stairs",
    "a06": "descending_stairs",
    "a07": "standing_in_elevator",
    "a08": "moving_in_elevator",
    "a09": "walking_in_parking_lot",
    "a10": "walking_treadmill_flat",
    "a11": "walking_treadmill_inclined",
    "a12": "running_treadmill",
    "a13": "exercising_stepper",
    "a14": "exercising_cross_trainer",
    "a15": "cycling_horizontal",
    "a16": "cycling_vertical",
    "a17": "rowing",
    "a18": "jumping",
    "a19": "playing_basketball",
}
DSADS_LABELS = tuple(DSADS_ACTIVITY_MAP[k] for k in sorted(DSADS_ACTIVITY_MAP))
DSADS_POS_COLS = {
    "torso": slice(0, 6),
    "right_arm": slice(9, 15),
    "left_arm": slice(18, 24),
    "right_leg": slice(27, 33),
    "left_leg": slice(36, 42),
}
DSADS_POSITIONS = tuple(sorted(DSADS_POS_COLS))
DSADS_NATIVE_FS = 25.0


def prepare_dsads(
    data_root: str | Path,
    preprocess: dict,
    positions: list[str] | tuple[str, ...] = DSADS_POSITIONS,
    subjects: list[str] | None = None,
    labels: tuple[str, ...] = DSADS_LABELS,
    source: bool = True,
    max_segments_per_subject_class: int | None = None,
):
    validate_spec(preprocess)
    target_fs = float(preprocess["target_fs"])
    if target_fs > DSADS_NATIVE_FS:
        raise ValueError(f"DSADS target_fs={target_fs} exceeds native {DSADS_NATIVE_FS} Hz")
    positions = tuple(sorted(positions))
    if not set(positions) <= set(DSADS_POS_COLS):
        raise ValueError(f"unknown DSADS positions: {positions}")
    base = Path(data_root) / "DSADS" / "data"
    if not base.is_dir():
        raise ValueError(f"missing DSADS directory: {base}")
    subjects = [str(s) if str(s).startswith("p") else f"p{s}" for s in (subjects or [f"p{i}" for i in range(1, 9)])]
    allowed = set(labels)
    expected_len = int(round(5.0 * target_fs))

    rows, truth = [], []
    arrays = {p: [] for p in positions}
    for sid in subjects:
        subject_id = f"DSADS:{sid}"
        kept = 0
        for act_code, label in sorted(DSADS_ACTIVITY_MAP.items()):
            if label not in allowed:
                continue
            seg_dir = base / act_code / sid
            if not seg_dir.is_dir():
                raise ValueError(f"missing DSADS directory: {seg_dir}")
            seg_files = sorted(seg_dir.glob("s*.txt"))
            if max_segments_per_subject_class is not None and len(seg_files) > max_segments_per_subject_class:
                idx = np.linspace(0, len(seg_files) - 1, max_segments_per_subject_class, dtype=int)
                seg_files = [seg_files[i] for i in idx]
            for seg_path in seg_files:
                raw = np.loadtxt(seg_path, delimiter=",", dtype=np.float32)
                if raw.ndim != 2 or raw.shape[1] < 42 or not np.isfinite(raw[:, :42]).all():
                    continue
                eid = f"DSADS:{sid}:{act_code}:{seg_path.stem}"
                rec_id = f"DSADS:{sid}:{act_code}"
                pos_arrs = {}
                valid_event = True
                for p in positions:
                    arr = _resample_if_needed(raw[:, DSADS_POS_COLS[p]], DSADS_NATIVE_FS, target_fs)
                    if len(arr) != expected_len or not np.isfinite(arr).all():
                        valid_event = False
                        break
                    pos_arrs[p] = arr
                if not valid_event:
                    continue
                for p in positions:
                    row = dict(
                        event_id=eid,
                        window_id=f"{eid}:{p}",
                        dataset_id="DSADS",
                        subject_id=subject_id,
                        recording_id=rec_id,
                        position=p,
                        fs_native=DSADS_NATIVE_FS,
                        fs_used=target_fs,
                        preprocess_id=preprocess["id"],
                    )
                    if source:
                        row["activity"] = label
                    rows.append(row)
                    arrays[p].append(pos_arrs[p])
                if not source:
                    truth.append(
                        dict(window_id=eid, dataset_id="DSADS", domain=subject_id, label=label, eligible=True)
                    )
                kept += 1
        print(f"prepared {subject_id}: {kept} {'source' if source else 'blind'} events", flush=True)

    if not rows:
        raise ValueError("DSADS: no usable events found")
    return pd.DataFrame(rows), {p: np.stack(v) for p, v in arrays.items()}, pd.DataFrame(truth)


WISDM_ACTIVITY_MAP = {
    "A": "walking",
    "B": "jogging",
    "C": "stairs",
    "D": "sitting",
    "E": "standing",
    "F": "typing",
    "G": "teeth",
    "H": "soup",
    "I": "chips",
    "J": "pasta",
    "K": "drinking",
    "L": "sandwich",
    "M": "kicking",
    "O": "catch",
    "P": "dribbling",
    "Q": "writing",
    "R": "clapping",
    "S": "folding",
}
WISDM_LABELS = tuple(WISDM_ACTIVITY_MAP[k] for k in sorted(WISDM_ACTIVITY_MAP))
WISDM_NATIVE_FS = 20.0


def _read_wisdm_sensor(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=["subject", "code", "ts", "x", "y", "z"],
        dtype={"subject": str, "code": str, "ts": np.float64, "x": np.float64, "y": np.float64, "z": str},
        on_bad_lines="skip",
    )
    df["z"] = pd.to_numeric(df["z"].str.rstrip("; \r\n"), errors="coerce")
    df["ts"] = df["ts"] * 1e-9
    df = df.dropna(subset=["code", "ts", "x", "y", "z"])
    return df


def _interp_wisdm_pair(acc_df: pd.DataFrame, gyr_df: pd.DataFrame, target_fs: float, max_gap_s: float = 0.5):
    """Align accel and gyro streams of one activity onto a uniform target_fs grid."""
    a = acc_df.sort_values("ts").drop_duplicates("ts")
    g = gyr_df.sort_values("ts").drop_duplicates("ts")
    if len(a) < 10 or len(g) < 10:
        return []
    at, gt = a["ts"].to_numpy(), g["ts"].to_numpy()
    av = a[["x", "y", "z"]].to_numpy(dtype=np.float64)
    gv = g[["x", "y", "z"]].to_numpy(dtype=np.float64)
    t_lo = max(float(at[0]), float(gt[0]))
    t_hi = min(float(at[-1]), float(gt[-1]))
    if t_hi <= t_lo:
        return []

    dt = 1.0 / target_fs
    grid = np.arange(t_lo, t_hi, dt, dtype=np.float64)
    if len(grid) < 10:
        return []

    def _valid_mask(ts_arr: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(ts_arr, grid, side="right")
        left = np.clip(idx - 1, 0, len(ts_arr) - 1)
        right = np.clip(idx, 0, len(ts_arr) - 1)
        return ((grid - ts_arr[left]) <= max_gap_s) & ((ts_arr[right] - grid) <= max_gap_s)

    valid = _valid_mask(at) & _valid_mask(gt)
    if not valid.any():
        return []

    padded = np.r_[False, valid, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    segments = []
    for s, e in zip(starts, ends):
        if e - s < 10:
            continue
        tg = grid[s:e]
        out = np.empty((len(tg), 6), dtype=np.float32)
        for c in range(3):
            out[:, c] = np.interp(tg, at, av[:, c])
            out[:, c + 3] = np.interp(tg, gt, gv[:, c])
        if np.isfinite(out).all():
            segments.append(out)
    return segments


def prepare_wisdm(
    data_root: str | Path,
    preprocess: dict,
    subjects: list[str],
    device: str = "watch",
    labels: tuple[str, ...] = WISDM_LABELS,
    source: bool = True,
    max_windows_per_subject_class: int | None = None,
):
    validate_spec(preprocess)
    target_fs = float(preprocess["target_fs"])
    if target_fs > WISDM_NATIVE_FS:
        raise ValueError(f"WISDM target_fs={target_fs} exceeds native {WISDM_NATIVE_FS} Hz")
    win_len = int(round(preprocess["window_seconds"] * target_fs))
    step = int(round(preprocess["stride_seconds"] * target_fs))
    allowed = set(labels)
    pos = "wrist" if device == "watch" else "pocket"

    raw_base = Path(data_root) / "WISDM" / "wisdm-dataset" / "wisdm-dataset" / "raw" / device
    if not raw_base.is_dir():
        raise ValueError(f"missing WISDM directory: {raw_base}")

    rows, arrays, truth = [], [], []
    for raw_sid in subjects:
        sid = str(raw_sid).strip()
        acc_path = raw_base / "accel" / f"data_{sid}_accel_{device}.txt"
        gyr_path = raw_base / "gyro" / f"data_{sid}_gyro_{device}.txt"
        if not acc_path.is_file() or not gyr_path.is_file():
            raise ValueError(f"missing WISDM files for subject {sid} ({device})")
        acc_all = _read_wisdm_sensor(acc_path)
        gyr_all = _read_wisdm_sensor(gyr_path)
        subject_id = f"WISDM:{sid}"
        kept = 0
        for code, label in sorted(WISDM_ACTIVITY_MAP.items()):
            if label not in allowed:
                continue
            a_sub = acc_all[acc_all["code"] == code]
            g_sub = gyr_all[gyr_all["code"] == code]
            if a_sub.empty or g_sub.empty:
                continue
            segs = _interp_wisdm_pair(a_sub, g_sub, target_fs)
            class_wins = []
            for seg_i, seg in enumerate(segs):
                if len(seg) < win_len:
                    continue
                for w_i, start in enumerate(range(0, len(seg) - win_len + 1, step)):
                    class_wins.append((seg_i, w_i, seg[start : start + win_len]))
            if not class_wins:
                continue
            if max_windows_per_subject_class is not None and len(class_wins) > max_windows_per_subject_class:
                idx = np.linspace(0, len(class_wins) - 1, max_windows_per_subject_class, dtype=int)
                class_wins = [class_wins[i] for i in idx]
            rec_id = f"WISDM:{device}:s{sid}:{code}"
            for seg_i, w_i, w in class_wins:
                wid = f"{rec_id}:g{seg_i:02d}:w{w_i:04d}"
                meta = dict(
                    window_id=wid,
                    dataset_id="WISDM",
                    subject_id=subject_id,
                    recording_id=rec_id,
                    position=pos,
                    fs_native=WISDM_NATIVE_FS,
                    fs_used=target_fs,
                    preprocess_id=preprocess["id"],
                )
                if source:
                    meta["activity"] = label
                else:
                    truth.append(
                        dict(window_id=wid, dataset_id="WISDM", domain=subject_id, label=label, eligible=True)
                    )
                rows.append(meta)
                arrays.append(w)
                kept += 1
        print(f"prepared {subject_id}: {kept} {'source' if source else 'blind'} windows", flush=True)

    if not rows:
        raise ValueError("WISDM: no usable windows found")
    return pd.DataFrame(rows), np.stack(arrays), pd.DataFrame(truth)


OPPORTUNITY_POS_COLS = {
    "back": (37, 38, 39, 40, 41, 42),
    "rua": (50, 51, 52, 53, 54, 55),
    "rla": (63, 64, 65, 66, 67, 68),
    "lua": (76, 77, 78, 79, 80, 81),
    "lla": (89, 90, 91, 92, 93, 94),
}
OPPORTUNITY_POSITIONS = tuple(sorted(OPPORTUNITY_POS_COLS))
OPPORTUNITY_NATIVE_FS = 30.0
_OPP_MG_TO_MS2 = _G_TO_MS2 / 1000.0
_OPP_MRAD_TO_RAD = 1.0 / 1000.0

OPPORTUNITY_LOCOMOTION_MAP = {
    1: "stand",
    2: "walk",
    4: "sit",
    5: "lie",
}
OPPORTUNITY_HL_MAP = {
    101: "relaxing",
    102: "coffee_time",
    103: "early_morning",
    104: "cleanup",
    105: "sandwich_time",
}
OPPORTUNITY_GESTURES_MAP = {
    406516: "open_door_1",
    406517: "open_door_2",
    404516: "close_door_1",
    404517: "close_door_2",
    406520: "open_fridge",
    404520: "close_fridge",
    406505: "open_dishwasher",
    404505: "close_dishwasher",
    406519: "open_drawer_1",
    404519: "close_drawer_1",
    406511: "open_drawer_2",
    404511: "close_drawer_2",
    406508: "open_drawer_3",
    404508: "close_drawer_3",
    408512: "clean_table",
    407521: "drink_from_cup",
    405506: "toggle_switch",
}
OPPORTUNITY_TASK_SPECS = {
    "locomotion": (243, OPPORTUNITY_LOCOMOTION_MAP),
    "hl_activity": (244, OPPORTUNITY_HL_MAP),
    "gestures": (249, OPPORTUNITY_GESTURES_MAP),
}
OPPORTUNITY_LOCOMOTION_LABELS = tuple(OPPORTUNITY_LOCOMOTION_MAP.values())
OPPORTUNITY_HL_LABELS = tuple(OPPORTUNITY_HL_MAP.values())
OPPORTUNITY_GESTURES_LABELS = tuple(OPPORTUNITY_GESTURES_MAP.values())


def _resolve_opportunity_dataset_dir(data_root: str | Path) -> Path:
    root = Path(data_root)
    candidates = [
        root / "opportunity" / "OpportunityUCIDataset" / "dataset",
        root / "Opportunity" / "OpportunityUCIDataset" / "dataset",
        root / "OpportunityUCIDataset" / "dataset",
        root / "opportunity" / "dataset",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise ValueError(f"missing Opportunity dataset directory under {root}")


def prepare_opportunity(
    data_root: str | Path,
    preprocess: dict,
    positions: list[str] | tuple[str, ...] = OPPORTUNITY_POSITIONS,
    subjects: list[str] | None = None,
    label_task: str = "locomotion",
    labels: tuple[str, ...] | None = None,
    runs: list[str] | tuple[str, ...] | None = None,
    source: bool = True,
    max_windows_per_subject_class: int | None = None,
):
    """Load Opportunity synchronized multi-IMU recordings in canonical SI units."""
    validate_spec(preprocess)
    target_fs = float(preprocess["target_fs"])
    if target_fs > OPPORTUNITY_NATIVE_FS:
        raise ValueError(f"Opportunity target_fs={target_fs} exceeds native {OPPORTUNITY_NATIVE_FS} Hz")
    task_key = str(label_task).lower()
    if task_key not in OPPORTUNITY_TASK_SPECS:
        raise ValueError(f"unknown Opportunity label_task={label_task!r}; valid={sorted(OPPORTUNITY_TASK_SPECS)}")
    label_col, code_map = OPPORTUNITY_TASK_SPECS[task_key]

    positions = tuple(sorted(positions))
    if not positions or not set(positions) <= set(OPPORTUNITY_POS_COLS):
        raise ValueError(f"unknown Opportunity positions: {positions}; valid={OPPORTUNITY_POSITIONS}")
    allowed = set(labels if labels is not None else code_map.values())
    active_code_map = {code: name for code, name in code_map.items() if name in allowed}
    if not active_code_map:
        raise ValueError(f"Opportunity ({task_key}): no labels matched {labels}")

    base = _resolve_opportunity_dataset_dir(data_root)
    raw_subs = subjects or ["S1", "S2", "S3", "S4"]
    norm_subs = []
    for s in raw_subs:
        st = str(s).strip().upper()
        norm_subs.append(st if st.startswith("S") else f"S{st}")
    allowed_runs = {r.strip().lower() for r in runs} if runs else None

    win_native = int(round(preprocess["window_seconds"] * OPPORTUNITY_NATIVE_FS))
    step_native = int(round(preprocess["stride_seconds"] * OPPORTUNITY_NATIVE_FS))
    expected_len = int(round(preprocess["window_seconds"] * target_fs))
    usecols = sorted({c for p in positions for c in OPPORTUNITY_POS_COLS[p]} | {label_col})

    rows, truth = [], []
    arrays = {p: [] for p in positions}
    for sid in norm_subs:
        subject_id = f"OPPORTUNITY:{sid}"
        dat_files = sorted(base.glob(f"{sid}-*.dat"))
        if allowed_runs is not None:
            dat_files = [fp for fp in dat_files if fp.stem.split("-", 1)[1].lower() in allowed_runs]
        if not dat_files:
            raise ValueError(f"missing Opportunity .dat files for {sid} in {base}")

        by_class: dict[str, list[tuple[str, str, dict[str, np.ndarray]]]] = {name: [] for name in active_code_map.values()}
        for fp in dat_files:
            run_name = fp.stem.split("-", 1)[1]
            rec_id = f"OPPORTUNITY:{sid}:{run_name}"
            df = pd.read_csv(fp, sep=r"\s+", header=None, usecols=usecols)
            y = df[label_col].to_numpy(dtype=np.int64)
            pos_raw = {}
            for p in positions:
                cols = list(OPPORTUNITY_POS_COLS[p])
                sig = df[cols].to_numpy(dtype=np.float64)
                sig[:, :3] *= _OPP_MG_TO_MS2
                sig[:, 3:6] *= _OPP_MRAD_TO_RAD
                pos_raw[p] = sig

            for w_idx, start in enumerate(range(0, len(y) - win_native + 1, step_native)):
                yw = y[start : start + win_native]
                code = int(yw[0])
                label = active_code_map.get(code)
                if label is None or not np.all(yw == code):
                    continue
                pos_wins = {}
                valid_event = True
                for p in positions:
                    seg = pos_raw[p][start : start + win_native]
                    if not np.isfinite(seg).all():
                        valid_event = False
                        break
                    arr = _resample_if_needed(seg, OPPORTUNITY_NATIVE_FS, target_fs)
                    if len(arr) != expected_len or not np.isfinite(arr).all():
                        valid_event = False
                        break
                    pos_wins[p] = np.ascontiguousarray(arr, dtype=np.float32)
                if not valid_event:
                    continue
                eid = f"{rec_id}:w{w_idx:04d}"
                by_class[label].append((eid, rec_id, pos_wins))
            del df, pos_raw, y

        kept = 0
        for label, events in sorted(by_class.items()):
            if not events:
                continue
            if max_windows_per_subject_class is not None and len(events) > max_windows_per_subject_class:
                idx = np.linspace(0, len(events) - 1, max_windows_per_subject_class, dtype=int)
                events = [events[i] for i in idx]
            for eid, rec_id, pos_wins in events:
                for p in positions:
                    row = dict(
                        event_id=eid,
                        window_id=f"{eid}:{p}",
                        dataset_id="OPPORTUNITY",
                        subject_id=subject_id,
                        recording_id=rec_id,
                        position=p,
                        fs_native=OPPORTUNITY_NATIVE_FS,
                        fs_used=target_fs,
                        preprocess_id=preprocess["id"],
                    )
                    if source:
                        row["activity"] = label
                    rows.append(row)
                    arrays[p].append(pos_wins[p])
                if not source:
                    truth.append(
                        dict(window_id=eid, dataset_id="OPPORTUNITY", domain=subject_id, label=label, eligible=True)
                    )
                kept += 1
        print(f"prepared {subject_id} ({task_key}): {kept} {'source' if source else 'blind'} events", flush=True)

    if not rows:
        raise ValueError(f"Opportunity ({task_key}): no usable events found")
    return pd.DataFrame(rows), {p: np.stack(v) for p, v in arrays.items()}, pd.DataFrame(truth)


SHOAIB_POS_COLS = {
    "left_pocket": (1, 2, 3, 7, 8, 9),
    "right_pocket": (15, 16, 17, 21, 22, 23),
    "wrist": (29, 30, 31, 35, 36, 37),
    "upper_arm": (43, 44, 45, 49, 50, 51),
    "belt": (57, 58, 59, 63, 64, 65),
}
SHOAIB_POSITIONS = tuple(sorted(SHOAIB_POS_COLS))
SHOAIB_LABELS = ("walking", "standing", "jogging", "sitting", "biking", "upstairs", "downstairs")
SHOAIB_NATIVE_FS = 50.0
_SHOAIB_LABEL_COL = 69
_SHOAIB_LABEL_FIX = {
    "upsatirs": "upstairs",
}


def _resolve_shoaib_dataset_dir(data_root: str | Path) -> Path:
    root = Path(data_root)
    candidates = [
        root / "shoaib" / "DataSet",
        root / "Shoaib" / "DataSet",
        root / "shoaib",
        root / "Shoaib",
    ]
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("Participant_*.csv")):
            return cand
    raise ValueError(f"missing Shoaib Participant_*.csv directory under {root}")


def prepare_shoaib(
    data_root: str | Path,
    preprocess: dict,
    positions: list[str] | tuple[str, ...] = SHOAIB_POSITIONS,
    subjects: list[str] | None = None,
    labels: tuple[str, ...] = SHOAIB_LABELS,
    source: bool = True,
    max_windows_per_subject_class: int | None = None,
):
    """Load Shoaib synchronized 5-placement smartphone recordings in canonical SI units."""
    validate_spec(preprocess)
    target_fs = float(preprocess["target_fs"])
    if target_fs > SHOAIB_NATIVE_FS:
        raise ValueError(f"Shoaib target_fs={target_fs} exceeds native {SHOAIB_NATIVE_FS} Hz")
    positions = tuple(sorted(positions))
    if not positions or not set(positions) <= set(SHOAIB_POS_COLS):
        raise ValueError(f"unknown Shoaib positions: {positions}; valid={SHOAIB_POSITIONS}")
    allowed = set(labels)
    base = _resolve_shoaib_dataset_dir(data_root)

    raw_subs = subjects or [str(i) for i in range(1, 11)]
    norm_subs = []
    for s in raw_subs:
        m = re.search(r"(\d+)", str(s))
        if not m:
            raise ValueError(f"invalid Shoaib subject id: {s!r}")
        norm_subs.append(m.group(1))

    win_native = int(round(preprocess["window_seconds"] * SHOAIB_NATIVE_FS))
    step_native = int(round(preprocess["stride_seconds"] * SHOAIB_NATIVE_FS))
    expected_len = int(round(preprocess["window_seconds"] * target_fs))
    usecols = sorted({c for p in positions for c in SHOAIB_POS_COLS[p]} | {_SHOAIB_LABEL_COL})

    rows, truth = [], []
    arrays = {p: [] for p in positions}
    for sid in norm_subs:
        fp = base / f"Participant_{sid}.csv"
        if not fp.is_file():
            raise ValueError(f"missing Shoaib file: {fp}")
        subject_id = f"SHOAIB:{sid}"
        df = pd.read_csv(fp, skiprows=2, header=None, usecols=usecols)
        raw_labels = df[_SHOAIB_LABEL_COL].astype(str).str.strip().str.lower().replace(_SHOAIB_LABEL_FIX).to_numpy()
        pos_raw = {
            p: df[list(SHOAIB_POS_COLS[p])].to_numpy(dtype=np.float32)
            for p in positions
        }

        change_idx = np.flatnonzero(raw_labels[1:] != raw_labels[:-1]) + 1
        bounds = np.concatenate(([0], change_idx, [len(raw_labels)]))
        by_class: dict[str, list[tuple[str, str, dict[str, np.ndarray]]]] = {name: [] for name in allowed}

        for run_i, (b0, b1) in enumerate(zip(bounds[:-1], bounds[1:])):
            label = str(raw_labels[b0])
            if label not in allowed or (b1 - b0) < win_native:
                continue
            rec_id = f"SHOAIB:p{sid}:{label}:r{run_i:02d}"
            for w_idx, start in enumerate(range(b0, b1 - win_native + 1, step_native)):
                pos_wins = {}
                valid_event = True
                for p in positions:
                    seg = pos_raw[p][start : start + win_native]
                    if not np.isfinite(seg).all():
                        valid_event = False
                        break
                    arr = _resample_if_needed(seg, SHOAIB_NATIVE_FS, target_fs)
                    if len(arr) != expected_len or not np.isfinite(arr).all():
                        valid_event = False
                        break
                    pos_wins[p] = np.ascontiguousarray(arr, dtype=np.float32)
                if not valid_event:
                    continue
                eid = f"{rec_id}:w{w_idx:04d}"
                by_class[label].append((eid, rec_id, pos_wins))
        del df, pos_raw, raw_labels

        kept = 0
        for label, events in sorted(by_class.items()):
            if not events:
                continue
            if max_windows_per_subject_class is not None and len(events) > max_windows_per_subject_class:
                idx = np.linspace(0, len(events) - 1, max_windows_per_subject_class, dtype=int)
                events = [events[i] for i in idx]
            for eid, rec_id, pos_wins in events:
                for p in positions:
                    row = dict(
                        event_id=eid,
                        window_id=f"{eid}:{p}",
                        dataset_id="SHOAIB",
                        subject_id=subject_id,
                        recording_id=rec_id,
                        position=p,
                        fs_native=SHOAIB_NATIVE_FS,
                        fs_used=target_fs,
                        preprocess_id=preprocess["id"],
                    )
                    if source:
                        row["activity"] = label
                    rows.append(row)
                    arrays[p].append(pos_wins[p])
                if not source:
                    truth.append(
                        dict(window_id=eid, dataset_id="SHOAIB", domain=subject_id, label=label, eligible=True)
                    )
                kept += 1
        print(f"prepared {subject_id}: {kept} {'source' if source else 'blind'} events", flush=True)

    if not rows:
        raise ValueError("Shoaib: no usable events found")
    return pd.DataFrame(rows), {p: np.stack(v) for p, v in arrays.items()}, pd.DataFrame(truth)
