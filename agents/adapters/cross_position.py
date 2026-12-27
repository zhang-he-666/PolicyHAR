"""Unified single- and multi-source Cross-Position HAR adapter.

Supports strict Cross-Position + Cross-Person evaluation across 4 multi-placement benchmarks:
  - PAMAP2  (hand, chest, ankle; 12 activities; 50 Hz)
  - DSADS   (torso, right_arm, left_arm, right_leg, left_leg; 19 activities; 25 Hz)
  - MHEALTH (ankle, wrist; 7 or 12 activities; 50 Hz)
  - WISDM   (watch, phone; 5 physically observable locomotion/posture activities; 20 Hz)

All streams are converted to canonical SI units (acc in m/s^2, gyro in rad/s).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data.adapters.benchmarks import (
    DSADS_ACTIVITY_MAP,
    DSADS_LABELS,
    DSADS_POS_COLS,
    DSADS_NATIVE_FS,
    OPPORTUNITY_LOCOMOTION_LABELS,
    OPPORTUNITY_POSITIONS,
    SHOAIB_LABELS,
    SHOAIB_POSITIONS,
    WISDM_LABELS,
    prepare_dsads,
    prepare_opportunity,
    prepare_shoaib,
    prepare_wisdm,
)
from data.adapters.cross_dataset import release, recording_files
from data.adapters.pamap2 import PAMAP2_ACTIVITY_MAP
from representation.encode import CHANNEL_ORDER
from signal_processing.spec import validate_spec
from signal_processing.window import process_recording


PAMAP2_POS_COLS = {
    "hand": (7, 8, 9, 10, 11, 12),
    "chest": (24, 25, 26, 27, 28, 29),
    "ankle": (41, 42, 43, 44, 45, 46),
}
PAMAP2_ALL_LABELS = tuple(v[0] for k, v in PAMAP2_ACTIVITY_MAP.items() if k != 0)
PAMAP2_CODE_TO_LABEL = {k: v[0] for k, v in PAMAP2_ACTIVITY_MAP.items() if k != 0}

MHEALTH_POS_COLS = {
    "ankle": (5, 6, 7, 8, 9, 10),
    "wrist": (14, 15, 16, 17, 18, 19),
}
MHEALTH_CODE_TO_LABEL = {
    1: "standing",
    2: "sitting",
    3: "lying",
    4: "walking",
    5: "climbing_stairs",
    6: "waist_bends",
    7: "frontal_elevation_arms",
    8: "knees_bending",
    9: "cycling",
    10: "jogging",
    11: "running",
    12: "jump_front_back",
}
MHEALTH_CORE7_LABELS = ("lying", "sitting", "standing", "walking", "running", "cycling", "climbing_stairs")
WISDM_LOCOMOTION5_LABELS = ("walking", "jogging", "stairs", "sitting", "standing")


DATASET_DEFAULTS = {
    "PAMAP2": dict(
        positions=("hand", "chest", "ankle"),
        subjects=[str(s) for s in range(101, 109)],
        held_subjects=["105", "106"],
        labels=PAMAP2_ALL_LABELS,
        window_seconds=5.0,
        stride_seconds=2.5,
        target_fs=50.0,
    ),
    "DSADS": dict(
        positions=tuple(sorted(DSADS_POS_COLS)),
        subjects=[f"p{i}" for i in range(1, 9)],
        held_subjects=["p7", "p8"],
        labels=DSADS_LABELS,
        window_seconds=5.0,
        stride_seconds=5.0,
        target_fs=25.0,
    ),
    "MHEALTH": dict(
        positions=("ankle", "wrist"),
        subjects=[str(s) for s in range(1, 11)],
        held_subjects=["1", "6"],
        labels=MHEALTH_CORE7_LABELS,
        window_seconds=5.0,
        stride_seconds=2.5,
        target_fs=50.0,
    ),
    "WISDM": dict(
        positions=("watch", "phone"),
        subjects=[str(s) for s in range(1600, 1651)],
        held_subjects=[str(s) for s in range(1641, 1651)],
        labels=WISDM_LOCOMOTION5_LABELS,
        window_seconds=10.0,
        stride_seconds=10.0,
        target_fs=20.0,
    ),
    "SHOAIB": dict(
        positions=SHOAIB_POSITIONS,
        subjects=[str(i) for i in range(1, 11)],
        held_subjects=["9", "10"],
        labels=SHOAIB_LABELS,
        window_seconds=5.0,
        stride_seconds=2.5,
        target_fs=50.0,
    ),
    "OPPORTUNITY": dict(
        positions=OPPORTUNITY_POSITIONS,
        subjects=["S1", "S2", "S3", "S4"],
        held_subjects=["S4"],
        labels=OPPORTUNITY_LOCOMOTION_LABELS,
        window_seconds=3.0,
        stride_seconds=1.5,
        target_fs=30.0,
    ),
}


def _load_continuous_single_pos(
    dataset: str,
    data_root: str | Path,
    preprocess: dict,
    position: str,
    subjects: list[str],
    allowed_labels: set[str],
    source: bool,
    position_tag: str,
    tag_subject_with_pos: bool = False,
):
    spec = release(dataset)
    cols = PAMAP2_POS_COLS[position] if dataset == "PAMAP2" else MHEALTH_POS_COLS[position]
    code_map = PAMAP2_CODE_TO_LABEL if dataset == "PAMAP2" else MHEALTH_CODE_TO_LABEL
    label_map = {k: v for k, v in code_map.items() if v in allowed_labels}

    arrays, rows, truth = [], [], []
    for file in recording_files(dataset, data_root, subjects):
        sid = re.search(r"subject(\d+)", file.stem, re.I)[1]
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        usecols = sorted({*cols, spec.label_column, *([spec.timestamp_column] if spec.timestamp_column is not None else [])})
        raw = pd.read_csv(file, sep=r"\s+", header=None, usecols=usecols)
        timestamps = raw[spec.timestamp_column].to_numpy() if spec.timestamp_column is not None else np.arange(len(raw)) / spec.fs
        base_subject = f"{spec.dataset_id}:{sid}"
        domain_subject = f"{base_subject}@{position}" if tag_subject_with_pos else base_subject
        recording = f"{spec.dataset_id}:{position}:{checksum[:24]}"
        orig_labels = raw[spec.label_column].to_numpy()

        rec_parts = []
        for ch, col in zip(CHANNEL_ORDER, cols):
            gyro = ch.startswith("gyro_")
            rec_parts.append(pd.DataFrame(dict(
                timestamp=timestamps, sample_index=np.arange(len(raw)), channel=ch,
                value=raw[col].to_numpy() * (spec.gyro_scale if gyro else 1.0),
                unit="rad/s" if gyro else "m/s²",
                dataset_id=spec.dataset_id, subject_id=domain_subject, original_subject_id=sid,
                recording_id=recording, position=position_tag,
            )))
        rec_df = pd.concat(rec_parts, ignore_index=True)
        windows = process_recording(
            rec_df,
            **{k: preprocess[k] for k in ("window_seconds", "stride_seconds", "target_fs", "max_gap_seconds")},
            spec_version=preprocess["version"],
        )
        del rec_df

        kept = 0
        for w in windows:
            lo, hi = np.searchsorted(timestamps, [w.t_start, w.t_end])
            uniq = np.unique(orig_labels[lo:hi])
            act = label_map.get(int(uniq[0])) if len(uniq) == 1 else None
            if source and act is None:
                continue
            wid = f"{position}:{w.window_id}"
            meta = dict(
                window_id=wid, dataset_id=spec.dataset_id, subject_id=domain_subject,
                base_subject_id=base_subject, physical_position=position,
                recording_id=recording, position=position_tag,
                fs_native=w.fs_native, fs_used=w.fs_used, preprocess_id=w.spec_hash,
            )
            if source:
                meta["activity"] = act
            else:
                truth.append(dict(
                    window_id=wid, dataset_id=spec.dataset_id, domain=base_subject,
                    label=act, eligible=act is not None,
                    exclusion_reason="eligible" if act else "unmapped_or_mixed",
                ))
            rows.append(meta)
            arrays.append(w.data.astype(np.float32))
            kept += 1
        print(f"prepared {base_subject} ({position}): {kept} {'source' if source else 'blind'} windows", flush=True)

    if not rows:
        raise ValueError(f"{dataset} ({position}): no usable windows")
    return pd.DataFrame(rows), np.stack(arrays), pd.DataFrame(truth)


def load_position_domain(
    dataset: str,
    data_root: str | Path,
    preprocess: dict,
    positions: list[str] | tuple[str, ...],
    subjects: list[str],
    labels: tuple[str, ...] | list[str],
    source: bool = True,
    position_tag: str = "shared",
    max_windows_per_subject_class: int | None = None,
    tag_subject_with_pos: bool = False,
):
    """Load one or more positions of a dataset into a unified unprefixed 6-axis feature space.

    When multiple source positions are passed (e.g. LOPO), windows from all source positions
    are concatenated under position_tag='shared' and optionally tagged with @position in subject_id
    so K2 leave-one-group-out mining selects cross-person AND cross-position invariant features.
    """
    validate_spec(preprocess)
    ds = dataset.upper()
    if ds not in DATASET_DEFAULTS:
        raise ValueError(f"unsupported cross-position dataset: {ds}")
    positions = list(positions)
    allowed_pos = set(DATASET_DEFAULTS[ds]["positions"])
    if not positions or not set(positions) <= allowed_pos:
        raise ValueError(f"{ds}: invalid positions {positions}; valid={sorted(allowed_pos)}")
    allowed_labels = set(labels)

    mds, arrs, truths = [], [], []
    for pos in positions:
        if ds in ("PAMAP2", "MHEALTH"):
            md, arr, tr = _load_continuous_single_pos(
                ds, data_root, preprocess, pos, subjects, allowed_labels,
                source=source, position_tag=position_tag, tag_subject_with_pos=tag_subject_with_pos,
            )
        elif ds == "DSADS":
            md_raw, arrs_map, tr_raw = prepare_dsads(
                data_root, preprocess, positions=(pos,), subjects=subjects,
                labels=tuple(labels), source=source,
                max_segments_per_subject_class=max_windows_per_subject_class,
            )
            md = md_raw.copy()
            arr = arrs_map[pos]
            md["base_subject_id"] = md["subject_id"]
            if tag_subject_with_pos:
                md["subject_id"] = md["subject_id"] + f"@{pos}"
            md["physical_position"] = pos
            md["position"] = position_tag
            if not source:
                eid_to_wid = dict(zip(md["event_id"], md["window_id"]))
                tr = tr_raw.copy()
                tr["window_id"] = tr["window_id"].map(eid_to_wid)
            else:
                tr = pd.DataFrame()
        elif ds == "WISDM":
            md, arr, tr = prepare_wisdm(
                data_root, preprocess, subjects=subjects, device=pos,
                labels=tuple(labels), source=source,
                max_windows_per_subject_class=max_windows_per_subject_class,
            )
            md["base_subject_id"] = md["subject_id"]
            if tag_subject_with_pos:
                md["subject_id"] = md["subject_id"] + f"@{pos}"
            md["physical_position"] = pos
            md["position"] = position_tag
        elif ds in ("SHOAIB", "OPPORTUNITY"):
            if ds == "SHOAIB":
                md_raw, arrs_map, tr_raw = prepare_shoaib(
                    data_root, preprocess, positions=(pos,), subjects=subjects,
                    labels=tuple(labels), source=source,
                    max_windows_per_subject_class=max_windows_per_subject_class,
                )
            else:
                md_raw, arrs_map, tr_raw = prepare_opportunity(
                    data_root, preprocess, positions=(pos,), subjects=subjects,
                    label_task="locomotion", labels=tuple(labels), source=source,
                    max_windows_per_subject_class=max_windows_per_subject_class,
                )
            md = md_raw.copy()
            arr = arrs_map[pos]
            md["base_subject_id"] = md["subject_id"]
            if tag_subject_with_pos:
                md["subject_id"] = md["subject_id"] + f"@{pos}"
            md["physical_position"] = pos
            md["position"] = position_tag
            if not source:
                eid_to_wid = dict(zip(md["event_id"], md["window_id"]))
                tr = tr_raw.copy()
                tr["window_id"] = tr["window_id"].map(eid_to_wid)
            else:
                tr = pd.DataFrame()
        else:
            raise ValueError(f"unsupported dataset: {ds}")

        mds.append(md)
        arrs.append(arr)
        if not tr.empty:
            truths.append(tr)

    return (
        pd.concat(mds, ignore_index=True),
        np.concatenate(arrs, axis=0),
        pd.concat(truths, ignore_index=True) if truths else pd.DataFrame(),
    )
