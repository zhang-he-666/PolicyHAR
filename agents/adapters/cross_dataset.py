"""Versioned continuous IMU releases for source-only cross-dataset evaluation.

Column indices are zero based. MHEALTH units and columns follow the README
distributed with MHEALTHDATASET; PAMAP2 follows the existing v2.0-rad-s adapter.
Chest-only MHEALTH and pre-windowed UCI HAR are deliberately not padded or joined
to manufacture a six-axis continuous recording.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from representation.encode import CHANNEL_ORDER


LABELS = ("lying","sitting","standing","walking","cycling","running")
MAPPING_VERSION = "pamap2-mhealth-common-six-v1"


@dataclass(frozen=True)
class Release:
    dataset_id: str
    release: str
    directory: str
    pattern: str
    fs: float
    columns: tuple
    label_column: int
    timestamp_column: int | None
    gyro_scale: float
    physical_position: str
    labels: dict


RELEASES = {
    "PAMAP2": Release("PAMAP2","Protocol-2012","PAMAP2/PAMAP2_Dataset/Protocol","subject*.dat",100.,
                       (41,42,43,44,45,46),1,0,1.,"ankle",{1:"lying",2:"sitting",3:"standing",4:"walking",5:"running",6:"cycling"}),
    "MHEALTH": Release("MHEALTH","MHEALTHDATASET-2013","Mhealth/MHEALTHDATASET","mHealth_subject*.log",50.,
                        (5,6,7,8,9,10),23,None,np.pi/180.,"left_ankle",{1:"standing",2:"sitting",3:"lying",4:"walking",9:"cycling",11:"running"}),
}


def release(name):
    key = name.upper()
    if key not in RELEASES:
        raise ValueError(f"unsupported continuous release {name}; registered: {sorted(RELEASES)}")
    return RELEASES[key]


def recording_files(name,data_root,subjects=None):
    spec = release(name)
    root = Path(data_root)/spec.directory
    files = sorted(root.glob(spec.pattern),key=lambda p:int(re.search(r"subject(\d+)",p.stem,re.I)[1]))
    if subjects is not None:
        wanted = set(map(str,subjects))
        files = [p for p in files if re.search(r"subject(\d+)",p.stem,re.I)[1] in wanted]
        found = {re.search(r"subject(\d+)",p.stem,re.I)[1] for p in files}
        if wanted != found:
            raise ValueError(f"{name}: missing requested subjects {sorted(wanted-found)}")
    if not files:
        raise ValueError(f"no {spec.dataset_id} recordings in {root}")
    return files


def read_canonical(name,path):
    """Return SI signal rows and a separate native annotation table."""
    spec,path = release(name),Path(path)
    sid = re.search(r"subject(\d+)",path.stem,re.I)[1]
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream,"sha256").hexdigest()
    cols = sorted({*spec.columns,spec.label_column,*([spec.timestamp_column] if spec.timestamp_column is not None else [])})
    raw = pd.read_csv(path,sep=r"\s+",header=None,usecols=cols)
    labels = raw[spec.label_column].to_numpy()
    if not np.isfinite(labels).all() or np.any(labels != np.floor(labels)):
        raise ValueError("native activity annotations must be finite integer codes")
    timestamps = raw[spec.timestamp_column].to_numpy() if spec.timestamp_column is not None else np.arange(len(raw))/spec.fs
    subject = f"{spec.dataset_id}:{sid}"
    recording = f"{spec.dataset_id}:{checksum[:24]}"
    annotations = pd.DataFrame(dict(timestamp=timestamps,original_label=raw[spec.label_column].to_numpy()))
    records = []
    for channel,column in zip(CHANNEL_ORDER,spec.columns):
        gyro = channel.startswith("gyro_")
        records.append(pd.DataFrame(dict(timestamp=timestamps,sample_index=np.arange(len(raw)),channel=channel,
            value=raw[column].to_numpy()*(spec.gyro_scale if gyro else 1.),unit="rad/s" if gyro else "m/s²",
            dataset_id=spec.dataset_id,subject_id=subject,original_subject_id=sid,recording_id=recording,position="ankle")))
    manifest = dict(dataset_id=spec.dataset_id,release=spec.release,subject_id=subject,original_subject_id=sid,
                    recording_id=recording,physical_position=spec.physical_position,position="ankle",fs_native=spec.fs,
                    file=str(path.resolve()),sha256=checksum,n_native_samples=len(raw),gyro_input_unit="deg/s" if spec.gyro_scale != 1 else "rad/s")
    return pd.concat(records,ignore_index=True),annotations,manifest


CROSS_DATASET_PAIRS = {
    ("UCIHAR", "USCHAD"): dict(
        labels=("walking", "walking_upstairs", "walking_downstairs", "sitting", "standing"),
        position="waist_hip",
        window_seconds=2.56,
        stride_seconds=1.28,
        target_fs=50.0,
        label_maps={
            "UCIHAR": {
                "WALKING": "walking",
                "WALKING_UPSTAIRS": "walking_upstairs",
                "WALKING_DOWNSTAIRS": "walking_downstairs",
                "SITTING": "sitting",
                "STANDING": "standing",
            },
            "USCHAD": {
                "walking-forward": "walking",
                "walking-upstairs": "walking_upstairs",
                "walking-downstairs": "walking_downstairs",
                "sitting": "sitting",
                "standing": "standing",
            },
        },
        placements={"UCIHAR": "waist", "USCHAD": "hip"},
        default_held={"UCIHAR": None, "USCHAD": ["11", "12", "13", "14"]},
    ),
    ("PAMAP2", "WISDM"): dict(
        labels=("walking", "standing", "jogging", "sitting", "stairs"),
        position="wrist",
        window_seconds=10.0,
        stride_seconds=10.0,
        target_fs=20.0,
        label_maps={
            "PAMAP2": {4: "walking", 3: "standing", 5: "jogging", 2: "sitting", 12: "stairs", 13: "stairs"},
            "WISDM": {"walking": "walking", "standing": "standing", "jogging": "jogging", "sitting": "sitting", "stairs": "stairs"},
        },
        placements={"PAMAP2": "wrist", "WISDM": "wrist"},
        default_held={"PAMAP2": ["105", "106"], "WISDM": [str(s) for s in range(1641, 1651)]},
    ),
    ("MHEALTH", "WISDM"): dict(
        labels=("walking", "standing", "jogging", "sitting", "stairs"),
        position="wrist",
        window_seconds=10.0,
        stride_seconds=10.0,
        target_fs=20.0,
        label_maps={
            "MHEALTH": {4: "walking", 1: "standing", 10: "jogging", 2: "sitting", 5: "stairs"},
            "WISDM": {"walking": "walking", "standing": "standing", "jogging": "jogging", "sitting": "sitting", "stairs": "stairs"},
        },
        placements={"MHEALTH": "wrist", "WISDM": "wrist"},
        default_held={"MHEALTH": ["1", "6"], "WISDM": [str(s) for s in range(1641, 1651)]},
    ),
    ("PAMAP2", "MHEALTH"): dict(
        labels=("lying", "sitting", "standing", "walking", "running", "cycling", "ascending_stairs"),
        position="ankle+wrist",
        positions=("ankle", "wrist"),
        window_seconds=5.0,
        stride_seconds=2.5,
        target_fs=50.0,
        label_maps={
            "PAMAP2": {1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running", 6: "cycling", 12: "ascending_stairs"},
            "MHEALTH": {3: "lying", 2: "sitting", 1: "standing", 4: "walking", 11: "running", 9: "cycling", 5: "ascending_stairs"},
        },
        placements={"PAMAP2": ("ankle", "wrist"), "MHEALTH": ("ankle", "wrist")},
        default_held={"PAMAP2": ["105", "106"], "MHEALTH": ["1", "6"]},
    ),
}


def pair_spec(source_dataset: str, target_dataset: str) -> dict:
    s, t = source_dataset.upper(), target_dataset.upper()
    if (s, t) in CROSS_DATASET_PAIRS:
        return CROSS_DATASET_PAIRS[(s, t)]
    if (t, s) in CROSS_DATASET_PAIRS:
        return CROSS_DATASET_PAIRS[(t, s)]
    raise ValueError(f"unsupported cross-dataset pair: {s} -> {t}")


_CONT_PLACEMENTS = {
    ("PAMAP2", "ankle"): (41, 42, 43, 44, 45, 46),
    ("PAMAP2", "chest"): (24, 25, 26, 27, 28, 29),
    ("PAMAP2", "wrist"): (7, 8, 9, 10, 11, 12),
    ("MHEALTH", "chest"): (0, 1, 2),
    ("MHEALTH", "ankle"): (5, 6, 7, 8, 9, 10),
    ("MHEALTH", "wrist"): (14, 15, 16, 17, 18, 19),
}


def _load_continuous_placement(dataset: str, data_root: str, preprocess: dict, placement: str | tuple | list,
                               label_map: dict, subjects=None, source: bool = True, position_tag: str = "ankle"):
    """Load PAMAP2 or MHEALTH at either ankle or wrist with arbitrary label_map and target_fs."""
    from signal_processing.window import process_recording
    spec = release(dataset)
    if isinstance(placement, (tuple, list)):
        placement = position_tag if position_tag in placement else placement[0]
    cols = _CONT_PLACEMENTS[(dataset.upper(), placement)]
    arrays, rows, truth = [], [], []
    for file in recording_files(dataset, data_root, subjects):
        sid = re.search(r"subject(\d+)", file.stem, re.I)[1]
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        usecols = sorted({*cols, spec.label_column, *([spec.timestamp_column] if spec.timestamp_column is not None else [])})
        raw = pd.read_csv(file, sep=r"\s+", header=None, usecols=usecols)
        timestamps = raw[spec.timestamp_column].to_numpy() if spec.timestamp_column is not None else np.arange(len(raw)) / spec.fs
        subject = f"{spec.dataset_id}:{sid}"
        recording = f"{spec.dataset_id}:{checksum[:24]}"
        annotations = pd.DataFrame(dict(timestamp=timestamps, original_label=raw[spec.label_column].to_numpy()))
        rec_parts = []
        for ch, col in zip(CHANNEL_ORDER, cols):
            gyro = ch.startswith("gyro_")
            rec_parts.append(pd.DataFrame(dict(
                timestamp=timestamps, sample_index=np.arange(len(raw)), channel=ch,
                value=raw[col].to_numpy() * (spec.gyro_scale if gyro else 1.0),
                unit="rad/s" if gyro else "m/s²",
                dataset_id=spec.dataset_id, subject_id=subject, original_subject_id=sid,
                recording_id=recording, position=position_tag,
            )))
        record = pd.concat(rec_parts, ignore_index=True)
        windows = process_recording(
            record,
            **{k: preprocess[k] for k in ("window_seconds", "stride_seconds", "target_fs", "max_gap_seconds")},
            spec_version=preprocess["version"],
        )
        del record
        times, orig_labels = annotations.timestamp.to_numpy(), annotations.original_label.to_numpy()
        kept = 0
        for w in windows:
            lo, hi = np.searchsorted(times, [w.t_start, w.t_end])
            uniq = np.unique(orig_labels[lo:hi])
            act = label_map.get(int(uniq[0])) if len(uniq) == 1 else None
            if source and act is None:
                continue
            meta = dict(
                window_id=w.window_id, dataset_id=spec.dataset_id, subject_id=subject,
                recording_id=w.recording_id, position=position_tag,
                fs_native=w.fs_native, fs_used=w.fs_used, preprocess_id=w.spec_hash,
            )
            if source:
                meta["activity"] = act
            else:
                truth.append(dict(
                    window_id=w.window_id, dataset_id=spec.dataset_id, domain=subject,
                    label=act, eligible=act is not None,
                    exclusion_reason="eligible" if act else "unmapped_or_mixed",
                ))
            rows.append(meta)
            arrays.append(w.data.astype(np.float32))
            kept += 1
        print(f"prepared {subject} ({placement}->{position_tag}): {kept} {'source' if source else 'blind'} windows", flush=True)
    if not rows:
        raise ValueError(f"{dataset} ({placement}): no usable windows")
    return pd.DataFrame(rows), np.stack(arrays), pd.DataFrame(truth)


def load_cross_dataset_domain(
    dataset: str,
    data_root: str,
    preprocess: dict,
    placement: str,
    label_map: dict,
    position_tag: str,
    subjects=None,
    split: str | None = None,
    source: bool = True,
    max_windows_per_subject_class: int | None = None,
):
    """Load any supported dataset (UCIHAR, USCHAD, PAMAP2, MHEALTH, WISDM) into canonical cross-dataset form."""
    ds = dataset.upper()
    if ds in ("PAMAP2", "MHEALTH"):
        return _load_continuous_placement(
            ds, data_root, preprocess, placement, label_map,
            subjects=subjects, source=source, position_tag=position_tag,
        )
    if ds == "UCIHAR":
        from data.adapters.ucihar import load_ucihar_split
        splits = [split] if split else (["train", "test"] if source else ["test"])
        mds, arrs, truths = [], [], []
        for sp in splits:
            md, arr, tr = load_ucihar_split(data_root, preprocess, sp, source=source)
            md["position"] = position_tag
            if source:
                md["activity"] = md["activity"].map(label_map)
                keep = md["activity"].notna().to_numpy()
                mds.append(md.loc[keep].reset_index(drop=True))
                arrs.append(arr[keep])
            else:
                tr["label"] = tr["label"].map(label_map)
                tr["eligible"] = tr["label"].notna()
                mds.append(md)
                arrs.append(arr)
                truths.append(tr)
        return (
            pd.concat(mds, ignore_index=True),
            np.concatenate(arrs, axis=0),
            pd.concat(truths, ignore_index=True) if truths else pd.DataFrame(),
        )
    if ds == "USCHAD":
        from data.adapters.benchmarks import prepare_uschad
        subs = [str(s) for s in (subjects if subjects is not None else range(1, 15))]
        md, arr, tr = prepare_uschad(data_root, preprocess, subjects=subs, labels=tuple(label_map.keys()), source=source)
        md["position"] = position_tag
        if source:
            md["activity"] = md["activity"].map(label_map)
        else:
            tr["label"] = tr["label"].map(label_map)
            tr["eligible"] = tr["label"].notna()
        return md, arr, tr
    if ds == "WISDM":
        from data.adapters.benchmarks import prepare_wisdm
        subs = [str(s) for s in (subjects if subjects is not None else range(1600, 1651))]
        md, arr, tr = prepare_wisdm(
            data_root, preprocess, subjects=subs, device="watch",
            labels=tuple(label_map.keys()), source=source,
            max_windows_per_subject_class=max_windows_per_subject_class,
        )
        md["position"] = position_tag
        if source:
            md["activity"] = md["activity"].map(label_map)
        else:
            tr["label"] = tr["label"].map(label_map)
            tr["eligible"] = tr["label"].notna()
        return md, arr, tr
    raise ValueError(f"unsupported cross-dataset domain: {ds}")


def load_cross_dataset_multi_domain(
    dataset: str,
    data_root: str,
    preprocess: dict,
    positions: tuple[str, ...] | list[str],
    label_map: dict,
    subjects=None,
    source: bool = True,
):
    """Load synchronized multi-placement (e.g. ankle+wrist) continuous windows for PAMAP2 or MHEALTH."""
    from runtime.multi_position import event_id
    from signal_processing.window import process_recording

    ds = dataset.upper()
    positions = tuple(sorted(positions))
    spec = release(ds)
    pos_cols = {p: _CONT_PLACEMENTS[(ds, p)] for p in positions}
    all_sensor_cols = [c for p in positions for c in pos_cols[p]]
    usecols = sorted({*all_sensor_cols, spec.label_column, *([spec.timestamp_column] if spec.timestamp_column is not None else [])})

    rows, truth = [], []
    arrays = {p: [] for p in positions}
    for file in recording_files(ds, data_root, subjects):
        sid = re.search(r"subject(\d+)", file.stem, re.I)[1]
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        raw = pd.read_csv(file, sep=r"\s+", header=None, usecols=usecols)
        finite_mask = np.isfinite(raw[all_sensor_cols].to_numpy(dtype=np.float64)).all(axis=1)
        raw = raw.loc[finite_mask].reset_index(drop=True)
        if raw.empty:
            continue
        timestamps = raw[spec.timestamp_column].to_numpy() if spec.timestamp_column is not None else np.arange(len(raw)) / spec.fs
        subject = f"{spec.dataset_id}:{sid}"
        recording = f"{spec.dataset_id}:{checksum[:24]}"
        orig_labels = raw[spec.label_column].to_numpy()

        views = {}
        for p in positions:
            rec_parts = []
            for ch, col in zip(CHANNEL_ORDER, pos_cols[p]):
                gyro = ch.startswith("gyro_")
                rec_parts.append(pd.DataFrame(dict(
                    timestamp=timestamps, sample_index=np.arange(len(raw)), channel=ch,
                    value=raw[col].to_numpy() * (spec.gyro_scale if gyro else 1.0),
                    unit="rad/s" if gyro else "m/s²",
                    dataset_id=spec.dataset_id, subject_id=subject, original_subject_id=sid,
                    recording_id=recording, position=p,
                )))
            rec_df = pd.concat(rec_parts, ignore_index=True)
            views[p] = process_recording(
                rec_df,
                **{k: preprocess[k] for k in ("window_seconds", "stride_seconds", "target_fs", "max_gap_seconds")},
                spec_version=preprocess["version"],
            )
            del rec_df

        anchor = views[positions[0]]
        if any(len(v) != len(anchor) for v in views.values()):
            raise ValueError(f"{ds} multi-position window count mismatch")
        kept = 0
        for i in range(len(anchor)):
            w0 = anchor[i]
            lo, hi = np.searchsorted(timestamps, [w0.t_start, w0.t_end])
            uniq = np.unique(orig_labels[lo:hi])
            act = label_map.get(int(uniq[0])) if len(uniq) == 1 else None
            if source and act is None:
                continue
            eid = event_id(spec.dataset_id, subject, recording, w0.t_start, w0.t_end, preprocess["id"])
            for p in positions:
                wp = views[p][i]
                row = dict(
                    event_id=eid, window_id=f"{eid}:{p}", dataset_id=spec.dataset_id,
                    subject_id=subject, recording_id=recording, position=p,
                    fs_native=wp.fs_native, fs_used=wp.fs_used, preprocess_id=wp.spec_hash,
                )
                if source:
                    row["activity"] = act
                rows.append(row)
                arrays[p].append(wp.data.astype(np.float32))
            if not source:
                truth.append(dict(
                    window_id=eid, dataset_id=spec.dataset_id, domain=subject,
                    label=act, eligible=act is not None,
                    exclusion_reason="eligible" if act else "unmapped_or_mixed",
                ))
            kept += 1
        print(f"prepared {subject} ({'+'.join(positions)}): {kept} {'source' if source else 'blind'} events", flush=True)

    if not rows:
        raise ValueError(f"{ds} ({'+'.join(positions)}): no usable synchronized events")
    return pd.DataFrame(rows), {p: np.stack(v) for p, v in arrays.items()}, pd.DataFrame(truth)
