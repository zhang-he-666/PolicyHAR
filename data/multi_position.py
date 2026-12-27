"""Label-blind synchronized PAMAP2 windows for multi-placement cross-person HAR."""
from collections import Counter
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from data.adapters.pamap2 import read_recording_vec, PAMAP2_CHANNEL_MAP, PAMAP2_ACTIVITY_MAP
from runtime.multi_position import event_id
from signal_processing.spec import validate_spec
from signal_processing.window import process_recording

POSITIONS = ("hand","chest","ankle")
LABELS = tuple(value[0] for key,value in PAMAP2_ACTIVITY_MAP.items() if key != 0)


def synchronized_windows(record, preprocess, positions):
    validate_spec(preprocess)
    positions = tuple(sorted(positions))
    if len(positions) < 2 or not set(positions) <= set(POSITIONS) or len(set(positions)) != len(positions):
        raise ValueError("select at least two distinct PAMAP2 placements")
    record = record[record.position.isin(positions)].copy()
    if set(record.position) != set(positions):
        raise ValueError("a required placement is absent")
    expected = len(positions)*len(preprocess["channels"])
    if set(record.channel) != set(preprocess["channels"]):
        raise ValueError("placement channels differ from source preprocessing")
    sidx = record["sample_index"].to_numpy()
    ts = record["timestamp"].to_numpy()
    pos_codes = pd.Categorical(record["position"], categories=positions).codes
    ch_codes = pd.Categorical(record["channel"], categories=sorted(preprocess["channels"])).codes
    pc = pos_codes.astype(np.int64) * len(preprocess["channels"]) + ch_codes.astype(np.int64)
    order = np.lexsort((pc, sidx))
    sidx_s, ts_s, pc_s = sidx[order], ts[order], pc[order]
    same = sidx_s[1:] == sidx_s[:-1]
    if np.any(same & (pc_s[1:] == pc_s[:-1])) or np.any(same & (ts_s[1:] != ts_s[:-1])):
        raise ValueError("placement samples must share one unambiguous physical clock")
    fin_s = np.isfinite(record["value"].to_numpy())[order]
    change = np.flatnonzero(np.r_[True, ~same, True])
    counts = np.diff(change)
    all_fin = np.logical_and.reduceat(fin_s, change[:-1])
    shared = sidx_s[change[:-1]][(counts == expected) & all_fin]
    clean = record[np.isin(sidx, shared)].drop(columns="activity_id",errors="ignore")
    views = {}
    for p in positions:
        view = clean[clean.position == p]
        if view.empty:
            raise ValueError("no complete synchronized samples")
        if view.groupby("channel").unit.first().to_dict() != preprocess["units"]:
            raise ValueError("convert each placement to the shared SI units before windowing")
        windows = process_recording(view,**{k:preprocess[k] for k in
            ("window_seconds","stride_seconds","target_fs","max_gap_seconds")},spec_version=preprocess["version"])
        if any(w.spec_hash != preprocess["id"] for w in windows):
            raise ValueError("synchronized window specification differs")
        views[p] = windows
    anchor = next(iter(views.values()))
    if any(len(windows) != len(anchor) or any((a.t_start,a.t_end) != (b.t_start,b.t_end)
           for a,b in zip(anchor,windows)) for windows in views.values()):
        raise ValueError("placement windows failed physical time alignment")
    return [{p:views[p][i] for p in positions} for i in range(len(anchor))]


def prepare(data_root, preprocess, positions, subjects, labels=LABELS, source=True,
            source_cap_per_class=None, target_cap=None):
    if source and target_cap is not None or not source and source_cap_per_class is not None:
        raise ValueError("source class sampling and chronological target sampling are separate")
    if not set(labels) <= set(LABELS):
        raise ValueError("unknown PAMAP2 activity ontology")
    rows, truth, manifests = [], [], []
    arrays = {p:[] for p in sorted(positions)}
    for sid in subjects:
        file = Path(data_root)/"PAMAP2/PAMAP2_Dataset/Protocol"/f"subject{sid}.dat"
        if not file.is_file():
            raise ValueError(f"missing PAMAP2 recording: {file}")
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
        record = read_recording_vec(file,PAMAP2_CHANNEL_MAP,str(sid))
        subject = "PAMAP2:"+str(sid)
        record["subject_id"] = subject
        record["recording_id"] = "PAMAP2:"+digest[:24]
        annotations = record[["sample_index","timestamp","activity_id"]].drop_duplicates("sample_index").sort_values("timestamp")
        times, activities = annotations.timestamp.to_numpy(),annotations.activity_id.to_numpy()
        windows = synchronized_windows(record,preprocess,positions)
        used, kept = Counter(), 0
        for views in windows:
            first = next(iter(views.values()))
            lo, hi = np.searchsorted(times,[first.t_start,first.t_end])
            original = np.unique(activities[lo:hi])
            label = PAMAP2_ACTIVITY_MAP.get(int(original[0]),(None,))[0] if len(original) == 1 else None
            label = label if label in labels else None
            if source:
                if label is None or source_cap_per_class is not None and used[label] >= source_cap_per_class:
                    continue
                used[label] += 1
            elif target_cap is not None and kept >= target_cap:
                break
            eid = event_id("PAMAP2",subject,first.recording_id,first.t_start,first.t_end,preprocess["id"])
            for p,w in views.items():
                row = dict(event_id=eid,window_id=w.window_id,dataset_id="PAMAP2",subject_id=subject,
                    recording_id=w.recording_id,position=p,t_start=w.t_start,t_end=w.t_end,previous_id=w.previous_id,
                    fs_native=w.fs_native,fs_used=w.fs_used,preprocess_id=w.spec_hash)
                if source:
                    row["activity"] = label
                rows.append(row)
                arrays[p].append(w.data.astype(np.float32))
            if not source:
                truth.append(dict(window_id=eid,label=label,domain=subject,eligible=label is not None,
                    exclusion_reason="eligible" if label else "mixed_window" if len(original) != 1 else "unmapped_activity"))
            kept += 1
        manifests.append(dict(file=str(file.resolve()),sha256=digest,subject_id=subject,n_events=kept))
        print(f"prepared {subject}: {kept} synchronized {'source' if source else 'blind'} events",flush=True)
    if not rows:
        raise ValueError("no synchronized events in the declared cross-person data")
    return pd.DataFrame(rows),{p:np.stack(x) for p,x in arrays.items()},pd.DataFrame(truth),manifests
