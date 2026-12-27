"""Canonical windows; target annotations remain in a separate scoring table."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from data.adapters.cross_dataset import release,recording_files,read_canonical,LABELS
from signal_processing.spec import validate_spec
from signal_processing.window import process_recording


def prepare(name,data_root,preprocess,subjects=None,source_cap_per_class=None,target_cap=None,source=True):
    validate_spec(preprocess)
    spec = release(name)
    if preprocess["target_fs"] > spec.fs:
        raise ValueError("common sampling rate cannot exceed a registered native bandwidth")
    if source and target_cap is not None or not source and source_cap_per_class is not None:
        raise ValueError("source class sampling and blind target sampling must remain separate")
    arrays,rows,truth,manifests = [],[],[],[]
    for file in recording_files(name,data_root,subjects):
        record,annotations,manifest = read_canonical(name,file)
        windows = process_recording(record,**{k:preprocess[k] for k in
            ("window_seconds","stride_seconds","target_fs","max_gap_seconds")},spec_version=preprocess["version"])
        del record
        times,labels = annotations.timestamp.to_numpy(),annotations.original_label.to_numpy()
        used = Counter()
        kept = 0
        for window in windows:
            if window.spec_hash != preprocess["id"]:
                raise ValueError("adapter preprocessing identity differs")
            lo,hi = np.searchsorted(times,[window.t_start,window.t_end])
            original = np.unique(labels[lo:hi])
            activity = spec.labels.get(int(original[0])) if len(original) == 1 else None
            reason = "eligible" if activity else "mixed_window" if len(original) != 1 else "unmapped_activity"
            if source:
                if activity is None or source_cap_per_class is not None and used[activity] >= source_cap_per_class:
                    continue
                used[activity] += 1
            elif target_cap is not None and kept >= target_cap:
                break
            meta = dict(window_id=window.window_id,dataset_id=spec.dataset_id,subject_id=manifest["subject_id"],
                        original_subject_id=manifest["original_subject_id"],position="ankle",physical_position=spec.physical_position,
                        recording_id=window.recording_id,t_start=window.t_start,t_end=window.t_end,previous_id=window.previous_id,
                        fs_native=window.fs_native,fs_used=window.fs_used,preprocess_id=window.spec_hash)
            if source:
                meta["activity"] = activity
            else:
                truth.append(dict(window_id=window.window_id,dataset_id=spec.dataset_id,domain=manifest["subject_id"],
                                  label=activity,eligible=activity is not None,exclusion_reason=reason))
            rows.append(meta)
            arrays.append(window.data.astype(np.float32))
            kept += 1
        manifests.append(dict(manifest,n_output_windows=kept))
        print(f"prepared {manifest['subject_id']}: {kept} {'source' if source else 'blind'} windows",flush=True)
        if not source and target_cap is not None and len(rows) >= target_cap:
            break
    if not rows:
        raise ValueError(f"{name}: no usable windows")
    frame = pd.DataFrame(rows)
    if not source and target_cap is not None:
        frame,arrays,truth = frame.iloc[:target_cap],arrays[:target_cap],truth[:target_cap]
    return frame,np.stack(arrays),pd.DataFrame(truth),manifests
