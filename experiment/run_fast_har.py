"""Streamlined ZARA + GPT-as-Policy runner for Cross-Person and Cross-Dataset HAR.

Supports:
  - Cross-Person (single-position): UCI-HAR, MHEALTH, USC-HAD, WISDM
  - Cross-Person (multi-position RRF): PAMAP2 (3-pos), DSADS (5-pos)
  - Cross-Dataset: PAMAP2 <-> MHEALTH

Usage:
  python -m experiments.run_fast_har experiments/configs/fast/ucihar_cross_person.json --out ccfa-workfiles/runs/fast-ucihar
  python -m experiments.run_fast_har experiments/configs/fast/uschad_cross_person.json --out ccfa-workfiles/runs/fast-uschad-max
  python -m experiments.run_fast_har experiments/configs/fast/dsads_cross_person.json --out ccfa-workfiles/runs/fast-dsads-max
  python -m experiments.run_fast_har experiments/configs/fast/wisdm_cross_person.json --out ccfa-workfiles/runs/fast-wisdm-max
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

from agents.frozen_replay import FrozenReplayClient
from data.adapters.benchmarks import (
    prepare_uschad, USCHAD_LABELS,
    prepare_dsads, DSADS_POSITIONS, DSADS_LABELS,
    prepare_wisdm, WISDM_LABELS,
    prepare_opportunity, OPPORTUNITY_POSITIONS, OPPORTUNITY_TASK_SPECS,
    prepare_shoaib, SHOAIB_POSITIONS, SHOAIB_LABELS,
)
from data.adapters.cross_dataset import (
    LABELS as SHARED_LABELS,
    pair_spec,
    load_cross_dataset_domain,
    load_cross_dataset_multi_domain,
)
from data.adapters.cross_position import (
    DATASET_DEFAULTS as CP_DEFAULTS,
    MHEALTH_CODE_TO_LABEL,
    load_position_domain,
)

MHEALTH_POSITIONS = ("ankle", "chest", "wrist")
MHEALTH_LABELS = tuple(MHEALTH_CODE_TO_LABEL[k] for k in sorted(MHEALTH_CODE_TO_LABEL))
from data.adapters.ucihar import load_ucihar_split as _load_ucihar_split, UCI_LABELS
from data.cross_dataset import prepare as prepare_continuous
from data.multi_position import prepare as prepare_pamap2_multi, POSITIONS as PAMAP2_POS, LABELS as PAMAP2_LABELS
from features.extract import extract_features, _cpu_workers
from mining.pairwise import analyze_pair
from representation.encode import encode_windows, encoder_meta, CHANNEL_ORDER
from retrieval.bank import build_reference_bank
from runtime.multi_position import PositionRRFIndex
from runtime.zara_policy import TaskKnowledge, build_task_knowledge, predict_zara_policy
from signal_processing.spec import window_spec


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _feature_cache_dir(out_dir: Path, payload: dict) -> Path:
    root = Path(os.environ.get("HAR_FEATURE_CACHE", str(out_dir.parent.parent / "feature_cache"))).resolve()
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]
    return root / f"{payload.get('task', 'task')}_{key}"


def _mine_k2_fast(valid_features: pd.DataFrame, repeats: int = 8) -> pd.DataFrame:
    """Fast threaded K2 mining using pruned batched permutation importance."""
    acts = sorted(valid_features["activity"].unique())
    pairs = []
    for a, b in itertools.combinations(acts, 2):
        sub = valid_features[valid_features["activity"].isin((a, b))]
        if sub.groupby("subject_id")["activity"].nunique().eq(2).sum() >= 2:
            pairs.append((a, b))
    if not pairs:
        raise ValueError("no activity pair has >= 2 paired source subjects")

    def _one(pair):
        sub = valid_features[valid_features["activity"].isin(pair)]
        st, _ = analyze_pair(sub, pair, n_repeats=repeats)
        return st

    workers = _cpu_workers()
    if workers > 1 and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(pairs))) as ex:
            frames = list(ex.map(_one, pairs))
    else:
        frames = [_one(p) for p in pairs]
    return pd.concat(frames, ignore_index=True)


def _sample_balanced(metadata: pd.DataFrame, truth: pd.DataFrame, per_class: int | None, seed: int = 42,
                     backfill: bool = False):
    """Select eligible target windows, optionally class-balanced per subject like ZARA Table 3."""
    eligible = truth[truth["eligible"]].copy()
    if per_class is None:
        keep_ids = set(eligible["window_id"])
    else:
        rng = np.random.default_rng(seed)
        picked = []
        for label, grp in eligible.groupby("label", sort=True):
            subs = sorted(grp["domain"].unique())
            quota = max(1, int(np.ceil(per_class / len(subs))))
            chosen = []
            for s in subs:
                sub_ids = grp.loc[grp["domain"] == s, "window_id"].to_numpy()
                if len(sub_ids) > quota:
                    idx = np.sort(rng.choice(len(sub_ids), quota, replace=False))
                    sub_ids = sub_ids[idx]
                chosen.extend(sub_ids.tolist())
            if backfill and len(chosen) < per_class:
                extra = grp.loc[~grp["window_id"].isin(chosen), "window_id"].to_numpy()
                need = per_class - len(chosen)
                if len(extra) > need:
                    extra = extra[np.sort(rng.choice(len(extra), need, replace=False))]
                chosen.extend(extra.tolist())
            picked.extend(chosen[:per_class])
        keep_ids = set(picked)
    mask = metadata["window_id"].isin(keep_ids).to_numpy()
    return mask, eligible[eligible["window_id"].isin(keep_ids)].copy()


def _build_single_snapshot(md: pd.DataFrame, feat_df: pd.DataFrame, emb: np.ndarray, position: str):
    valid = feat_df[feat_df["valid"]]
    wide = valid.pivot(index="window_id", columns="feature_id", values="value").reindex(md["window_id"])
    meta = md.copy().reset_index(drop=True)
    meta["ref_id"] = [f"{position}:{wid}" for wid in meta["window_id"]]
    index, ref_ids = build_reference_bank(emb, meta)
    return SimpleNamespace(
        reference_index=index,
        reference_ids=ref_ids,
        reference_metadata=meta,
        reference_features=wide,
        position=position,
    )


def _build_multi_snapshot(md: pd.DataFrame, feat_df: pd.DataFrame, embs: dict, positions: list[str]):
    positions = sorted(positions)
    by_pos = {p: md[md["position"] == p].reset_index(drop=True) for p in positions}
    anchor = by_pos[positions[0]].copy()
    shared = anchor["event_id"].tolist()

    emb_aligned = {}
    feat_parts = []
    valid = feat_df[feat_df["valid"]]
    for p in positions:
        sub_md = by_pos[p].set_index("event_id").loc[shared]
        idx_map = {eid: i for i, eid in enumerate(by_pos[p]["event_id"])}
        row_order = [idx_map[e] for e in shared]
        emb_aligned[p] = embs[p][row_order]
        w = valid[valid["position"] == p].pivot(index="window_id", columns="feature_id", values="value")
        w = w.reindex(sub_md["window_id"].to_numpy())
        w.index = pd.Index(shared)
        feat_parts.append(w.rename(columns=lambda f, p=p: f"{p}::{f}"))

    pos_tag = "+".join(positions)
    meta = anchor.copy()
    meta["window_id"] = shared
    meta["ref_id"] = shared
    meta["position"] = pos_tag
    index = PositionRRFIndex(emb_aligned, shared, rrf_k=60, per_position_k=100)
    return SimpleNamespace(
        reference_index=index,
        reference_ids=np.asarray(shared),
        reference_metadata=meta,
        reference_features=pd.concat(feat_parts, axis=1),
        position=pos_tag,
    )


def _run_predictions(
    queries: list,
    snapshot,
    knowledge: TaskKnowledge,
    client,
    out_dir: Path,
    position: str,
    cfg: dict,
):
    cache_path = out_dir / "llm_cache.json"
    partial_path = out_dir / "predictions.partial.jsonl"
    try:
        cached_client = FrozenReplayClient(client, cache_path=cache_path, persist_every=20)
    except ValueError:
        print(f"[cache] code or client changed; resetting stale {cache_path.name} and partial predictions", flush=True)
        cache_path.unlink(missing_ok=True)
        partial_path.unlink(missing_ok=True)
        cached_client = FrozenReplayClient(client, cache_path=cache_path, persist_every=20)
    completed = {}
    if partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                completed[obj["query_id"]] = obj
    pending = [q for q in queries if q["query_id"] not in completed]

    def _one(q):
        return predict_zara_policy(
            query_id=q["query_id"],
            query_features=q["features"],
            query_embedding=q["embedding"],
            snapshot=snapshot,
            knowledge=knowledge,
            llm_client=cached_client,
            position=position,
            excluded=q.get("excluded", ()),
            k_per_class=int(cfg.get("k_per_class", 10)),
            coarse_features=int(cfg.get("coarse_features", 10)),
            fine_features=int(cfg.get("fine_features", 8)),
            max_shortlist=int(cfg.get("max_shortlist", 3)),
            enable_probing=bool(cfg.get("enable_probing", True)),
            enable_fast_exit=bool(cfg.get("enable_fast_exit", True)),
            prefer_rot_inv=bool(cfg.get("prefer_rot_inv", False)),
            expand_axis_triads=bool(cfg.get("expand_axis_triads", False)),
            use_pooled_sd=bool(cfg.get("use_pooled_sd", True)),
            enable_position_weights=bool(cfg.get("enable_position_weights", True)),
        )

    workers = max(1, int(os.environ.get("HAR_LLM_WORKERS", "28")))
    try:
        with partial_path.open("a", encoding="utf-8") as pstream:
            if workers > 1 and len(pending) > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = [ex.submit(_one, q) for q in pending]
                    for fut in as_completed(futures):
                        res = fut.result()
                        completed[res["query_id"]] = res
                        pstream.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                        pstream.flush()
            else:
                for q in pending:
                    res = _one(q)
                    completed[res["query_id"]] = res
                    pstream.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                    pstream.flush()
    finally:
        cached_client.persist()

    ordered = [completed[q["query_id"]] for q in queries]
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in ordered:
            stream.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    partial_path.unlink(missing_ok=True)
    return ordered


def _score_predictions(preds: list, truth_map: dict, labels: list[str]):
    y_true = [truth_map[r["query_id"]] for r in preds]
    y_pred = [r["prediction"] or "__unresolved__" for r in preds]
    probes = sum(1 for r in preds if any(t.get("stage") == "probe_adjust" for t in r.get("trace", [])))
    fast_exits = sum(
        1 for r in preds
        if any(t.get("stage") == "fast_exit" for t in r.get("trace", []))
        or (len(r.get("candidates") or []) == 1)
    )
    shortlist_hits = sum(1 for r in preds if truth_map[r["query_id"]] in (r.get("candidates") or []))
    return dict(
        n=len(preds),
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        pruning_upper_bound=float(shortlist_hits / max(1, len(preds))),
        fast_exit_rate=float(fast_exits / max(1, len(preds))),
        probe_rate=float(probes / max(1, len(preds))),
        mean_llm_calls=float(np.mean([r["resource_usage"]["llm_calls"] for r in preds])),
        mean_tokens=float(np.mean([r["resource_usage"].get("observed_tokens", 0) for r in preds])),
        mean_latency_s=float(np.mean([r["resource_usage"]["elapsed_seconds"] for r in preds])),
        per_class=classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    )


def _run_single_position_pipeline(
    tag: str,
    loader_fn,
    labels: list[str],
    position: str,
    cache_payload: dict,
    exclude_self_subject: bool,
    cfg: dict,
    out_dir: Path,
    client,
):
    """Shared single-position pipeline with disk-cached features, Mantis embeddings, and K2."""
    cdir = _feature_cache_dir(out_dir, cache_payload)
    ready = cdir / "READY.json"
    if ready.is_file():
        print(f"[{tag}] loading cached features/embeddings/K2 from {cdir.name}", flush=True)
        s_md = pd.read_parquet(cdir / "s_md.parquet")
        s_feat = pd.read_parquet(cdir / "s_feat.parquet")
        s_emb = np.load(cdir / "s_emb.npy")
        t_md_s = pd.read_parquet(cdir / "t_md.parquet")
        t_feat = pd.read_parquet(cdir / "t_feat.parquet")
        t_emb = np.load(cdir / "t_emb.npy")
        sel_truth = pd.read_parquet(cdir / "truth.parquet")
        k2 = pd.read_parquet(cdir / "k2.parquet")
    else:
        s_md, s_arr, t_md, t_arr, t_truth = loader_fn()
        mask, sel_truth = _sample_balanced(t_md, t_truth, cfg.get("eval_per_class"), int(cfg.get("seed", 42)),
                                         backfill=bool(cfg.get("sample_backfill", False)))
        t_md_s, t_arr_s = t_md.loc[mask].reset_index(drop=True), t_arr[mask]
        print(f"[{tag}] train={len(s_md)}, eval={len(t_md_s)} — extracting features, Mantis & K2...", flush=True)
        s_feat = extract_features(s_md, s_arr)
        s_emb = encode_windows(s_arr, list(CHANNEL_ORDER))
        t_feat = extract_features(t_md_s, t_arr_s)
        t_emb = encode_windows(t_arr_s, list(CHANNEL_ORDER))
        k2 = _mine_k2_fast(s_feat[s_feat["valid"]], repeats=int(cfg.get("repeats", 8)))
        cdir.mkdir(parents=True, exist_ok=True)
        s_md.to_parquet(cdir / "s_md.parquet", index=False)
        s_feat.to_parquet(cdir / "s_feat.parquet", index=False)
        np.save(cdir / "s_emb.npy", s_emb)
        t_md_s.to_parquet(cdir / "t_md.parquet", index=False)
        t_feat.to_parquet(cdir / "t_feat.parquet", index=False)
        np.save(cdir / "t_emb.npy", t_emb)
        sel_truth.to_parquet(cdir / "truth.parquet", index=False)
        k2.to_parquet(cdir / "k2.parquet", index=False)
        _write_json(ready, cache_payload)

    knowledge = build_task_knowledge(
        k2, labels, position=position,
        source_domains=s_md["subject_id"].unique(), llm_client=client,
        enable_guidance=bool(cfg.get("enable_guidance", True)),
    )
    _write_json(out_dir / "task_guidance.json", asdict(knowledge))
    snapshot = _build_single_snapshot(s_md, s_feat, s_emb, position)
    t_wide = t_feat[t_feat["valid"]].pivot(index="window_id", columns="feature_id", values="value")
    queries = [
        dict(
            query_id=row["window_id"],
            features={f: float(v) for f, v in t_wide.loc[row["window_id"]].dropna().items()},
            embedding=t_emb[i],
            excluded=[row["subject_id"]] if exclude_self_subject else [],
        )
        for i, row in enumerate(t_md_s.to_dict("records"))
    ]
    print(f"[{tag}] running ZARA+Policy LLM inference on {len(queries)} queries...", flush=True)
    preds = _run_predictions(queries, snapshot, knowledge, client, out_dir, position, cfg)
    truth_map = dict(zip(sel_truth["window_id"], sel_truth["label"]))
    metrics = _score_predictions(preds, truth_map, labels)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def _run_multi_position_pipeline(
    tag: str,
    loader_fn,
    positions: list[str],
    labels: list[str],
    cache_payload: dict,
    cfg: dict,
    out_dir: Path,
    client,
):
    """Shared multi-position RRF pipeline with disk-cached features, Mantis embeddings, and K2."""
    positions = sorted(positions)
    pos_tag = "+".join(positions)
    cdir = _feature_cache_dir(out_dir, cache_payload)
    ready = cdir / "READY.json"
    if ready.is_file():
        print(f"[{tag}] loading cached multi-pos features/embeddings/K2 from {cdir.name}", flush=True)
        s_md = pd.read_parquet(cdir / "s_md.parquet")
        s_feat_df = pd.read_parquet(cdir / "s_feat.parquet")
        s_embs = {p: np.load(cdir / f"s_emb_{p}.npy") for p in positions}
        t_sub_md = pd.read_parquet(cdir / "t_sub_md.parquet")
        t_feat_df = pd.read_parquet(cdir / "t_feat.parquet")
        t_embs = {p: np.load(cdir / f"t_emb_{p}.npy") for p in positions}
        eval_events = pd.read_parquet(cdir / "eval_events.parquet")
        sel_truth = pd.read_parquet(cdir / "truth.parquet")
        k2 = pd.read_parquet(cdir / "k2.parquet")
    else:
        s_md, s_arrs, t_md, t_arrs, t_truth = loader_fn()
        anchor_t = t_md[t_md["position"] == positions[0]].reset_index(drop=True)
        anchor_for_sample = anchor_t.assign(window_id=anchor_t["event_id"])
        mask, sel_truth = _sample_balanced(anchor_for_sample, t_truth, cfg.get("eval_per_class"), int(cfg.get("seed", 42)),
                                         backfill=bool(cfg.get("sample_backfill", False)))
        keep_eids = set(sel_truth["window_id"])
        eval_events = anchor_t.loc[mask].reset_index(drop=True)
        print(f"[{tag}] train_events={s_md['event_id'].nunique()}, eval_events={len(keep_eids)} — extracting...", flush=True)

        s_feats, s_embs, t_feats, t_embs = [], {}, [], {}
        for p in positions:
            pos_channels = list(CHANNEL_ORDER[: s_arrs[p].shape[2]])
            sm = s_md[s_md["position"] == p].reset_index(drop=True)
            s_feats.append(extract_features(sm, s_arrs[p], channels=pos_channels))
            s_embs[p] = encode_windows(s_arrs[p], pos_channels, order=tuple(pos_channels))
            tm_all = t_md[t_md["position"] == p].reset_index(drop=True)
            tm_mask = tm_all["event_id"].isin(keep_eids).to_numpy()
            tm = tm_all.loc[tm_mask].reset_index(drop=True)
            t_feats.append(extract_features(tm, t_arrs[p][tm_mask], channels=pos_channels))
            t_embs[p] = encode_windows(t_arrs[p][tm_mask], pos_channels, order=tuple(pos_channels))

        s_feat_df = pd.concat(s_feats, ignore_index=True)
        t_feat_df = pd.concat(t_feats, ignore_index=True)
        t_sub_md = t_md[t_md["event_id"].isin(keep_eids)].copy().reset_index(drop=True)
        ns_valid = s_feat_df[s_feat_df["valid"]].copy()
        ns_valid["feature_id"] = ns_valid["position"] + "::" + ns_valid["feature_id"]
        wid_to_eid = dict(zip(s_md["window_id"], s_md["event_id"]))
        ns_valid["window_id"] = ns_valid["window_id"].map(wid_to_eid)
        k2 = _mine_k2_fast(ns_valid, repeats=int(cfg.get("repeats", 8)))

        cdir.mkdir(parents=True, exist_ok=True)
        s_md.to_parquet(cdir / "s_md.parquet", index=False)
        s_feat_df.to_parquet(cdir / "s_feat.parquet", index=False)
        t_sub_md.to_parquet(cdir / "t_sub_md.parquet", index=False)
        t_feat_df.to_parquet(cdir / "t_feat.parquet", index=False)
        eval_events.to_parquet(cdir / "eval_events.parquet", index=False)
        sel_truth.to_parquet(cdir / "truth.parquet", index=False)
        k2.to_parquet(cdir / "k2.parquet", index=False)
        for p in positions:
            np.save(cdir / f"s_emb_{p}.npy", s_embs[p])
            np.save(cdir / f"t_emb_{p}.npy", t_embs[p])
        _write_json(ready, cache_payload)

    knowledge = build_task_knowledge(
        k2, labels, position=pos_tag,
        source_domains=s_md["subject_id"].unique(), llm_client=client,
        enable_guidance=bool(cfg.get("enable_guidance", True)),
    )
    _write_json(out_dir / "task_guidance.json", asdict(knowledge))
    snapshot = _build_multi_snapshot(s_md, s_feat_df, s_embs, positions)

    t_valid = t_feat_df[t_feat_df["valid"]].copy()
    t_valid["feature_id"] = t_valid["position"] + "::" + t_valid["feature_id"]
    t_wid_to_eid = dict(zip(t_sub_md["window_id"], t_sub_md["event_id"]))
    t_valid["window_id"] = t_valid["window_id"].map(t_wid_to_eid)
    t_wide = t_valid.pivot(index="window_id", columns="feature_id", values="value")
    queries = []
    for i, row in enumerate(eval_events.to_dict("records")):
        eid = row["event_id"]
        joint_emb = np.concatenate([t_embs[p][i] for p in positions]).astype(np.float32)
        queries.append(dict(
            query_id=eid,
            features={f: float(v) for f, v in t_wide.loc[eid].dropna().items()},
            embedding=joint_emb,
            excluded=[row["subject_id"]],
        ))
    print(f"[{tag}] running ZARA+Policy LLM inference on {len(queries)} queries...", flush=True)
    preds = _run_predictions(queries, snapshot, knowledge, client, out_dir, pos_tag, cfg)
    truth_map = dict(zip(sel_truth["window_id"], sel_truth["label"]))
    metrics = _score_predictions(preds, truth_map, labels)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def run(spec_path: Path, out_dir: Path, client=None):
    spec_path = Path(spec_path).resolve()
    cfg = json.loads(spec_path.read_text(encoding="utf-8"))
    if client is None:
        raise ValueError("final LLM workflow requires an initialized LLM client")
    data_root = str((spec_path.parent / cfg["data_root"]).resolve())
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    task = cfg["task"]
    repeats = int(cfg.get("repeats", 8))
    eval_per_class = cfg.get("eval_per_class")
    seed = int(cfg.get("seed", 42))
    enc = encoder_meta()

    if task == "ucihar_cross_person":
        pre = window_spec(window_seconds=2.56, stride_seconds=1.28, target_fs=50.0)
        def _load():
            s_md, s_arr, _ = _load_ucihar_split(data_root, pre, "train", source=True)
            t_md, t_arr, t_truth = _load_ucihar_split(data_root, pre, "test", source=False)
            return s_md, s_arr, t_md, t_arr, t_truth
        return _run_single_position_pipeline(
            "UCI-HAR", _load, list(UCI_LABELS), "waist",
            dict(task=task, pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats),
            True, cfg, out_dir, client,
        )

    if task == "mhealth_cross_person":
        pre = window_spec(
            window_seconds=cfg.get("window_seconds", 2.56),
            stride_seconds=cfg.get("stride_seconds", 1.28),
            target_fs=cfg.get("target_fs", 50.0),
        )
        positions = sorted(cfg.get("positions", list(MHEALTH_POSITIONS)))
        all_subs = [str(s) for s in cfg.get("subjects", range(1, 11))]
        held_subs = [str(s) for s in cfg.get("held_subjects", ["1", "6"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        labels = list(cfg.get("labels", MHEALTH_LABELS))
        label_map = {k: v for k, v in MHEALTH_CODE_TO_LABEL.items() if v in set(labels)}
        def _load():
            s_md, s_arrs, _ = load_cross_dataset_multi_domain(
                "MHEALTH", data_root, pre, positions, label_map, subjects=src_subs, source=True,
            )
            t_md, t_arrs, t_truth = load_cross_dataset_multi_domain(
                "MHEALTH", data_root, pre, positions, label_map, subjects=held_subs, source=False,
            )
            return s_md, s_arrs, t_md, t_arrs, t_truth
        cache_payload = dict(
            task=task, pos=positions, src=src_subs, held=held_subs, labels=labels,
            pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats,
        )
        if len(positions) == 1:
            pos = positions[0]
            def _load_single():
                s_md, s_arrs, t_md, t_arrs, t_truth = _load()
                eid_to_wid = dict(zip(t_md["event_id"], t_md["window_id"]))
                t_truth = t_truth.copy()
                t_truth["window_id"] = t_truth["window_id"].map(eid_to_wid)
                return s_md, s_arrs[pos], t_md, t_arrs[pos], t_truth
            return _run_single_position_pipeline(
                f"MHEALTH-{pos}", _load_single, labels, pos,
                cache_payload, True, cfg, out_dir, client,
            )
        return _run_multi_position_pipeline(
            f"MHEALTH-{len(positions)}pos", _load, positions, labels,
            cache_payload, cfg, out_dir, client,
        )

    if task == "pamap2_cross_person":
        pre = window_spec(window_seconds=cfg.get("window_seconds", 5.0),
                          stride_seconds=cfg.get("stride_seconds", 2.5), target_fs=cfg.get("target_fs", 50.0))
        positions = sorted(cfg.get("positions", list(PAMAP2_POS)))
        all_subs = [str(s) for s in cfg.get("subjects", range(101, 109))]
        held_subs = [str(s) for s in cfg.get("held_subjects", ["105", "106"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        labels = list(cfg.get("labels", PAMAP2_LABELS))
        def _load():
            s_md, s_arrs, _, _ = prepare_pamap2_multi(data_root, pre, positions, src_subs, labels=labels, source=True)
            t_md, t_arrs, t_truth, _ = prepare_pamap2_multi(data_root, pre, positions, held_subs, labels=labels, source=False)
            return s_md, s_arrs, t_md, t_arrs, t_truth
        return _run_multi_position_pipeline(
            f"PAMAP2-{len(positions)}pos", _load, positions, labels,
            dict(task=task, pos=positions, src=src_subs, held=held_subs, labels=labels, pre=pre["id"],
                 enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats),
            cfg, out_dir, client,
        )

    if task == "cross_dataset":
        src_ds, tgt_ds = cfg["source_dataset"].upper(), cfg["target_dataset"].upper()
        ps = pair_spec(src_ds, tgt_ds)
        transfer_mode = str(cfg.get("transfer_mode", "knowledge_only")).strip().lower()
        if transfer_mode not in ("knowledge_only", "source_only"):
            raise ValueError(f"transfer_mode must be knowledge_only or source_only, got {transfer_mode!r}")
        pos_tag = str(cfg.get("position", ps["position"]))
        labels = list(cfg.get("labels", ps["labels"]))
        pre = window_spec(
            window_seconds=cfg.get("window_seconds", ps["window_seconds"]),
            stride_seconds=cfg.get("stride_seconds", ps["stride_seconds"]),
            target_fs=cfg.get("target_fs", ps["target_fs"]),
        )
        src_place = ps["placements"][src_ds]
        tgt_place = ps["placements"][tgt_ds]
        src_lmap = {k: v for k, v in ps["label_maps"][src_ds].items() if v in labels}
        tgt_lmap = {k: v for k, v in ps["label_maps"][tgt_ds].items() if v in labels}
        max_w = cfg.get("max_windows_per_subject_class", 12)

        def _all_subs(ds: str):
            if ds == "PAMAP2":
                return [str(s) for s in range(101, 109)]
            if ds == "MHEALTH":
                return [str(s) for s in range(1, 11)]
            if ds == "USCHAD":
                return [str(s) for s in range(1, 15)]
            if ds == "WISDM":
                return [str(s) for s in range(1600, 1651)]
            return None

        tgt_held = cfg.get("target_held_subjects", ps["default_held"].get(tgt_ds))
        if tgt_held is not None:
            tgt_held = [str(s) for s in tgt_held]
        tgt_all = _all_subs(tgt_ds)
        tgt_train = [s for s in tgt_all if s not in (tgt_held or [])] if tgt_all else None

        run_cfg = dict(cfg)
        run_cfg.setdefault("expand_axis_triads", True)
        if transfer_mode == "source_only":
            run_cfg.setdefault("prefer_rot_inv", True)
            run_cfg.setdefault("enable_fast_exit", False)

        pos_list = cfg.get("positions") or ps.get("positions")
        if pos_list and len(pos_list) >= 2:
            positions = sorted(pos_list)
            pos_tag = "+".join(positions)
            tag = f"CrossDataset[{transfer_mode}:{pos_tag}] {src_ds}->{tgt_ds}"
            cache_payload = dict(
                task=task, transfer_mode=transfer_mode, src=src_ds, tgt=tgt_ds,
                positions=positions, labels=labels, tgt_held=tgt_held,
                pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats,
            )
            cdir = _feature_cache_dir(out_dir, cache_payload)
            ready = cdir / "READY.json"
            if ready.is_file():
                print(f"[{tag}] loading cached multi-pos features/embeddings/K2 from {cdir.name}", flush=True)
                k2 = pd.read_parquet(cdir / "k2.parquet")
                db_md = pd.read_parquet(cdir / "db_md.parquet")
                db_feat_df = pd.read_parquet(cdir / "db_feat.parquet")
                db_embs = {p: np.load(cdir / f"db_emb_{p}.npy") for p in positions}
                t_sub_md = pd.read_parquet(cdir / "t_sub_md.parquet")
                t_feat_df = pd.read_parquet(cdir / "t_feat.parquet")
                t_embs = {p: np.load(cdir / f"t_emb_{p}.npy") for p in positions}
                eval_events = pd.read_parquet(cdir / "eval_events.parquet")
                sel_truth = pd.read_parquet(cdir / "truth.parquet")
                src_domains = json.loads((cdir / "src_domains.json").read_text(encoding="utf-8"))
            else:
                s_md, s_arrs, _ = load_cross_dataset_multi_domain(
                    src_ds, data_root, pre, positions, src_lmap, subjects=_all_subs(src_ds), source=True,
                )
                t_md, t_arrs, t_truth = load_cross_dataset_multi_domain(
                    tgt_ds, data_root, pre, positions, tgt_lmap,
                    subjects=tgt_held if transfer_mode == "knowledge_only" else (tgt_held or _all_subs(tgt_ds)),
                    source=False,
                )
                anchor_t = t_md[t_md["position"] == positions[0]].reset_index(drop=True)
                anchor_for_sample = anchor_t.assign(window_id=anchor_t["event_id"])
                mask, sel_truth = _sample_balanced(anchor_for_sample, t_truth, eval_per_class, seed,
                                                     backfill=bool(cfg.get("sample_backfill", False)))
                keep_eids = set(sel_truth["window_id"])
                eval_events = anchor_t.loc[mask].reset_index(drop=True)

                s_feats = []
                for p in positions:
                    pos_channels = list(CHANNEL_ORDER[: s_arrs[p].shape[2]])
                    sm = s_md[s_md["position"] == p].reset_index(drop=True)
                    s_feats.append(extract_features(sm, s_arrs[p], channels=pos_channels))
                s_feat_df = pd.concat(s_feats, ignore_index=True)
                ns_valid = s_feat_df[s_feat_df["valid"]].copy()
                ns_valid["feature_id"] = ns_valid["position"] + "::" + ns_valid["feature_id"]
                ns_valid["window_id"] = ns_valid["window_id"].map(dict(zip(s_md["window_id"], s_md["event_id"])))
                k2 = _mine_k2_fast(ns_valid, repeats=repeats)
                src_domains = sorted(map(str, s_md["subject_id"].unique()))

                if transfer_mode == "knowledge_only":
                    db_md, db_arrs, _ = load_cross_dataset_multi_domain(
                        tgt_ds, data_root, pre, positions, tgt_lmap, subjects=tgt_train, source=True,
                    )
                    print(f"[{tag}] src_k2={s_md['event_id'].nunique()}, tgt_db={db_md['event_id'].nunique()}, eval={len(keep_eids)}", flush=True)
                    db_feats, db_embs = [], {}
                    for p in positions:
                        pos_channels = list(CHANNEL_ORDER[: db_arrs[p].shape[2]])
                        dm = db_md[db_md["position"] == p].reset_index(drop=True)
                        db_feats.append(extract_features(dm, db_arrs[p], channels=pos_channels))
                        db_embs[p] = encode_windows(db_arrs[p], pos_channels, order=tuple(pos_channels))
                    db_feat_df = pd.concat(db_feats, ignore_index=True)
                else:
                    print(f"[{tag}] src_db={s_md['event_id'].nunique()}, eval={len(keep_eids)}", flush=True)
                    db_md, db_feat_df = s_md, s_feat_df
                    db_embs = {
                        p: encode_windows(
                            s_arrs[p],
                            list(CHANNEL_ORDER[: s_arrs[p].shape[2]]),
                            order=tuple(CHANNEL_ORDER[: s_arrs[p].shape[2]]),
                        )
                        for p in positions
                    }

                t_feats, t_embs = [], {}
                for p in positions:
                    pos_channels = list(CHANNEL_ORDER[: t_arrs[p].shape[2]])
                    tm_all = t_md[t_md["position"] == p].reset_index(drop=True)
                    tm_mask = tm_all["event_id"].isin(keep_eids).to_numpy()
                    tm = tm_all.loc[tm_mask].reset_index(drop=True)
                    t_feats.append(extract_features(tm, t_arrs[p][tm_mask], channels=pos_channels))
                    t_embs[p] = encode_windows(t_arrs[p][tm_mask], pos_channels, order=tuple(pos_channels))
                t_feat_df = pd.concat(t_feats, ignore_index=True)
                t_sub_md = t_md[t_md["event_id"].isin(keep_eids)].copy().reset_index(drop=True)

                cdir.mkdir(parents=True, exist_ok=True)
                k2.to_parquet(cdir / "k2.parquet", index=False)
                db_md.to_parquet(cdir / "db_md.parquet", index=False)
                db_feat_df.to_parquet(cdir / "db_feat.parquet", index=False)
                t_sub_md.to_parquet(cdir / "t_sub_md.parquet", index=False)
                t_feat_df.to_parquet(cdir / "t_feat.parquet", index=False)
                eval_events.to_parquet(cdir / "eval_events.parquet", index=False)
                sel_truth.to_parquet(cdir / "truth.parquet", index=False)
                for p in positions:
                    np.save(cdir / f"db_emb_{p}.npy", db_embs[p])
                    np.save(cdir / f"t_emb_{p}.npy", t_embs[p])
                _write_json(cdir / "src_domains.json", src_domains)
                _write_json(ready, cache_payload)

            knowledge = build_task_knowledge(k2, labels, position=pos_tag, source_domains=src_domains, llm_client=client, enable_guidance=bool(cfg.get("enable_guidance", True)))
            _write_json(out_dir / "task_guidance.json", asdict(knowledge))
            snapshot = _build_multi_snapshot(db_md, db_feat_df, db_embs, positions)
            t_valid = t_feat_df[t_feat_df["valid"]].copy()
            t_valid["feature_id"] = t_valid["position"] + "::" + t_valid["feature_id"]
            t_valid["window_id"] = t_valid["window_id"].map(dict(zip(t_sub_md["window_id"], t_sub_md["event_id"])))
            t_wide = t_valid.pivot(index="window_id", columns="feature_id", values="value")
            queries = []
            for i, row in enumerate(eval_events.to_dict("records")):
                eid = row["event_id"]
                joint_emb = np.concatenate([t_embs[p][i] for p in positions]).astype(np.float32)
                queries.append(dict(
                    query_id=eid,
                    features={f: float(v) for f, v in t_wide.loc[eid].dropna().items()},
                    embedding=joint_emb,
                    excluded=[row["subject_id"]] if transfer_mode == "knowledge_only" else [],
                ))
            print(f"[{tag}] running ZARA+Policy LLM inference on {len(queries)} queries...", flush=True)
            preds = _run_predictions(queries, snapshot, knowledge, client, out_dir, pos_tag, run_cfg)
            truth_map = dict(zip(sel_truth["window_id"], sel_truth["label"]))
            metrics = _score_predictions(preds, truth_map, labels)
            metrics["transfer_mode"] = transfer_mode
            _write_json(out_dir / "metrics.json", metrics)
            return metrics

        tag = f"CrossDataset[{transfer_mode}] {src_ds}->{tgt_ds}"
        cache_payload = dict(
            task=task, transfer_mode=transfer_mode, src=src_ds, tgt=tgt_ds,
            pos=pos_tag, labels=labels, tgt_held=tgt_held, max_w=max_w,
            pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats,
        )
        cdir = _feature_cache_dir(out_dir, cache_payload)
        ready = cdir / "READY.json"
        if ready.is_file():
            print(f"[{tag}] loading cached features/embeddings/K2 from {cdir.name}", flush=True)
            k2 = pd.read_parquet(cdir / "k2.parquet")
            db_md = pd.read_parquet(cdir / "db_md.parquet")
            db_feat = pd.read_parquet(cdir / "db_feat.parquet")
            db_emb = np.load(cdir / "db_emb.npy")
            t_md_s = pd.read_parquet(cdir / "t_md.parquet")
            t_feat = pd.read_parquet(cdir / "t_feat.parquet")
            t_emb = np.load(cdir / "t_emb.npy")
            sel_truth = pd.read_parquet(cdir / "truth.parquet")
            src_domains = json.loads((cdir / "src_domains.json").read_text(encoding="utf-8"))
        else:
            s_md, s_arr, _ = load_cross_dataset_domain(
                src_ds, data_root, pre, src_place, src_lmap, pos_tag,
                subjects=_all_subs(src_ds), split="train" if src_ds == "UCIHAR" else None,
                source=True, max_windows_per_subject_class=max_w if src_ds == "WISDM" else None,
            )
            t_md, t_arr, t_truth = load_cross_dataset_domain(
                tgt_ds, data_root, pre, tgt_place, tgt_lmap, pos_tag,
                subjects=tgt_held if transfer_mode == "knowledge_only" else (tgt_held or _all_subs(tgt_ds)),
                split="test" if tgt_ds == "UCIHAR" else None, source=False,
            )
            mask, sel_truth = _sample_balanced(t_md, t_truth, eval_per_class, seed,
                                             backfill=bool(cfg.get("sample_backfill", False)))
            t_md_s, t_arr_s = t_md.loc[mask].reset_index(drop=True), t_arr[mask]
            s_feat = extract_features(s_md, s_arr)
            k2 = _mine_k2_fast(s_feat[s_feat["valid"]], repeats=repeats)
            src_domains = sorted(map(str, s_md["subject_id"].unique()))
            if transfer_mode == "knowledge_only":
                db_md, db_arr, _ = load_cross_dataset_domain(
                    tgt_ds, data_root, pre, tgt_place, tgt_lmap, pos_tag,
                    subjects=tgt_train, split="train" if tgt_ds == "UCIHAR" else None,
                    source=True, max_windows_per_subject_class=max_w if tgt_ds == "WISDM" else None,
                )
                print(f"[{tag}] src_k2={len(s_md)}, tgt_db={len(db_md)}, eval={len(t_md_s)}", flush=True)
                db_feat = extract_features(db_md, db_arr)
                db_emb = encode_windows(db_arr, list(CHANNEL_ORDER))
            else:
                print(f"[{tag}] src_db={len(s_md)}, eval={len(t_md_s)}", flush=True)
                db_md, db_feat = s_md, s_feat
                db_emb = encode_windows(s_arr, list(CHANNEL_ORDER))
            t_feat = extract_features(t_md_s, t_arr_s)
            t_emb = encode_windows(t_arr_s, list(CHANNEL_ORDER))
            cdir.mkdir(parents=True, exist_ok=True)
            k2.to_parquet(cdir / "k2.parquet", index=False)
            db_md.to_parquet(cdir / "db_md.parquet", index=False)
            db_feat.to_parquet(cdir / "db_feat.parquet", index=False)
            np.save(cdir / "db_emb.npy", db_emb)
            t_md_s.to_parquet(cdir / "t_md.parquet", index=False)
            t_feat.to_parquet(cdir / "t_feat.parquet", index=False)
            np.save(cdir / "t_emb.npy", t_emb)
            sel_truth.to_parquet(cdir / "truth.parquet", index=False)
            _write_json(cdir / "src_domains.json", src_domains)
            _write_json(ready, cache_payload)

        knowledge = build_task_knowledge(k2, labels, position=pos_tag, source_domains=src_domains, llm_client=client, enable_guidance=bool(cfg.get("enable_guidance", True)))
        _write_json(out_dir / "task_guidance.json", asdict(knowledge))
        snapshot = _build_single_snapshot(db_md, db_feat, db_emb, pos_tag)
        t_wide = t_feat[t_feat["valid"]].pivot(index="window_id", columns="feature_id", values="value")
        queries = [
            dict(
                query_id=row["window_id"],
                features={f: float(v) for f, v in t_wide.loc[row["window_id"]].dropna().items()},
                embedding=t_emb[i],
                excluded=[row["subject_id"]] if transfer_mode == "knowledge_only" else [],
            )
            for i, row in enumerate(t_md_s.to_dict("records"))
        ]
        print(f"[{tag}] running ZARA+Policy LLM inference on {len(queries)} queries...", flush=True)
        preds = _run_predictions(queries, snapshot, knowledge, client, out_dir, pos_tag, run_cfg)
        truth_map = dict(zip(sel_truth["window_id"], sel_truth["label"]))
        metrics = _score_predictions(preds, truth_map, labels)
        metrics["transfer_mode"] = transfer_mode
        _write_json(out_dir / "metrics.json", metrics)
        return metrics

    if task == "cross_position":
        ds = str(cfg["dataset"]).upper()
        if ds not in CP_DEFAULTS:
            raise ValueError(f"unsupported cross_position dataset: {ds}")
        dfl = CP_DEFAULTS[ds]
        src_positions = [str(p) for p in cfg["source_positions"]]
        tgt_pos = str(cfg["target_position"])
        if tgt_pos in src_positions:
            raise ValueError(f"target_position {tgt_pos!r} must not appear in source_positions {src_positions}")
        transfer_mode = str(cfg.get("transfer_mode", "knowledge_only")).strip().lower()
        if transfer_mode not in ("knowledge_only", "source_only"):
            raise ValueError(f"transfer_mode must be knowledge_only or source_only, got {transfer_mode!r}")

        all_subs = [str(s) for s in cfg.get("subjects", dfl["subjects"])]
        held_subs = [str(s) for s in cfg.get("held_subjects", dfl["held_subjects"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        if not src_subs or not held_subs or set(src_subs) & set(held_subs):
            raise ValueError("cross_position requires non-empty disjoint source and held subjects")
        labels = list(cfg.get("labels", dfl["labels"]))
        pre = window_spec(
            window_seconds=cfg.get("window_seconds", dfl["window_seconds"]),
            stride_seconds=cfg.get("stride_seconds", dfl["stride_seconds"]),
            target_fs=cfg.get("target_fs", dfl["target_fs"]),
        )
        max_w = cfg.get("max_windows_per_subject_class", 12 if ds == "WISDM" else None)
        pos_tag = f"{'+'.join(src_positions)}->{tgt_pos}"

        run_cfg = dict(cfg)
        run_cfg.setdefault("expand_axis_triads", True)
        if transfer_mode == "source_only":
            run_cfg.setdefault("prefer_rot_inv", True)
            run_cfg.setdefault("enable_fast_exit", False)

        tag = f"CrossPos[{transfer_mode}] {ds} {pos_tag}"
        cache_payload = dict(
            task=task, dataset=ds, transfer_mode=transfer_mode,
            src_pos=sorted(src_positions), tgt_pos=tgt_pos,
            src_subs=src_subs, held_subs=held_subs, labels=labels, max_w=max_w,
            pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats,
        )
        cdir = _feature_cache_dir(out_dir, cache_payload)
        ready = cdir / "READY.json"
        if ready.is_file():
            print(f"[{tag}] loading cached features/embeddings/K2 from {cdir.name}", flush=True)
            k2 = pd.read_parquet(cdir / "k2.parquet")
            db_md = pd.read_parquet(cdir / "db_md.parquet")
            db_feat = pd.read_parquet(cdir / "db_feat.parquet")
            db_emb = np.load(cdir / "db_emb.npy")
            t_md_s = pd.read_parquet(cdir / "t_md.parquet")
            t_feat = pd.read_parquet(cdir / "t_feat.parquet")
            t_emb = np.load(cdir / "t_emb.npy")
            sel_truth = pd.read_parquet(cdir / "truth.parquet")
            src_domains = json.loads((cdir / "src_domains.json").read_text(encoding="utf-8"))
        else:
            s_md, s_arr, _ = load_position_domain(
                ds, data_root, pre, src_positions, src_subs, labels,
                source=True, position_tag="shared",
                max_windows_per_subject_class=max_w,
                tag_subject_with_pos=len(src_positions) > 1,
            )
            t_md, t_arr, t_truth = load_position_domain(
                ds, data_root, pre, [tgt_pos], held_subs, labels,
                source=False, position_tag="shared",
            )
            mask, sel_truth = _sample_balanced(t_md, t_truth, eval_per_class, seed,
                                             backfill=bool(cfg.get("sample_backfill", False)))
            t_md_s, t_arr_s = t_md.loc[mask].reset_index(drop=True), t_arr[mask]
            s_feat = extract_features(s_md, s_arr)
            k2 = _mine_k2_fast(s_feat[s_feat["valid"]], repeats=repeats)
            src_domains = sorted(map(str, s_md["subject_id"].unique()))

            if transfer_mode == "knowledge_only":
                db_md, db_arr, _ = load_position_domain(
                    ds, data_root, pre, [tgt_pos], src_subs, labels,
                    source=True, position_tag="shared",
                    max_windows_per_subject_class=max_w,
                )
                print(f"[{tag}] src_k2={len(s_md)}, tgt_db={len(db_md)}, eval={len(t_md_s)}", flush=True)
                db_feat = extract_features(db_md, db_arr)
                db_emb = encode_windows(db_arr, list(CHANNEL_ORDER))
            else:
                print(f"[{tag}] src_db={len(s_md)}, eval={len(t_md_s)}", flush=True)
                db_md, db_feat = s_md, s_feat
                db_emb = encode_windows(s_arr, list(CHANNEL_ORDER))

            db_base_subs = set(db_md["base_subject_id"]) if "base_subject_id" in db_md else set(db_md["subject_id"])
            ev_base_subs = set(t_md_s["base_subject_id"]) if "base_subject_id" in t_md_s else set(t_md_s["subject_id"])
            if db_base_subs & ev_base_subs:
                raise RuntimeError(f"subject leakage detected: {db_base_subs & ev_base_subs}")

            t_feat = extract_features(t_md_s, t_arr_s)
            t_emb = encode_windows(t_arr_s, list(CHANNEL_ORDER))

            cdir.mkdir(parents=True, exist_ok=True)
            k2.to_parquet(cdir / "k2.parquet", index=False)
            db_md.to_parquet(cdir / "db_md.parquet", index=False)
            db_feat.to_parquet(cdir / "db_feat.parquet", index=False)
            np.save(cdir / "db_emb.npy", db_emb)
            t_md_s.to_parquet(cdir / "t_md.parquet", index=False)
            t_feat.to_parquet(cdir / "t_feat.parquet", index=False)
            np.save(cdir / "t_emb.npy", t_emb)
            sel_truth.to_parquet(cdir / "truth.parquet", index=False)
            _write_json(cdir / "src_domains.json", src_domains)
            _write_json(ready, cache_payload)

        knowledge = build_task_knowledge(k2, labels, position=pos_tag, source_domains=src_domains, llm_client=client, enable_guidance=bool(cfg.get("enable_guidance", True)))
        _write_json(out_dir / "task_guidance.json", asdict(knowledge))
        snapshot = _build_single_snapshot(db_md, db_feat, db_emb, "shared")
        t_wide = t_feat[t_feat["valid"]].pivot(index="window_id", columns="feature_id", values="value")
        queries = [
            dict(
                query_id=row["window_id"],
                features={f: float(v) for f, v in t_wide.loc[row["window_id"]].dropna().items()},
                embedding=t_emb[i],
                excluded=[row["subject_id"]],
            )
            for i, row in enumerate(t_md_s.to_dict("records"))
        ]
        print(f"[{tag}] running ZARA+Policy LLM inference on {len(queries)} queries...", flush=True)
        preds = _run_predictions(queries, snapshot, knowledge, client, out_dir, "shared", run_cfg)
        truth_map = dict(zip(sel_truth["window_id"], sel_truth["label"]))
        metrics = _score_predictions(preds, truth_map, labels)
        metrics["transfer_mode"] = transfer_mode
        metrics["dataset"] = ds
        metrics["source_positions"] = src_positions
        metrics["target_position"] = tgt_pos
        _write_json(out_dir / "metrics.json", metrics)
        return metrics

    if task == "uschad_cross_person":
        pre = window_spec(window_seconds=cfg.get("window_seconds", 5.0),
                          stride_seconds=cfg.get("stride_seconds", 2.5), target_fs=cfg.get("target_fs", 50.0))
        all_subs = [str(s) for s in cfg.get("subjects", range(1, 15))]
        held_subs = [str(s) for s in cfg.get("held_subjects", ["11", "12", "13", "14"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        labels = list(cfg.get("labels", USCHAD_LABELS))
        def _load():
            s_md, s_arr, _ = prepare_uschad(data_root, pre, subjects=src_subs, labels=tuple(labels), source=True)
            t_md, t_arr, t_truth = prepare_uschad(data_root, pre, subjects=held_subs, labels=tuple(labels), source=False)
            return s_md, s_arr, t_md, t_arr, t_truth
        return _run_single_position_pipeline(
            "USC-HAD", _load, labels, "hip",
            dict(task=task, src=src_subs, held=held_subs, labels=labels, pre=pre["id"],
                 enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats),
            True, cfg, out_dir, client,
        )

    if task == "dsads_cross_person":
        pre = window_spec(window_seconds=cfg.get("window_seconds", 5.0),
                          stride_seconds=cfg.get("stride_seconds", 5.0), target_fs=cfg.get("target_fs", 25.0))
        positions = sorted(cfg.get("positions", list(DSADS_POSITIONS)))
        all_subs = [str(s) for s in cfg.get("subjects", [f"p{i}" for i in range(1, 9)])]
        held_subs = [str(s) for s in cfg.get("held_subjects", ["p7", "p8"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        labels = list(cfg.get("labels", DSADS_LABELS))
        max_segs = cfg.get("max_segments_per_subject_class")
        def _load():
            s_md, s_arrs, _ = prepare_dsads(data_root, pre, positions, src_subs, labels=tuple(labels),
                                            source=True, max_segments_per_subject_class=max_segs)
            t_md, t_arrs, t_truth = prepare_dsads(data_root, pre, positions, held_subs, labels=tuple(labels), source=False)
            return s_md, s_arrs, t_md, t_arrs, t_truth
        return _run_multi_position_pipeline(
            f"DSADS-{len(positions)}pos", _load, positions, labels,
            dict(task=task, pos=positions, src=src_subs, held=held_subs, labels=labels, max_segs=max_segs,
                 pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats),
            cfg, out_dir, client,
        )

    if task == "wisdm_cross_person":
        pre = window_spec(window_seconds=cfg.get("window_seconds", 5.0),
                          stride_seconds=cfg.get("stride_seconds", 5.0), target_fs=cfg.get("target_fs", 20.0))
        device = cfg.get("device", "watch")
        pos = "wrist" if device == "watch" else "pocket"
        all_subs = [str(s) for s in cfg.get("subjects", range(1600, 1651))]
        held_subs = [str(s) for s in cfg.get("held_subjects", [str(s) for s in range(1641, 1651)])]
        src_subs = [s for s in all_subs if s not in held_subs]
        labels = list(cfg.get("labels", WISDM_LABELS))
        max_w = cfg.get("max_windows_per_subject_class", 12)
        def _load():
            s_md, s_arr, _ = prepare_wisdm(data_root, pre, subjects=src_subs, device=device, labels=tuple(labels),
                                           source=True, max_windows_per_subject_class=max_w)
            t_md, t_arr, t_truth = prepare_wisdm(data_root, pre, subjects=held_subs, device=device,
                                                 labels=tuple(labels), source=False)
            return s_md, s_arr, t_md, t_arr, t_truth
        return _run_single_position_pipeline(
            f"WISDM-{device}", _load, labels, pos,
            dict(task=task, device=device, src=src_subs, held=held_subs, labels=labels, max_w=max_w,
                 pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats),
            True, cfg, out_dir, client,
        )

    if task == "opportunity_cross_person":
        label_task = str(cfg.get("label_task", "locomotion")).lower()
        if label_task not in OPPORTUNITY_TASK_SPECS:
            raise ValueError(f"unknown Opportunity label_task: {label_task}")
        default_win = 1.0 if label_task == "gestures" else (5.0 if label_task == "hl_activity" else 3.0)
        default_stride = 0.5 if label_task == "gestures" else (2.5 if label_task == "hl_activity" else 1.5)
        pre = window_spec(
            window_seconds=cfg.get("window_seconds", default_win),
            stride_seconds=cfg.get("stride_seconds", default_stride),
            target_fs=cfg.get("target_fs", 30.0),
        )
        positions = sorted(cfg.get("positions", list(OPPORTUNITY_POSITIONS)))
        all_subs = [str(s) for s in cfg.get("subjects", ["S1", "S2", "S3", "S4"])]
        held_subs = [str(s) for s in cfg.get("held_subjects", ["S4"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        default_labels = list(OPPORTUNITY_TASK_SPECS[label_task][1].values())
        labels = list(cfg.get("labels", default_labels))
        runs = cfg.get("runs")
        max_w = cfg.get("max_windows_per_subject_class")
        def _load():
            s_md, s_arrs, _ = prepare_opportunity(
                data_root, pre, positions=positions, subjects=src_subs, label_task=label_task,
                labels=tuple(labels), runs=runs, source=True, max_windows_per_subject_class=max_w,
            )
            t_md, t_arrs, t_truth = prepare_opportunity(
                data_root, pre, positions=positions, subjects=held_subs, label_task=label_task,
                labels=tuple(labels), runs=runs, source=False,
            )
            return s_md, s_arrs, t_md, t_arrs, t_truth
        cache_payload = dict(
            task=task, label_task=label_task, pos=positions, src=src_subs, held=held_subs,
            labels=labels, runs=runs, max_w=max_w, pre=pre["id"], enc=enc["revision"],
            eval_per_class=eval_per_class, seed=seed, repeats=repeats,
        )
        if len(positions) == 1:
            pos = positions[0]
            def _load_single():
                s_md, s_arrs, t_md, t_arrs, t_truth = _load()
                eid_to_wid = dict(zip(t_md["event_id"], t_md["window_id"]))
                t_truth = t_truth.copy()
                t_truth["window_id"] = t_truth["window_id"].map(eid_to_wid)
                return s_md, s_arrs[pos], t_md, t_arrs[pos], t_truth
            return _run_single_position_pipeline(
                f"OPP-{label_task}-{pos}", _load_single, labels, pos,
                cache_payload, True, cfg, out_dir, client,
            )
        return _run_multi_position_pipeline(
            f"OPP-{label_task}-{len(positions)}pos", _load, positions, labels,
            cache_payload, cfg, out_dir, client,
        )

    if task == "shoaib_cross_person":
        pre = window_spec(
            window_seconds=cfg.get("window_seconds", 5.0),
            stride_seconds=cfg.get("stride_seconds", 2.5),
            target_fs=cfg.get("target_fs", 50.0),
        )
        positions = sorted(cfg.get("positions", list(SHOAIB_POSITIONS)))
        all_subs = [str(s) for s in cfg.get("subjects", [str(i) for i in range(1, 11)])]
        held_subs = [str(s) for s in cfg.get("held_subjects", ["9", "10"])]
        src_subs = [s for s in all_subs if s not in held_subs]
        labels = list(cfg.get("labels", SHOAIB_LABELS))
        max_w = cfg.get("max_windows_per_subject_class")
        def _load():
            s_md, s_arrs, _ = prepare_shoaib(
                data_root, pre, positions=positions, subjects=src_subs,
                labels=tuple(labels), source=True, max_windows_per_subject_class=max_w,
            )
            t_md, t_arrs, t_truth = prepare_shoaib(
                data_root, pre, positions=positions, subjects=held_subs,
                labels=tuple(labels), source=False,
            )
            return s_md, s_arrs, t_md, t_arrs, t_truth
        cache_payload = dict(
            task=task, pos=positions, src=src_subs, held=held_subs, labels=labels, max_w=max_w,
            pre=pre["id"], enc=enc["revision"], eval_per_class=eval_per_class, seed=seed, repeats=repeats,
        )
        if len(positions) == 1:
            pos = positions[0]
            def _load_single():
                s_md, s_arrs, t_md, t_arrs, t_truth = _load()
                eid_to_wid = dict(zip(t_md["event_id"], t_md["window_id"]))
                t_truth = t_truth.copy()
                t_truth["window_id"] = t_truth["window_id"].map(eid_to_wid)
                return s_md, s_arrs[pos], t_md, t_arrs[pos], t_truth
            return _run_single_position_pipeline(
                f"SHOAIB-{pos}", _load_single, labels, pos,
                cache_payload, True, cfg, out_dir, client,
            )
        return _run_multi_position_pipeline(
            f"SHOAIB-{len(positions)}pos", _load, positions, labels,
            cache_payload, cfg, out_dir, client,
        )

    raise ValueError(f"unknown task: {task}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transfer-mode", choices=("knowledge_only", "source_only"), default=None,
                        help="Override transfer_mode for cross_dataset or cross_position configs")
    args = parser.parse_args()
    from agents.llm_client import DeepSeekClient
    client = DeepSeekClient()
    if args.transfer_mode is not None:
        cfg_tmp = json.loads(args.spec.read_text(encoding="utf-8"))
        cfg_tmp["transfer_mode"] = args.transfer_mode
        tmp_spec = args.out.resolve() / "_resolved_spec.json"
        _write_json(tmp_spec, cfg_tmp)
        cfg_tmp["data_root"] = str((args.spec.resolve().parent / cfg_tmp["data_root"]).resolve())
        _write_json(tmp_spec, cfg_tmp)
        res = run(tmp_spec, args.out, client=client)
    else:
        res = run(args.spec, args.out, client=client)
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, ensure_ascii=False, indent=2))
