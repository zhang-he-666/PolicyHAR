"""ZARA + GPT-as-Policy: Evidence-Grounded, Closed-Loop Adaptive HAR Reasoning Engine.

Combines:
1. ZARA (ACL 2026): Offline pairwise feature-importance registry K + placement-specific
   class-wise Mantis retrieval (with multi-sensor RRF) + structured QUERY vs class mean±std
   tables + Evidence Pruning.
2. GPT-as-Tactile-Policy: Offline distilled Task Guidance K_tau (probing & corrective
   principles) + online closed-loop adaptive probing (probe -> adjust -> decide) triggered
   only when initial evidence is ambiguous or domain-shifted.
"""
from dataclasses import dataclass, field
from itertools import combinations
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agents.llm_client import Message, role_client, report_fallback
from retrieval.bank import search_reference_bank, knn_class_votes


ROTATION_INVARIANT_TOKENS = (
    "_mag.", "acc_dyn_mag.", "peak_hz", "centroid_hz", "spectral_entropy",
    "autocorr_peak_lag", "jerk_rms", "jerk_peak", "stft_energy", "band_",
    "magnitude_corr", "intensity_ratio",
)


def is_rotation_invariant(feature_id: str) -> bool:
    return any(tok in feature_id for tok in ROTATION_INVARIANT_TOKENS)


@dataclass
class TaskKnowledge:
    """Compact offline knowledge base: pairwise feature registry K + distilled guidance K_tau."""
    activities: List[str]
    pair_features: Dict[str, List[Dict[str, Any]]]
    global_stats: Dict[str, Dict[str, Tuple[float, float, float]]]
    guidance: str = ""
    position: str = "single"
    source_domains: List[str] = field(default_factory=list)


def build_task_knowledge(
    pair_stats: pd.DataFrame,
    activities: Sequence[str],
    position: str = "single",
    source_domains: Sequence[str] = (),
    llm_client: Any = None,
    enable_guidance: bool = True,
) -> TaskKnowledge:
    """Build compact pairwise feature registry K and distill Task Guidance K_tau (at most 1 LLM call)."""
    pair_features: Dict[str, List[Dict[str, Any]]] = {}
    global_stats: Dict[str, Dict[str, Tuple[float, float, float]]] = {}

    if pair_stats is not None and not pair_stats.empty:
        for pid, grp in pair_stats.groupby("pair_id"):
            pos_grp = grp[grp["importance_mean"] > 0].sort_values("importance_mean", ascending=False)
            total_d = float(pos_grp["importance_mean"].sum())
            rows = []
            for r in pos_grp.head(15).itertuples():
                d_val = float(r.importance_mean)
                s_val = float(getattr(r, "importance_std", 0.0) or 0.0)
                rows.append(dict(
                    feature_id=str(r.feature_id),
                    D=d_val,
                    S=s_val,
                    power_pct=round(100.0 * d_val / total_d, 1) if total_d > 0 else 0.0,
                    stable=bool(getattr(r, "stable", True)),
                    rot_inv=is_rotation_invariant(str(r.feature_id)),
                ))
            pair_features[str(pid)] = rows
            for r in grp.itertuples():
                fid = str(r.feature_id)
                global_stats.setdefault(str(r.activity_a), {})[fid] = (float(r.q25_a), float(r.median_a), float(r.q75_a))
                global_stats.setdefault(str(r.activity_b), {})[fid] = (float(r.q25_b), float(r.median_b), float(r.q75_b))

    guidance = _distill_task_guidance(list(activities), pair_features, position, llm_client) if enable_guidance else ""
    return TaskKnowledge(
        activities=sorted(set(activities)),
        pair_features=pair_features,
        global_stats=global_stats,
        guidance=guidance,
        position=position,
        source_domains=sorted(map(str, source_domains)),
    )


def _distill_task_guidance(
    activities: List[str],
    pair_features: Dict[str, List[Dict[str, Any]]],
    position: str,
    llm_client: Any = None,
) -> str:
    """GPT-as-Policy offline experience summarization: 1 concise LLM call producing K_tau."""
    summary_lines = []
    for pid, feats in sorted(pair_features.items()):
        top3 = ", ".join(
            f"{f['feature_id']}({f['power_pct']}%{'/rot-inv' if f['rot_inv'] else ''}{'' if f['stable'] else '/shift-prone'})"
            for f in feats[:3]
        )
        if top3:
            summary_lines.append(f"- {pid}: {top3}")
    default_guidance = (
        f"Sensor placement: {position}. Activities: {', '.join(activities)}.\n"
        "Principles:\n"
        "1. Compare QUERY values directly against each candidate's class-wise retrieved mean±std band.\n"
        "2. Weight features with higher Discriminative Power (%) and cross-subject stability.\n"
        "3. If static postures overlap or single-axis means conflict across users/devices, trigger "
        "`probe_orientation_invariant` to inspect rotation-invariant magnitude/frequency/dynamic cues, "
        "or `probe_global_distribution` to compare against full source medians."
    )
    client = role_client(llm_client, "task_guidance")
    if client is None or not summary_lines:
        return default_guidance

    prompt = (
        f"Sensor placement: {position}\n"
        f"Activities: {', '.join(activities)}\n"
        "Top source-domain discriminative features per activity pair:\n"
        + "\n".join(summary_lines[:40])
        + "\n\nSummarize into a concise (<= 220 words) Task Skill Guide for online HAR reasoning covering:\n"
        "1) Broad physical cues separating static vs locomotion vs vigorous activities;\n"
        "2) Hardest confusing pairs and their decisive features;\n"
        "3) When to trigger corrective probes (`probe_orientation_invariant`, `probe_local_expand`, `probe_global_distribution`) under cross-person or cross-dataset shift.\n"
        "Return JSON: {\"guidance\": \"...\"}"
    )
    try:
        raw = client.generate(
            [
                Message("system", "You distill offline IMU sensor statistics into concise, actionable physical reasoning guidance. Return JSON only."),
                Message("user", prompt),
            ],
            temperature=0.0,
            max_tokens=800,
            json_mode=True,
        )
        parsed = json.loads(raw)
        text = str(parsed.get("guidance") or "").strip()
        if text:
            return text
    except Exception:
        report_fallback(client, "agent2", "guidance_distill_fallback")
    return default_guidance


def select_discriminative_features(
    knowledge: TaskKnowledge,
    candidates: Sequence[str],
    available_features: Dict[str, float],
    max_features: int = 10,
    rotation_invariant_only: bool = False,
    pair_balanced: bool = False,
    prefer_rot_inv: bool = False,
) -> List[Dict[str, Any]]:
    """Deterministically rank features for a candidate set using pairwise importance K.

    When pair_balanced=True (used in Stage 2 fine-grained discrimination), guarantees
    each confusing candidate pair receives top-2 dedicated features before filling
    remaining slots by total weighted importance.
    """
    scores: Dict[str, float] = {}
    pair_notes: Dict[str, List[str]] = {}
    stable_flags: Dict[str, bool] = {}
    pair_top: List[List[str]] = []

    for a, b in combinations(candidates, 2):
        pid = f"{a}|{b}" if f"{a}|{b}" in knowledge.pair_features else f"{b}|{a}"
        feats = knowledge.pair_features.get(pid, [])
        per_pair: List[Tuple[float, str]] = []
        for row in feats:
            fid = row["feature_id"]
            val = available_features.get(fid)
            if val is None or not math.isfinite(val):
                continue
            if rotation_invariant_only and not row["rot_inv"]:
                continue
            weight = row["D"] * (1.15 if row["stable"] else 0.85)
            if prefer_rot_inv:
                weight *= 1.5 if row["rot_inv"] else 0.65
            scores[fid] = scores.get(fid, 0.0) + weight
            pair_notes.setdefault(fid, []).append(f"{pid}({row['power_pct']}%)")
            stable_flags[fid] = stable_flags.get(fid, True) and row["stable"]
            per_pair.append((weight, fid))
        if per_pair:
            per_pair.sort(key=lambda kv: (-kv[0], kv[1]))
            pair_top.append([fid for _, fid in per_pair[:2]])

    if pair_balanced and pair_top and len(candidates) <= 5:
        chosen: List[str] = []
        seen: set = set()
        seen_keys: set = set()
        for slot in range(2):
            for p_fids in pair_top:
                for fid in p_fids[slot:]:
                    dk = _feature_dedup_key(fid)
                    if fid not in seen and dk not in seen_keys:
                        chosen.append(fid)
                        seen.add(fid)
                        seen_keys.add(dk)
                        break
                if len(chosen) >= max_features:
                    break
            if len(chosen) >= max_features:
                break
        if len(chosen) < max_features:
            for fid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
                dk = _feature_dedup_key(fid)
                if fid not in seen and dk not in seen_keys:
                    chosen.append(fid)
                    seen.add(fid)
                    seen_keys.add(dk)
                    if len(chosen) >= max_features:
                        break
        ranked = [(fid, scores[fid]) for fid in chosen[:max_features]]
    else:
        ranked = []
        seen_keys = set()
        for fid, sc in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
            dk = _feature_dedup_key(fid)
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            ranked.append((fid, sc))
            if len(ranked) >= max_features:
                break

    if not ranked and rotation_invariant_only:
        fallback_fids = sorted(
            fid for fid, v in available_features.items()
            if v is not None and math.isfinite(v) and is_rotation_invariant(fid)
        )[:max_features]
        return [dict(feature_id=fid, score=0.0, pairs="rotation-invariant", stable=True) for fid in fallback_fids]

    return [
        dict(
            feature_id=fid,
            score=round(sc, 4),
            pairs=", ".join(pair_notes[fid][:3]),
            stable=stable_flags.get(fid, True),
        )
        for fid, sc in ranked
    ]


_AXIS_RE = re.compile(r"((?:acc_dyn|acc|gyro|tilt)_)([xyz])(?=[._]|$)")


def _feature_dedup_key(feature_id: str) -> str:
    """Group collinear statistics on the same channel (e.g. mean/median, std/iqr) to maximize feature diversity."""
    parts = feature_id.split(".")
    if len(parts) < 2:
        return feature_id
    chan = parts[0]
    stat = parts[1]
    if stat in ("mean", "median", "q50"):
        return f"{chan}.__level__"
    if chan.endswith("_mag") and stat == "rms":
        return f"{chan}.__level__"
    if stat in ("std", "iqr", "mad"):
        return f"{chan}.__spread__"
    return feature_id


def _axis_triad_siblings(feature_id: str) -> List[str]:
    """Return {x, y, z} sibling feature IDs if feature_id is axis-specific, else [feature_id]."""
    if not _AXIS_RE.search(feature_id):
        return [feature_id]
    return [_AXIS_RE.sub(rf"\g<1>{ax}", feature_id, count=1) for ax in ("x", "y", "z")]


def _snapshot_global_stats(snapshot: Any) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    """Lazily compute and cache per-activity (q25, median, q75) from the active retrieval bank."""
    cached = getattr(snapshot, "_cached_global_stats", None)
    if cached is not None:
        return cached
    ref_feats = getattr(snapshot, "reference_features", None)
    ref_meta = getattr(snapshot, "reference_metadata", None)
    if ref_feats is None or ref_feats.empty or ref_meta is None or "activity" not in ref_meta.columns:
        return {}
    stats: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    act_series = pd.Series(ref_meta["activity"].to_numpy(), index=ref_meta["window_id"].to_numpy())
    aligned = ref_feats.copy()
    aligned["__act__"] = act_series.reindex(aligned.index).to_numpy()
    for act, grp in aligned.groupby("__act__"):
        if pd.isna(act):
            continue
        num = grp.drop(columns=["__act__"])
        qs = num.quantile([0.25, 0.5, 0.75])
        act_dict: Dict[str, Tuple[float, float, float]] = {}
        for col in num.columns:
            q25, med, q75 = qs.loc[0.25, col], qs.loc[0.5, col], qs.loc[0.75, col]
            if math.isfinite(q25) and math.isfinite(med) and math.isfinite(q75):
                act_dict[str(col)] = (float(q25), float(med), float(q75))
        stats[str(act)] = act_dict
    try:
        snapshot._cached_global_stats = stats
    except Exception:
        pass
    return stats


def _expand_and_rank_axis_triads(
    selected_features: Sequence[Dict[str, Any]],
    snapshot: Any,
    candidates: Sequence[str],
    available_features: Dict[str, float],
    neighbor_cache: Dict[str, List[Dict]],
    k_per_class: int,
    max_features: int,
) -> List[Dict[str, Any]]:
    """Expand transferred axis-specific features to {x,y,z} triads and rank by target-bank local Fisher separation."""
    ref_feats = getattr(snapshot, "reference_features", pd.DataFrame())
    if ref_feats is None or ref_feats.empty or len(candidates) < 2:
        return list(selected_features)

    class_subs: Dict[str, pd.DataFrame] = {}
    for label in candidates:
        refs = neighbor_cache.get(f"{label}:{k_per_class}", [])
        wids = [r["window_id"] for r in refs if r.get("window_id") in ref_feats.index]
        if wids:
            class_subs[label] = ref_feats.loc[wids]
    if len(class_subs) < 2:
        return list(selected_features)

    pool: Dict[str, Dict[str, Any]] = {}
    for f in selected_features:
        for sib in _axis_triad_siblings(f["feature_id"]):
            val = available_features.get(sib)
            if val is None or not math.isfinite(val) or sib not in ref_feats.columns:
                continue
            if sib not in pool or f["score"] > pool[sib]["score"]:
                pool[sib] = dict(
                    feature_id=sib,
                    score=float(f.get("score") or 0.0),
                    pairs=f.get("pairs", ""),
                    stable=bool(f.get("stable", True)),
                )

    scored: List[Tuple[float, float, Dict[str, Any]]] = []
    for fid, meta in pool.items():
        stats_per_cls = []
        for label, sub in class_subs.items():
            vals = sub[fid].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                stats_per_cls.append((float(vals.mean()), float(vals.std(ddof=1))))
        fisher = 0.0
        for (m1, s1), (m2, s2) in combinations(stats_per_cls, 2):
            denom = math.sqrt(s1 * s1 + s2 * s2) + 1e-3 * max(abs(m1), abs(m2), 1.0)
            fisher = max(fisher, abs(m1 - m2) / denom)
        combined = max(meta["score"], 0.05) * (0.15 + min(fisher, 5.0))
        item = dict(meta, local_fisher=round(fisher, 2))
        scored.append((combined, fisher, item))

    scored.sort(key=lambda t: (-t[0], -t[1], t[2]["feature_id"]))
    out: List[Dict[str, Any]] = []
    seen_keys: set = set()
    for _, _, item in scored:
        dk = _feature_dedup_key(item["feature_id"])
        if dk in seen_keys:
            continue
        seen_keys.add(dk)
        out.append(item)
        if len(out) >= max_features:
            break
    return out


def _pair_position_weights(
    knowledge: TaskKnowledge,
    candidates: Sequence[str],
    positions: Sequence[str],
) -> Optional[Dict[str, float]]:
    """Compute K2-driven placement weights for a multi-position shortlist."""
    if not positions or len(positions) < 2:
        return None
    totals = {p: 0.0 for p in positions}
    for a, b in combinations(candidates, 2):
        pid = f"{a}|{b}" if f"{a}|{b}" in knowledge.pair_features else f"{b}|{a}"
        for row in knowledge.pair_features.get(pid, []):
            fid = row["feature_id"]
            if "::" in fid:
                p = fid.split("::", 1)[0]
                if p in totals:
                    totals[p] += float(row.get("D") or 0.0)
    grand = sum(totals.values())
    if grand <= 0:
        return None
    floor = 0.25 * (grand / len(positions))
    return {p: round((v + floor) / (grand + floor * len(positions)), 3) for p, v in totals.items()}


def _format_per_position_sims(
    neighbor_cache: Dict[str, List[Dict]],
    candidates: Sequence[str],
    k_per_class: int,
    cache_tag: str = "",
) -> str:
    """Format compact per-placement cosine similarities for multi-position candidates."""
    lines = []
    for label in candidates:
        refs = neighbor_cache.get(f"{label}:{k_per_class}{cache_tag}", [])
        if not refs or "position_cosines" not in refs[0]:
            continue
        pos_keys = sorted(refs[0]["position_cosines"])
        parts = []
        for p in pos_keys:
            vals = [r["position_cosines"][p] for r in refs if p in r.get("position_cosines", {})]
            if vals:
                parts.append(f"{p}={float(np.mean(vals)):.3f}")
        if parts:
            lines.append(f"- {label}: " + ", ".join(parts))
    return "\n".join(lines)


def _shift_diagnostic(
    query_features: Dict[str, float],
    selected_features: Sequence[Dict[str, Any]],
    per_feature_z: Dict[str, List[float]],
) -> str:
    """Detect whether axis-specific features deviate far more than rotation-invariant features."""
    axis_z, rot_z = [], []
    for f in selected_features:
        fid = f["feature_id"]
        zs = per_feature_z.get(fid)
        if not zs:
            continue
        best_z = min(zs)
        if is_rotation_invariant(fid):
            rot_z.append(best_z)
        else:
            axis_z.append(best_z)
    if not axis_z or not rot_z:
        return ""
    mean_axis = float(np.mean(axis_z))
    mean_rot = float(np.mean(rot_z))
    ratio = mean_axis / max(mean_rot, 0.25)
    if ratio >= 2.0 and mean_axis >= 1.5:
        return (
            f"Shift Diagnostic: axis-specific features deviate {ratio:.1f}x more than rotation-invariant features "
            f"(min-z {mean_axis:.2f} vs {mean_rot:.2f}) — possible sensor orientation/subject shift; "
            "consider `probe_orientation_invariant` if candidates conflict."
        )
    return ""


def classwise_retrieve_table(
    snapshot: Any,
    query_embedding: Optional[np.ndarray],
    query_features: Dict[str, float],
    candidates: Sequence[str],
    selected_features: Sequence[Dict[str, Any]],
    k_per_class: int = 10,
    position: Optional[str] = None,
    excluded: Sequence[str] = (),
    use_global: bool = False,
    knowledge: Optional[TaskKnowledge] = None,
    neighbor_cache: Optional[Dict[str, List[Dict]]] = None,
    knn_votes: Optional[Dict[str, float]] = None,
    sort_by_sim: bool = False,
    annotate_sigma: bool = False,
    per_feature_z_out: Optional[Dict[str, List[float]]] = None,
    position_weights: Optional[Dict[str, float]] = None,
    max_per_subject: Optional[int] = None,
    cache_tag: str = "",
    use_pooled_sd: bool = True,
) -> Tuple[str, Dict[str, float], Dict[str, float]]:
    """Build ZARA-style Markdown table comparing QUERY against each candidate's class-wise mean±std.

    Returns (markdown_table, class_mean_sim, class_weighted_z_distances).
    """
    fids = [f["feature_id"] for f in selected_features]
    fweights = {f["feature_id"]: max(float(f.get("score") or 0.0), 1e-3) for f in selected_features}
    ref_feats = getattr(snapshot, "reference_features", pd.DataFrame())
    ref_index = getattr(snapshot, "reference_index", None)
    ref_ids = getattr(snapshot, "reference_ids", None)
    ref_meta = getattr(snapshot, "reference_metadata", None)

    class_sims: Dict[str, float] = {}
    class_dists: Dict[str, float] = {}
    use_votes = bool(knn_votes)
    cache = neighbor_cache if neighbor_cache is not None else {}
    bank_globals = _snapshot_global_stats(snapshot) if use_global else {}

    raw_stats: Dict[str, Dict[str, Tuple[float, float, Optional[Tuple[float, float, float]]]]] = {}
    for label in candidates:
        raw_stats[label] = {}
        if not use_global and query_embedding is not None and ref_index is not None and not ref_feats.empty:
            cache_key = f"{label}:{k_per_class}{cache_tag}"
            if cache_key not in cache:
                cache[cache_key] = search_reference_bank(
                    query_embedding, ref_index, ref_ids,
                    k=k_per_class, position_filter=position,
                    metadata=ref_meta, exclude_subject_ids=list(excluded),
                    activity_filter=label,
                    position_weights=position_weights,
                    max_per_subject=max_per_subject,
                )
            refs = cache[cache_key]
            if refs:
                class_sims[label] = float(np.mean([r["score"] for r in refs]))
                wids = [r["window_id"] for r in refs if r.get("window_id") in ref_feats.index]
                sub = ref_feats.loc[wids] if wids else pd.DataFrame()
            else:
                sub = pd.DataFrame()
            for f in fids:
                if not sub.empty and f in sub:
                    vals = sub[f].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if len(vals) >= 2:
                        raw_stats[label][f] = (float(vals.mean()), float(vals.std(ddof=1)), None)
                    elif len(vals) == 1:
                        raw_stats[label][f] = (float(vals[0]), -1.0, None)
        else:
            gstats = bank_globals.get(label) or (knowledge.global_stats.get(label, {}) if knowledge is not None else {})
            for f in fids:
                if f in gstats:
                    q25, med, q75 = gstats[f]
                    iqr = max(q75 - q25, 1e-3 * max(abs(med), 1.0))
                    raw_stats[label][f] = (med, iqr, (q25, med, q75))

    feat_sep: Dict[str, float] = {}
    feat_pooled_sd: Dict[str, float] = {}
    for f in fids:
        pts = [(raw_stats[c][f][0], raw_stats[c][f][1]) for c in candidates if f in raw_stats[c] and raw_stats[c][f][1] >= 0]
        sep = 0.0
        for (m1, s1), (m2, s2) in combinations(pts, 2):
            denom = math.sqrt(s1 * s1 + s2 * s2) + 1e-3 * max(abs(m1), abs(m2), 1.0)
            sep = max(sep, abs(m1 - m2) / denom)
        feat_sep[f] = min(max(sep, 0.05), 5.0) if len(pts) >= 2 else 1.0
        if pts:
            feat_pooled_sd[f] = math.sqrt(sum(s * s for _, s in pts) / len(pts))
        else:
            feat_pooled_sd[f] = 0.0

    row_records: List[Tuple[str, Optional[float], float, List[str]]] = []
    for label in candidates:
        cells = []
        z_num = 0.0
        z_den = 0.0
        sim_val = class_sims.get(label)
        for f in fids:
            entry = raw_stats[label].get(f)
            if entry is None:
                cells.append("N/A")
                continue
            center, spread, q_tuple = entry
            if spread < 0:
                cells.append(f"{center:.3g}")
                continue
            z_val = None
            if f in query_features and math.isfinite(query_features[f]):
                if use_pooled_sd:
                    pooled = feat_pooled_sd.get(f, spread)
                    eff_spread = max(pooled if pooled > 0 else spread, 1e-3 * max(abs(center), 1.0))
                    w = fweights[f] * feat_sep[f]
                else:
                    eff_spread = max(spread, 1e-3 * max(abs(center), 1.0))
                    w = fweights[f]
                z_val = abs(query_features[f] - center) / eff_spread
                z_num += w * min(z_val, 15.0)
                z_den += w
                if per_feature_z_out is not None:
                    per_feature_z_out.setdefault(f, []).append(z_val)
            if q_tuple is None:
                if annotate_sigma and z_val is not None:
                    cells.append(f"{center:.3g}±{spread:.2g} ({min(z_val, 99.0):.1f}σ)")
                else:
                    cells.append(f"{center:.3g}±{spread:.2g}")
            else:
                q25, med, q75 = q_tuple
                if annotate_sigma and z_val is not None:
                    cells.append(f"{med:.3g} [{q25:.3g},{q75:.3g}] ({min(z_val, 99.0):.1f}i)")
                else:
                    cells.append(f"{med:.3g} [{q25:.3g},{q75:.3g}]")

        w_zdist = (z_num / z_den) if z_den > 0 else float("inf")
        class_dists[label] = w_zdist
        row_records.append((label, sim_val, w_zdist, cells))

    if sort_by_sim:
        row_records.sort(key=lambda r: (-(r[1] if r[1] is not None else -1e9), r[2], r[0]))

    extra_cols = ["Sim"] + (["kNN%"] if use_votes else []) + ["W-ZDist"]
    header = "| Activity | " + " | ".join(extra_cols) + " | " + " | ".join(fids) + " |"
    sep = "| --- | " + " | ".join(["---"] * (len(extra_cols) + len(fids))) + " |"
    q_extra = ["-"] * len(extra_cols)
    q_cells = [f"{query_features[f]:.3g}" if f in query_features and math.isfinite(query_features[f]) else "N/A" for f in fids]
    rows_md = [header, sep, "| **QUERY** | " + " | ".join(q_extra) + " | " + " | ".join(q_cells) + " |"]

    for label, sim_val, w_zdist, cells in row_records:
        sim_str = f"{sim_val:.3f}" if sim_val is not None else "-"
        z_str = f"{w_zdist:.2f}" if math.isfinite(w_zdist) else "N/A"
        row_extra = [sim_str]
        if use_votes:
            row_extra.append(f"{100.0 * knn_votes.get(label, 0.0):.0f}%")
        row_extra.append(z_str)
        rows_md.append(f"| {label} | " + " | ".join(row_extra) + " | " + " | ".join(cells) + " |")

    return "\n".join(rows_md), class_sims, class_dists


def _call_json_with_retry(client, messages: List[Message], validator, role: str, max_tokens: int = 1200):
    """Run one LLM call with 1-turn validation repair."""
    convo = list(messages)
    for attempt in range(2):
        raw = ""
        try:
            raw = client.generate(convo, temperature=0.0, max_tokens=max_tokens, json_mode=True)
            parsed = json.loads(raw)
            return validator(parsed)
        except (ValueError, KeyError, TypeError) as exc:
            if attempt == 0:
                rec = getattr(client, "record_validation_retry", None)
                if rec is not None:
                    rec(role)
                convo.extend([
                    Message("assistant", raw),
                    Message("user", f"Validation error: {exc}. Return strictly valid JSON fixing this error."),
                ])
                continue
            report_fallback(client, role, "validation_fallback")
            return None
        except Exception:
            report_fallback(client, role, "request_fallback")
            return None
    return None


def predict_zara_policy(
    query_id: str,
    query_features: Dict[str, float],
    query_embedding: Optional[np.ndarray],
    snapshot: Any,
    knowledge: TaskKnowledge,
    llm_client: Any,
    position: Optional[str] = None,
    excluded: Sequence[str] = (),
    k_per_class: int = 10,
    coarse_features: int = 10,
    fine_features: int = 8,
    max_shortlist: int = 3,
    enable_probing: bool = True,
    enable_fast_exit: bool = True,
    prefer_rot_inv: bool = False,
    expand_axis_triads: bool = False,
    use_pooled_sd: bool = True,
    enable_position_weights: bool = True,
) -> Dict[str, Any]:
    """Execute the streamlined 1-to-3-call ZARA + GPT-as-Policy closed-loop prediction."""
    from runtime.usage import UsageMeter
    meter = UsageMeter(llm_client, {"max_llm_calls": 8, "max_calls": 40})
    client = meter.client
    candidates = list(knowledge.activities)
    neighbor_cache: Dict[str, List[Dict]] = {}
    trace: List[Dict[str, Any]] = []

    if not candidates:
        return dict(query_id=query_id, prediction=None, provisional_label=None, status="abstain",
                    reasoning="no_candidates", trace=trace, resource_usage=meter.finish(0))

    eff_shortlist = max(max_shortlist, 4) if len(candidates) >= 10 else max_shortlist

    ref_index = getattr(snapshot, "reference_index", None)
    ref_ids = getattr(snapshot, "reference_ids", None)
    ref_meta = getattr(snapshot, "reference_metadata", None)
    knn_votes = (
        knn_class_votes(
            query_embedding, ref_index, ref_ids, ref_meta,
            k=20, position_filter=position, exclude_subject_ids=list(excluded),
        )
        if query_embedding is not None and ref_index is not None else {}
    )

    max_per_sub = max(3, int(math.ceil(k_per_class / 3))) if k_per_class >= 6 else None

    coarse_sel = select_discriminative_features(
        knowledge, candidates, query_features, max_features=coarse_features, prefer_rot_inv=prefer_rot_inv
    )
    coarse_table, coarse_sims, coarse_dists = classwise_retrieve_table(
        snapshot, query_embedding, query_features, candidates, coarse_sel,
        k_per_class=k_per_class, position=position, excluded=excluded,
        knowledge=knowledge, neighbor_cache=neighbor_cache,
        knn_votes=knn_votes, sort_by_sim=True, max_per_subject=max_per_sub,
        use_pooled_sd=use_pooled_sd,
    )

    shortlist = candidates
    prune_reason = "small_candidate_set"
    if len(candidates) > 2:
        pruner = role_client(client, "agent6")
        if pruner is not None:
            min_keep = 1 if enable_fast_exit else 2
            prune_sys = (
                "You are an expert HAR Evidence Pruning agent (ZARA). "
                "Rows are sorted by embedding similarity (Sim). Compare QUERY against each activity's "
                "Sim, global Top-20 kNN vote share (kNN%), power-weighted standardized distance (W-ZDist, lower is better), "
                "and feature mean±std bands.\n"
                f"Narrow candidates to the {min_keep} to {eff_shortlist} most plausible activities "
                "(output 1 when a single activity clearly dominates Sim, kNN% >= 80%, and W-ZDist with no close runner-up; "
                "otherwise keep all plausible candidates so the true activity is never dropped).\n"
                'Return JSON only: {"candidates": ["act1", "act2"], "reason": "concise comparison"}'
            )
            prune_user = f"Candidates: {candidates}\n\nClass-Wise Feature Table:\n{coarse_table}"

            def _validate_prune(ans):
                picked = [c for c in (ans.get("candidates") or []) if c in candidates]
                picked = list(dict.fromkeys(picked))[:eff_shortlist]
                if not picked:
                    raise ValueError(f"candidates must be a nonempty subset of {candidates}")
                return picked, str(ans.get("reason") or "")

            res = _call_json_with_retry(pruner, [Message("system", prune_sys), Message("user", prune_user)],
                                        _validate_prune, "agent6", max_tokens=400)
            if res is not None:
                shortlist, prune_reason = res
            else:
                shortlist = sorted(candidates, key=lambda c: coarse_dists.get(c, float("inf")))[:eff_shortlist]
                prune_reason = "distance_fallback"
        else:
            shortlist = sorted(candidates, key=lambda c: coarse_dists.get(c, float("inf")))[:eff_shortlist]
            prune_reason = "no_client_distance_fallback"

        if coarse_sims and knn_votes:
            sim_top1 = max(coarse_sims, key=lambda c: coarse_sims[c])
            if sim_top1 not in shortlist and knn_votes.get(sim_top1, 0.0) >= 0.35:
                if len(shortlist) >= eff_shortlist:
                    shortlist = shortlist[:-1] + [sim_top1]
                else:
                    shortlist = shortlist + [sim_top1]

    trace.append(dict(stage="prune", shortlist=shortlist, reason=prune_reason,
                      n_features=len(coarse_sel), sims={c: round(coarse_sims[c], 3) for c in shortlist if c in coarse_sims}))

    if len(shortlist) == 1:
        label = shortlist[0]
        return dict(query_id=query_id, prediction=label, provisional_label=label, status="accept",
                    candidates=shortlist, reasoning=prune_reason, trace=trace,
                    total_cost=len(candidates), resource_usage=meter.finish(len(candidates)))

    if enable_fast_exit and coarse_sims and knn_votes and len(shortlist) > 1:
        top1 = shortlist[0]
        sim_ranked = sorted(coarse_sims.items(), key=lambda kv: -kv[1])
        dist_ranked = sorted(
            ((c, coarse_dists[c]) for c in candidates if math.isfinite(coarse_dists.get(c, float("inf")))),
            key=lambda kv: kv[1],
        )
        if len(sim_ranked) >= 2 and len(dist_ranked) >= 2:
            sim_top1, sim_gap = sim_ranked[0][0], sim_ranked[0][1] - sim_ranked[1][1]
            dist_top1, dist_gap = dist_ranked[0][0], dist_ranked[1][1] - dist_ranked[0][1]
            knn_top = knn_votes.get(top1, 0.0)
            strong_consensus = (
                top1 == sim_top1 == dist_top1
                and (
                    (knn_top >= 0.80 and sim_gap >= 0.035 and dist_gap >= 0.12)
                    or (knn_top >= 0.60 and sim_gap >= 0.03 and dist_gap >= 0.25)
                )
            )
            if strong_consensus:
                trace.append(dict(stage="fast_exit", label=top1, knn_vote=round(knn_votes[top1], 2),
                                  sim_gap=round(sim_gap, 3), z_gap=round(dist_gap, 2)))
                return dict(query_id=query_id, prediction=top1, provisional_label=top1, status="accept",
                            candidates=shortlist, reasoning=f"fast_exit: {prune_reason}", trace=trace,
                            total_cost=len(candidates), resource_usage=meter.finish(len(candidates)))

    multi_positions = getattr(ref_index, "positions", None)
    pos_weights = (
        _pair_position_weights(knowledge, shortlist, multi_positions)
        if (multi_positions and enable_position_weights) else None
    )
    stage2_tag = ":pw" if pos_weights else ""

    fine_sel = select_discriminative_features(
        knowledge, shortlist, query_features, max_features=fine_features,
        pair_balanced=True, prefer_rot_inv=prefer_rot_inv,
    )
    if expand_axis_triads:
        fine_sel = _expand_and_rank_axis_triads(
            fine_sel, snapshot, shortlist, query_features, neighbor_cache, k_per_class, fine_features
        )
    per_feat_z: Dict[str, List[float]] = {}
    fine_table, fine_sims, fine_dists = classwise_retrieve_table(
        snapshot, query_embedding, query_features, shortlist, fine_sel,
        k_per_class=k_per_class, position=position, excluded=excluded,
        knowledge=knowledge, neighbor_cache=neighbor_cache,
        knn_votes=knn_votes, sort_by_sim=True, annotate_sigma=True,
        per_feature_z_out=per_feat_z,
        position_weights=pos_weights, max_per_subject=max_per_sub, cache_tag=stage2_tag,
        use_pooled_sd=use_pooled_sd,
    )
    per_pos_note = (
        _format_per_position_sims(neighbor_cache, shortlist, k_per_class, cache_tag=stage2_tag)
        if enable_position_weights else ""
    )
    shift_note = _shift_diagnostic(query_features, fine_sel, per_feat_z)
    guide_lines = "\n".join(
        f"- {f['feature_id']}: power={f['pairs']}, cross_subject_stable={f['stable']}"
        for f in fine_sel
    )
    allowed_actions = (
        ["decide", "probe_pairwise_contrast", "probe_orientation_invariant", "probe_local_expand", "probe_global_distribution"]
        if enable_probing else ["decide"]
    )

    reasoner = role_client(client, "agent7")
    final_label = None
    final_reason = ""
    probe_action = "decide"

    if reasoner is not None:
        dec_sys = (
            "You are an evidence-grounded HAR Decision & Probing Policy (ZARA + GPT-as-Policy). "
            "Compare QUERY feature values against each shortlisted activity's mean±std (and σ deviation), "
            "W-ZDist (power-weighted Z-distance, lower is better), Sim, kNN%, and Discriminative Power.\n"
            f"Allowed actions: {allowed_actions}.\n"
            "- Choose `decide` if one activity clearly fits the fine-grained evidence (weigh full-waveform Sim & kNN% alongside pooled-SD W-ZDist and high-separation features; "
            "do not override strong Sim/kNN% consensus over a small difference on one feature).\n"
            "- Choose `probe_pairwise_contrast` when the top-2 fine-grained activities are closely tied (e.g. moving vs standing in elevator, flat vs inclined/parking walking, lying postures) "
            "and you want Top-10 dedicated features solely contrasting those top-2 candidates.\n"
            "- Choose `probe_orientation_invariant` ONLY for dynamic/locomotion activities when axis-specific cues conflict due to sensor rotation; "
            "do NOT use it for static postures (e.g. sitting vs standing vs lying), where gravity-axis tilt IS the physical signal.\n"
            "- Choose `probe_local_expand` ONLY if local neighbor stds are noisy/wide and expanding k=10->25 will clarify.\n"
            "- Choose `probe_global_distribution` ONLY if local neighbors disagree with physics and you want full class medians [q25, q75].\n"
            'Return JSON only: {"action": "...", "predicted_class": "<best guess from shortlist>", "confidence": "high|medium|low", "reason": "..."}'
            + (f"\n\nTask Guidance (K_tau):\n{knowledge.guidance}" if knowledge.guidance else "")
        )
        pos_block = (
            f"\nPer-Placement Cosine Similarity (weights={pos_weights}):\n{per_pos_note}\n"
            if per_pos_note else ""
        )
        dec_user = (
            f"Shortlist: {shortlist}\n"
            + (f"{shift_note}\n" if shift_note else "")
            + pos_block
            + f"\nFeature Discriminative Power:\n{guide_lines}\n\n"
            f"Fine-Grained Class-Wise Feature Table:\n{fine_table}"
        )

        def _validate_stage2(ans):
            act = str(ans.get("action") or "decide").strip()
            if act not in allowed_actions:
                raise ValueError(f"action must be one of {allowed_actions}")
            pred = ans.get("predicted_class")
            if pred not in shortlist:
                raise ValueError(f"predicted_class {pred!r} must be in shortlist {shortlist}")
            return act, pred, str(ans.get("confidence") or "medium"), str(ans.get("reason") or "")

        res2 = _call_json_with_retry(reasoner, [Message("system", dec_sys), Message("user", dec_user)],
                                     _validate_stage2, "agent7", max_tokens=8000)
        if res2 is not None:
            probe_action, final_label, conf_lvl, final_reason = res2
        else:
            final_label = min(shortlist, key=lambda c: fine_dists.get(c, float("inf")))
            final_reason = "stage2_distance_fallback"
            conf_lvl = "low"
        trace.append(dict(stage="decision_or_probe", action=probe_action, provisional=final_label,
                          confidence=conf_lvl, reason=final_reason))
    else:
        final_label = min(shortlist, key=lambda c: fine_dists.get(c, float("inf")))
        final_reason = "no_client_distance_fallback"

    tool_calls = len(candidates) + len(shortlist)
    if enable_probing and probe_action != "decide" and reasoner is not None:
        probe_candidates = list(shortlist)
        if probe_action == "probe_pairwise_contrast" and len(shortlist) >= 2:
            rivals = [c for c in shortlist if c != final_label]
            rivals.sort(key=lambda c: (fine_dists.get(c, float("inf")), -fine_sims.get(c, -1.0)))
            pair_two = [final_label, rivals[0]]
            probe_candidates = pair_two
            pair_pw = (
                _pair_position_weights(knowledge, pair_two, multi_positions)
                if (multi_positions and enable_position_weights) else None
            )
            pair_tag = ":pairpw" if pair_pw else ""
            pair_sel = select_discriminative_features(
                knowledge, pair_two, query_features, max_features=max(10, fine_features + 2),
                pair_balanced=True, prefer_rot_inv=prefer_rot_inv,
            )
            if expand_axis_triads:
                pair_sel = _expand_and_rank_axis_triads(
                    pair_sel, snapshot, pair_two, query_features, neighbor_cache, k_per_class, max(10, fine_features + 2)
                )
            pair_table, _, _ = classwise_retrieve_table(
                snapshot, query_embedding, query_features, pair_two, pair_sel,
                k_per_class=k_per_class, position=position, excluded=excluded,
                knowledge=knowledge, neighbor_cache=neighbor_cache,
                knn_votes=knn_votes, sort_by_sim=True, annotate_sigma=True,
                position_weights=pair_pw, max_per_subject=max_per_sub, cache_tag=pair_tag,
                use_pooled_sd=use_pooled_sd,
            )
            pair_pos_note = (
                _format_per_position_sims(neighbor_cache, pair_two, k_per_class, cache_tag=pair_tag)
                if enable_position_weights else ""
            )
            probe_table = (
                (f"Pair-Weighted Per-Placement Cosine (weights={pair_pw}):\n{pair_pos_note}\n\n" if pair_pos_note else "")
                + f"Dedicated Top-{len(pair_sel)} Pairwise Contrast Table ({pair_two[0]} vs {pair_two[1]}):\n{pair_table}"
            )
            probe_desc = f"Focused Top-2 Pairwise Contrast ({pair_two[0]} vs {pair_two[1]})"
        elif probe_action == "probe_orientation_invariant":
            probe_sel = select_discriminative_features(
                knowledge, shortlist, query_features, max_features=fine_features,
                rotation_invariant_only=True, pair_balanced=True,
            )
            local_probe, _, _ = classwise_retrieve_table(
                snapshot, query_embedding, query_features, shortlist, probe_sel,
                k_per_class=k_per_class, position=position, excluded=excluded,
                knowledge=knowledge, neighbor_cache=neighbor_cache, annotate_sigma=True,
                position_weights=pos_weights, max_per_subject=max_per_sub, cache_tag=stage2_tag,
            )
            global_probe, _, _ = classwise_retrieve_table(
                snapshot, query_embedding, query_features, shortlist, probe_sel,
                use_global=True, knowledge=knowledge, annotate_sigma=True,
            )
            probe_table = (
                f"Local Retrieved Rotation-Invariant Table:\n{local_probe}\n\n"
                f"Global Source-Domain Rotation-Invariant Table (unbiased by orientation-shifted neighbors):\n{global_probe}"
            )
            probe_desc = "Rotation-Invariant Magnitude/Frequency/Dynamic Features (local + global source distributions)"
        elif probe_action == "probe_local_expand":
            probe_table, _, _ = classwise_retrieve_table(
                snapshot, query_embedding, query_features, shortlist, fine_sel,
                k_per_class=max(25, k_per_class * 2), position=position, excluded=excluded,
                knowledge=knowledge, neighbor_cache=neighbor_cache, annotate_sigma=True,
                position_weights=pos_weights, cache_tag=stage2_tag,
            )
            probe_desc = f"Expanded Local Retrieval (k={max(25, k_per_class * 2)} per class)"
        else:
            probe_table, _, _ = classwise_retrieve_table(
                snapshot, query_embedding, query_features, shortlist, fine_sel,
                use_global=True, knowledge=knowledge, annotate_sigma=True,
            )
            probe_desc = "Full Source-Domain Class Distributions (median [q25, q75])"
        tool_calls += len(probe_candidates)

        adj_sys = (
            "You are an evidence-grounded HAR Final Decision Agent. "
            "You previously requested a corrective probe to resolve ambiguity. "
            "Combine your previous hypothesis with the new probe evidence and pick the single most likely activity.\n"
            'Return JSON only: {"predicted_class": "<ClassName>", "reason": "<concise final rationale>"}'
            + (f"\n\nTask Guidance (K_tau):\n{knowledge.guidance}" if knowledge.guidance else "")
        )
        adj_user = (
            f"Shortlist: {shortlist}\n"
            f"Previous Hypothesis: {final_label} ({final_reason})\n"
            f"Executed Probe: {probe_action} — {probe_desc}\n\n"
            f"New Probe Evidence:\n{probe_table}"
        )

        def _validate_stage3(ans):
            pred = ans.get("predicted_class")
            if pred not in shortlist:
                raise ValueError(f"predicted_class {pred!r} must be in shortlist {shortlist}")
            return pred, str(ans.get("reason") or "")

        res3 = _call_json_with_retry(reasoner, [Message("system", adj_sys), Message("user", adj_user)],
                                     _validate_stage3, "agent7", max_tokens=8000)
        if res3 is not None:
            final_label, final_reason = res3
        trace.append(dict(stage="probe_adjust", probe=probe_action, final_label=final_label, reason=final_reason))

    return dict(
        query_id=query_id,
        prediction=final_label,
        provisional_label=final_label,
        confidence=None,
        status="accept" if final_label is not None else "abstain",
        candidates=shortlist,
        reasoning=final_reason,
        trace=trace,
        total_cost=tool_calls,
        resource_usage=meter.finish(tool_calls),
    )
