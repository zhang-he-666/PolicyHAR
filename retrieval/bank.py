"""
冻结编码器与参考样本库
建立能回到原始运动窗口的参考库
"""
import numpy as np
import pandas as pd
import faiss
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import hashlib


def unit_rows(x: np.ndarray) -> np.ndarray:
    """
    L2 归一化向量

    Args:
        x: 输入矩阵 [N, D]

    Returns:
        归一化后的矩阵
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)

    if not np.isfinite(x).all() or np.any(norms == 0):
        raise ValueError("invalid embedding")

    return np.ascontiguousarray(x / norms)


def build_reference_bank(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    index_path: Optional[Path] = None
) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
    """
    构建参考样本库

    Args:
        embeddings: 嵌入向量 [N, D]
        metadata: 元数据表，必须包含 ref_id
        index_path: 索引保存路径（可选）

    Returns:
        (FAISS 索引, ref_id 数组)
    """
    normalized = unit_rows(embeddings)

    dim = normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(normalized)

    ref_ids = metadata['ref_id'].values

    if len(ref_ids) != len(embeddings):
        raise ValueError("metadata length mismatch")

    if index_path:
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_path))

        metadata_path = index_path.parent / "metadata.parquet"
        metadata.to_parquet(metadata_path)

    return index, ref_ids


_BANK_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_META_CACHE: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}


def _cached_vecs(index: faiss.IndexFlatIP) -> np.ndarray:
    key = (id(index), int(index.ntotal))
    vecs = _BANK_CACHE.get(key)
    if vecs is None:
        if len(_BANK_CACHE) >= 8:
            _BANK_CACHE.clear()
        if hasattr(index, "reconstruct_n"):
            vecs = np.ascontiguousarray(index.reconstruct_n(0, int(index.ntotal)), dtype=np.float32)
        else:
            vecs = faiss.vector_to_array(index.xb).reshape(index.ntotal, index.d).copy()
        _BANK_CACHE[key] = vecs
    return vecs


def _cached_meta_cols(metadata: pd.DataFrame) -> Dict[str, np.ndarray]:
    key = (id(metadata), len(metadata))
    cols = _META_CACHE.get(key)
    if cols is None:
        if len(_META_CACHE) >= 8:
            _META_CACHE.clear()
        cols = {}
        if "position" in metadata.columns:
            cols["position"] = metadata["position"].to_numpy()
        if "activity" in metadata.columns:
            act_arr = metadata["activity"].to_numpy()
            cols["activity"] = act_arr
            by_act: Dict[str, np.ndarray] = {}
            for act in pd.unique(act_arr):
                by_act[act] = np.flatnonzero(act_arr == act)
            cols["by_activity"] = by_act
        if "subject_id" in metadata.columns:
            cols["subject_id"] = metadata["subject_id"].astype(str).to_numpy()
        if "window_id" in metadata.columns:
            cols["window_id"] = metadata["window_id"].to_numpy()
        _META_CACHE[key] = cols
    return cols


def search_reference_bank(
    query: np.ndarray,
    index: faiss.IndexFlatIP,
    ref_ids: np.ndarray,
    k: int = 5,
    position_filter: Optional[str] = None,
    metadata: Optional[pd.DataFrame] = None,
    exclude_subject_ids: Optional[List[str]] = None,
    activity_filter: Optional[str] = None,
    position_weights: Optional[Dict[str, float]] = None,
    max_per_subject: Optional[int] = None,
) -> List[Dict]:
    """
    检索参考样本

    Args:
        query: 查询向量 [D] 或 [1, D]
        index: FAISS 索引
        ref_ids: 参考 ID 数组
        k: 返回前 k 个
        position_filter: 位置过滤（可选）
        metadata: 元数据表（用于过滤）

    Returns:
        检索结果列表
    """
    if k < 1:
        return []
    if query.ndim == 1:
        query = query[None, :]

    query_norm = unit_rows(query)

    has_filter = position_filter is not None or bool(exclude_subject_ids) or activity_filter is not None
    allowed = None
    rows = None
    mcols = None
    if has_filter:
        if metadata is None:
            raise ValueError("filters require metadata")
        if len(metadata) != index.ntotal:
            raise ValueError("metadata not aligned with index")
        mcols = _cached_meta_cols(metadata)
        if hasattr(index, "retrieve_fused"):
            keep = np.ones(len(metadata), dtype=bool)
            if position_filter is not None and "position" in mcols:
                keep &= (mcols["position"] == position_filter)
            if activity_filter is not None and "activity" in mcols:
                keep &= (mcols["activity"] == activity_filter)
            if exclude_subject_ids and "subject_id" in mcols:
                banned = {str(s) for s in exclude_subject_ids}
                keep &= ~np.isin(mcols["subject_id"], list(banned))
            allowed = keep
        else:
            if activity_filter is not None and "by_activity" in mcols:
                rows = mcols["by_activity"].get(activity_filter, np.empty(0, dtype=np.int64))
            else:
                rows = np.arange(len(metadata), dtype=np.int64)
            if len(rows) and position_filter is not None and "position" in mcols:
                rows = rows[mcols["position"][rows] == position_filter]
            if len(rows) and exclude_subject_ids and "subject_id" in mcols:
                banned = [str(s) for s in exclude_subject_ids]
                rows = rows[~np.isin(mcols["subject_id"][rows], banned)]

    if hasattr(index, "retrieve_fused"):
        return index.retrieve_fused(
            query_norm, k, allowed, metadata, ref_ids,
            position_weights=position_weights, max_per_subject=max_per_subject,
        )
    if (rows is not None or not has_filter) and (hasattr(index, "reconstruct_n") or hasattr(index, "xb")) and index.ntotal > 0:
        if rows is None:
            rows = np.arange(index.ntotal, dtype=np.int64)
        if not len(rows):
            return []
        vecs = _cached_vecs(index)
        sims = vecs[rows] @ query_norm[0]
        limit = min(k, len(rows))
        pool_k = min(len(rows), max(limit * 4, 40)) if max_per_subject else limit
        if len(rows) > pool_k:
            kth = float(np.partition(sims, len(rows) - pool_k)[len(rows) - pool_k])
            keep = np.flatnonzero(sims >= kth)
        else:
            keep = np.arange(len(rows))
        ranked_all = sorted(((float(sims[i]), int(rows[i])) for i in keep), key=lambda v: (-v[0], v[1]))
        subs = mcols.get("subject_id") if mcols else None
        if max_per_subject and subs is not None:
            picked, overflow, counts = [], [], {}
            for item in ranked_all:
                s = subs[item[1]]
                if counts.get(s, 0) < max_per_subject:
                    picked.append(item)
                    counts[s] = counts.get(s, 0) + 1
                    if len(picked) >= limit:
                        break
                else:
                    overflow.append(item)
            if len(picked) < limit:
                picked.extend(overflow[: limit - len(picked)])
            ranked = picked[:limit]
        else:
            ranked = ranked_all[:limit]
        results = []
        wids = mcols.get("window_id") if mcols else None
        acts = mcols.get("activity") if mcols else None
        for score, idx in ranked:
            if wids is not None:
                result = {"ref_id": str(ref_ids[idx]), "window_id": wids[idx], "score": float(score)}
                if acts is not None:
                    result["activity"] = acts[idx]
            else:
                result = {"ref_id": str(ref_ids[idx]), "score": float(score)}
                if metadata is not None:
                    result.update(metadata.iloc[idx].to_dict())
                    result["ref_id"] = str(ref_ids[idx])
            results.append(result)
        return results
    k_search = index.ntotal if allowed is not None else min(k, index.ntotal)
    scores, indices = index.search(query_norm, k_search)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(ref_ids):
            continue
        if allowed is not None and not allowed[idx]:
            continue
        result = {"ref_id": str(ref_ids[idx]), "score": float(score)}
        if metadata is not None:
            result.update(metadata.iloc[int(idx)].to_dict())
            result["ref_id"] = str(ref_ids[idx])
        results.append(result)
        if len(results) >= k:
            break

    return results


def knn_class_votes(
    query: np.ndarray,
    index,
    ref_ids: np.ndarray,
    metadata: Optional[pd.DataFrame],
    k: int = 20,
    position_filter: Optional[str] = None,
    exclude_subject_ids: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute normalized global Top-K neighbor class vote shares for a query."""
    if query is None or index is None or metadata is None or "activity" not in metadata.columns:
        return {}
    refs = search_reference_bank(
        query, index, ref_ids, k=k,
        position_filter=position_filter,
        metadata=metadata,
        exclude_subject_ids=exclude_subject_ids,
        activity_filter=None,
    )
    if not refs:
        return {}
    counts: Dict[str, int] = {}
    for r in refs:
        act = r.get("activity")
        if act is not None:
            counts[act] = counts.get(act, 0) + 1
    total = sum(counts.values())
    return {a: c / total for a, c in counts.items()} if total else {}
