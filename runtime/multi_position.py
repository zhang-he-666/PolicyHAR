"""Placement-specific retrieval and event-level RRF for synchronized multi-position HAR."""
import numpy as np

from retrieval.bank import unit_rows
from signal_processing.spec import identity


def event_id(dataset_id, subject_id, recording_id, t_start, t_end, preprocess_id):
    return "event_" + identity(dict(
        dataset_id=str(dataset_id),
        subject_id=str(subject_id),
        recording_id=str(recording_id),
        t_start=f"{float(t_start):.9f}",
        t_end=f"{float(t_end):.9f}",
        preprocess_id=preprocess_id,
    ))[:24]


class PositionRRFIndex:
    def __init__(self, embeddings, event_ids, rrf_k=60, per_position_k=100):
        if not np.isfinite(rrf_k) or rrf_k <= 0 or not isinstance(per_position_k, int) or per_position_k < 1:
            raise ValueError("invalid RRF parameters")
        self.positions = tuple(embeddings)
        self.vectors = {p: unit_rows(x) for p, x in embeddings.items()}
        self.event_ids = np.asarray(event_ids)
        self.ntotal = len(event_ids)
        self.widths = {p: x.shape[1] for p, x in self.vectors.items()}
        if any(len(x) != self.ntotal for x in self.vectors.values()):
            raise ValueError("placement banks must align by event identity")
        self.d = sum(self.widths.values())
        self.rrf_k, self.per_position_k = rrf_k, per_position_k

    def split(self, vector):
        parts, start = {}, 0
        for p, width in self.widths.items():
            parts[p] = unit_rows(np.asarray(vector)[None, start : start + width])[0]
            start += width
        return parts

    def retrieve_fused(self, queries, k, allowed, metadata, ref_ids, position_weights=None, max_per_subject=None):
        if len(queries) != 1:
            raise ValueError("joint retrieval accepts one synchronized query")
        rows = np.flatnonzero(allowed) if allowed is not None else np.arange(self.ntotal)
        if not len(rows):
            return []
        per_pos_sims = {}
        weighted_cos = np.zeros(len(rows), dtype=np.float32)
        total_w = 0.0
        for p, query in self.split(queries[0]).items():
            w = float(position_weights.get(p, 1.0)) if position_weights else 1.0
            if w <= 0:
                w = 1e-3
            sims = self.vectors[p][rows] @ query
            per_pos_sims[p] = sims
            weighted_cos += w * sims
            total_w += w
        weighted_cos /= float(total_w)

        limit = min(k, len(rows))
        pool_k = min(len(rows), max(limit * 4, 40)) if max_per_subject else limit
        if len(rows) > pool_k:
            kth = float(np.partition(weighted_cos, len(rows) - pool_k)[len(rows) - pool_k])
            keep = np.flatnonzero(weighted_cos >= kth)
        else:
            keep = np.arange(len(rows))
        ranked_all = sorted(
            ((float(weighted_cos[i]), int(rows[i]), int(i)) for i in keep),
            key=lambda v: (-v[0], str(self.event_ids[v[1]])),
        )
        if max_per_subject and metadata is not None and "subject_id" in metadata.columns:
            subs = metadata["subject_id"].astype(str).to_numpy()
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
        return [
            dict(
                metadata.iloc[row].to_dict(),
                ref_id=str(ref_ids[row]),
                score=float(score),
                retrieval_kind="position_weighted_cosine" if position_weights else "position_mean_cosine",
                position_cosines={p: float(per_pos_sims[p][local_i]) for p in self.positions},
            )
            for score, row, local_i in ranked
        ]
