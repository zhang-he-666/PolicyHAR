"""
活动对判别分析 (K2)
为每一对活动构建可复算的判别知识
"""
import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def analyze_pair(
    features: pd.DataFrame,
    pair: Tuple[str, str],
    group_col: str = "subject_id",
    n_repeats: int = 8,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    分析单个活动对

    Args:
        features: 特征表 (window_id, activity, feature_id, value, subject_id, ...)
        pair: (activity_a, activity_b)
        group_col: 分组列名
        n_repeats: 置换重复次数
        random_state: 随机种子

    Returns:
        (统计表, 重要性表)
    """
    activity_a, activity_b = pair
    pair_id = f"{activity_a}|{activity_b}"

    mask = features['activity'].isin([activity_a, activity_b])
    pair_data = features[mask].copy()

    if pair_data.empty:
        raise ValueError(f"No data for pair {pair_id}")

    pivot = pair_data.pivot_table(
        index=['window_id', 'activity', group_col],
        columns='feature_id',
        values='value',
        aggfunc='first'
    ).reset_index()

    feature_cols = [c for c in pivot.columns if c not in ['window_id', 'activity', group_col]]

    y = (pivot['activity'] == activity_b).astype(int).values
    groups = pivot[group_col].values
    X = pivot[feature_cols].values

    if len(np.unique(y)) != 2:
        raise ValueError(f"Pair {pair_id} lacks both classes")

    unique_groups = np.unique(groups)
    importance_records = []

    for held_group in unique_groups:
        train_mask = groups != held_group
        test_mask = groups == held_group

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
            continue

        clf = RandomForestClassifier(
            n_estimators=50,
            max_depth=3,
            random_state=random_state,
            class_weight="balanced"
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        baseline_f1 = float(f1_score(y_test, y_pred, average="macro"))

        used_features = sorted({int(f) for est in clf.estimators_ for f in est.tree_.feature if f >= 0})
        drops = np.zeros((len(feature_cols), n_repeats), dtype=float)
        if used_features:
            rng = np.random.default_rng(random_state)
            X_test_f32 = np.asarray(X_test, dtype=np.float32)
            n_test, n_feats = X_test_f32.shape
            feats_per_chunk = max(1, 2_000_000 // max(1, n_test * n_repeats * max(1, n_feats)))
            for start in range(0, len(used_features), feats_per_chunk):
                chunk = used_features[start : start + feats_per_chunk]
                m = len(chunk) * n_repeats
                X_batch = np.tile(X_test_f32, (m, 1))
                for ci, feat_idx in enumerate(chunk):
                    orig_col = X_test_f32[:, feat_idx]
                    for r in range(n_repeats):
                        row_lo = (ci * n_repeats + r) * n_test
                        X_batch[row_lo : row_lo + n_test, feat_idx] = orig_col[rng.permutation(n_test)]
                preds = clf.predict(X_batch).reshape(len(chunk), n_repeats, n_test)
                for ci, feat_idx in enumerate(chunk):
                    for r in range(n_repeats):
                        perm_f1 = float(f1_score(y_test, preds[ci, r], average="macro"))
                        drops[feat_idx, r] = baseline_f1 - perm_f1

        held_str = str(held_group)
        for feat_idx, feat_name in enumerate(feature_cols):
            feat_drops = drops[feat_idx]
            for repeat_idx in range(n_repeats):
                importance_records.append({
                    "pair_id": pair_id,
                    "held_domain": held_str,
                    "feature_id": feat_name,
                    "baseline_f1": baseline_f1,
                    "repeat": repeat_idx,
                    "drop": float(feat_drops[repeat_idx])
                })

    importance_df = pd.DataFrame(importance_records)
    if importance_df.empty or importance_df.held_domain.nunique() < 2:
        raise ValueError(f"Pair {pair_id} needs at least two usable held-subject folds")

    imp_grouped = importance_df.groupby("feature_id")
    imp_mean = imp_grouped["drop"].mean().to_dict()
    imp_std = imp_grouped["drop"].std().to_dict()
    imp_domains = imp_grouped["held_domain"].unique().to_dict()

    X_a = X[y == 0]
    X_b = X[y == 1]
    stats_records = []
    for feat_idx, feat_name in enumerate(feature_cols):
        col_a = X_a[:, feat_idx]
        a_values = col_a[np.isfinite(col_a)]
        col_b = X_b[:, feat_idx]
        b_values = col_b[np.isfinite(col_b)]

        if len(a_values) == 0 or len(b_values) == 0:
            continue

        D = float(imp_mean[feat_name])
        S = float(imp_std[feat_name])
        domains_tested = imp_domains[feat_name].tolist()
        stable = (D > 0 and S / (abs(D) + 1e-6) < 2.0)

        qa25, med_a, qa75 = np.percentile(a_values, [25, 50, 75])
        qb25, med_b, qb75 = np.percentile(b_values, [25, 50, 75])
        stats_records.append({
            "pair_id": pair_id,
            "activity_a": activity_a,
            "activity_b": activity_b,
            "feature_id": feat_name,
            "median_a": float(med_a),
            "q25_a": float(qa25),
            "q75_a": float(qa75),
            "support_a": int(len(a_values)),
            "median_b": float(med_b),
            "q25_b": float(qb25),
            "q75_b": float(qb75),
            "support_b": int(len(b_values)),
            "importance_mean": D,
            "importance_std": S,
            "domains_tested": domains_tested,
            "stable": stable
        })

    stats_df = pd.DataFrame(stats_records)

    return stats_df, importance_df
