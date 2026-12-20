"""Discover representative appearance modes in learned phenotype embeddings.

This module is deliberately independent of the database and image storage.  It
clusters embeddings in memory and returns indices into the caller's records.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def _normalized_rows(features):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if not len(values):
        return values
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-8, None)


def discover_typical_modes(
    features,
    quality_scores=None,
    display_scores=None,
    display_eligible=None,
    *,
    max_modes=3,
    min_silhouette=0.16,
    third_mode_improvement=0.025,
    min_center_cosine_distance=0.01,
    random_state=42,
    evidence_per_mode=3,
    representative_candidate_fraction=0.60,
):
    """Select one to three robust modes and real representatives.

    The caller supplies deep embeddings. K-means only partitions that learned
    space; no taxonomy, image, or prototype record is written by this helper.
    Small outlier clusters are rejected before silhouette can influence model
    selection.
    """
    values = _normalized_rows(features)
    sample_count = len(values)
    if sample_count == 0:
        raise ValueError("at least one feature is required")

    if quality_scores is None:
        quality = np.ones(sample_count, dtype=np.float32)
    else:
        quality = np.asarray(quality_scores, dtype=np.float32).reshape(-1)
        if len(quality) != sample_count:
            raise ValueError("quality_scores must match the number of features")
        quality = np.nan_to_num(quality, nan=0.0, posinf=1.0, neginf=0.0)
        quality = np.clip(quality, 0.0, 1.0)

    if display_scores is None:
        display = quality.copy()
    else:
        display = np.asarray(display_scores, dtype=np.float32).reshape(-1)
        if len(display) != sample_count:
            raise ValueError("display_scores must match the number of features")
        display = np.nan_to_num(display, nan=0.0, posinf=1.0, neginf=0.0)
        display = np.clip(display, 0.0, 1.0)

    if display_eligible is None:
        eligible = np.ones(sample_count, dtype=bool)
    else:
        eligible = np.asarray(display_eligible, dtype=bool).reshape(-1)
        if len(eligible) != sample_count:
            raise ValueError("display_eligible must match the number of features")

    maximum = max(1, min(int(max_modes), 3, sample_count))
    minimum_cluster_size = max(3, int(math.ceil(0.12 * sample_count)))
    candidates = []
    fitted = {}

    for mode_count in range(2, maximum + 1):
        if sample_count < mode_count * minimum_cluster_size:
            candidates.append({
                "k": mode_count,
                "status": "rejected",
                "silhouette": None,
                "cluster_sizes": [],
                "reason": "insufficient_samples",
            })
            continue
        estimator = KMeans(
            n_clusters=mode_count,
            n_init=20,
            random_state=random_state,
        )
        labels = estimator.fit_predict(values)
        sizes = np.bincount(labels, minlength=mode_count)
        if np.any(sizes < minimum_cluster_size):
            candidates.append({
                "k": mode_count,
                "status": "rejected",
                "silhouette": None,
                "cluster_sizes": sizes.astype(int).tolist(),
                "reason": "small_cluster",
            })
            continue
        normalized_centers = _normalized_rows(estimator.cluster_centers_)
        center_similarity = normalized_centers @ normalized_centers.T
        center_distances = 1.0 - center_similarity[np.triu_indices(mode_count, 1)]
        minimum_center_distance = float(np.min(center_distances))
        if minimum_center_distance < min_center_cosine_distance:
            candidates.append({
                "k": mode_count,
                "status": "rejected",
                "silhouette": None,
                "cluster_sizes": sizes.astype(int).tolist(),
                "minimum_center_distance": minimum_center_distance,
                "reason": "centers_too_close",
            })
            continue
        score = float(silhouette_score(values, labels, metric="cosine"))
        candidate = {
            "k": mode_count,
            "status": "eligible",
            "silhouette": score,
            "cluster_sizes": sizes.astype(int).tolist(),
            "minimum_center_distance": minimum_center_distance,
            "reason": "eligible",
        }
        candidates.append(candidate)
        fitted[mode_count] = (labels, estimator.cluster_centers_)

    selected_k = 1
    selected_silhouette = None
    candidate_two = next((row for row in candidates if row["k"] == 2), None)
    if (
        candidate_two
        and candidate_two["status"] == "eligible"
        and candidate_two["silhouette"] >= min_silhouette
    ):
        selected_k = 2
        selected_silhouette = candidate_two["silhouette"]

    candidate_three = next((row for row in candidates if row["k"] == 3), None)
    if (
        selected_k == 2
        and candidate_three
        and candidate_three["status"] == "eligible"
        and candidate_three["silhouette"]
        >= selected_silhouette + third_mode_improvement
    ):
        selected_k = 3
        selected_silhouette = candidate_three["silhouette"]

    if selected_k == 1:
        labels = np.zeros(sample_count, dtype=np.int64)
        centers = values.mean(axis=0, keepdims=True)
    else:
        labels, centers = fitted[selected_k]
    centers = _normalized_rows(centers)

    raw_modes = []
    for cluster_index in range(selected_k):
        member_indices = np.flatnonzero(labels == cluster_index)
        similarities = values[member_indices] @ centers[cluster_index]
        similarity_low = float(np.percentile(similarities, 10))
        similarity_high = float(np.max(similarities))
        normalized_similarity = (
            (similarities - similarity_low)
            / max(similarity_high - similarity_low, 1e-6)
        ).clip(0.0, 1.0)
        representative_scores = (
            0.60 * normalized_similarity
            + 0.30 * display[member_indices]
            + 0.10 * quality[member_indices]
        )

        candidate_count = min(
            len(member_indices),
            max(
                int(evidence_per_mode),
                int(math.ceil(len(member_indices) * representative_candidate_fraction)),
            ),
        )
        phenotype_order = np.argsort(-similarities, kind="stable")
        candidate_local = phenotype_order[:candidate_count]
        eligible_local = np.flatnonzero(eligible[member_indices])
        if len(eligible_local):
            eligible_candidates = np.intersect1d(
                candidate_local, eligible_local, assume_unique=False
            )
            candidate_local = (
                eligible_candidates if len(eligible_candidates) else eligible_local
            )
        representative_local = int(
            candidate_local[np.argmax(representative_scores[candidate_local])]
        )
        representative_index = int(member_indices[representative_local])

        selected_local = [representative_local]
        support_limit = max(0, int(evidence_per_mode) - 1)
        while len(selected_local) - 1 < support_limit:
            remaining = [
                int(index) for index in candidate_local
                if int(index) not in selected_local
            ]
            if not remaining:
                break
            selected_features = values[member_indices[selected_local]]
            candidate_features = values[member_indices[remaining]]
            maximum_similarity = (candidate_features @ selected_features.T).max(axis=1)
            diversity = np.clip(1.0 - maximum_similarity, 0.0, 2.0)
            if float(diversity.max()) > float(diversity.min()):
                diversity = (
                    (diversity - diversity.min())
                    / (diversity.max() - diversity.min())
                )
            support_scores = 0.75 * representative_scores[remaining] + 0.25 * diversity
            selected_local.append(remaining[int(np.argmax(support_scores))])

        evidence_indices = [int(member_indices[index]) for index in selected_local]
        support_indices = evidence_indices[1:]
        raw_modes.append({
            "cluster_index": int(cluster_index),
            "member_indices": member_indices.astype(int).tolist(),
            "member_similarities": similarities.astype(float).tolist(),
            "representative_index": representative_index,
            "evidence_indices": evidence_indices,
            "support_indices": support_indices,
            "assigned_image_count": int(len(member_indices)),
            "support_fraction": float(len(member_indices) / sample_count),
            "cohesion_mean": float(np.mean(similarities)),
            "cohesion_p10": float(np.percentile(similarities, 10)),
            "dispersion": float(1.0 - np.mean(similarities)),
            "quality_score": float(np.median(quality[member_indices])),
            "representative_similarity": float(
                values[representative_index] @ centers[cluster_index]
            ),
            "representative_score": float(
                representative_scores[representative_local]
            ),
            "representative_display_score": float(display[representative_index]),
            "representative_eligible": bool(eligible[representative_index]),
            "eligible_image_count": int(eligible[member_indices].sum()),
        })

    raw_modes.sort(
        key=lambda row: (-row["assigned_image_count"], row["cluster_index"])
    )
    for display_index, mode in enumerate(raw_modes, 1):
        mode["mode"] = display_index

    for candidate in candidates:
        if candidate["k"] == selected_k:
            candidate["status"] = "selected"
            candidate["reason"] = "selected"

    return {
        "selected_k": selected_k,
        "silhouette": selected_silhouette,
        "minimum_cluster_size": minimum_cluster_size,
        "candidate_scores": candidates,
        "modes": raw_modes,
    }
