"""Deterministic complete-link reconstruction of physical shell candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .relationships import RelationshipConfig, build_relationships


@dataclass(frozen=True)
class ReconstructionConfig:
    """Configuration for the conservative deterministic baseline."""

    spatial_tolerance_kpc: float = 0.60
    velocity_tolerance_kms: float = 30.0
    minimum_extent_ratio: float = 0.45
    minimum_pair_score: float = 0.55
    min_distinct_cuts: int = 2

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_pair_score <= 1.0:
            raise ValueError("minimum_pair_score must be between zero and one")
        if self.min_distinct_cuts < 2:
            raise ValueError("min_distinct_cuts must be at least two")

    def relationship_config(self) -> RelationshipConfig:
        return RelationshipConfig(
            spatial_tolerance_kpc=self.spatial_tolerance_kpc,
            velocity_tolerance_kms=self.velocity_tolerance_kms,
            minimum_extent_ratio=self.minimum_extent_ratio,
        )


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def _can_merge(
    left: Sequence[str],
    right: Sequence[str],
    detections: Mapping[str, Mapping[str, Any]],
    pair_scores: Mapping[tuple[str, str], float],
    minimum_pair_score: float,
) -> tuple[bool, float]:
    left_cuts = {str(detections[item]["cut_id"]) for item in left}
    right_cuts = {str(detections[item]["cut_id"]) for item in right}
    if left_cuts & right_cuts:
        return False, 0.0
    cross_scores = [pair_scores.get(_pair_key(a, b), 0.0) for a in left for b in right]
    if not cross_scores or min(cross_scores) < minimum_pair_score:
        return False, 0.0
    return True, float(np.mean(cross_scores))


def _complete_link_clusters(
    detections: Mapping[str, Mapping[str, Any]],
    relationships: Sequence[Mapping[str, Any]],
    *,
    minimum_pair_score: float,
) -> list[list[str]]:
    pair_scores = {
        _pair_key(str(item["source_detection_id"]), str(item["target_detection_id"])): (
            float(item["compatibility_score"]) if item["geometrically_compatible"] else 0.0
        )
        for item in relationships
    }
    clusters = [[item] for item in sorted(detections)]

    while True:
        choices: list[tuple[float, tuple[str, ...], int, int]] = []
        for left_index in range(len(clusters)):
            for right_index in range(left_index + 1, len(clusters)):
                allowed, mean_score = _can_merge(
                    clusters[left_index],
                    clusters[right_index],
                    detections,
                    pair_scores,
                    minimum_pair_score,
                )
                if allowed:
                    merged_ids = tuple(sorted(clusters[left_index] + clusters[right_index]))
                    choices.append((mean_score, merged_ids, left_index, right_index))
        if not choices:
            break
        _, _, left_index, right_index = sorted(choices, key=lambda item: (-item[0], item[1]))[0]
        merged = sorted(clusters[left_index] + clusters[right_index])
        clusters = [
            cluster
            for index, cluster in enumerate(clusters)
            if index not in (left_index, right_index)
        ]
        clusters.append(merged)
        clusters.sort(key=lambda cluster: tuple(cluster))
    return clusters


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(values, weights=weights))


def _estimate_shell(
    member_ids: Sequence[str],
    detections: Mapping[str, Mapping[str, Any]],
    pair_scores: Mapping[tuple[str, str], float],
    candidate_index: int,
) -> dict[str, Any]:
    members = [detections[item] for item in member_ids]
    weights = np.asarray([max(float(item["probability"]["mean"]), 1e-6) for item in members])
    xy = np.asarray([item["component"]["centroid_kpc"] for item in members], dtype=float)
    velocities = np.asarray([item["component"]["velocity_center_kms"] for item in members], dtype=float)
    center_x = _weighted_mean(xy[:, 0], weights)
    center_y = _weighted_mean(xy[:, 1], weights)
    center_velocity = _weighted_mean(velocities, weights)

    centered = xy - np.asarray([center_x, center_y])
    covariance = (centered * weights[:, None]).T @ centered / float(weights.sum())
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    major_vector = eigenvectors[:, order[0]]
    half_extents = np.asarray(
        [float(item["component"]["spatial_extent_kpc"]) / 2.0 for item in members]
    )
    semi_major = float(np.median(half_extents) + np.sqrt(eigenvalues[0]))
    semi_minor = float(np.median(half_extents) + np.sqrt(eigenvalues[1]))
    position_angle = float(np.degrees(np.arctan2(major_vector[1], major_vector[0])) % 180.0)

    velocity_half_width = max(
        abs(float(item["component"]["velocity_center_kms"]) - center_velocity)
        + float(item["component"]["velocity_extent_kms"]) / 2.0
        for item in members
    )
    cluster_pair_scores = [
        pair_scores[_pair_key(a, b)]
        for index, a in enumerate(member_ids)
        for b in member_ids[index + 1 :]
    ]
    mean_pair_score = float(np.mean(cluster_pair_scores)) if cluster_pair_scores else 0.0
    mean_peak_probability = float(np.mean([item["probability"]["peak"] for item in members]))
    support_factor = min(1.0, len({item["cut_id"] for item in members}) / 4.0)
    confidence = float(np.clip(mean_pair_score * mean_peak_probability * support_factor, 0.0, 1.0))

    return {
        "candidate_id": f"det-candidate-{candidate_index:04d}",
        "member_detection_ids": list(member_ids),
        "center": {
            "x_kpc": round(center_x, 6),
            "y_kpc": round(center_y, 6),
            "velocity_kms": round(center_velocity, 6),
        },
        "geometry": {
            "semi_major_kpc": round(max(semi_major, semi_minor), 6),
            "semi_minor_kpc": round(min(semi_major, semi_minor), 6),
            "position_angle_deg": round(position_angle, 6),
        },
        "kinematics": {"velocity_half_width_kms": round(float(velocity_half_width), 6)},
        "support": {
            "member_count": len(member_ids),
            "distinct_cut_count": len({str(item["cut_id"]) for item in members}),
        },
        "confidence": round(confidence, 6),
        "evidence": [
            f"complete-link mean pair compatibility={mean_pair_score:.3f}",
            f"supported by {len(member_ids)} detections from distinct cuts",
        ],
        "quality_flags": [],
    }


def reconstruct_shells(
    payload: Mapping[str, Any],
    *,
    config: ReconstructionConfig | None = None,
) -> dict[str, Any]:
    """Group compatible detections and estimate physical candidate properties."""

    cfg = config or ReconstructionConfig()
    detection_items = list(payload.get("detections", []))
    detection_by_id = {str(item["detection_id"]): item for item in detection_items}
    if len(detection_by_id) != len(detection_items):
        raise ValueError("detection_id values must be unique")

    relationships = build_relationships(detection_items, config=cfg.relationship_config())
    pair_scores = {
        _pair_key(str(item["source_detection_id"]), str(item["target_detection_id"])): float(
            item["compatibility_score"]
        )
        for item in relationships
    }
    clusters = _complete_link_clusters(
        detection_by_id,
        relationships,
        minimum_pair_score=cfg.minimum_pair_score,
    )
    accepted = [
        cluster
        for cluster in clusters
        if len({str(detection_by_id[item]["cut_id"]) for item in cluster}) >= cfg.min_distinct_cuts
    ]
    assigned = {item for cluster in accepted for item in cluster}
    shells = [
        _estimate_shell(cluster, detection_by_id, pair_scores, index)
        for index, cluster in enumerate(sorted(accepted, key=lambda item: tuple(item)), start=1)
    ]
    unassigned = sorted(set(detection_by_id) - assigned)

    return {
        "schema_version": "1.0.0",
        "study_id": str(payload["study_id"]),
        "galaxy_id": str(payload["galaxy"]["galaxy_id"]),
        "backend": "deterministic-complete-link-v1",
        "shells": shells,
        "unassigned_detection_ids": unassigned,
        "diagnostics": {
            "reasoning_summary": (
                f"complete-link reconstruction from {len(detection_items)} detections "
                f"and {len(relationships)} pair relationships"
            )
        },
    }


__all__ = ["ReconstructionConfig", "reconstruct_shells"]
