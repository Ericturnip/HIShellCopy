"""Pairwise numerical relationships for 2D PV detections."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import hypot, sin, radians
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class RelationshipConfig:
    """Hard gates and score scales for candidate compatibility."""

    spatial_tolerance_kpc: float = 0.60
    velocity_tolerance_kms: float = 30.0
    minimum_extent_ratio: float = 0.45

    def __post_init__(self) -> None:
        if self.spatial_tolerance_kpc <= 0 or self.velocity_tolerance_kms <= 0:
            raise ValueError("relationship tolerances must be positive")
        if not 0.0 <= self.minimum_extent_ratio <= 1.0:
            raise ValueError("minimum_extent_ratio must be between zero and one")


def _angle_difference_deg(a: float, b: float) -> float:
    raw = abs(float(a) - float(b)) % 180.0
    return min(raw, 180.0 - raw)


def _interval_iou(center_a: float, width_a: float, center_b: float, width_b: float) -> float:
    a0, a1 = center_a - width_a / 2.0, center_a + width_a / 2.0
    b0, b1 = center_b - width_b / 2.0, center_b + width_b / 2.0
    overlap = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return 0.0 if union <= 0.0 else overlap / union


def component_relationship(
    source: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    config: RelationshipConfig | None = None,
) -> dict[str, Any]:
    """Return physical pair features and a bounded compatibility score."""

    cfg = config or RelationshipConfig()
    source_component = source["component"]
    target_component = target["component"]
    sx, sy = (float(value) for value in source_component["centroid_kpc"])
    tx, ty = (float(value) for value in target_component["centroid_kpc"])
    spatial_separation = hypot(sx - tx, sy - ty)

    source_velocity = float(source_component["velocity_center_kms"])
    target_velocity = float(target_component["velocity_center_kms"])
    velocity_separation = abs(source_velocity - target_velocity)
    source_velocity_extent = float(source_component["velocity_extent_kms"])
    target_velocity_extent = float(target_component["velocity_extent_kms"])
    velocity_iou = _interval_iou(
        source_velocity,
        source_velocity_extent,
        target_velocity,
        target_velocity_extent,
    )

    source_extent = float(source_component["spatial_extent_kpc"])
    target_extent = float(target_component["spatial_extent_kpc"])
    extent_ratio = min(source_extent, target_extent) / max(source_extent, target_extent)
    angle_difference = _angle_difference_deg(source["cut"]["angle_deg"], target["cut"]["angle_deg"])
    distinct_cuts = source["cut_id"] != target["cut_id"]

    compatible = bool(
        distinct_cuts
        and spatial_separation <= cfg.spatial_tolerance_kpc
        and velocity_separation <= cfg.velocity_tolerance_kms
        and extent_ratio >= cfg.minimum_extent_ratio
    )
    if compatible:
        spatial_score = max(0.0, 1.0 - spatial_separation / cfg.spatial_tolerance_kpc)
        velocity_score = max(0.0, 1.0 - velocity_separation / cfg.velocity_tolerance_kms)
        angle_diversity_score = 0.5 + 0.5 * sin(radians(angle_difference))
        score = (
            0.40 * spatial_score
            + 0.35 * velocity_score
            + 0.15 * extent_ratio
            + 0.10 * angle_diversity_score
        )
    else:
        score = 0.0

    return {
        "source_detection_id": str(source["detection_id"]),
        "target_detection_id": str(target["detection_id"]),
        "spatial_separation_kpc": round(spatial_separation, 6),
        "velocity_separation_kms": round(velocity_separation, 6),
        "velocity_interval_iou": round(velocity_iou, 6),
        "orientation_difference_deg": round(angle_difference, 6),
        "spatial_extent_ratio": round(extent_ratio, 6),
        "geometrically_compatible": compatible,
        "compatibility_score": round(float(score), 6),
    }


def build_relationships(
    detections: Iterable[Mapping[str, Any]],
    *,
    config: RelationshipConfig | None = None,
) -> list[dict[str, Any]]:
    """Build pair features in stable detection-ID order."""

    ordered = sorted(detections, key=lambda item: str(item["detection_id"]))
    return [component_relationship(a, b, config=config) for a, b in combinations(ordered, 2)]


__all__ = ["RelationshipConfig", "build_relationships", "component_relationship"]
