from __future__ import annotations

from copy import deepcopy

import pytest

from hishells_pv.experimental.reconstruction.deterministic import (
    ReconstructionConfig,
    reconstruct_shells,
)
from hishells_pv.experimental.reconstruction.relationships import build_relationships


def _detection(
    detection_id: str,
    cut_id: str,
    x_kpc: float,
    y_kpc: float,
    velocity_kms: float,
    angle_deg: float,
) -> dict:
    return {
        "detection_id": detection_id,
        "cut_id": cut_id,
        "cut": {"center_kpc": [0.0, 0.0], "angle_deg": angle_deg},
        "component": {
            "centroid_kpc": [x_kpc, y_kpc],
            "velocity_center_kms": velocity_kms,
            "bbox_pv": {
                "position_min_kpc": -0.45,
                "position_max_kpc": 0.45,
                "velocity_min_kms": velocity_kms - 10.0,
                "velocity_max_kms": velocity_kms + 10.0,
            },
            "spatial_extent_kpc": 0.9,
            "velocity_extent_kms": 20.0,
            "ellipse": {
                "semi_major_kpc": 0.45,
                "semi_minor_kpc": 0.35,
                "position_angle_deg": angle_deg,
            },
        },
        "probability": {"mean": 0.80, "peak": 0.95, "integrated": 10.0},
        "quality_flags": [],
    }


def _bundle() -> dict:
    return {
        "schema_version": "1.0.0",
        "study_id": "synthetic-study",
        "galaxy": {
            "galaxy_id": "g-001",
            "coordinate_frame": "galaxy_cartesian_kpc",
            "distance_mpc": 3.4,
        },
        "selection": {
            "detector_model_id": "pv-unet-checkpoint-a",
            "probability_threshold": 0.5,
            "blind_cuts_only": True,
        },
        "detections": [
            _detection("d-1", "c-1", 0.00, 0.00, 100.0, 0.0),
            _detection("d-2", "c-2", 0.08, -0.03, 102.0, 60.0),
            _detection("d-3", "c-3", -0.05, 0.06, 99.0, 120.0),
            _detection("d-4", "c-4", 2.50, 2.00, 180.0, 45.0),
        ],
        "relationships": [],
    }


def test_relationships_distinguish_coherent_and_distant_detections() -> None:
    relationships = build_relationships(_bundle()["detections"])
    by_pair = {
        frozenset((r["source_detection_id"], r["target_detection_id"])): r
        for r in relationships
    }

    assert by_pair[frozenset(("d-1", "d-2"))]["geometrically_compatible"] is True
    assert by_pair[frozenset(("d-1", "d-4"))]["geometrically_compatible"] is False
    assert by_pair[frozenset(("d-1", "d-2"))]["compatibility_score"] > 0.75
    assert by_pair[frozenset(("d-1", "d-4"))]["compatibility_score"] == 0.0


def test_reconstruction_groups_multiple_cuts_and_keeps_outlier_unassigned() -> None:
    result = reconstruct_shells(_bundle())

    assert len(result["shells"]) == 1
    shell = result["shells"][0]
    assert shell["member_detection_ids"] == ["d-1", "d-2", "d-3"]
    assert shell["support"]["distinct_cut_count"] == 3
    assert shell["center"]["velocity_kms"] == pytest.approx(100.333333, abs=0.01)
    assert result["unassigned_detection_ids"] == ["d-4"]


def test_complete_link_prevents_one_weak_bridge_from_merging_shells() -> None:
    bundle = _bundle()
    bridge = _detection("d-5", "c-5", 0.35, 0.0, 100.0, 30.0)
    other = _detection("d-6", "c-6", 0.72, 0.0, 100.0, 90.0)
    bundle["detections"] = bundle["detections"][:3] + [bridge, other]
    config = ReconstructionConfig(spatial_tolerance_kpc=0.5, min_distinct_cuts=2)

    result = reconstruct_shells(bundle, config=config)
    memberships = [set(shell["member_detection_ids"]) for shell in result["shells"]]

    assert not any({"d-1", "d-6"}.issubset(members) for members in memberships)


def test_same_cut_components_cannot_form_a_shell_candidate() -> None:
    bundle = deepcopy(_bundle())
    bundle["detections"] = [
        _detection("d-1", "c-1", 0.0, 0.0, 100.0, 0.0),
        _detection("d-2", "c-1", 0.02, 0.01, 101.0, 0.0),
    ]

    result = reconstruct_shells(bundle, config=ReconstructionConfig(min_distinct_cuts=2))

    assert result["shells"] == []
    assert result["unassigned_detection_ids"] == ["d-1", "d-2"]
