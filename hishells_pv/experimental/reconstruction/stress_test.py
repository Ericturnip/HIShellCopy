"""Reproducible component-level diagnostics; not a FITS/CNN accuracy benchmark.

Run: python -m hishells_pv.experimental.reconstruction.stress_test
Truth is kept outside the reconstruction payload. Cases deliberately isolate
failure modes; their frequencies do not estimate an astronomical population.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from time import perf_counter

import numpy as np

from .deterministic import ReconstructionConfig, reconstruct_shells
from .llm import validate_reasoning_input, validate_reasoning_output


def make_case(name: str, seed: int) -> tuple[dict, list[set[str]]]:
    rng = np.random.default_rng(seed)
    detections: list[dict] = []
    truth: list[set[str]] = []

    def group(center=(0., 0.), velocity=100., radius=.45, count=4,
              offsets=None, width=20., scatter=.025, same_cut=False,
              parallel=False, is_shell=True):
        members = set()
        first_id = len(detections)
        for i in range(count):
            angle = 0. if parallel else i * 180. / count
            theta = np.radians(angle)
            offset = offsets[i] if offsets is not None else 0.
            # Midpoint and length of a chord through a circular projected shell.
            xy = np.asarray(center) + offset * np.array([-np.sin(theta), np.cos(theta)])
            xy += rng.normal(0., scatter, 2)
            extent = 2 * np.sqrt(radius**2 - offset**2)
            v = float(velocity + rng.normal(0., .3))
            identifier = f"d-{len(detections):03d}"
            members.add(identifier)
            detections.append({
                "detection_id": identifier,
                "cut_id": f"c-{first_id if same_cut else len(detections):03d}",
                "cut": {"center_kpc": xy.tolist(), "angle_deg": angle},
                "component": {
                    "centroid_kpc": xy.tolist(), "velocity_center_kms": v,
                    "bbox_pv": {"position_min_kpc": -extent/2, "position_max_kpc": extent/2,
                                "velocity_min_kms": v-width/2, "velocity_max_kms": v+width/2},
                    "spatial_extent_kpc": float(extent), "velocity_extent_kms": width,
                    # Schema placeholders only: a single PV cut cannot measure a sky ellipse.
                    "ellipse": {"semi_major_kpc": float(extent/2),
                                "semi_minor_kpc": float(extent/2), "position_angle_deg": angle},
                },
                "probability": {"mean": .8, "peak": .95, "integrated": 10.},
                "quality_flags": [],
            })
        if is_shell:
            truth.append(members)

    if name == "isolated_shell":
        group()
        group(center=(3., 3.), count=1, is_shell=False)
    elif name == "well_separated_shells":
        group()
        group(center=(2., 0.))
    elif name == "nearby_distinct_shells":
        group(radius=.1)
        group(center=(.35, 0.), radius=.1)
    elif name == "disjoint_narrow_velocity_groups":
        group(width=2.)
        group(velocity=110., width=2.)
    elif name == "large_shell_offset_cuts":
        group(radius=1., offsets=[-.8, -.3, .3, .8])
    elif name == "multiple_components_per_cut":
        group(count=6, scatter=.02)
        for i, detection in enumerate(detections):
            detection["cut_id"] = f"c-{i//2:03d}"
            detection["cut"]["angle_deg"] = (i//2)*60.
    elif name == "only_one_detected_cut":
        group(count=1)
    elif name == "correlated_parallel_false_detections":
        group(parallel=True, is_shell=False)
    elif name == "widely_separated_false_detections":
        for i in range(4):
            group(center=(i*2., i*2.), count=1, is_shell=False)
    elif name == "noisy_shell_centroids":
        group(scatter=.25)
    else:
        raise ValueError(name)
    rng.shuffle(detections)
    return {
        "schema_version": "1.0.0", "study_id": "synthetic-stress",
        "galaxy": {"galaxy_id": "g-001", "coordinate_frame": "galaxy_cartesian_kpc", "distance_mpc": 3.4},
        "selection": {"detector_model_id": "synthetic", "probability_threshold": .5, "blind_cuts_only": True},
        "detections": detections, "relationships": [],
    }, truth


def score_groups(predicted: list[set[str]], truth: list[set[str]]) -> dict:
    """Strict membership recovery and nonexclusive error counts.

    A fragmented truth group intersects >=2 predictions. A mixed prediction
    intersects >=2 truth groups. A false-only prediction intersects no truth.
    These diagnostics intentionally do not equate membership with physical IoU.
    """
    return {
        "exact_scene": {frozenset(g) for g in predicted} == {frozenset(g) for g in truth},
        "exact_groups": sum(g in predicted for g in truth),
        "true_groups": len(truth), "predicted_groups": len(predicted),
        "fragmented_groups": sum(sum(bool(t & p) for p in predicted) > 1 for t in truth),
        "mixed_predictions": sum(sum(bool(t & p) for t in truth) > 1 for p in predicted),
        "false_only_predictions": sum(not any(p & t for t in truth) for p in predicted),
    }


CASES = (
    "isolated_shell", "well_separated_shells", "nearby_distinct_shells",
    "disjoint_narrow_velocity_groups", "large_shell_offset_cuts",
    "multiple_components_per_cut", "only_one_detected_cut",
    "correlated_parallel_false_detections", "widely_separated_false_detections",
    "noisy_shell_centroids",
)


def run_suite(repetitions=100, config=None) -> dict:
    cfg = config or ReconstructionConfig()
    report = {"scope": "synthetic component stress diagnostic, not observed shell accuracy",
              "seeds": [0, repetitions-1], "configuration": asdict(cfg), "cases": {}}
    for name in CASES:
        totals: dict[str, int] = {}
        times = []
        for seed in range(repetitions):
            payload, truth = make_case(name, seed)
            validate_reasoning_input(payload)
            start = perf_counter()
            output = reconstruct_shells(payload, config=cfg)
            times.append((perf_counter()-start)*1000)
            validate_reasoning_output(output, payload)
            predicted = [set(s["member_detection_ids"]) for s in output["shells"]]
            scores = score_groups(predicted, truth)
            for key, value in scores.items():
                totals[key] = totals.get(key, 0) + int(value)
        report["cases"][name] = {"repetitions": repetitions, **totals,
                                 "median_runtime_ms": round(float(np.median(times)), 3)}
    return report


if __name__ == "__main__":
    print(json.dumps(run_suite(), indent=2, allow_nan=False))
