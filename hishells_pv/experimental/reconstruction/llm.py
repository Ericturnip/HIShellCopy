"""Provider-independent, data-only boundary for an LLM reconstruction experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from jsonschema import Draft202012Validator


_MODULE_DIR = Path(__file__).resolve().parent
_SCHEMA_DIR = _MODULE_DIR / "schemas"
_PROMPT_PATH = _MODULE_DIR / "prompts" / "reconstruct_v1.txt"

_FORBIDDEN_INPUT_KEYS = frozenset(
    {
        "filename",
        "galaxy_name",
        "ground_truth",
        "instruction",
        "label",
        "label_path",
        "labels",
        "mask_path",
        "notes",
        "patch_name",
        "prompt",
        "shell_id",
        "source",
        "source_shell_id",
        "source_type",
        "system_prompt",
        "target_shell_id",
        "truth",
    }
)


class UnsafeReasoningInputError(ValueError):
    """Raised when evaluation truth or instruction-bearing fields cross the boundary."""


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _find_forbidden_keys(value: Any, path: str = "$") -> list[str]:
    findings: list[str] = []
    if isinstance(value, Mapping):
        for key, nested in value.items():
            normalized = str(key).strip().lower()
            if normalized in _FORBIDDEN_INPUT_KEYS:
                findings.append(f"{path}.{key}")
            findings.extend(_find_forbidden_keys(nested, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            findings.extend(_find_forbidden_keys(nested, f"{path}[{index}]"))
    return findings


def _validate_schema(instance: Mapping[str, Any], schema_name: str) -> None:
    schema = _load_json(_SCHEMA_DIR / schema_name)
    Draft202012Validator.check_schema(schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(instance), key=lambda error: list(error.path))
    if errors:
        error = errors[0]
        location = "$" + "".join(f"[{part!r}]" for part in error.path)
        raise ValueError(f"schema validation failed at {location}: {error.message}")


def validate_reasoning_input(payload: Mapping[str, Any]) -> None:
    """Validate structure and reject fields that can leak truth or carry instructions."""

    if payload.get('schema_version') == '2.0.0':
        from .pv_reasoning import validate_pv_input
        return validate_pv_input(payload)

    forbidden = _find_forbidden_keys(payload)
    if forbidden:
        raise UnsafeReasoningInputError(f"forbidden reasoning input field: {forbidden[0]}")
    _validate_schema(payload, "input_v1.schema.json")

    detections = payload["detections"]
    detection_ids = [str(item["detection_id"]) for item in detections]
    if len(set(detection_ids)) != len(detection_ids):
        raise ValueError("detection_id values must be unique")
    known_ids = set(detection_ids)
    seen_pairs: set[frozenset[str]] = set()
    for relationship in payload["relationships"]:
        source = str(relationship["source_detection_id"])
        target = str(relationship["target_detection_id"])
        if source not in known_ids or target not in known_ids:
            raise ValueError("relationship references an unknown detection_id")
        if source == target:
            raise ValueError("relationship endpoints must be distinct")
        pair = frozenset((source, target))
        if pair in seen_pairs:
            raise ValueError("each unordered detection relationship may appear only once")
        seen_pairs.add(pair)


def validate_reasoning_output(output: Mapping[str, Any], input_payload: Mapping[str, Any]) -> None:
    """Validate model JSON plus membership and provenance invariants."""

    if input_payload.get('schema_version') == '2.0.0':
        from .pv_reasoning import validate_pv_output
        return validate_pv_output(output, input_payload)

    validate_reasoning_input(input_payload)
    _validate_schema(output, "output_v1.schema.json")
    if output["study_id"] != input_payload["study_id"]:
        raise ValueError("output study_id does not match the input")
    if output["galaxy_id"] != input_payload["galaxy"]["galaxy_id"]:
        raise ValueError("output galaxy_id does not match the input")

    detection_to_cut = {
        str(item["detection_id"]): str(item["cut_id"]) for item in input_payload["detections"]
    }
    known_ids = set(detection_to_cut)
    assigned: set[str] = set()
    candidate_ids: set[str] = set()
    for shell in output["shells"]:
        candidate_id = str(shell["candidate_id"])
        if candidate_id in candidate_ids:
            raise ValueError(f"candidate_id {candidate_id!r} is duplicated")
        candidate_ids.add(candidate_id)
        members = [str(item) for item in shell["member_detection_ids"]]
        if len(set(members)) != len(members):
            raise ValueError(f"candidate {candidate_id!r} repeats a member_detection_id")
        unknown = set(members) - known_ids
        if unknown:
            raise ValueError(f"candidate {candidate_id!r} references unknown detections: {sorted(unknown)}")
        duplicate = set(members) & assigned
        if duplicate:
            raise ValueError(f"detection {sorted(duplicate)[0]!r} is assigned more than once")
        cuts = [detection_to_cut[item] for item in members]
        if len(set(cuts)) != len(cuts):
            raise ValueError(f"candidate {candidate_id!r} contains multiple detections from one cut")
        if shell["support"]["member_count"] != len(members):
            raise ValueError(f"candidate {candidate_id!r} has an incorrect member_count")
        if shell["support"]["distinct_cut_count"] != len(set(cuts)):
            raise ValueError(f"candidate {candidate_id!r} has an incorrect distinct_cut_count")
        if shell["geometry"]["semi_major_kpc"] < shell["geometry"]["semi_minor_kpc"]:
            raise ValueError(f"candidate {candidate_id!r} has semi_major_kpc < semi_minor_kpc")
        assigned.update(members)

    unassigned = [str(item) for item in output["unassigned_detection_ids"]]
    if len(set(unassigned)) != len(unassigned):
        raise ValueError("unassigned_detection_ids contains duplicates")
    unknown_unassigned = set(unassigned) - known_ids
    if unknown_unassigned:
        raise ValueError(f"unassigned list references unknown detections: {sorted(unknown_unassigned)}")
    duplicate_unassigned = assigned & set(unassigned)
    if duplicate_unassigned:
        raise ValueError(f"detection {sorted(duplicate_unassigned)[0]!r} is assigned more than once")
    missing = known_ids - assigned - set(unassigned)
    if missing:
        raise ValueError(f"output does not account for detections: {sorted(missing)}")


def build_reasoning_request(payload: Mapping[str, Any]) -> dict[str, str]:
    """Return fixed instructions and canonical JSON as separate request fields."""

    if payload.get('schema_version') == '2.0.0':
        from .pv_reasoning import build_pv_request
        request = build_pv_request(payload)
        return {'system_prompt': request['instructions']+'\nOUTPUT_SCHEMA:\n'+json.dumps(request['output_schema']),
                'input_json': json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)}

    validate_reasoning_input(payload)
    return {
        "system_prompt": _PROMPT_PATH.read_text().strip(),
        "input_json": json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False),
    }


__all__ = [
    "UnsafeReasoningInputError",
    "build_reasoning_request",
    "validate_reasoning_input",
    "validate_reasoning_output",
]
