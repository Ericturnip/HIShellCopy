# Experimental Reconstruction Baselines Implementation Plan

**Goal:** Add isolated, testable scaffolds for deterministic 2D-to-3D
reconstruction, structured LLM reasoning, and a compact 3D U-Net without wiring
them into the existing HIShell pipeline.

**Design:**
`docs/superpowers/specs/2026-09-13-experimental-reconstruction-baselines-design.md`

**Architecture:** New modules are confined to `hishells_pv/experimental/`.
Detections use one physical-coordinate JSON contract shared by the deterministic
and LLM experiments. The 3D model has a separate cube-patch contract and no
dependency on PV inference.

**Tech stack:** Python 3.11, NumPy, jsonschema, PyTorch, pytest.

---

### Task 1: Freeze the behavior with synthetic tests

**Files:**
- Create: `tests/test_experimental_reconstruction.py`
- Create: `tests/test_experimental_llm.py`
- Create: `tests/test_experimental_cube3d.py`

Write tests for graph compatibility and complete-link grouping, LLM schema and
semantic safety checks, and 3D patch/model shape contracts. Run the tests and
observe the expected import failures before implementation.

### Task 2: Implement deterministic reconstruction

**Files:**
- Create: `hishells_pv/experimental/reconstruction/relationships.py`
- Create: `hishells_pv/experimental/reconstruction/deterministic.py`

Implement physical pair features, compatibility scoring, deterministic
complete-link agglomeration, shell property estimation, and explicit unassigned
detections. Do not modify current inference or aggregation modules.

### Task 3: Implement the LLM data-only boundary

**Files:**
- Create: `hishells_pv/experimental/reconstruction/llm.py`
- Create: `hishells_pv/experimental/reconstruction/schemas/input_v1.schema.json`
- Create: `hishells_pv/experimental/reconstruction/schemas/output_v1.schema.json`
- Create: `hishells_pv/experimental/reconstruction/prompts/reconstruct_v1.txt`
- Create: `hishells_pv/experimental/reconstruction/examples/input_v1.json`

Add fail-closed forbidden-field scanning, JSON Schema validation, output
membership invariants, and request construction with a fixed system prompt and
a serialized JSON user payload. Add no provider SDK or network calls.

### Task 4: Implement the compact 3D U-Net scaffold

**Files:**
- Create: `hishells_pv/experimental/cube3d/config.py`
- Create: `hishells_pv/experimental/cube3d/model.py`

Implement the physical patch specification and compact GroupNorm 3D U-Net.
Return logits of the same `(V,Y,X)` shape. Add no training loop.

### Task 5: Document isolation and verify

**Files:**
- Create: `hishells_pv/experimental/README.md`
- Create: package `__init__.py` files

Document intended entry points, current exclusions, and the future adapter point
after 2D component extraction. Run focused tests, the full test suite, import
checks, and inspect the git diff to confirm no production pipeline file changed.
