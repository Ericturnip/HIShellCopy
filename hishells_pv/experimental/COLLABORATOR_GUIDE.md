# Experimental reconstruction: collaborator handoff

## Start here

This bundle shares research scaffolding and a reproducible **baseline**, not a
successful 3D shell finder. The current 2D CNN is frozen. No new neural-network
training, LLM-provider integration, or production CLI change is included.

The three research paths stay separate:

| Path | Implemented | Not implemented |
| --- | --- | --- |
| Deterministic reconstruction | Centroid/extent grouping, cached equivalent scheduler, real-data evaluation, numerical PV evidence | Better footprint fitting, duplicate consolidation, independent-cut acceptance |
| LLM reconstruction | Strict v1/v2 JSON contracts, validators, fixed prompts, one ready-to-paste real-data example | Provider API, agent loop, representative LLM benchmark |
| Direct 3D CNN | Compact PyTorch 3D U-Net and physical patch contract | Patch dataset, labels, loss/training loop, trained weights, evaluation |

**Scientific constraint:** cavity existence and measurable expansion are separate
questions. Expansion can support a candidate when observable; a missing closed
PV ellipse is not a universal rejection criterion. Never give catalog shell
types, IDs, labels, or truth-derived membership to either reconstruction method.
Catalog information belongs only in evaluation, after predictions are fixed.

## Setup and tests (no FITS data required)

From the repository root, use Python 3.11 and the setup in the root README:

```sh
python -m pip install -e '.[dev]'
python -m pytest
```

At handoff the full suite has 128 tests, including 80 cached-scheduler
equivalence cases. Unit tests establish code behavior, **not** scientific
accuracy. PyTorch tests do not require importing TensorFlow. CNN caching does.
The original local TensorFlow/Python 3.13 installation crashed during import;
a separate Python 3.11 TensorFlow 2.18.1 environment worked. If needed, generate
cuts/evaluate in the astronomy environment and run the caching script directly
with the Python executable from a working TensorFlow environment. No machine-
specific Python path is required by these recipes.

Data-free deterministic smoke test:

```sh
python - <<'PY'
import json
from importlib.resources import files
from hishells_pv.experimental.reconstruction import reconstruct_shells

root = files('hishells_pv.experimental.reconstruction')
payload = json.loads(root.joinpath('examples/input_v1.json').read_text())
result = reconstruct_shells(payload)
print(json.dumps(result, indent=2))
PY
```

Synthetic diagnostics (no FITS files or trained model needed):

```sh
python -m hishells_pv.experimental.reconstruction.stress_test
python -m hishells_pv.experimental.reconstruction.expansion_diagnostic
```

## Real-data reproduction

### Required files

- The repository's `J_AJ_141_23_table7.dat.txt` catalog and
  `training_data/configs/` files.
- The retained checkpoint
  `artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras`.
- Your own THINGS cubes, placed/symlinked at the paths in the configs, e.g.
  `data/raw/HO_II_NA_CUBE_THINGS.FITS`,
  `data/raw/NGC_3184_NA_CUBE_THINGS.FITS`, and
  `data/raw/NGC_7793_NA_CUBE_THINGS.FITS`.

Run generation from the **repository root**, since configs use relative paths.
Raw cubes, generated cuts, predictions, large full-galaxy JSON requests, and
audit figures are not in Git. The two-galaxy cut/prediction products need roughly
1.2 GB locally, in addition to cubes and evaluation outputs. Runtime/memory
depends strongly on the number of components because pair construction remains
quadratic. The cached scheduler avoids repeated all-group rescans but does not
remove that all-pairs memory cost.

### Holmberg II example

Use new output directories. Recipes intentionally refuse to overwrite an
existing output directory. Generation uses no catalog or label data.

```sh
python -m hishells_pv.experimental.reconstruction.recipes.generate_samples \
  --galaxies ho_ii --output runs/hoii/data

# Execute this step in a working TensorFlow environment if separate.
python hishells_pv/experimental/reconstruction/cache_real_predictions.py \
  --data-root runs/hoii/data \
  --model artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras \
  --output runs/hoii/predictions

# Back in the astronomy/scientific Python environment, if separate.
python -m hishells_pv.experimental.reconstruction.recipes.cached_schedule \
  --cache runs/hoii/predictions --output runs/hoii/results_cached

python -m hishells_pv.experimental.reconstruction.recipes.audit_hoii \
  --run-root runs/hoii --output runs/hoii/audit
```

The last command is specifically a Holmberg II diagnostic. It expects
`predictions/` and `results_cached/ho_ii/` under the run root. Its panel selection
filters a combined manifest to Holmberg II. Shells with no covered cuts are
reported in `unobserved_catalog_ids` rather than causing the audit to stop. It
uses catalog truth deliberately for **evaluation-only inspection**, never to
generate reconstruction input. A selected PV image cannot confirm a physical
shell by itself. The generator accepts `ddo53`, `ho_ii`, `ngc_3184`, and
`ngc_7793`; those are the original CNN test galaxies, not a tuning set.

### NGC 3184 and NGC 7793

```sh
python -m hishells_pv.experimental.reconstruction.recipes.generate_samples \
  --galaxies ngc_3184 ngc_7793 --output runs/additional/data
python hishells_pv/experimental/reconstruction/cache_real_predictions.py \
  --data-root runs/additional/data \
  --model artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras \
  --output runs/additional/predictions
python -m hishells_pv.experimental.reconstruction.recipes.cached_schedule \
  --cache runs/additional/predictions --output runs/additional/results
```

The recipe uses the recorded seed and fixed 256-center/eight-angle budget; it
does not cover every 0.09-kpc grid point. Check `covered_by_two_cuts` rather than
assuming the same cut budget observes the same fraction of every galaxy.

The reference (slower) evaluator remains available:

```sh
python -m hishells_pv.experimental.reconstruction.real_data_test \
  --cache runs/hoii/predictions --output runs/hoii/results_reference
```

The cached runner substitutes only the scheduler inside its own process. It
does not modify the production module or any file. Tests compare exact grouping
to the reference, including tie ordering and same-cut restrictions. It retains
the reference algorithm's known scientific weaknesses.

### Outputs and portability

Each completed evaluation writes a top-level `summary.json` and per-galaxy:

- `metrics.json`, `matches.json`: supported one-to-one catalog correspondences.
- `deterministic_output.json`: candidate objects and memberships.
- `evidence.json`: numerical PV input before catalog joining.
- `catalog_truth.json`, coverage and CNN-contact files: **evaluation-only**.
- `expansion_diagnostics.json`: diagnostic fits, not an acceptance filter.
- `llm_request.json`: complete numerical input/prompt/schema; potentially large.

Cut and prediction manifests contain absolute source paths and input hashes.
They are local provenance records, not portable datasets. Regenerate on another
machine, or deliberately rebase paths and verify hashes before reusing a cache;
do not assume copying a `runs/` folder alone makes it runnable elsewhere.

## Test the LLM contract manually

The ready-to-paste file is
[`reconstruction/examples/real_pv_v2_request.json`](reconstruction/examples/real_pv_v2_request.json).
It contains `instructions`, `output_schema`, and `input` for eight real DDO 53
detections. Give that whole object to a fresh reasoning session and request only
schema-conforming JSON. This is an illustrative neighborhood, not a performance
benchmark. The fixed prompt reduces instruction-bearing fields; it is not a
guarantee against all prompt-injection or memorization effects.

Validate a saved response against the exact input sent:

```sh
python - <<'PY'
import json
from pathlib import Path
from hishells_pv.experimental.reconstruction.pv_reasoning import validate_pv_output

request = json.loads(Path('hishells_pv/experimental/reconstruction/examples/real_pv_v2_request.json').read_text())
response = json.loads(Path('response.json').read_text())
validate_pv_output(response, request['input'])
print('Response conforms to the contract; this does not establish accuracy.')
PY
```

For a small packet from another completed run:

```sh
python -m hishells_pv.experimental.reconstruction.export_pv_packet \
  --evidence runs/hoii/results_cached/ho_ii/evidence.json \
  --output runs/hoii/llm_packet.json
```

V2 dictionaries in `pv_reasoning.py` are canonical. Update the exported schema
JSON and tests together if the contract changes. Retain v1 for historical
reproduction. Do not use the deterministic candidate assignments as hidden
instructions to the LLM when comparing the two approaches.

## Results and the next work

| Galaxy | Catalog matches | Candidates | Catalog precision |
| --- | ---: | ---: | ---: |
| DDO 53 | 2/3 | 35 | 5.71% |
| Holmberg II | 27/40 | 488 | 5.53% |
| NGC 3184 | 12/40 | 412 | 2.91% |
| NGC 7793 | 17/27 | 538 | 3.16% |

These are provisional catalog matches, not confirmed physical reconstructions.
Unmatched does not automatically mean spurious; catalog incompleteness and
duplicate candidates complicate precision. Coverage also differs substantially.
The baseline is poor, and passing tests must not be presented as validation of
the scientific method.

The small, path-free measured-results snapshot is
[`baseline_2026-09-14.json`](reconstruction/benchmarks/baseline_2026-09-14.json).
Read [`MULTIGALAXY_AUDIT.md`](reconstruction/MULTIGALAXY_AUDIT.md) for coverage,
type-stratified results, failure inspection, runtime, and limitations;
[`REAL_DATA_REPORT.md`](reconstruction/REAL_DATA_REPORT.md) records earlier runs.
Older design/planning documents are historical; they are not proof that all
planned work was implemented.

Next: geometry-first footprint/size fitting, evidence-aware consolidation,
independent-cut confirmation, then **optional** expansion evidence. Benchmark
each change separately. The audit report spells out this proposed comparison;
it has not been implemented. Use development galaxies for tuning, preserve
whole-galaxy splits, and never mix neighboring cuts of one shell across folds.
The four historical test galaxies have already been inspected and should not
be described as a newly sealed publication holdout.

Keep work under `experimental/` and its tests until explicitly promoted. Do not
wire it into production aggregation, train the 3D scaffold, implement a provider
API, or silently replace baseline scores as part of a reconstruction change.
