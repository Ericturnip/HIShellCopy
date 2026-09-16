# Experimental research modules

This namespace keeps the next-stage benchmarks separate from the current
HIShell PV pipeline. Importing `hishells_pv.experimental` does not register CLI
commands or change inference behavior.

**Collaborator start here:** [setup, runnable recipes, contracts, results, and
remaining work](COLLABORATOR_GUIDE.md). No raw FITS data or prediction caches are
included. The current reconstruction is a poorly performing research baseline,
not a validated physical shell finder. Expansion remains optional evidence.

## Packages

- `reconstruction`: converts already-extracted 2D PV components into physical
  shell candidates. `deterministic.py` is the non-LLM complete-link graph
  baseline. `llm.py`, `schemas/`, `prompts/`, and `examples/` define a provider-
  independent, data-only reasoning boundary.
- `cube3d`: contains the cube-patch physical contract and compact 3D U-Net
  architecture. It intentionally contains no data loader, training loop,
  optimizer, or checkpoint logic yet.

## Real-data adapter and evaluation

`reconstruction/pv_evidence.py` now extracts connected components and numerical
PV profiles from probability maps. `real_data_test.py` maps standardized-cut
metadata through the cube WCS, calls the frozen deterministic baseline, and
then cross-references the catalog. These are manually invoked experiments after
2D inference; the current CLI and aggregation remain unchanged.

Use the v2 reasoning contract in `reconstruction/pv_reasoning.py` for new LLM
experiments. It preserves sampled PV intervals, observing coverage, and channel
sampling. V1 remains available to reproduce the initial centroid-only tests.

See `reconstruction/REAL_DATA_REPORT.md` for the executed real-data experiments.

Catalog truth, target shell IDs, filenames that reveal catalog identity, and
labels must never enter a blind reconstruction payload. They belong only in a
separate evaluation join performed after prediction.
