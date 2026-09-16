# Experimental 2D-to-3D reconstruction

The deterministic algorithm starts from physical detection records. Separate
experimental runners now cache real CNN predictions, extract PV evidence, and
perform catalog evaluation after predictions are fixed. No production CLI is
connected to these experiments.

For installation, data requirements, portable commands and measured results,
see the [collaborator guide](../COLLABORATOR_GUIDE.md). Dense-run scripts now
ship under `recipes/`; they are not production CLI commands. Historical
`runs/...` paths in reports identify local artifacts, not files included in Git.

## Deterministic baseline

```python
from hishells_pv.experimental.reconstruction import reconstruct_shells

result = reconstruct_shells(payload)
```

`payload["detections"]` contains components already back-projected into a shared
sky-plane physical frame. The baseline computes every cross-cut relationship,
applies hard physical gates, then uses complete-link agglomeration. A component
cannot be placed in more than one candidate, and two components from the same
cut cannot be used to support one candidate.

The defaults are deliberately simple starting points, not scientifically tuned
values: 0.60 kpc center separation, 30 km/s velocity separation, 0.45 minimum
extent ratio, 0.55 minimum pair score, and two distinct cuts. Thresholds must be
tuned only on development galaxies.

## LLM boundary (v2 preferred)

`llm.build_reasoning_request(payload)` validates the input and returns a fixed
system prompt plus canonical JSON in separate fields. It performs no network
call. After a reasoning model returns parsed JSON, call
`llm.validate_reasoning_output(output, payload)` before evaluation or storage.

V2 uses `pv_reasoning.build_pv_request(payload)` to produce a self-contained
JSON object with `instructions`, `output_schema`, and `input`. It includes
sampled foreground intervals versus position, beam and channel sampling,
missing-data flags, and uniform-expansion physics. Sky ellipses are no longer
invented from single PV cuts. Multiple components may belong to a shell from
one cut, but they count as one supporting cut. Expansion estimates can be null.

`llm.build_reasoning_request` and its validators dispatch by schema version,
so existing callers can pass a v2 payload. The schema dictionaries in
`pv_reasoning.py` are canonical; `schemas/*_v2.schema.json` are exported copies
for external tools. The complete example request includes its output schema.

The real example `examples/real_pv_v2_request.json` contains eight detections
from eight DDO 53 blind cuts. Selection uses proximity to the highest-scoring
component, not catalog truth; it is illustrative rather than representative.
Its explicit subset flag prevents implying that omitted detections are absent.
V1 examples remain for historical reproduction.

## Real-data entry points

- `cache_real_predictions.py`: run the shipped CNN over existing blind PV cuts;
  writes new cached maps and checkpoint/source provenance, without reading labels.
- `pv_evidence.py`: validity-masked components with per-position velocity runs.
- `real_data_test.py`: WCS adapter, frozen clustering, and one-to-one catalog
  evaluation requiring observing-cut support. Catalog truth stays outside input.
- `export_pv_packet.py`: small self-contained real-data request for a fresh LLM.

All output directories must be new, to avoid mixing predictions across runs.
`REAL_DATA_REPORT.md` records the results and exact reproduction commands.
