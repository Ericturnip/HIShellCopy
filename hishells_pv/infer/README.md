# `infer`

Runs the trained detector and turns probability maps into reviewable products.

- `infer_pv.py`: writes probability maps for generated PV cuts.
- `calibrate.py`: evaluates thresholds on a split.
- `components.py`: extracts connected candidate components.
- `postprocess.py`: filters and ranks component outputs.
- `aggregate.py`: aggregates PV evidence back toward sky-plane vote maps.

The report's vote-map figures come from the `aggregate_*` outputs written by this layer.

