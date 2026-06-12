# `hishells_pv`

This is the report-facing Python package. Each folder corresponds to one stage of the PV-shell detector: catalog loading, PV construction, dataset loading, model definition, training, and inference.

The installed command drivers and the `hishells-pv` dispatcher both call into this package.

## Stage Map

- `catalog/`: Bagetakos table parsing and conversion from sky/catalog quantities into pixel-space shell records.
- `pv/`: PV cut construction, fixed physical-window standardization, and mask painting.
- `data/`: dataset readers and normalization for PyTorch and the retained TensorFlow path.
- `models/`: PyTorch `UNetPV`, `BCETverskyLoss`, and evaluation metrics.
- `train/`: PyTorch training for the reported detector, plus the TensorFlow cross-check trainer.
- `infer/`: inference, threshold calibration, connected components, post-processing, and sky aggregation.
- `pipeline/`: dataset generation used by the `generate` command.
- `utils/`: shared config, FITS/WCS, YAML, and JSON helpers.
