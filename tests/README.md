# `tests`

Data-free checks for the public pipeline.

The tests cover Bagetakos catalog parsing, PyTorch dataset loading and z-score normalization, the `UNetPV` forward pass, `BCETverskyLoss`, and a synthetic end-to-end training step. They are meant to catch packaging and API breakage without requiring the THINGS FITS cubes.

Experimental tests additionally cover deterministic reconstruction, exact cached-
scheduler equivalence, LLM input/output contracts and exported schemas, numerical
PV evidence, catalog matching, expansion diagnostics, and the untrained compact
3D U-Net. Run `python -m pytest` from the repository root. These tests require no
THINGS cubes, network access, LLM provider, or TensorFlow inference. Passing them
does not establish shell-level scientific accuracy.
