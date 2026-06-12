# `tests`

Data-free checks for the public pipeline.

The tests cover Bagetakos catalog parsing, PyTorch dataset loading and z-score normalization, the `UNetPV` forward pass, `BCETverskyLoss`, and a synthetic end-to-end training step. They are meant to catch packaging and API breakage without requiring the THINGS FITS cubes.

