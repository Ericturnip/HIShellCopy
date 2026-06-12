# `data`

Turns generated PV arrays and label masks into model-ready datasets.

`dataset.py` is the PyTorch path used by the reported detector. It provides `PVPatchDataset` and finite-value z-score normalization. `tensorflow_dataset.py` supports the retained Keras checkpoint and TensorFlow cross-check training path.

