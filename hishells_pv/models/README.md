# `models`

Defines the PyTorch detector used in the report.

- `unet.py`: `UNetPV`, the 2D U-Net/CNN segmentation model.
- `losses.py`: `BCETverskyLoss`, the recall-leaning segmentation loss.
- `metrics.py`: patch-level and pixel-level metric helpers.

The Keras model/loss files are kept so the retained TensorFlow checkpoint can still be loaded and checked.

