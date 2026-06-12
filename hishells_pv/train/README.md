# `train`

Training entry points live here.

`torch.py` trains the report-facing PyTorch `UNetPV` detector and writes `history_torch.csv`, `best_model.pt`, `high_recall_model.pt`, and `final_model.pt` into a run directory. `tensorflow.py` is the TensorFlow/Keras training path kept alongside the PyTorch detector for the cross-check artifact.

