# HIShells-PV

This repository contains the code used in the report *Automating H I Shell Detection*. The detector works on position-velocity (PV) slices from THINGS H I cubes: it builds standardized PV cuts, paints catalog-based shell masks, trains a high-recall U-Net, and converts model probabilities into shell-candidate products.

All implementation code lives in the `hishells_pv` package, including the command-line drivers named in the report.

## Repository Layout

```text
hishells_pv/
  catalog/      Bagetakos table loading
  pv/           PV cuts, standardization, and labels
  data/         PyTorch and TensorFlow dataset loaders
  models/       UNetPV, BCETverskyLoss, and metrics
  train/        PyTorch training and TensorFlow cross-check training
  infer/        inference, calibration, components, post-processing, aggregation
  pipeline/     dataset generation behind the generate command
  experimental/ isolated reconstruction/LLM contracts and untrained 3D baseline
training_data/  checked-in galaxy configs and manifest
artifacts/      retained TensorFlow/Keras checkpoint and metadata
notebooks/      shell-type selection-effects notebook
tests/          data-free pytest checks
```

The raw THINGS FITS cubes are not included. Put them under `data/raw/` or symlink them there so the paths in `training_data/configs/` resolve.

## Experimental reconstruction research

The next-stage deterministic reconstruction, numerical LLM contract, and compact
untrained 3D U-Net live separately under `hishells_pv/experimental/`. They do not
change the commands below. Start with the [collaborator guide](hishells_pv/experimental/COLLABORATOR_GUIDE.md)
for reproducible experiments, measured limitations, and the remaining work.

## Install

Python 3.11 is the intended version.

```bash
python -m pip install -e ".[dev]"
```

There is also a Conda environment file:

```bash
conda env create -f environment.yml
conda activate hishells
pip install -e .
```

TensorFlow can be picky on Apple Silicon. The PyTorch detector does not need the TensorFlow environment; the retained Keras model and TensorFlow cross-check path do.

## Quick Checks

Load the Bagetakos catalog:

```bash
python - <<'PY'
from hishells_pv.catalog import load_bagetakos_table7

catalog = load_bagetakos_table7("J_AJ_141_23_table7.dat.txt")
print(len(catalog))
print(sorted(catalog["shell_type"].dropna().astype(int).unique()))
PY
```

Expected output: `1046` rows and shell types `[1, 2, 3]`.

Run the tests:

```bash
pytest
```

The suite checks catalog parsing, the U-Net forward pass, the BCE-Tversky loss, dataset loading, and a synthetic end-to-end training step. It does not need proprietary FITS data.

## Commands

After `pip install -e .`, the report-facing drivers are:

```bash
generate
train
infer
calibrate
postprocess
aggregate-all
```

They also share one package dispatcher:

```bash
hishells-pv generate
hishells-pv train
hishells-pv infer
hishells-pv calibrate
hishells-pv postprocess
hishells-pv aggregate-all
```

Without installing entry points, use `python -m hishells_pv.cli <command>`.

## Reproduce The PyTorch Detector

Generate the standardized PV dataset:

```bash
generate \
  --out-root training_data/standardized_5kpc_200kms_clean_physical_baseline \
  --spatial-window-kpc 5.0 \
  --velocity-window-kms 200.0 \
  --target-velocity-bins 96 \
  --target-spatial-pixels 256 \
  --grid-stride-pix 32 \
  --grid-max-per-galaxy 2000 \
  --grid-angle-step-deg 22.5 \
  --stress-galaxies ngc_3031 \
  --force
```

Train the report model:

```bash
train \
  --config training_data/standardized_5kpc_200kms_clean_physical_baseline/train_standardized_high_recall.yaml \
  --run pv_unet_real \
  --device auto
```

That run writes:

```text
runs/pv_unet_real/history_torch.csv
runs/pv_unet_real/best_model.pt
runs/pv_unet_real/high_recall_model.pt
runs/pv_unet_real/final_model.pt
```

Detector-metric figures in the report come from `history_torch.csv`. Vote maps come from `aggregate_*` outputs. Catalog figures come from the notebook listed below.

## Retained Keras Checkpoint

The repository also keeps the TensorFlow/Keras checkpoint used as a cross-check artifact:

```text
artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras
artifacts/model_metadata.json
```

The metadata records the checkpoint hash, model settings, threshold, and condensed validation/test/stress metrics.

Run inference with the retained Keras model after PV arrays have been generated:

```bash
infer \
  --config training_data/standardized_5kpc_200kms_clean_physical_baseline/train_standardized_high_recall.yaml \
  --model artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras \
  --out runs/published_model_inference
```

## Shell-Type Analysis

The selection-effects study lives here:

```text
notebooks/shell_type_selection_effects.ipynb
```

It uses the checked-in Bagetakos tables, so it can be rerun without the FITS cubes. The notebook is the source for the catalog-side figures in the report, including the random-forest Type confusion matrix and the Type 2/Type 3 expansion-velocity comparison.

## Report Trace

The code organization matches the report text:

- `catalog/` loads the I. Bagetakos et al. (2011) tables through `load_bagetakos_table7`.
- `pv/` makes and standardizes PV cuts and paints labels.
- `data/dataset.py` builds the PyTorch dataset and z-score normalization.
- `models/` holds `UNetPV`, `BCETverskyLoss`, and the metrics.
- `train/` runs training.
- `infer/` handles inference, threshold calibration, component extraction, post-processing, and sky aggregation.

Given the THINGS cubes, the Bagetakos catalog tables, and this code, the report results can be regenerated from the public pipeline.
