# `pipeline`

Contains the dataset-generation pipeline behind the `generate` command.

`generate.py` reads the galaxy configs in `training_data/configs/`, loads the THINGS cubes, builds standardized PV cuts, paints labels, writes train/validation/test/stress manifests, and emits the training YAML consumed by `train`.
