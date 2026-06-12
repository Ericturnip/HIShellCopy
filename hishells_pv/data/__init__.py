"""Dataset helpers for PyTorch and TensorFlow training paths."""

from __future__ import annotations


def __getattr__(name: str):
    if name in {"PVPatchDataset", "normalize", "read_manifest", "zscore_finite"}:
        from . import dataset

        return getattr(dataset, name)
    raise AttributeError(name)


__all__ = ["PVPatchDataset", "normalize", "read_manifest", "zscore_finite"]
