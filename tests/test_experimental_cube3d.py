from __future__ import annotations

import pytest
import torch

from hishells_pv.experimental.cube3d.config import CubePatchSpec
from hishells_pv.experimental.cube3d.model import CompactUNet3D


def test_default_patch_spec_has_requested_physical_sampling() -> None:
    spec = CubePatchSpec()

    assert spec.array_shape_vyx == (64, 64, 64)
    assert spec.spatial_voxel_kpc == pytest.approx(0.05)
    assert spec.velocity_channel_kms == pytest.approx(2.5)
    assert spec.input_channels == ("standardized_intensity", "validity_mask")


def test_patch_spec_rejects_shapes_incompatible_with_unet_depth() -> None:
    spec = CubePatchSpec(array_shape_vyx=(30, 64, 64))

    with pytest.raises(ValueError, match="divisible"):
        spec.validate_for_depth(3)


def test_compact_unet3d_preserves_volume_shape_and_returns_logits() -> None:
    model = CompactUNet3D(in_channels=2, out_channels=1, base_filters=4, depth=2, dropout=0.0)
    volume = torch.randn(1, 2, 16, 32, 32)

    logits = model(volume)

    assert logits.shape == (1, 1, 16, 32, 32)
    assert torch.isfinite(logits).all()
