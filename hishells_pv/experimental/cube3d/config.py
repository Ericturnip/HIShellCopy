"""Physical and tensor contract for the future 3D cube benchmark."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CubePatchSpec:
    """Default `(V,Y,X)` patch sampled in galaxy-centric physical units."""

    array_shape_vyx: tuple[int, int, int] = (64, 64, 64)
    spatial_size_kpc: tuple[float, float] = (3.2, 3.2)
    velocity_size_kms: float = 160.0
    input_channels: tuple[str, str] = ("standardized_intensity", "validity_mask")

    def __post_init__(self) -> None:
        if len(self.array_shape_vyx) != 3 or any(value <= 0 for value in self.array_shape_vyx):
            raise ValueError("array_shape_vyx must contain three positive dimensions")
        if len(self.spatial_size_kpc) != 2 or any(value <= 0 for value in self.spatial_size_kpc):
            raise ValueError("spatial_size_kpc must contain two positive dimensions")
        if self.velocity_size_kms <= 0:
            raise ValueError("velocity_size_kms must be positive")

    @property
    def spatial_voxel_kpc(self) -> float:
        y_size, x_size = self.spatial_size_kpc
        _, y_voxels, x_voxels = self.array_shape_vyx
        y_sampling = y_size / y_voxels
        x_sampling = x_size / x_voxels
        if abs(y_sampling - x_sampling) > 1e-12:
            raise ValueError("the baseline requires square spatial voxels")
        return x_sampling

    @property
    def velocity_channel_kms(self) -> float:
        return self.velocity_size_kms / self.array_shape_vyx[0]

    def validate_for_depth(self, depth: int) -> None:
        if depth < 1:
            raise ValueError("depth must be positive")
        divisor = 2**depth
        if any(size % divisor for size in self.array_shape_vyx):
            raise ValueError(f"every patch dimension must be divisible by 2**depth ({divisor})")

    def input_memory_mib(self, *, batch_size: int = 1, bytes_per_value: int = 4) -> float:
        """Return input-tensor memory only; activations are model/runtime dependent."""

        if batch_size <= 0 or bytes_per_value <= 0:
            raise ValueError("batch_size and bytes_per_value must be positive")
        values = batch_size * len(self.input_channels)
        for size in self.array_shape_vyx:
            values *= size
        return values * bytes_per_value / (1024.0**2)


__all__ = ["CubePatchSpec"]
