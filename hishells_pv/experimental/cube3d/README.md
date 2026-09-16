# Compact 3D U-Net scaffold

The future baseline consumes a tensor with axes `(batch, channel, velocity, y,
x)`. Channel zero is standardized HI intensity and channel one is the validity
mask. `CubePatchSpec` defines the default `64 x 64 x 64` volume covering
160 km/s by 3.2 kpc by 3.2 kpc, or 2.5 km/s and 50 pc per voxel.

`CompactUNet3D` defaults to depth three and base width 12. It uses GroupNorm so
batch sizes of one or two remain viable and returns one logit volume with the
same spatial/velocity shape. Apply sigmoid outside the model when probabilities
are required.

This package contains no training, loss, sampling, cube reprojection, catalog
label generation, checkpointing, or CLI integration. Those choices remain for
the later benchmark implementation.
