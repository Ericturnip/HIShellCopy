# `pv`

Builds the position-velocity examples used by the detector.

This layer samples PV cuts from an H I cube, centers them on a local velocity estimate, standardizes them to a fixed physical window, and paints catalog-derived shell masks onto the standardized PV grid. The report uses this stage to create model inputs with shape `(96, 256)`.

Useful modules:

- `standardized_cuts.py`: fixed-kpc and fixed-km/s PV sampling.
- `label_pv.py`: catalog-shell mask painting.
- `make_pv.py`: older direct PV generation path retained inside the package.

