# `catalog`

Loads the Bagetakos et al. (2011) shell tables used by the report.

The main public function is `load_bagetakos_table7`, which returns a normalized table with shell identifiers, host galaxy names, shell types, positions, sizes, and expansion velocities where available. `catalog_to_pixel_shells` then converts those catalog rows into pixel-space shells for a specific THINGS cube WCS.

