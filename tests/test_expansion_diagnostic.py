import numpy as np
import pytest

from hishells_pv.experimental.reconstruction.expansion_diagnostic import (
    fit_surface, simulated_cuts, surface_residual,
)


def test_recovers_known_axes_without_being_given_center_or_speed():
    points = np.array([[1, 0, 100], [-1, 0, 100], [0, 1, 100], [0, -1, 100],
                       [0, 0, 110], [0, 0, 90]], dtype=float)
    model = fit_surface(points)
    assert model["center"] == pytest.approx([0., 0., 100.], abs=1e-10)
    assert model["radius_kpc"] == pytest.approx(1.)
    assert model["expansion_kms"] == pytest.approx(10.)
    assert surface_residual(points, model) < 1e-10


def test_scrambling_preserves_per_cut_marginals():
    original = simulated_cuts(7)
    scrambled = simulated_cuts(7, shuffle_velocity=True)
    for a, b in zip(original, scrambled):
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        np.testing.assert_array_equal(np.sort(a[:, 2]), np.sort(b[:, 2]))
        assert not np.array_equal(a[:, 2], b[:, 2])


def test_degenerate_geometry_is_rejected():
    with pytest.raises(ValueError, match="independent geometry"):
        fit_surface(np.ones((10, 3)))
