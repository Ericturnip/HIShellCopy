"""Ideal spherical expansion feasibility test, separate from reconstruction.

Fits point samples of shell walls, NOT filled CNN masks. This is an algebraic
least-squares diagnostic, not a production robust fit or a real-data benchmark.
One cut is withheld. Within-cut velocity shuffling preserves the spatial and
velocity marginals, extents, and centers while destroying the PV curve.
"""

from __future__ import annotations

import json

import numpy as np


def fit_surface(points: np.ndarray) -> dict:
    """Fit (x-x0)^2+(y-y0)^2 + a*(v-v0)^2 = R^2, with a=(R/u)^2.

    Centering velocities improves conditioning. Coefficient of x^2+y^2 is
    fixed to one; a nonpositive spectral coefficient is not a physical fit.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6 or not np.isfinite(points).all():
        raise ValueError("need at least six finite (x,y,v) points")
    origin = points.mean(axis=0)
    x, y, v = (points-origin).T
    design = np.column_stack((v*v, x, y, v, np.ones(len(v))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, -(x*x+y*y), rcond=None)
    if rank < 5:
        raise ValueError("insufficient independent geometry")
    a, b, c, d, e = coefficients
    if a <= 0:
        raise ValueError("no physical positive expansion solution")
    center = np.array([-b/2, -c/2, -d/(2*a)])
    radius2 = center[0]**2+center[1]**2+a*center[2]**2-e
    if radius2 <= 0:
        raise ValueError("nonpositive fitted radius")
    return {"center": (center+origin).tolist(), "radius_kpc": float(np.sqrt(radius2)),
            "expansion_kms": float(np.sqrt(radius2/a))}


def surface_residual(points: np.ndarray, model: dict) -> float:
    shifted = np.asarray(points)-np.asarray(model["center"])
    q = (shifted[:, 0]**2+shifted[:, 1]**2)/model["radius_kpc"]**2
    q += shifted[:, 2]**2/model["expansion_kms"]**2
    return float(np.median(np.abs(q-1)))


def simulated_cuts(seed: int, *, shuffle_velocity=False) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    cuts = []
    radius, speed = .6, 12.
    for angle, offset in ((0., -.18), (45., .06), (90., .24), (135., -.12)):
        theta = np.radians(angle)
        half_chord = np.sqrt(radius**2-offset**2)
        s = np.linspace(-.95*half_chord, .95*half_chord, 40)
        xy = s[:, None]*[np.cos(theta), np.sin(theta)]
        xy += offset*np.array([-np.sin(theta), np.cos(theta)]) + [.1, -.2]
        dv = speed*np.sqrt(1-(s*s+offset*offset)/radius**2)
        xy = np.concatenate((xy, xy))
        xy += rng.normal(0., .005, xy.shape)
        velocity = np.concatenate((100.+dv, 100.-dv)) + rng.normal(0., .3, 80)
        cuts.append(np.column_stack((xy, velocity)))
    if shuffle_velocity:
        # A separate stream leaves measurement noise identical between conditions.
        shuffle_rng = np.random.default_rng(seed+100000)
        for cut in cuts:
            cut[:, 2] = shuffle_rng.permutation(cut[:, 2])
    return cuts


def run_diagnostic(repetitions=100) -> dict:
    result = {"scope": "ideal shell-wall samples; three fit cuts and one unseen cut",
              "truth": {"radius_kpc": .6, "expansion_kms": 12., "center": [.1, -.2, 100.]},
              "noise": {"position_sigma_kpc": .005, "velocity_sigma_kms": .3},
              "seeds": [0, repetitions-1], "conditions": {}}
    for name, shuffle in (("uniform_expansion", False), ("velocity_scrambled", True)):
        residuals, radius_errors, speed_errors = [], [], []
        invalid = 0
        for seed in range(repetitions):
            cuts = simulated_cuts(seed, shuffle_velocity=shuffle)
            try:
                model = fit_surface(np.concatenate(cuts[:3]))
            except ValueError:
                invalid += 1
                continue
            residuals.append(surface_residual(cuts[3], model))
            radius_errors.append(abs(model["radius_kpc"]/.6-1))
            speed_errors.append(abs(model["expansion_kms"]/12.-1))
        result["conditions"][name] = {
            "runs": repetitions, "invalid_fits": invalid,
            "median_heldout_residual": float(np.median(residuals)) if residuals else None,
            "heldout_residual_below_0p1": sum(r < .1 for r in residuals),
            "median_radius_relative_error": float(np.median(radius_errors)) if radius_errors else None,
            "median_expansion_relative_error": float(np.median(speed_errors)) if speed_errors else None,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(run_diagnostic(), indent=2, allow_nan=False))
