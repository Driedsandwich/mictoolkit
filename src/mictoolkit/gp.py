"""Gaussian-process posterior-uncertainty selection on a microscopy grid."""

import numpy as np

from .loop import random_point


def gp_uncertainty(region, observed, rng, limit):
    """Select the largest posterior standard deviation under a fixed Matérn kernel.

    The first measurement is random. Coordinates are scaled to the allowed
    rectangle and scalar measurements are standardized by the Gaussian process.
    """
    if not observed:
        return random_point(region, observed, rng, limit)
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern

    values = np.asarray(list(observed.values()))
    if values.ndim != 1:
        raise ValueError("GP uncertainty selection requires scalar observations")
    r0, r1, c0, c1 = region.bounds
    origin = np.array([r0, c0])
    span = np.array([max(r1 - r0 - 1, 1), max(c1 - c0 - 1, 1)])
    points = region.available(observed)
    model = GaussianProcessRegressor(kernel=Matern(length_scale=0.15, nu=1.5),
                                     optimizer=None, alpha=1e-6, normalize_y=True)
    model.fit((np.asarray(list(observed)) - origin) / span, values)
    # Chunk candidates so the covariance and triangular-solve arrays stay small.
    uncertainty = np.concatenate([
        model.predict((points[start:start + 8192] - origin) / span, return_std=True)[1]
        for start in range(0, len(points), 8192)
    ])
    ties = np.flatnonzero(np.isclose(uncertainty, uncertainty.max(), rtol=1e-12, atol=0))
    return tuple(points[rng.choice(ties)])
