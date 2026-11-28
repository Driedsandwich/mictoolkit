"""Simulate image degradation and compare same-unit reconstruction errors."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter


@dataclass(frozen=True)
class Degradation:
    gaussian_sigma: float = 0
    poisson_peak: float | None = None
    dose_fraction: float = 1
    drift: tuple[float, float] = (0, 0)
    blur_sigma: float = 0
    row_jitter: float = 0


def _real(data):
    data = np.asarray(data)
    if data.dtype.kind not in "buif":
        raise ValueError("Expected real-valued numeric data")
    return data.astype(float, copy=False)


def degrade(image, effects: Degradation, *, seed=None):
    """Blur, ramp drift, jitter, count noise, then Gaussian noise, with reflected edges.

    Drift is (row, column) displacement in pixels by the final scan row.
    Jitter is the horizontal displacement standard deviation in pixels per row.
    Gaussian noise is in the recorded signal unit. Peak specifies expected counts
    at the input maximum and full exposure, for a nonnegative intensity image.
    """
    image = _real(image)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Degradation requires a nonempty finite 2D image")
    magnitudes = (effects.gaussian_sigma, effects.blur_sigma, effects.row_jitter)
    if not all(np.isfinite(value) and value >= 0 for value in magnitudes):
        raise ValueError("Gaussian, blur and row jitter sigmas must be finite and nonnegative")
    if len(effects.drift) != 2 or not np.isfinite(effects.drift).all():
        raise ValueError("drift must contain two finite pixel displacements")
    if not 0 < effects.dose_fraction <= 1:
        raise ValueError("dose_fraction must be in (0, 1]")
    if effects.poisson_peak is None and effects.dose_fraction != 1:
        raise ValueError("dose_fraction requires a poisson_peak")
    rng = np.random.default_rng(seed)
    output = gaussian_filter(image, effects.blur_sigma) if effects.blur_sigma else image.copy()
    if any(effects.drift) or effects.row_jitter:
        row, col = np.indices(image.shape, dtype=float)
        ramp = row / max(1, image.shape[0] - 1)
        jitter = rng.normal(0, effects.row_jitter, (image.shape[0], 1))
        output = map_coordinates(output, (row - ramp * effects.drift[0],
                                          col - ramp * effects.drift[1] - jitter),
                                 order=1, mode="reflect")
    if effects.poisson_peak is not None:
        counts = effects.poisson_peak * effects.dose_fraction
        if not np.isfinite(counts) or counts <= 0 or np.any(image < 0):
            raise ValueError("Poisson model requires positive finite counts and nonnegative intensities")
        scale = float(image.max())
        if scale:
            rate = np.clip(output / scale, 0, 1) * counts
            output = (rng.poisson(rate) / counts) * scale
    if effects.gaussian_sigma:
        output += rng.normal(0, effects.gaussian_sigma, output.shape)
    return output


def _block_totals(errors, block_size):
    if errors.ndim != 2 or block_size == 1:
        finite = errors[np.isfinite(errors)]
        return np.abs(finite), finite ** 2, np.ones(finite.size, dtype=int)
    starts = [np.arange(0, n, block_size) for n in errors.shape]
    finite = np.isfinite(errors)
    values = np.where(finite, errors, 0)

    def sum_blocks(array):
        return np.add.reduceat(np.add.reduceat(array, starts[0], axis=0), starts[1], axis=1)

    count = sum_blocks(finite)
    keep = count > 0
    return sum_blocks(np.abs(values))[keep], sum_blocks(values ** 2)[keep], count[keep]


def errors(reference, estimate, unit, *, bootstrap=500, block_size=8, seed=0):
    """Compute paired finite-pixel errors and percentile block-bootstrap intervals.

    Two-dimensional data use nonoverlapping square blocks (edge blocks kept).
    Other dimensions use independent entries. Set bootstrap=0 to omit intervals.
    """
    reference, estimate = _real(reference), _real(estimate)
    if reference.shape != estimate.shape:
        raise ValueError("Reference and estimate must have identical shapes")
    if type(bootstrap) is not int or bootstrap < 0 or type(block_size) is not int or block_size < 1:
        raise ValueError("bootstrap must be a nonnegative integer and block_size a positive integer")
    paired = np.isfinite(reference) & np.isfinite(estimate)
    residual = np.full(reference.shape, np.nan)
    with np.errstate(over="ignore"):
        np.subtract(estimate, reference, where=paired, out=residual)
    if not paired.any() or not np.isfinite(residual[paired]).all():
        raise ValueError("No finite paired pixels or residual exceeds float range")
    # Normalize before squaring for very small or large physical units.
    scale = float(np.max(np.abs(residual[paired])))
    absolute, squared, count = _block_totals(residual / (scale or 1), block_size)
    n = int(count.sum())
    result = {"unit": unit, "n": n, "mae": scale * float(absolute.sum() / n),
              "rmse": scale * float(np.sqrt(squared.sum() / n)),
              "mae_ci95": None, "rmse_ci95": None, "bootstrap_blocks": len(count)}
    if bootstrap and len(count) > 1:
        rng = np.random.default_rng(seed)
        replicates = np.empty((bootstrap, 2))
        for index in range(bootstrap):
            draws = rng.integers(len(count), size=len(count))
            total = count[draws].sum()
            replicates[index] = absolute[draws].sum() / total, np.sqrt(squared[draws].sum() / total)
        intervals = (scale * np.quantile(replicates, (0.025, 0.975), axis=0)).T.tolist()
        result["mae_ci95"], result["rmse_ci95"] = intervals
    return result


def compare(reference, observed, unit, *, method=None, bootstrap=500, block_size=8, seed=0):
    """Return rows for identity, 3×3 median, and an optional callable on a copy."""
    observed = _real(observed)
    if observed.ndim != 2 or not np.isfinite(observed).all():
        raise ValueError("Baseline comparison requires a finite 2D observation")
    estimates = [("identity", observed), ("median_3x3", median_filter(observed, size=3))]
    if method is not None:
        estimate = _real(method(observed.copy()))
        if estimate.shape != np.shape(reference):
            raise ValueError("Custom method must preserve the image shape")
        if not np.all(np.isfinite(estimate[np.isfinite(reference)])):
            raise ValueError("Custom method must predict every finite reference pixel")
        estimates.append(("custom", estimate))
    return [{"method": name, **errors(reference, estimate, unit, bootstrap=bootstrap,
                                      block_size=block_size, seed=seed)}
            for name, estimate in estimates]


def validate(image, unit, effects: Degradation, *, seed=0, bootstrap=500, block_size=8):
    """Degrade a reference and return baseline comparison rows."""
    observed = degrade(image, effects, seed=seed)
    return compare(image, observed, unit, bootstrap=bootstrap, block_size=block_size, seed=seed)
