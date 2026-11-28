"""Sparse spectral acquisition and empirical component maps for an NSID cube."""

from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from .io import _local_storage, _nsid_axes, _nsid_channels, _text
from .loop import Region, acquire


def _coefficients(spectra, basis):
    design = np.ascontiguousarray(basis.T)
    return np.array([nnls(design, spectrum)[0] for spectrum in spectra])


def _interpolate(region, observations, weights):
    indices = np.asarray(list(observations))
    distances, neighbors = cKDTree(indices).query(region.points(), k=min(4, len(indices)))
    distances = distances.reshape(region.capacity, -1)
    neighbors = neighbors.reshape(region.capacity, -1)
    exact = distances[:, :1] == 0
    kernel = np.where(exact, distances == 0, 1 / np.maximum(distances, 1e-12) ** 2)
    kernel /= kernel.sum(axis=1, keepdims=True)
    maps = np.einsum("nk,nkj->nj", kernel, weights[neighbors])
    return maps.reshape((*region.shape, weights.shape[1]))


def _evaluate(cube, maps, basis, measured):
    # This offline pass runs after the basis and maps are fixed.
    component_squares = np.zeros(maps.shape[-1])
    spectral_squares, values, held_out = 0.0, 0, 0
    mask = np.ones(cube.shape[:2], dtype=bool)
    for point in measured:
        mask[point] = False
    for row, keep in enumerate(mask):
        if not keep.any():
            continue
        spectra = np.maximum(cube[row, :, :][keep], 0)
        reference = _coefficients(spectra, basis)
        estimate = maps[row, keep]
        component_squares += np.square(estimate - reference).sum(axis=0)
        spectral_squares += float(np.square(estimate @ basis - spectra).sum())
        values += spectra.size
        held_out += len(spectra)
    return {"held_out_pixels": held_out,
            "component_rmse": np.sqrt(component_squares / held_out).tolist(),
            "clipped_spectral_rmse": float(np.sqrt(spectral_squares / values))}


def sparse_components(path, budget, selector, *, components=3, seed=0, channel=None,
                      evaluate=False, log=None):
    """Acquire single-pixel spectra, learn an NMF basis, and interpolate coefficient maps.

    Returns a summary and arrays for `maps` (axis0, axis1, component), `basis`
    (component, energy), `energy`, spatial coordinates, and sampled `points`.
    """
    from sklearn.decomposition import NMF

    if type(components) is not int or components < 1:
        raise ValueError("components must be a positive integer")
    with h5py.File(Path(path), "r") as handle:
        choices = [item for item in _nsid_channels(handle)
                   if _text(item.attrs.get("data_type")) == "SPECTRAL_IMAGE"
                   and (channel is None or channel == item.name)]
        if len(choices) != 1:
            raise ValueError("Choose the path of a single NSID spectral image")
        cube = choices[0]
        _local_storage(cube)
        if cube.ndim != 3 or cube.dtype.kind not in "buif":
            raise ValueError("Expected a real (spatial, spatial, spectral) array")
        warnings = []
        axes, attrs = _nsid_axes(cube, warnings)
        kinds = [(tr.get("dimension_type") or "").lower() for tr in attrs]
        if kinds != ["spatial", "spatial", "spectral"]:
            raise ValueError("Expected two spatial axes followed by a spectral axis")
        region = Region(cube.shape[:2])
        limit = min(budget.limit, region.capacity)
        if components > min(limit, cube.shape[-1]):
            raise ValueError("The point budget and spectral length must cover the component count")
        if evaluate and limit >= region.capacity:
            raise ValueError("Offline error evaluation requires unsampled pixels")
        run = acquire(region, lambda point: cube[point + (slice(None),)], selector, budget,
                      seed=seed, log=log)
        measured = np.asarray(list(run.observations.values()))
        clipped = np.maximum(measured, 0)
        if not clipped.any():
            raise ValueError("No positive measured spectral intensity for NMF")
        model = NMF(n_components=components, init="nndsvda", random_state=seed,
                    max_iter=800, tol=1e-4)
        model.fit(clipped)
        basis = model.components_
        totals = basis.sum(axis=1)
        if np.any(totals == 0):
            raise ValueError("NMF produced an empty component")
        basis = basis / totals[:, None]
        weights = _coefficients(clipped, basis)
        maps = _interpolate(region, run.observations, weights)
        info = {"channel": cube.name, "cube_shape": list(cube.shape), "signal_unit": _text(cube.attrs["units"]),
                "energy_unit": axes[-1]["unit"], "map_shape": list(maps.shape), "seed": seed,
                "measurements": len(run.observations), "total_pixels": region.capacity, "reason": run.reason,
                "negative_measured_fraction": float(np.mean(measured < 0)),
                "nmf_iterations": int(model.n_iter_), "nmf_max_iterations": model.max_iter,
                "warnings": warnings}
        if evaluate:
            info["offline_evaluation"] = _evaluate(cube, maps, basis, run.observations)
        arrays = {"maps": maps, "basis": basis, "energy": axes[-1]["values"],
                  "axis0": axes[0]["values"], "axis1": axes[1]["values"],
                  "points": np.asarray(list(run.observations))}
        return info, arrays
