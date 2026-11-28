from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

from mictoolkit.io import describe, load
from mictoolkit.loop import Budget, Region, SELECTORS, acquire, replay
from mictoolkit.validate import Degradation, compare, degrade, errors


def test_nsid_channel_selection_and_recorded_axis_units(tmp_path):
    path = tmp_path / "fixture.h5"
    with h5py.File(path, "w") as handle:
        for label, quantity, unit, axis_unit in (("a", "height", "m", "m"), ("b", "phase", "deg", "deg")):
            group = handle.create_group(label)
            ds = group.create_dataset("main", data=np.arange(6).reshape(2, 3))
            ds.attrs.update(quantity=quantity, units=unit, data_type="IMAGE")
            for axis, (name, n) in enumerate(zip(("x", "y"), ds.shape, strict=True)):
                scale = group.create_dataset(name, data=np.arange(n) * 0.1)
                scale.make_scale(name)
                scale.attrs.update(name=name, units=axis_unit, dimension_type="SPATIAL")
                ds.dims[axis].attach_scale(scale)
    assert [item["quantity"] for item in describe(path)["channels"]] == ["height", "phase"]
    assert load(path).quantity == "height"
    data, axes, quantity, unit, meta = load(path, channel="/b/main")
    assert (quantity, unit, data.shape) == ("phase", "deg", (2, 3))
    assert [axis["unit"] for axis in axes] == ["deg", "deg"]
    np.testing.assert_array_equal(axes[1]["values"], [0, 0.1, 0.2])
    assert len(meta["warnings"]) == 2
    with pytest.raises(ValueError, match="0 matches"):
        load(path, channel="absent")


def test_npy_and_cli(tmp_path):
    path = tmp_path / "image.npy"
    np.save(path, np.arange(6).reshape(2, 3))
    data, axes, quantity, unit, meta = load(path)
    assert (quantity, unit) == (None, None)
    assert meta["warnings"]
    assert axes[1]["unit"] is None
    np.testing.assert_array_equal(data, np.arange(6).reshape(2, 3))
    result = subprocess.run([sys.executable, "-m", "mictoolkit", "load", str(path)],
                            cwd=tmp_path, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["finite_count"] == 6
    np.save(path, np.array([object()]))
    with pytest.raises(ValueError, match="pickle"):
        load(path)


def test_metrics_and_baselines():
    ref = np.zeros((4, 4))
    observed = np.ones_like(ref) * 2e-9
    result = errors(ref, observed, "m", bootstrap=40, block_size=2)
    assert result["mae"] == result["rmse"] == 2e-9
    assert result["unit"] == "m"
    assert result["mae_ci95"] == result["rmse_ci95"] == [2e-9, 2e-9]
    rows = compare(ref, observed, "m", method=lambda image: image - 2e-9, bootstrap=0)
    assert [row["method"] for row in rows] == ["identity", "median_3x3", "custom"]
    assert rows[-1]["rmse"] == 0
    with pytest.raises(ValueError, match="identical shapes"):
        errors(ref, observed.ravel(), "m")


def test_degradation_noise_dose_and_geometry():
    image = np.ones((80, 80))
    effects = Degradation(gaussian_sigma=0.01, poisson_peak=100, dose_fraction=0.25)
    np.testing.assert_array_equal(degrade(image, effects, seed=7), degrade(image, effects, seed=7))
    full = degrade(image, Degradation(poisson_peak=100), seed=7)
    reduced = degrade(image, Degradation(poisson_peak=100, dose_fraction=0.25), seed=7)
    assert reduced.std() > full.std()
    impulse = np.zeros((80, 80))
    impulse[60, 40] = 1
    for artifact in (Degradation(drift=(0, 2)), Degradation(blur_sigma=1),
                     Degradation(row_jitter=1)):
        assert not np.array_equal(impulse, degrade(impulse, artifact, seed=7))
    with pytest.raises(ValueError, match="nonnegative"):
        degrade(-image, effects)
    with pytest.raises(ValueError, match="requires"):
        degrade(image, Degradation(dose_fraction=0.25))


@pytest.mark.parametrize("policy", SELECTORS)
def test_loop_budget_bounds_and_replay(tmp_path, policy):
    region = Region((7, 9), (1, 6, 2, 7))
    budget = Budget(10, max_dose=0.3, max_time=4, dose_per_point=0.1, time_per_point=1)
    path = tmp_path / "acquire.jsonl"
    with path.open("w") as log:
        run = acquire(region, sum, SELECTORS[policy], budget, log=log)
    assert run.reason == "budget_exhausted"
    assert len(run.observations) == 3
    assert all(region.check(p) == p for p in run.observations)
    assert run.rows[-1]["dose"] == 0.3
    decoded = replay(path)
    assert decoded["reason"] == run.reason
    assert [tuple(m["point"]) for m in decoded["measurements"]] == list(run.observations)
    tampered = path.read_text().replace('"measurements": 3', '"measurements": 4')
    path.write_text(tampered)
    with pytest.raises(ValueError, match="out-of-order"):
        replay(path)


def test_loop_guards_and_target():
    region = Region((3, 4))
    measured = []

    def measure(point):
        measured.append(point)
        return 1.0

    with pytest.raises(ValueError, match="outside"):
        acquire(region, measure, lambda *_: (-1, 0), Budget(3))
    assert not measured
    with pytest.raises(ValueError, match="Repeat"):
        acquire(region, measure, lambda *_: (0, 0), Budget(3), log=StringIO())
    assert measured == [(0, 0)]
    run = acquire(region, measure, SELECTORS["grid"], Budget(10),
                  score=lambda seen: {"rmse": 1 / len(seen)}, target_rmse=0.5)
    assert run.reason == "target_reached"
    assert len(run.observations) == 2
    time_limited = acquire(region, measure, SELECTORS["grid"],
                           Budget(10, max_time=0.5, time_per_point=1))
    assert time_limited.reason == "budget_exhausted"
    assert not time_limited.observations


def test_bundled_ibw_and_afm():
    location = os.environ.get("MICROTOOLKIT_REPO")
    if not location:
        pytest.skip("Set MICROTOOLKIT_REPO to the local DTMicroscope checkout")
    repo = Path(location)
    wave = load(repo / "notebooks/AFM/temp/scan_0001.ibw")
    assert wave.data.shape == (256, 256, 6)
    assert [a["unit"] for a in wave.axes] == ["m", "m", None]
    assert wave.meta["axis_element_labels"][2][0] == "HeightRetrace"

    from mictoolkit.afm import AFMExperiment

    experiment = AFMExperiment(repo / "data/AFM/PZT_final0001.h5", "HeightRetrace")
    for point in ((1, 12), (12, 1), (255, 255)):
        assert experiment.measure(point) == float(experiment.reference[point])


def test_ibw_extended_units_preserve_axis_slots(monkeypatch, tmp_path):
    from igor2 import binarywave

    wave = {"bin_header": {"dimEUnitsSize": [0, 9, 0, 0]},
            "wave_header": {"bname": b"example", "sfA": [0.5, 2], "sfB": [0, 1],
                            "dimUnits": [b"s", b""], "dataUnits": b"m"},
            "wData": np.ones((3, 2)), "dimension_units": b"angstroms", "data_units": b"meters"}
    monkeypatch.setattr(binarywave, "load", lambda path: {"version": 5, "wave": wave})
    loaded = load(tmp_path / "extended.ibw")
    assert loaded.unit == "meters"
    assert [axis["unit"] for axis in loaded.axes] == ["s", "angstroms"]
    np.testing.assert_array_equal(loaded.axes[1]["values"], [1, 3])
