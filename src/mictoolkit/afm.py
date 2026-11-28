"""Adapter and offline scoring for the local DTMicroscope AFM."""

from contextlib import redirect_stdout
import csv
from pathlib import Path
import sys

import numpy as np

from .gp import gp_uncertainty
from .io import load
from .loop import Region, SELECTORS, acquire, nearest
from .validate import errors


AFM_SELECTORS = {**SELECTORS, "gp": gp_uncertainty}


class AFMExperiment:
    def __init__(self, path, channel):
        from DTMicroscope.base.afm import AFM_Microscope
        from sidpy import Dataset, Dimension

        loaded = load(path, channel=channel)
        if (loaded.data.ndim != 2 or loaded.data.dtype.kind not in "buif"
                or not np.isfinite(loaded.data).all()):
            raise ValueError("The AFM experiment needs a finite real 2D image")
        if [axis["name"].lower() for axis in loaded.axes] != ["x", "y"]:
            raise ValueError("The AFM adapter requires valid x, y dimension scales")
        for axis in loaded.axes:
            values = axis["values"]
            if not axis["unit"] or not np.isfinite(values).all() or len(np.unique(values)) != len(values):
                raise ValueError("AFM coordinates require units and finite, unique values")
        self.reference = loaded.data
        self.unit = loaded.unit
        self.quantity = loaded.quantity
        self.region = Region(self.reference.shape)
        self.pixels = self.region.points()
        # Supply a single channel so instrument coordinates always belong to it.
        dataset = Dataset.from_array(self.reference, name=loaded.quantity or "image",
                                     datatype="IMAGE", units=loaded.unit or "generic")
        for index, axis in enumerate(loaded.axes):
            dataset.set_dimension(index, Dimension(axis["values"], name=axis["name"].lower(),
                                                   units=axis["unit"], dimension_type="spatial"))
        self.microscope = AFM_Microscope()
        self.microscope.data_dict = {"signal": dataset}
        with redirect_stdout(sys.stderr):
            self.microscope.setup_microscope()

    def measure(self, point):
        x_index, y_index = self.region.check(point)
        xy = (self.microscope.x_coords[x_index], self.microscope.y_coords[y_index])
        # The API accepts a two-endpoint path; coincident endpoints give one pixel.
        return self.microscope.scan_arbitrary_path([xy, xy], channels=["signal"]).item()

    def score(self, observations):
        estimate = nearest(self.pixels, observations).reshape(self.region.shape)
        result = errors(self.reference, estimate, self.unit, bootstrap=0)
        return {key: result[key] for key in ("unit", "n", "mae", "rmse")}


def afm_curves(experiment, budget, *, policies=("random", "grid", "uncertainty"),
               seed=0, bounds=None, target_rmse=None, log_dir=None):
    region = Region(experiment.region.shape, bounds)
    rows, results = [], []
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    for name in policies:
        arguments = (region, experiment.measure, AFM_SELECTORS[name], budget)
        options = {"seed": seed, "score": experiment.score, "target_rmse": target_rmse}
        if log_dir is None:
            run = acquire(*arguments, **options)
        else:
            log_path = Path(log_dir) / f"{name}.jsonl"
            with log_path.open("x", encoding="utf-8") as stream:
                run = acquire(*arguments, **options, log=stream)
        rows.extend({"policy": name, "seed": seed, **row} for row in run.rows)
        final = run.rows[-1] if run.rows else {}
        results.append({"policy": name, "measurements": len(run.observations), "reason": run.reason,
                        "rmse": final.get("rmse"), "unit": experiment.unit})
    return rows, results


def benchmark(experiment, budget, target_rmse, seeds):
    """Compare first threshold crossing with a common nearest-neighbor reconstruction."""
    table = []
    for seed in seeds:
        _, results = afm_curves(experiment, budget, policies=("random", "grid", "gp"),
                                 seed=seed, target_rmse=target_rmse)
        hits = {row["policy"]: row["measurements"] if row["reason"] == "target_reached" else None
                for row in results}
        delta = {policy: hits[policy] - hits["gp"]
                 if hits[policy] is not None and hits["gp"] is not None else None
                 for policy in ("random", "grid")}
        table.append({"seed": seed, "first_hit": hits, "gp_savings": delta, "runs": results})
    return {"quantity": experiment.quantity, "unit": experiment.unit, "target_rmse": target_rmse,
            "point_budget": budget.limit, "table": table}


def save_curves(rows, csv_path, png_path, *, name, unit):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fields = ["policy", "seed", "measurements", "row", "column", "dose", "time", "n", "mae",
              "rmse", "unit"]
    with Path(csv_path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            r, c = row["point"]
            writer.writerow({key: row.get(key) for key in fields} | {"row": r, "column": c})
    figure = Figure(figsize=(8.3, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    display_scale, display_unit = (1e9, "nm") if unit == "m" else (1, unit or "unknown unit")
    for policy, seed in dict.fromkeys((row["policy"], row["seed"]) for row in rows):
        series = [row for row in rows if row["policy"] == policy and row["seed"] == seed]
        label = {"uncertainty": "Max nearest-distance"}.get(policy, policy)
        axes.plot([row["measurements"] for row in series],
                  [row["rmse"] * display_scale for row in series], label=label, linewidth=1.8)
    axes.set(xlabel="Measurements", ylabel=f"Full-image RMSE ({display_unit})",
             title=f"AFM sparse acquisition | {name}")
    axes.grid(alpha=0.25)
    if rows:
        axes.legend()
    figure.savefig(png_path, dpi=160)
