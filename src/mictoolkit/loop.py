"""Budgeted acquisition on a discrete 2D grid, independent of the instrument."""

from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import math
import operator
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, TypeAlias

import numpy as np
from scipy.spatial import cKDTree


Point: TypeAlias = tuple[int, int]
Value: TypeAlias = float | tuple[float, ...]


@dataclass(frozen=True)
class Region:
    shape: tuple[int, int]
    bounds: tuple[int, int, int, int] | None = None

    def __post_init__(self):
        if len(self.shape) != 2 or any(type(n) is not int or n < 1 for n in self.shape):
            raise ValueError("shape must contain two positive integers")
        object.__setattr__(self, "shape", tuple(self.shape))
        h, w = self.shape
        bounds = self.bounds if self.bounds is not None else (0, h, 0, w)
        if len(bounds) != 4 or any(type(n) is not int for n in bounds):
            raise ValueError("bounds must contain four integers")
        r0, r1, c0, c1 = bounds
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            raise ValueError("bounds must be nonempty and inside shape")
        object.__setattr__(self, "bounds", tuple(bounds))

    @property
    def capacity(self):
        r0, r1, c0, c1 = self.bounds
        return (r1 - r0) * (c1 - c0)

    def points(self):
        r0, r1, c0, c1 = self.bounds
        row, col = np.mgrid[r0:r1, c0:c1]
        return np.column_stack((row.ravel(), col.ravel()))

    def check(self, point):
        try:
            point = tuple(point)
            if any(isinstance(value, (bool, np.bool_)) for value in point):
                raise TypeError("Boolean index")
            row, col = map(operator.index, point)
        except (TypeError, ValueError):
            raise ValueError("selector must return two integer indices") from None
        r0, r1, c0, c1 = self.bounds
        if not (r0 <= row < r1 and c0 <= col < c1):
            raise ValueError(f"Point {(row, col)} is outside the allowed region")
        return row, col

    def available(self, observed):
        points = self.points()
        if not observed:
            return points
        r0, _, c0, c1 = self.bounds
        used = np.asarray(list(observed))
        keep = np.ones(len(points), dtype=bool)
        keep[(used[:, 0] - r0) * (c1 - c0) + used[:, 1] - c0] = False
        return points[keep]


@dataclass(frozen=True)
class Budget:
    max_measurements: int
    max_dose: float | None = None
    max_time: float | None = None
    dose_per_point: float = 0
    time_per_point: float = 0

    def __post_init__(self):
        if type(self.max_measurements) is not int or self.max_measurements < 0:
            raise ValueError("max_measurements must be a nonnegative integer")
        for cost, cap in ((self.dose_per_point, self.max_dose), (self.time_per_point, self.max_time)):
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Per-point costs must be finite and nonnegative")
            if cap is not None and (not math.isfinite(cap) or cap < 0 or cost == 0):
                raise ValueError("A finite cap requires a nonnegative limit and a positive point cost")

    @property
    def limit(self):
        limit = self.max_measurements
        for cap, cost in ((self.max_dose, self.dose_per_point), (self.max_time, self.time_per_point)):
            if cap is not None:
                numerator, denominator = Decimal(str(cap)).as_integer_ratio()
                cost_num, cost_den = Decimal(str(cost)).as_integer_ratio()
                limit = min(limit, (numerator * cost_den) // (denominator * cost_num))
        return limit

    def totals(self, count):
        return {name: float(Decimal(str(cost)) * count) for name, cost in
                (("dose", self.dose_per_point), ("time", self.time_per_point))}


Selector: TypeAlias = Callable[[Region, Mapping[Point, Value], np.random.Generator, int], Point]


def random_point(region, observed, rng, limit):
    points = region.available(observed)
    return tuple(points[rng.integers(len(points))])


def grid_point(region, observed, rng, limit):
    r0, r1, c0, c1 = region.bounds
    h, w = r1 - r0, c1 - c0
    rows = min(h, limit, max(1, math.ceil(math.sqrt(limit * h / w)), math.ceil(limit / w)))
    base, extra = divmod(limit, rows)
    grid_rows = r0 + ((np.arange(rows) + 0.5) * h / rows).astype(int)
    for index, row in enumerate(grid_rows):
        cols = base + (index < extra)
        for col in c0 + ((np.arange(cols) + 0.5) * w / cols).astype(int):
            if (row, col) not in observed:
                return row, col
    return tuple(region.available(observed)[0])


def max_uncertainty(region, observed, rng, limit):
    """Maximize distance to the nearest observation as a coverage uncertainty proxy."""
    if not observed:
        return random_point(region, observed, rng, limit)
    points = region.available(observed)
    distances, _ = cKDTree(list(observed)).query(points)
    ties = np.flatnonzero(distances == distances.max())
    return tuple(points[rng.choice(ties)])


SELECTORS: dict[str, Selector] = {"random": random_point, "grid": grid_point,
                                   "uncertainty": max_uncertainty}


def _value(value):
    raw = np.asarray(value)
    if raw.dtype.kind not in "buif" or raw.ndim > 1 or not raw.size:
        raise ValueError("A measurement must be a finite real scalar or nonempty vector")
    payload = raw.astype(float, copy=False)
    if not np.isfinite(payload).all():
        raise ValueError("A measurement must be finite")
    return float(payload) if payload.ndim == 0 else tuple(payload.tolist())


def _stop(region, budget, count):
    if count >= budget.limit:
        return "budget_exhausted"
    if count >= region.capacity:
        return "region_exhausted"
    return None


def _pick(region, selector, observed, rng, limit):
    point = region.check(selector(region, MappingProxyType(observed), rng, min(limit, region.capacity)))
    if point in observed:
        raise ValueError(f"Repeat measurement rejected at {point}")
    return point


def propose(region, budget, selector, observed, *, seed=0):
    """Check externally supplied observations and propose one point without measuring it."""
    checked = {region.check(point): _value(value) for point, value in observed.items()}
    stop = _stop(region, budget, len(checked))
    if stop:
        return {"point": None, "reason": stop}
    rng = np.random.default_rng(seed)
    return {"point": _pick(region, selector, checked, rng, budget.limit), "reason": None}


@dataclass
class Run:
    observations: dict[Point, Value]
    rows: list[dict]
    reason: str


def acquire(region, measure, selector, budget, *, score=None, target_rmse=None, seed=0, log=None):
    """Select, measure, record, score, and stop. Costs are scheduled, not wall-clock time.

    The optional scorer gets observations only and returns a mapping including
    `rmse` for threshold stopping. Logs use a caller-owned text stream.
    """
    if target_rmse is not None and (score is None or not math.isfinite(target_rmse) or target_rmse < 0):
        raise ValueError("target_rmse requires a scorer and a finite nonnegative threshold")

    def emit(event, **payload):
        if log is not None:
            log.write(json.dumps({"event": event, **payload}, allow_nan=False) + "\n")
            log.flush()

    seen, rows = {}, []
    rng = np.random.default_rng(seed)
    stop = _stop(region, budget, 0)
    emit("start", shape=region.shape, bounds=region.bounds, budget=asdict(budget),
         seed=seed, target_rmse=target_rmse)
    while stop is None:
        point = _pick(region, selector, seen, rng, budget.limit)
        value = _value(measure(point))
        seen[point] = value
        count = len(seen)
        totals = budget.totals(count)
        emit("measurement", measurements=count, point=point, value=value, **totals)
        metrics = score(MappingProxyType(seen)) if score is not None else {}
        row = {**metrics, "measurements": count, "point": point, **totals}
        rows.append(row)
        emit("score", row=row)
        rmse = metrics.get("rmse")
        if target_rmse is not None and (rmse is None or not math.isfinite(rmse) or rmse < 0):
            raise ValueError("The scorer must return finite nonnegative RMSE")
        stop = ("target_reached" if target_rmse is not None and rmse <= target_rmse
                else _stop(region, budget, count))
    emit("stop", reason=stop, measurements=len(seen))
    return Run(seen, rows, stop)


def replay(path):
    """Read an acquisition JSONL, checking point ordering, bounds, and budget."""
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("Each log line must contain an object")
            records.append(record)
    if not records or records[0].get("event") != "start":
        raise ValueError("Missing acquisition start")
    start = records[0]
    region = Region(tuple(start["shape"]), tuple(start["bounds"]))
    budget = Budget(**start["budget"])
    points, measurements, rows = set(), [], []
    reason = "incomplete"
    target = start.get("target_rmse")
    expected_stop = _stop(region, budget, 0)
    for record in records[1:]:
        event = record.get("event")
        if reason != "incomplete":
            raise ValueError("Unexpected record after stop")
        if event == "measurement" and len(rows) == len(measurements) and expected_stop is None:
            point = region.check(record["point"])
            count = len(measurements) + 1
            if point in points or record["measurements"] != count:
                raise ValueError("Duplicate or out-of-order measurement")
            if any(record.get(key) != value for key, value in budget.totals(count).items()):
                raise ValueError("Incorrect logged measurement costs")
            _value(record["value"])
            points.add(point)
            measurements.append(record)
        elif event == "score" and len(rows) + 1 == len(measurements):
            row = record["row"]
            last = measurements[-1]
            if any(row.get(key) != last[key] for key in ("measurements", "point", "dose", "time")):
                raise ValueError("Logged score does not match its measurement")
            rows.append(row)
            rmse = row.get("rmse")
            if target is not None and (rmse is None or not math.isfinite(rmse) or rmse < 0):
                raise ValueError("Invalid logged RMSE")
            expected_stop = ("target_reached" if target is not None and rmse <= target
                             else _stop(region, budget, len(measurements)))
        elif event == "stop" and len(rows) == len(measurements):
            if record.get("reason") != expected_stop or expected_stop is None:
                raise ValueError("Unexpected stop reason")
            if record.get("measurements") != len(measurements):
                raise ValueError("Incorrect stop count")
            reason = expected_stop
        else:
            raise ValueError(f"Unexpected acquisition event: {event!r}")
    return {"start": start, "measurements": measurements, "rows": rows, "reason": reason}


def nearest(points, observations):
    """Reconstruct scalar or vector values at query points from their nearest sample."""
    _, indices = cKDTree(list(observations)).query(points)
    return np.asarray(list(observations.values()))[indices]
