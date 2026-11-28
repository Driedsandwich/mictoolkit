"""Serve local microscope tools via the official MCP SDK and stdio."""

import argparse
from asyncio import Lock
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
import numpy as np
from pydantic import Field

from . import io
from .loop import Budget, Region, SELECTORS, propose, replay as replay_log
from .validate import Degradation, validate as validate_image


PointCount = Annotated[int, Field(ge=0, le=50, strict=True)]
Dose = Annotated[float, Field(ge=0, le=50, allow_inf_nan=False)]
Seconds = Annotated[float, Field(ge=0, le=60, allow_inf_nan=False)]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1, strict=True)]
GridIndex = Annotated[int, Field(ge=0, le=1024, strict=True)]
NonnegativeSigma = Annotated[float, Field(ge=0, le=1e12, allow_inf_nan=False)]
PixelDrift = Annotated[float, Field(ge=-1024, le=1024, allow_inf_nan=False)]
PathInput = Annotated[str, Field(min_length=1, max_length=1024)]
MAX_DATA_BYTES = 128 * 1024**2
MAX_IMAGE_PIXELS = 1024**2
MAX_GRID_PIXELS = 512**2
MAX_LOG_BYTES = 2 * 1024**2
DATA_SUFFIXES = io.HDF_SUFFIXES | {".ibw", ".npy"}


def _allowed_file(root, name, suffixes, cap):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError("Expected an allowed file under the configured root")
    if path.stat().st_size > cap:
        raise ValueError("File exceeds byte limit")
    return path


def _dataset_description(root, name):
    path = _allowed_file(root, name, DATA_SUFFIXES, MAX_DATA_BYTES)
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError("Expected a single .npy array")
        if array.nbytes > MAX_DATA_BYTES:
            raise ValueError("Decoded array exceeds byte limit")
    result = io.describe(path)
    result["path"] = str(path.relative_to(root))
    return path, result


def _select(result, channel):
    channels = result["channels"]
    if channel is None:
        return channels[0]
    matches = [item for item in channels
               if item["channel"] is not None and channel in (item["channel"], item["quantity"])]
    if len(matches) != 1:
        raise ValueError("Select an unambiguous NSID channel path")
    return matches[0]


class AuditedMCP(FastMCP):
    def __init__(self, audit):
        self.audit = audit
        self.sequence = 0
        self.call_lock = Lock()
        super().__init__("mictoolkit")

    async def call_tool(self, name, arguments):
        async with self.call_lock:
            self.sequence += 1
            status = "error"
            started = datetime.now(timezone.utc).isoformat()
            try:
                result = await super().call_tool(name, arguments)
                status = "ok"
                return result
            finally:
                dry_run = (arguments or {}).get("dry_run", True)
                row = {"sequence": self.sequence, "time": started, "tool": name,
                       "dry_run": dry_run if isinstance(dry_run, bool) else None, "status": status}
                self.audit.write(json.dumps(row, allow_nan=False) + "\n")
                self.audit.flush()


def make_server(dataset_root, replay_root, audit):
    root, logs = Path(dataset_root).resolve(strict=True), Path(replay_root).resolve(strict=True)
    if not root.is_dir() or not logs.is_dir():
        raise ValueError("Dataset and replay roots must be directories")
    server = AuditedMCP(audit)

    @server.tool()
    def describe_dataset(path: PathInput, dry_run: bool = True) -> dict[str, Any]:
        """List local datasets and their recorded units and axes."""
        _, result = _dataset_description(root, path)
        return {**result, "dry_run": dry_run}

    @server.tool()
    def analyze(path: PathInput, channel: str | None = None, dry_run: bool = True) -> dict[str, Any]:
        """Summarize a single channel. Dry run returns its layout and units."""
        resolved, description = _dataset_description(root, path)
        selection = _select(description, channel)
        dtype = np.dtype(selection["dtype"])
        count = math.prod(selection["shape"])
        if dtype.kind not in "buifc" or count * (dtype.itemsize + 1) > MAX_DATA_BYTES:
            raise ValueError("Channel exceeds numeric analysis limit")
        result = selection if dry_run else io.summary(io.load(resolved, channel=channel))
        return {**result, "dry_run": dry_run}

    @server.tool()
    def validate(
        path: PathInput, channel: str | None = None, gaussian_sigma: NonnegativeSigma = 0,
        poisson_peak: Annotated[float, Field(gt=0, le=1e9, allow_inf_nan=False)] | None = None,
        dose_fraction: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)] = 1,
        drift: tuple[PixelDrift, PixelDrift] = (0, 0),
        blur_sigma: Annotated[float, Field(ge=0, le=16, allow_inf_nan=False)] = 0,
        row_jitter: Annotated[float, Field(ge=0, le=1024, allow_inf_nan=False)] = 0,
        bootstrap: Annotated[int, Field(ge=0, le=500, strict=True)] = 100,
        block_size: Annotated[int, Field(ge=1, le=1024, strict=True)] = 8,
        seed: Seed = 0, dry_run: bool = True,
    ) -> dict[str, Any]:
        """Simulate image degradation and compare baselines on a local reference."""
        resolved, description = _dataset_description(root, path)
        selection = _select(description, channel)
        shape = selection["shape"]
        if (len(shape) != 2 or not 0 < math.prod(shape) <= MAX_IMAGE_PIXELS
                or np.dtype(selection["dtype"]).kind not in "buif"):
            raise ValueError("Validation requires a real 2D image of at most 1,048,576 pixels")
        blocks = math.prod(math.ceil(n / block_size) for n in shape)
        if bootstrap * blocks > 20_000_000:
            raise ValueError("Bootstrap work exceeds limit; use larger blocks or fewer resamples")
        if dose_fraction != 1 and poisson_peak is None:
            raise ValueError("dose_fraction requires poisson_peak")
        effects = Degradation(gaussian_sigma, poisson_peak, dose_fraction, drift, blur_sigma, row_jitter)
        result = {"dry_run": dry_run, "channel": selection, "effects": asdict(effects)}
        if not dry_run:
            loaded = io.load(resolved, channel=channel)
            result["rows"] = validate_image(loaded.data, loaded.unit, effects, seed=seed,
                                            bootstrap=bootstrap, block_size=block_size)
        return result

    @server.tool()
    def propose_next_measurement(
        shape: tuple[GridIndex, GridIndex],
        policy: Literal["random", "grid", "uncertainty"] = "uncertainty",
        observed: Annotated[list[tuple[GridIndex, GridIndex]], Field(max_length=50)] | None = None,
        bounds: tuple[GridIndex, GridIndex, GridIndex, GridIndex] | None = None,
        max_measurements: PointCount = 50, max_dose: Dose = 50, max_time: Seconds = 60,
        dose_per_point: Dose = 1, time_per_point: Seconds = 1,
        seed: Seed = 0, dry_run: bool = True,
    ) -> dict[str, Any]:
        """Return a guarded point proposal from pixel indices and prior observations."""
        if math.prod(shape) > MAX_GRID_PIXELS:
            raise ValueError("Proposal grid exceeds 262,144 pixels")
        region = Region(shape, bounds)
        observed = observed or []
        seen = dict.fromkeys(observed, 0.0)
        if len(seen) != len(observed):
            raise ValueError("Duplicate observed point")
        budget = Budget(max_measurements, max_dose, max_time, dose_per_point, time_per_point)
        if len(seen) > budget.limit:
            raise ValueError("Prior observations exceed the stated budget")
        result = propose(region, budget, SELECTORS[policy], seen, seed=seed)
        return {**result, "dry_run": dry_run, "measured": False,
                "observed": len(seen), "effective_limit": budget.limit}

    @server.tool()
    def replay(path: PathInput, dry_run: bool = True) -> dict[str, Any]:
        """Inspect a local acquisition JSONL without running the instrument."""
        resolved = _allowed_file(logs, path, {".jsonl"}, MAX_LOG_BYTES)
        if dry_run:
            return {"path": str(resolved.relative_to(logs)), "bytes": resolved.stat().st_size,
                    "dry_run": True}
        return {**replay_log(resolved), "dry_run": False}

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path)
    parser.add_argument("--audit", type=Path, required=True, help="New JSONL audit file")
    args = parser.parse_args()
    with args.audit.open("x", encoding="utf-8") as audit:
        make_server(args.dataset_root, args.replay_root or args.dataset_root, audit).run(transport="stdio")


if __name__ == "__main__":
    main()
