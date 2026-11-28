"""Command line interface for local microscopy experiments."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import io
from .loop import SELECTORS, Budget, replay
from .validate import Degradation, validate


def _add_channel(parser):
    parser.add_argument("--channel", help="NSID channel path or unique quantity")


def _validation_args(parser):
    _add_channel(parser)
    parser.add_argument("--gaussian-sigma", type=float, default=0)
    parser.add_argument("--poisson-peak", type=float)
    parser.add_argument("--dose-fraction", type=float, default=1)
    parser.add_argument("--drift", type=float, nargs=2, default=(0, 0), metavar=("ROW", "COL"))
    parser.add_argument("--blur-sigma", type=float, default=0)
    parser.add_argument("--row-jitter", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--block-size", type=int, default=8)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("describe", "load", "validate", "loop", "replay", "benchmark", "eels"):
        commands.add_parser(command).add_argument("path", type=Path)
    _add_channel(commands.choices["load"])
    commands.choices["load"].add_argument("--save", type=Path, help="Export selected data as .npy")
    _validation_args(commands.choices["validate"])
    loop = commands.choices["loop"]
    loop.add_argument("--channel", default="HeightRetrace")
    loop.add_argument("--points", type=int, default=50)
    loop.add_argument("--seed", type=int, default=0)
    loop.add_argument("--policies", choices=[*SELECTORS, "gp"], nargs="+", default=list(SELECTORS))
    loop.add_argument("--bounds", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"))
    loop.add_argument("--max-dose", type=float)
    loop.add_argument("--max-time", type=float)
    loop.add_argument("--dose-per-point", type=float, default=1)
    loop.add_argument("--time-per-point", type=float, default=1)
    loop.add_argument("--target-rmse", type=float)
    loop.add_argument("--csv", type=Path, default=Path("loop_curves.csv"))
    loop.add_argument("--png", type=Path, default=Path("loop_curves.png"))
    loop.add_argument("--log-dir", type=Path)

    benchmark = commands.choices["benchmark"]
    benchmark.add_argument("--channel", default="HeightRetrace")
    benchmark.add_argument("--points", type=int, default=50)
    benchmark.add_argument("--target-rmse", type=float, required=True)
    benchmark.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    eels = commands.choices["eels"]
    _add_channel(eels)
    eels.add_argument("--policy", choices=SELECTORS, default="uncertainty")
    eels.add_argument("--points", type=int, default=50)
    eels.add_argument("--components", type=int, default=3)
    eels.add_argument("--seed", type=int, default=0)
    eels.add_argument("--evaluate", action="store_true", help="Evaluate on the unsampled cube offline")
    eels.add_argument("--npz", type=Path, help="Write maps, spectra, coordinates, and sampled indices")
    return parser


def _run(args):
    if args.command == "describe":
        return io.describe(args.path)
    if args.command == "load":
        loaded = io.load(args.path, channel=args.channel)
        if args.save is not None:
            import numpy as np

            if args.save.suffix.lower() != ".npy":
                raise ValueError("--save requires a .npy path")
            with args.save.open("xb") as stream:
                np.save(stream, loaded.data, allow_pickle=False)
        return io.summary(loaded)
    if args.command == "validate":
        loaded = io.load(args.path, channel=args.channel)
        effects = Degradation(args.gaussian_sigma, args.poisson_peak, args.dose_fraction,
                              tuple(args.drift), args.blur_sigma, args.row_jitter)
        return {"quantity": loaded.quantity, "warnings": loaded.meta["warnings"],
                "effects": asdict(effects),
                "rows": validate(loaded.data, loaded.unit, effects, seed=args.seed,
                                 bootstrap=args.bootstrap, block_size=args.block_size)}
    if args.command == "loop":
        from .afm import AFMExperiment, afm_curves, save_curves

        if len(set(args.policies)) != len(args.policies):
            raise ValueError("Select each policy at most once")
        budget = Budget(args.points, args.max_dose, args.max_time, args.dose_per_point,
                        args.time_per_point)
        experiment = AFMExperiment(args.path, args.channel)
        rows, results = afm_curves(experiment, budget, policies=args.policies, seed=args.seed,
                                   bounds=args.bounds, target_rmse=args.target_rmse,
                                   log_dir=args.log_dir)
        save_curves(rows, args.csv, args.png, name=experiment.quantity, unit=experiment.unit)
        return {"image": experiment.quantity, "shape": list(experiment.region.shape),
                "runs": results, "csv": str(args.csv), "png": str(args.png)}

    if args.command == "benchmark":
        from .afm import AFMExperiment, benchmark

        return benchmark(AFMExperiment(args.path, args.channel), Budget(args.points),
                         args.target_rmse, args.seeds)

    if args.command == "eels":
        import numpy as np

        from .eels import sparse_components

        if args.npz is not None and args.npz.suffix.lower() != ".npz":
            raise ValueError("--npz requires a .npz path")
        result, arrays = sparse_components(args.path, Budget(args.points), SELECTORS[args.policy],
                                           components=args.components, seed=args.seed,
                                           channel=args.channel, evaluate=args.evaluate)
        if args.npz is not None:
            with args.npz.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
        return {"policy": args.policy, **result}
    return replay(args.path)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ImportError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
