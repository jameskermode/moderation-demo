from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from moderation.core import build_moderator
from moderation.io import read_moodle_csv, write_moderated_csv
from moderation.plots import histogram_overlay, qq_plot


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="moderate",
        description="Moderate a Moodle gradebook to a target distribution.",
    )
    p.add_argument("input", type=Path, help="Moodle gradebook CSV.")
    p.add_argument(
        "--column",
        default=None,
        help="Mark column name. If omitted, auto-detect a column matching 'Course total'.",
    )

    tgt = p.add_argument_group("target distribution (pick one mode)")
    tgt.add_argument("--target-mean", type=float, default=None, help="Target mean (use with --target-std).")
    tgt.add_argument("--target-std", type=float, default=None, help="Target standard deviation (use with --target-mean).")
    tgt.add_argument(
        "--target-sample",
        type=Path,
        default=None,
        help="CSV of a reference cohort to match the empirical CDF of.",
    )
    tgt.add_argument(
        "--target-column",
        default=None,
        help="Column in --target-sample CSV (auto-detect 'Course total' if omitted).",
    )

    p.add_argument("--lo", type=float, default=0.0, help="Lower endpoint for anchoring (default 0).")
    p.add_argument("--hi", type=float, default=100.0, help="Upper endpoint for anchoring (default 100).")
    p.add_argument(
        "--no-fix-endpoints",
        dest="fix_endpoints",
        action="store_false",
        help="Do not force the mapping through (lo, lo) and (hi, hi).",
    )
    p.set_defaults(fix_endpoints=True)

    p.add_argument("--output", type=Path, default=None, help="Output CSV path (default: <input>-moderated.csv).")
    p.add_argument("--plots-dir", type=Path, default=None, help="Directory to write qq.png and hist.png.")

    return p.parse_args(argv)


def _resolve_target(args: argparse.Namespace) -> tuple[float, float] | np.ndarray:
    mean_std_given = args.target_mean is not None or args.target_std is not None
    sample_given = args.target_sample is not None

    if mean_std_given and sample_given:
        raise SystemExit("--target-mean/--target-std and --target-sample are mutually exclusive.")
    if not mean_std_given and not sample_given:
        raise SystemExit(
            "Specify a target: either --target-mean + --target-std, or --target-sample."
        )

    if mean_std_given:
        if args.target_mean is None or args.target_std is None:
            raise SystemExit("Both --target-mean and --target-std are required together.")
        return (args.target_mean, args.target_std)

    df, col = read_moodle_csv(args.target_sample, column=args.target_column)
    sample = df[col].to_numpy()
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise SystemExit(f"Target sample {args.target_sample} has no numeric values in column {col!r}.")
    return sample


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        df, col = read_moodle_csv(args.input, column=args.column)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    try:
        target = _resolve_target(args)
    except SystemExit as e:
        print(str(e), file=sys.stderr)
        return 2

    raw_col = df[col].to_numpy()
    finite = np.isfinite(raw_col)
    raw_finite = raw_col[finite]

    if raw_finite.size == 0:
        print(f"No numeric marks in column {col!r}.", file=sys.stderr)
        return 2

    m = build_moderator(
        raw_finite,
        target=target,
        fix_endpoints=args.fix_endpoints,
        lo=args.lo,
        hi=args.hi,
    )
    moderated_finite = m(raw_finite)

    moderated_full = np.full_like(raw_col, np.nan, dtype=float)
    moderated_full[finite] = moderated_finite

    out = args.output or args.input.with_name(args.input.stem + "-moderated.csv")
    write_moderated_csv(df, col, moderated_full, out)

    if args.plots_dir is not None:
        args.plots_dir.mkdir(parents=True, exist_ok=True)
        qq_plot(raw_finite, moderated_finite, args.plots_dir / "qq.png")
        histogram_overlay(raw_finite, moderated_finite, args.plots_dir / "hist.png")

    print(f"Wrote {out}")
    if args.plots_dir is not None:
        print(f"Wrote plots to {args.plots_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
