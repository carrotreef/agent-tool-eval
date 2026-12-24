"""CLI for saved tool-call traces. Never invokes an agent."""
import argparse
import json
import sys
from pathlib import Path
from .evaluator import InputError, build_report, markdown, read_rows


def probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a value from 0 to 1")
    return value


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def bounded_int(minimum, maximum):
    def parse(value):
        x = int(value)
        if not minimum <= x <= maximum:
            raise argparse.ArgumentTypeError(f"expected an integer from {minimum} to {maximum}")
        return x
    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="gold JSONL")
    parser.add_argument("traces", type=Path, help="candidate JSONL")
    parser.add_argument("--baseline", type=Path, help="baseline JSONL on same IDs")
    parser.add_argument("--min-strict-rate", type=probability)
    parser.add_argument("--max-wrong-dispatch", type=nonnegative)
    parser.add_argument("--trials", type=bounded_int(1,1000), help="declared independent trials per case; add trial=1..K to every trace")
    parser.add_argument("--min-all-correct-rate", type=probability, help="minimum fraction of cases with every trial correct; needs --trials")
    parser.add_argument("--bootstrap-samples", type=bounded_int(100,10000), default=2000)
    parser.add_argument("--bootstrap-seed", type=bounded_int(0,2**32-1), default=42)
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args(argv)
    try:
        report = build_report(read_rows(args.cases), read_rows(args.traces, trials=args.trials),
                              read_rows(args.baseline, trials=args.trials) if args.baseline else None,
                              args.min_strict_rate, args.max_wrong_dispatch, trials=args.trials,
                              bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed,
                              min_all_correct=args.min_all_correct_rate)
        output = json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False)+"\n" if args.format == "json" else markdown(report)
        print(output, end="")
    except (InputError, RecursionError, OverflowError, ValueError) as exc:
        # InputError carries only safe structural diagnostics. Other errors
        # never echo user-controlled values.
        print(f"agent-tool-eval: {exc if isinstance(exc, InputError) else 'invalid input'}", file=sys.stderr)
        return 2
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
