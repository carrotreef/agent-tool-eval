"""CLI for saved tool-call traces. Never invokes an agent."""
import argparse
import json
import re
import sys
from pathlib import Path
from . import __version__
from .evaluator import InputError, build_report, markdown, read_rows


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse messages may include arbitrary invalid values or arguments.
        # Keep command-line diagnostics free of credentials/payloads too.
        self.print_usage(sys.stderr)
        match = re.match(r"argument (--[a-z][a-z-]*):", message)
        option = match.group(1) if match else None
        if option in self._option_string_actions:
            self.exit(2, f"agent-tool-eval: invalid value for {option}; use --help\n")
        self.exit(2, "agent-tool-eval: invalid command arguments; use --help\n")


def signed_rate(value):
    result = float(value)
    if not -1 <= result <= 1:
        raise argparse.ArgumentTypeError("expected a value from -1 to 1")
    return result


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
    parser = _SafeArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"agent-tool-eval {__version__}")
    parser.add_argument("cases", type=Path, help="gold JSONL")
    parser.add_argument("traces", type=Path, help="candidate JSONL")
    parser.add_argument("--baseline", type=Path, help="baseline JSONL on same IDs")
    parser.add_argument("--min-strict-rate", type=probability)
    parser.add_argument("--max-wrong-dispatch", type=nonnegative)
    parser.add_argument("--max-regressions", type=nonnegative, help="maximum number of paired cases with fewer strict successes; requires baseline")
    parser.add_argument("--min-strict-delta", type=signed_rate, help="minimum candidate-minus-baseline strict-rate delta in [-1,1]")
    parser.add_argument("--gate-on-ci", action="store_true", help="add a gate on the paired 95% strict-delta CI lower bound at --min-strict-delta")
    parser.add_argument("--trials", type=bounded_int(1,1000), help="declared independent trials per case; add trial=1..K to every trace")
    parser.add_argument("--min-all-correct-rate", type=probability, help="minimum fraction of cases with every trial correct; needs --trials")
    parser.add_argument("--bootstrap-samples", type=bounded_int(100,10000), default=2000)
    parser.add_argument("--bootstrap-seed", type=bounded_int(0,2**32-1), default=42)
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args(argv)
    try:
        report = build_report(read_rows(args.cases, source="cases"), read_rows(args.traces, trials=args.trials, source="candidate"),
                              read_rows(args.baseline, trials=args.trials, source="baseline") if args.baseline else None,
                              args.min_strict_rate, args.max_wrong_dispatch, trials=args.trials,
                              bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed,
                              min_all_correct=args.min_all_correct_rate, max_regressions=args.max_regressions,
                              min_strict_delta=args.min_strict_delta, gate_on_ci=args.gate_on_ci)
        output = json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False)+"\n" if args.format == "json" else markdown(report)
        print(output, end="")
    except (InputError, RecursionError, OverflowError, ValueError) as exc:
        # InputError carries only safe structural diagnostics. Other errors
        # never echo user-controlled values.
        print(f"agent-tool-eval: {exc if isinstance(exc, InputError) else 'invalid input'}", file=sys.stderr)
        return 2
    return 1 if report["gate"]["passed"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
