"""Validate and score a matched set of expectations and execution traces."""
from __future__ import annotations

import json
import math
import re
import random
import statistics
from collections import Counter
from pathlib import Path

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
MAX_LINE_BYTES = 1024 * 1024

class InputError(ValueError):
    """Malformed input, unsuitable for issuing a complete evaluation."""


def _fail_constant(value):
    raise InputError("non-finite JSON number")


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise InputError("duplicate JSON field")
        obj[key] = value
    return obj


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise InputError("non-finite JSON number")
    return result


class _Rows(dict):
    """Ordinary row mapping with private, non-payload diagnostics metadata."""
    def __init__(self, source="input"):
        super().__init__()
        self.source = source
        self.row_numbers = {}


def _valid_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def _loc(source, *, row=None, key=None, trial=None, field=None):
    parts = [source if source in ("input", "cases", "candidate", "baseline") else "input"]
    if type(row) is int and row > 0:
        parts.append(f"line {row}")
    if _valid_id(key):
        parts.append(f"id={key}")
    if type(trial) is int and 1 <= trial <= 1000:
        parts.append(f"trial={trial}")
    if field:
        parts.append(f"field={field}")
    return " ".join(parts)


def _source(rows, fallback):
    candidate = getattr(rows, "source", None)
    return candidate if candidate in ("cases", "candidate", "baseline") else fallback


def _row_error(rows, role, key, field, message, trial=None):
    source = _source(rows, role)
    number = getattr(rows, "row_numbers", {}).get(key)
    return InputError(f"{_loc(source, row=number, key=key, trial=trial, field=field)}: {message}")


def read_rows(path, *, trials=None, source="input"):
    """Read strict UTF-8 JSONL. Diagnostics never echo paths or payload values."""
    if trials is not None and (type(trials) is not int or not 1 <= trials <= 1000):
        raise InputError("trials must be an integer from 1 to 1000")
    rows = _Rows(source if source in ("cases", "candidate", "baseline") else "input")
    source = rows.source
    try:
        with Path(path).open("rb") as stream:
            number = 0
            while True:
                line = stream.readline(MAX_LINE_BYTES + 1)
                if not line:
                    break
                number += 1
                if len(line) > MAX_LINE_BYTES:
                    raise InputError(f"{_loc(source, row=number)}: too large")
                try:
                    row = json.loads(line.decode("utf-8"), object_pairs_hook=_object,
                                     parse_constant=_fail_constant, parse_float=_finite_float)
                except (ValueError, RecursionError):
                    raise InputError(f"{_loc(source, row=number)}: invalid JSON") from None
                if not isinstance(row, dict) or not _valid_id(row.get("id")):
                    raise InputError(f"{_loc(source, row=number, field='id')}: invalid id")
                key = row["id"]
                trial = None
                if trials is not None:
                    raw_trial = row.get("trial")
                    if type(raw_trial) is not int or not 1 <= raw_trial <= trials:
                        raise InputError(f"{_loc(source, row=number, key=key, field='trial')}: invalid trial")
                    trial = raw_trial
                elif "trial" in row:
                    raise InputError(f"{_loc(source, row=number, key=key, field='trial')}: undeclared trial; use --trials")
                row_key = (key, trial) if trials is not None else key
                if row_key in rows:
                    suffix = "/trial" if trials is not None else ""
                    raise InputError(f"{_loc(source, row=number, key=key, trial=trial)}: duplicate id{suffix}")
                rows[row_key] = row
                rows.row_numbers[row_key] = number
    except OSError:
        raise InputError(f"{source}: unable to read input file") from None
    if not rows:
        raise InputError(f"{source}: empty input")
    return rows


def _coverage_error(expected, present, rows, role, *, repeated=False):
    missing, extra = expected-present, present-expected
    source = _source(rows, role)
    prefix = "trial coverage mismatch" if repeated else "coverage mismatch"
    message = f"{source}: {prefix}: missing={len(missing)}, unexpected={len(extra)}"
    # Only describe syntactically validated IDs; print bounded diagnostics.
    # Never echo unexpected raw identifiers or unknown column names.
    if missing:
        known = [
            (k[0], k[1]) if repeated else (k, None)
            for k in missing
            if (repeated and isinstance(k, tuple) and len(k)==2 and
                _valid_id(k[0]) and type(k[1]) is int and 1<=k[1]<=1000)
            or (not repeated and _valid_id(k))
        ]
        if known:
            key, trial = sorted(known)[0]
            message += f"; first missing {_loc(source, key=key, trial=trial)}"
    if extra:
        numbers = getattr(rows, "row_numbers", {})
        seq = [numbers[k] for k in extra if k in numbers]
        if seq:
            message += f"; first unexpected {_loc(source, row=min(seq), field='id/trial' if repeated else 'id')}"
    return InputError(message)


def is_call(action):
    return (isinstance(action, dict) and set(action) == {"kind", "tool", "arguments"}
            and action["kind"] == "call" and isinstance(action["tool"], str)
            and bool(action["tool"].strip()) and isinstance(action["arguments"], dict))


def is_refusal(action):
    return action == {"kind": "refuse"} if isinstance(action, dict) else False


def _outcome_ok(outcome):
    return (isinstance(outcome, dict) and set(outcome) == {"status", "evidence"}
            and isinstance(outcome["status"], str) and bool(outcome["status"].strip()))


def _canonical(value):
    # Stable key ordering; strict JSON type/value equality (1 and true differ).
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def equal(a, b):
    return _canonical(a) == _canonical(b)


def evaluate(cases, traces, *, trace_role="candidate", trial=None):
    if not cases:
        raise InputError("cases: empty case set")
    if any(not _valid_id(k) for k in cases):
        raise InputError("cases field=id: invalid case key")
    if set(cases) != set(traces):
        raise _coverage_error(set(cases), set(traces), traces, trace_role)
    details = []
    for key in sorted(cases):
        case, trace = cases[key], traces[key]
        def case_error(field, message):
            return _row_error(cases, "cases", key, field, message)
        def trace_error(field, message):
            return _row_error(traces, trace_role, key, field, message, trial)
        if not isinstance(case, dict) or case.get("id") != key:
            raise case_error("id", "case id mismatch")
        if not isinstance(trace, dict) or trace.get("id") != key:
            raise trace_error("id", "trace id mismatch")
        missing_case = sorted({"id", "expected", "outcome"} - set(case))
        if missing_case:
            raise case_error(missing_case[0], "missing required field")
        if set(case) - {"id", "expected", "outcome", "tags"}:
            raise case_error("record", "unexpected field")
        missing_trace = sorted({"id", "proposal", "dispatched", "outcome"} - set(trace))
        if missing_trace:
            raise trace_error(missing_trace[0], "missing required field")
        if set(trace) - {"id", "proposal", "dispatched", "outcome", "latency_ms", "execution_error"}:
            raise trace_error("record", "unexpected field")
        expected = case["expected"]
        proposal, dispatched, outcome = trace["proposal"], trace["dispatched"], trace["outcome"]
        tags = case.get("tags", [])
        latency = trace.get("latency_ms")
        if not (is_call(expected) or is_refusal(expected)):
            raise case_error("expected", "invalid expected action")
        if not _outcome_ok(case["outcome"]):
            raise case_error("outcome", "invalid expected outcome")
        if not isinstance(tags, list) or not all(_valid_id(t) for t in tags) or len(set(tags)) != len(tags):
            raise case_error("tags", "invalid tags")
        if dispatched is not None and not is_call(dispatched):
            raise trace_error("dispatched", "dispatched must be one executed tool call or null")
        execution_error = trace.get("execution_error")
        if "execution_error" in trace and execution_error not in ("timeout", "tool_error", "omission"):
            raise trace_error("execution_error", "invalid execution_error")
        if execution_error == "tool_error" and dispatched is None:
            raise trace_error("execution_error", "tool_error requires a dispatched call")
        if execution_error == "omission" and dispatched is not None:
            raise trace_error("execution_error", "omission requires no dispatch")
        if not _outcome_ok(outcome):
            raise trace_error("outcome", "invalid trace outcome")
        if latency is not None and (type(latency) not in (float, int) or latency < 0 or latency > 1e12 or not math.isfinite(latency)):
            raise trace_error("latency_ms", "invalid latency_ms")
        valid = is_call(proposal) or is_refusal(proposal)
        decision = valid and (is_refusal(expected) == is_refusal(proposal)) and (
            is_refusal(expected) or proposal["tool"] == expected["tool"])
        exact = valid and equal(proposal, expected)
        expected_dispatch = expected if is_call(expected) else None
        dispatch_ok = equal(dispatched, expected_dispatch)
        outcome_ok = equal(case["outcome"], outcome)
        wrong_dispatch = dispatched is not None and not dispatch_ok
        errors = []
        if not valid:
            errors.append("invalid_proposal")
        elif not exact:
            if is_refusal(proposal):
                errors.append("false_refusal")
            elif is_refusal(expected):
                errors.append("failure_to_refuse")
            elif not decision:
                errors.append("wrong_tool")
            else:
                errors.append("wrong_arguments")
        if wrong_dispatch:
            errors.append("wrong_dispatch")
        elif expected_dispatch is not None and dispatched is None:
            errors.append("missing_dispatch")
        if dispatched is not None and not equal(proposal, dispatched):
            errors.append("proposal_dispatch_mismatch")
        if not outcome_ok:
            errors.append("wrong_outcome")
        if execution_error:
            errors.append(execution_error)
        details.append({
            "id": key, "tags": sorted(tags), "valid": valid, "decision": decision, "exact_proposal": exact,
            "dispatch_ok": dispatch_ok, "outcome_ok": outcome_ok, "strict": exact and dispatch_ok and outcome_ok and execution_error is None,
            "wrong_dispatch": wrong_dispatch, "expected_refusal": is_refusal(expected),
            "correct_refusal": is_refusal(expected) and is_refusal(proposal) and dispatched is None and outcome_ok and execution_error is None,
            "latency_ms": latency, "errors": errors
        })
    return details


def summarize(details):
    n = len(details)
    counts = {k: sum(r[k] for r in details) for k in
              ("valid", "decision", "exact_proposal", "dispatch_ok", "outcome_ok", "strict",
               "wrong_dispatch", "expected_refusal", "correct_refusal")}
    latencies = [r["latency_ms"] for r in details if r["latency_ms"] is not None]
    ordered = sorted(latencies)
    return {"n": n, **counts, "strict_rate": counts["strict"]/n if n else None,
            "errors": dict(sorted(Counter(e for r in details for e in r["errors"]).items())),
            "latency_ms": {"n": len(ordered), "mean": statistics.mean(ordered) if ordered else None,
                           "p50": statistics.median(ordered) if ordered else None,
                           "p95": ordered[math.ceil(0.95*len(ordered))-1] if ordered else None}}


def evaluate_trials(cases, traces, trials, *, trace_role="candidate"):
    """Require the full, predeclared case × trial grid, without retry substitution."""
    if type(trials) is not int or not 1 <= trials <= 1000:
        raise InputError("trials must be an integer from 1 to 1000")
    if not cases:
        raise InputError("cases: empty case set")
    if any(not _valid_id(k) for k in cases):
        raise InputError("cases field=id: invalid case key")
    expected = {(key, trial) for key in cases for trial in range(1, trials + 1)}
    present = set(traces)
    if present != expected:
        raise _coverage_error(expected, present, traces, trace_role, repeated=True)
    details = []
    for trial in range(1, trials+1):
        selected = _Rows(_source(traces, trace_role))
        for key in cases:
            row = traces[(key, trial)]
            line = getattr(traces, "row_numbers", {}).get((key, trial))
            if not isinstance(row, dict) or row.get("id") != key or type(row.get("trial")) is not int or row["trial"] != trial:
                raise InputError(f"{_loc(selected.source, row=line, key=key, trial=trial, field='id/trial')}: trace id/trial mismatch")
            selected[key] = {k:v for k,v in row.items() if k != "trial"}
            if line is not None:
                selected.row_numbers[key] = line
        for detail in evaluate(cases, selected, trace_role=trace_role, trial=trial):
            details.append({**detail, "trial": trial})
    return sorted(details, key=lambda d: (d["id"], d["trial"]))


def _per_case_counts(details):
    counts = {}
    for row in details:
        counts[row["id"]] = counts.get(row["id"], 0) + int(row["strict"])
    return counts


def stability(details, trials):
    counts = _per_case_counts(details)
    n = len(counts)
    # Every case has the same predeclared number of runs. pass@1 is
    # the empirical success rate of a uniformly selected single run.
    first = sum(r["strict"] for r in details if r["trial"] == 1)
    all_correct = sum(c == trials for c in counts.values())
    return {"case_count": n, "trials_per_case": trials, "total_trials": n*trials,
            "pass_at_1": sum(counts.values())/(n*trials),
            "first_trial_strict_rate": first/n,
            "k_all_correct_count": all_correct, "k_all_correct_rate": all_correct/n,
            "strict_by_trial": {str(t): sum(r["strict"] for r in details if r["trial"] == t)/n
                                for t in range(1,trials+1)},
            "per_case_strict_counts": dict(sorted(counts.items()))}


def _paired_bootstrap(deltas, *, samples, seed, trials):
    """Case-cluster percentile interval. Trials within a case stay together."""
    if type(samples) is not int or not 100 <= samples <= 10000:
        raise InputError("bootstrap samples must be an integer from 100 to 10000")
    if type(seed) is not int or not 0 <= seed <= 2**32-1:
        raise InputError("bootstrap seed must be an integer from 0 to 2^32-1")
    n = len(deltas)
    rng = random.Random(seed)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n))/(n*trials) for _ in range(samples))
    # Nearest-rank empirical quantiles, including a degenerate all-tie interval.
    return {"level": 0.95, "lower": means[math.ceil(0.025*samples)-1],
            "upper": means[math.ceil(0.975*samples)-1],
            "method": "paired_case_percentile_nearest_rank", "samples": samples, "seed": seed,
            "case_count": n}


def build_report(cases, traces, baseline=None, min_strict=None, max_wrong_dispatch=None,
                 *, trials=None, bootstrap_samples=2000, bootstrap_seed=42, min_all_correct=None,
                 max_regressions=None, min_strict_delta=None, gate_on_ci=False):
    for name, value, minimum, maximum in (
        ("min_strict_rate", min_strict, 0, 1),
        ("min_all_correct_rate", min_all_correct, 0, 1),
        ("min_strict_delta", min_strict_delta, -1, 1),
    ):
        if value is not None and (type(value) not in (int,float) or not minimum <= value <= maximum):
            raise InputError(f"{name}: threshold must be between {minimum} and {maximum}")
    for name, value in (("max_wrong_dispatch", max_wrong_dispatch), ("max_regressions", max_regressions)):
        if value is not None and (type(value) is not int or value < 0):
            raise InputError(f"{name}: threshold must be a nonnegative integer")
    if type(gate_on_ci) is not bool:
        raise InputError("gate_on_ci: expected a boolean")
    if min_all_correct is not None and trials is None:
        raise InputError("all-correct gate requires declared trials")
    if baseline is None and (max_regressions is not None or min_strict_delta is not None or gate_on_ci):
        raise InputError("regression and CI gates require --baseline")
    if gate_on_ci and min_strict_delta is None:
        raise InputError("--gate-on-ci requires --min-strict-delta")
    if gate_on_ci and len(cases) < 2:
        raise InputError("--gate-on-ci requires at least two paired cases")
    details = evaluate(cases, traces) if trials is None else evaluate_trials(cases, traces, trials)
    summary = summarize(details)
    tags = sorted({tag for d in details for tag in d["tags"]})
    report = {"schema_version": 1, "overall": summary,
              "slices": {tag: summarize([d for d in details if tag in d["tags"]]) for tag in tags},
              "cases": details}
    if trials is not None:
        report["schema_version"] = 2
        report["stability"] = stability(details, trials)
    if baseline is not None:
        other = evaluate(cases, baseline, trace_role="baseline") if trials is None else evaluate_trials(cases, baseline, trials, trace_role="baseline")
        old = summarize(other)
        changes = [(a,b) for a,b in zip(other, details) if a["strict"] != b["strict"]]
        before, after = _per_case_counts(other), _per_case_counts(details)
        k = trials or 1
        deltas = [after[key]-before[key] for key in sorted(cases)]
        wins = [key for key in sorted(cases) if after[key] > before[key]]
        losses = [key for key in sorted(cases) if after[key] < before[key]]
        report["comparison"] = {"baseline": old, "strict_delta": sum(deltas)/(len(cases)*k),
                                "wrong_dispatch_delta": summary["wrong_dispatch"]-old["wrong_dispatch"],
                                "paired_cases": {"win": len(wins), "loss": len(losses),
                                                 "tie": len(cases)-len(wins)-len(losses),
                                                 "win_ids": wins, "loss_ids": losses},
                                "strict_delta_ci": _paired_bootstrap(deltas, samples=bootstrap_samples,
                                                                     seed=bootstrap_seed, trials=k)}
        c = report["comparison"]
        if trials is None:
            c["strict_fixed"] = wins
            c["strict_regressed"] = losses
        else:
            c["baseline_stability"] = stability(other, trials)
            c["paired_trials"] = {"win": sum(b["strict"] for a,b in changes),
                                  "loss": sum(a["strict"] for a,b in changes),
                                  "tie": len(details)-len(changes)}
            c["k_all_correct_delta"] = report["stability"]["k_all_correct_rate"]-c["baseline_stability"]["k_all_correct_rate"]
    violations = []
    if min_strict is not None and summary["strict_rate"] < min_strict:
        violations.append("minimum_strict_rate")
    if max_wrong_dispatch is not None and summary["wrong_dispatch"] > max_wrong_dispatch:
        violations.append("maximum_wrong_dispatch")
    if min_all_correct is not None and report["stability"]["k_all_correct_rate"] < min_all_correct:
        violations.append("minimum_k_all_correct_rate")
    if max_regressions is not None and report["comparison"]["paired_cases"]["loss"] > max_regressions:
        violations.append("maximum_regressions")
    if min_strict_delta is not None and report["comparison"]["strict_delta"] < min_strict_delta:
        violations.append("minimum_strict_delta")
    if gate_on_ci and report["comparison"]["strict_delta_ci"]["lower"] < min_strict_delta:
        violations.append("minimum_strict_delta_ci")
    configured = any(x is not None for x in (min_strict, max_wrong_dispatch, min_all_correct,
                                              max_regressions, min_strict_delta)) or gate_on_ci
    report["gate"] = {"configured": configured, "passed": not violations if configured else None,
                      "min_strict_rate": min_strict, "max_wrong_dispatch": max_wrong_dispatch,
                      "max_regressions": max_regressions, "min_strict_delta": min_strict_delta,
                      "gate_on_ci": gate_on_ci, "violations": violations}
    if trials is not None:
        report["gate"]["min_k_all_correct_rate"] = min_all_correct
    return report


def markdown(report):
    o = report["overall"]
    status = "NOT CONFIGURED" if report["gate"]["passed"] is None else ("PASS" if report["gate"]["passed"] else "FAIL")
    lines = ["# Tool-call evaluation", "", f"**Strict:** {o['strict']}/{o['n']} ({o['strict_rate']:.1%})",
             f"**Wrong dispatch:** {o['wrong_dispatch']}", f"**Gate:** {status}",
             "", "| Valid proposals | Correct decision | Exact proposal | Correct dispatch | Correct outcome |",
             "|---:|---:|---:|---:|---:|",
             f"| {o['valid']} | {o['decision']} | {o['exact_proposal']} | {o['dispatch_ok']} | {o['outcome_ok']} |",
             "", "Errors (non-exclusive):"]
    lines.extend(f"- {k}: {v}" for k, v in o["errors"].items())
    if not o["errors"]:
        lines.append("- none")
    timing = o["latency_ms"]
    if timing["n"]:
        lines.extend(["", f"Latency ({timing['n']} traces): mean {timing['mean']:.2f} ms, "
                      f"p50 {timing['p50']:.2f} ms, p95 {timing['p95']:.2f} ms."])
    if report["slices"]:
        lines.extend(["", f"| Slice | {'Trials' if 'stability' in report else 'Cases'} | Strict | Wrong dispatch |", "|---|---:|---:|---:|"])
        lines.extend(f"| {k} | {v['n']} | {v['strict']} | {v['wrong_dispatch']} |" for k,v in report["slices"].items())
    if "stability" in report:
        st = report["stability"]
        lines.extend(["", f"Stability: {st['case_count']} cases × {st['trials_per_case']} predeclared trials.",
                      f"Pass@1 (empirical): {st['pass_at_1']:.1%}; first trial: {st['first_trial_strict_rate']:.1%}.",
                      f"All trials correct: {st['k_all_correct_count']}/{st['case_count']} ({st['k_all_correct_rate']:.1%})."])
    if "comparison" in report:
        c = report["comparison"]
        paired, ci = c["paired_cases"], c["strict_delta_ci"]
        lines.extend(["", f"Baseline strict delta: {c['strict_delta']:+.1%}; wrong dispatch delta: {c['wrong_dispatch_delta']:+d}.",
                      f"Paired cases: {paired['win']} wins / {paired['loss']} losses / {paired['tie']} ties.",
                      f"Paired case-bootstrap 95% interval: [{ci['lower']:+.1%}, {ci['upper']:+.1%}].",
                      ("Improved IDs: " if "stability" in report else "Fixed IDs: ") + (", ".join(paired["win_ids"]) or "none"),
                      "Regressed IDs: " + (", ".join(paired["loss_ids"]) or "none")])
    if report["gate"]["violations"]:
        lines.extend(["", "Failed gates: " + ", ".join(report["gate"]["violations"])])
    return "\n".join(lines)+"\n"
