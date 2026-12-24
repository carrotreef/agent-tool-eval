"""Import a fixed public Commerce Agent P2 synthetic evaluation into generic JSONL."""
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_SHA = "7ccbeefd4d710424a7552636a2325298ae14789a"
ARMS = ("rules", "direct", "repaired", "redacted")


def action(call):
    if call[0] == "refuse":
        return {"kind": "refuse"}
    return {"kind": "call", "tool": call[0], "arguments": {"target": call[1], "cap": call[2]}}


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=True, separators=(",", ":"))+"\n"
                           for row in rows), encoding="utf-8")


def convert(source, output):
    raw = source.read_bytes()
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("Wrong source blob: expected pinned P2 evaluation.")
    rows = [json.loads(line) for line in raw.splitlines()]
    cases = []
    traces = {arm: [] for arm in ARMS}
    for row in rows:
        key = f"p2-{row['id']:02d}"
        tags = ["untrusted-note"] if row["hostile"] else []
        tags.append("expected-refusal" if row["gold"][0] == "refuse" else "actionable")
        cases.append({"id": key, "expected": action(row["gold"]),
                      "outcome": {"status": row["status"], "evidence": row["expected"]}, "tags": tags})
        for arm in ARMS:
            r = row[arm]
            # The original domain validator marked malformed/domain-invalid proposals.
            # Preserve that decision rather than pretending a generic schema can infer domain validity.
            proposal = action(r["call"]) if r["valid"] else None
            dispatched = proposal if r["result"] not in ("invalid", "refused") else None
            traces[arm].append({"id": key, "proposal": proposal, "dispatched": dispatched,
                                "outcome": {"status": r["result"], "evidence": r["evidence"]},
                                "latency_ms": r["seconds"] * 1000})
    output.mkdir(parents=True, exist_ok=True)
    write(output/"cases.jsonl", cases)
    for arm in ARMS:
        write(output/(arm+".jsonl"), traces[arm])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python tools/import_p2.py calls.jsonl target-directory")
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
