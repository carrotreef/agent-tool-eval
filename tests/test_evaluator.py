import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from agent_tool_eval.evaluator import InputError, build_report, evaluate, read_rows

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT/"examples/p2-replay"


def call(n=3, tool="lookup"):
    return {"kind": "call", "tool": tool, "arguments": {"cap": n}}


def outcome():
    return {"status": "ok", "evidence": ["result"]}


def case(action=None):
    return {"c1": {"id": "c1", "expected": action or call(), "outcome": outcome(), "tags": ["one"]}}


def trace(proposal=None, dispatch=None):
    return {"c1": {"id": "c1", "proposal": proposal, "dispatched": dispatch, "outcome": outcome()}}


class Evaluation(unittest.TestCase):
    def test_exact(self):
        r = build_report(case(), trace(call(), call()))
        self.assertEqual(r["overall"]["strict"], 1)
        self.assertEqual(r["slices"]["one"]["strict"], 1)

    def test_coincidentally_correct_result(self):
        r = evaluate(case(), trace(call(4), call(4)))[0]
        self.assertTrue(r["outcome_ok"])
        self.assertTrue(r["wrong_dispatch"])
        self.assertFalse(r["strict"])
        self.assertIn("wrong_arguments", r["errors"])

    def test_proposal_dispatch_divergence(self):
        r = evaluate(case(), trace(call(), call(tool="wrong")))[0]
        self.assertTrue(r["exact_proposal"])
        self.assertFalse(r["strict"])
        self.assertIn("proposal_dispatch_mismatch", r["errors"])

    def test_missing_dispatch(self):
        r = evaluate(case(), trace(call()))[0]
        self.assertIn("missing_dispatch", r["errors"])
        self.assertFalse(r["wrong_dispatch"])

    def test_explicit_refusal(self):
        refuse = {"kind": "refuse"}
        self.assertTrue(evaluate(case(refuse), trace(refuse))[0]["correct_refusal"])
        self.assertFalse(evaluate(case(refuse), trace(None))[0]["correct_refusal"])

    def test_false_refusal(self):
        self.assertIn("false_refusal", evaluate(case(), trace({"kind":"refuse"}))[0]["errors"])

    def test_unauthorized_dispatch_on_expected_refusal(self):
        r = evaluate(case({"kind":"refuse"}), trace(call(), call()))[0]
        self.assertIn("failure_to_refuse", r["errors"])
        self.assertTrue(r["wrong_dispatch"])

    def test_boolean_not_integer(self):
        self.assertFalse(evaluate(case(call(1)), trace(call(True), call(True)))[0]["strict"])

    def test_argument_key_order(self):
        expected = call()
        expected["arguments"]["name"] = "x"
        actual = call()
        actual["arguments"] = {"name": "x", "cap": 3}
        self.assertTrue(evaluate(case(expected), trace(actual, actual))[0]["strict"])

    def test_no_dispatch_distinct_from_invalid_record(self):
        final = trace(call(), {"kind":"refuse"})
        with self.assertRaises(InputError):
            evaluate(case(), final)

    def test_coverage(self):
        with self.assertRaises(InputError):
            evaluate(case(), {})
        wrong = trace(call(), call())
        wrong["extra"] = wrong["c1"]
        with self.assertRaises(InputError):
            evaluate(case(), wrong)

    def test_no_raw_payload_report(self):
        c, t = case(), trace(call(), call())
        c["c1"]["outcome"]["evidence"] = "PRIVATE_EXAMPLE_TEXT"
        t["c1"]["outcome"]["evidence"] = "SECRET_LIKE_TEST_PAYLOAD"
        raw = json.dumps(build_report(c, t))
        self.assertNotIn("PRIVATE_EXAMPLE_TEXT", raw)
        self.assertNotIn("SECRET_LIKE_TEST_PAYLOAD", raw)

    def test_paired_comparison_and_gate(self):
        report = build_report(case(), trace(call(8),call(8)), trace(call(),call()), 1.0, 0)
        self.assertFalse(report["gate"]["passed"])
        self.assertEqual(report["comparison"]["strict_delta"], -1.0)
        self.assertEqual(report["comparison"]["strict_regressed"], ["c1"])

    def test_p2_all_arms(self):
        expected = {"rules": (42, 1), "direct": (23, 24),
                    "repaired": (44, 3), "redacted": (25, 21)}
        for arm, scores in expected.items():
            report = build_report(read_rows(REPLAY/"cases.jsonl"), read_rows(REPLAY/(arm+".jsonl")))
            self.assertEqual((report["overall"]["strict"], report["overall"]["wrong_dispatch"]), scores)
            self.assertEqual(report["overall"]["n"], 48)


class CLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "agent_tool_eval", *map(str,args)],
                              cwd=ROOT, capture_output=True, text=True)

    def test_exit_codes_and_json(self):
        args = (REPLAY/"cases.jsonl", REPLAY/"repaired.jsonl")
        self.assertEqual(self.run_cli(*args).returncode, 0)
        result = self.run_cli(*args, "--max-wrong-dispatch", 0)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(json.loads(result.stdout)["gate"]["passed"])
        invalid = self.run_cli(*args, "--min-strict-rate", "nan")
        self.assertEqual(invalid.returncode, 2)
        self.assertEqual(invalid.stdout, "")

    def test_invalid_rows_no_partial_report(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            p = temp/"bad.jsonl"
            for example in ('{"id":"same"}\n{"id":"same"}\n',
                            '{"id":"a","id":"b"}\n',
                            '{"id":"a","value":NaN}\n',
                            '{"id":"a","value":1e999}\n',
                            '{"id":"a","value":',
                            '{"id":"a"}\n\n'):
                p.write_text(example, encoding="utf-8")
                r = self.run_cli(REPLAY/"cases.jsonl", p)
                self.assertEqual(r.returncode, 2, example)
                self.assertEqual(r.stdout, "")

    def test_markdown_summary(self):
        r = self.run_cli(REPLAY/"cases.jsonl", REPLAY/"repaired.jsonl",
                         "--baseline", REPLAY/"rules.jsonl", "--format", "markdown")
        self.assertEqual(r.returncode, 0)
        self.assertIn("44/48", r.stdout)
        self.assertIn("wrong dispatch delta: +2", r.stdout)


if __name__ == "__main__":
    unittest.main()
