import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_tool_eval.evaluator import InputError, build_report, read_rows

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "examples/p2-replay"
REPEATED = ROOT / "examples/repeated"


class RegressionCLI(unittest.TestCase):
    def cli(self, cases, candidate, *options):
        return subprocess.run(
            [sys.executable, "-m", "agent_tool_eval", str(cases), str(candidate), *map(str, options)],
            cwd=ROOT, capture_output=True, text=True,
        )

    def p2(self, *options, candidate="repaired"):
        return self.cli(P2/"cases.jsonl", P2/f"{candidate}.jsonl", *options)

    def repeated(self, *options, candidate=None):
        return self.cli(REPEATED/"cases.jsonl", candidate or REPEATED/"candidate.jsonl",
                        "--trials", "3", *options)

    def report(self, result, expected_code):
        self.assertEqual(result.returncode, expected_code, result.stderr)
        return json.loads(result.stdout)

    def test_unconfigured_is_not_a_pass(self):
        r = self.report(self.p2(), 0)
        self.assertIs(r["gate"]["configured"], False)
        self.assertIsNone(r["gate"]["passed"])
        r = self.report(self.p2("--baseline", P2/"rules.jsonl"), 0)
        self.assertIsNone(r["gate"]["passed"])
        md = self.p2("--format", "markdown")
        self.assertIn("**Gate:** NOT CONFIGURED", md.stdout)

    def test_configured_legacy_gates(self):
        r = self.report(self.p2("--min-strict-rate", ".9", "--max-wrong-dispatch", "3"),0)
        self.assertTrue(r["gate"]["configured"])
        self.assertTrue(r["gate"]["passed"])
        r = self.report(self.p2("--min-strict-rate", ".95", "--max-wrong-dispatch", "1"),1)
        self.assertCountEqual(r["gate"]["violations"],["minimum_strict_rate","maximum_wrong_dispatch"])
        r = self.report(self.repeated("--min-all-correct-rate","0.1"),1)
        self.assertIn("minimum_k_all_correct_rate",r["gate"]["violations"])

    def test_single_case_regressions_and_delta(self):
        base = ("--baseline", P2/"rules.jsonl")
        r = self.report(self.p2(*base, "--max-regressions", "0", "--min-strict-delta", ".04"),1)
        self.assertEqual(r["comparison"]["paired_cases"]["loss"],1)
        self.assertEqual(r["gate"]["violations"],["maximum_regressions"])
        r = self.report(self.p2(*base,"--max-regressions","1","--min-strict-delta",".05"),1)
        self.assertEqual(r["gate"]["violations"],["minimum_strict_delta"])
        r = self.report(self.p2(*base,"--max-regressions","1","--min-strict-delta",".04"),0)
        self.assertTrue(r["gate"]["passed"])
        self.assertEqual(r["gate"]["min_strict_delta"],.04)

    def test_signed_negative_delta(self):
        base=("--baseline", P2/"rules.jsonl")
        self.report(self.p2(*base,"--min-strict-delta","-.4",candidate="direct"),0)
        r=self.report(self.p2(*base,"--min-strict-delta","-.39",candidate="direct"),1)
        self.assertIn("minimum_strict_delta",r["gate"]["violations"])

    def test_repeat_regression_counts_cases_not_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate=Path(tmp)/"candidate.jsonl"
            rows=[json.loads(line) for line in (REPEATED/"candidate.jsonl").read_text().splitlines()]
            for row in rows:
                if row["id"]=="b":
                    row["execution_error"]="timeout"
            candidate.write_text("".join(json.dumps(row)+"\n" for row in rows))
            options=("--baseline",REPEATED/"baseline.jsonl")
            r=self.report(self.repeated(*options,"--max-regressions","1",candidate=candidate),0)
            self.assertEqual(r["comparison"]["paired_cases"]["loss"],1)
            self.assertEqual(r["comparison"]["paired_trials"]["loss"],3)
            r=self.report(self.repeated(*options,"--max-regressions","0",candidate=candidate),1)
            self.assertEqual(r["gate"]["violations"],["maximum_regressions"])

    def test_repeat_ci_margin(self):
        base=("--baseline",REPEATED/"baseline.jsonl")
        r=self.report(self.repeated(*base,"--min-strict-delta","0"),0)
        self.assertFalse(r["gate"]["gate_on_ci"])
        r=self.report(self.repeated(*base,"--min-strict-delta","0","--gate-on-ci"),1)
        self.assertEqual(r["gate"]["violations"],["minimum_strict_delta_ci"])
        self.assertTrue(r["gate"]["gate_on_ci"])
        self.assertAlmostEqual(r["comparison"]["strict_delta_ci"]["lower"],-1/3)
        self.report(self.repeated(*base,"--min-strict-delta","-.34","--gate-on-ci"),0)

    def test_baseline_gate_config_errors(self):
        base=("--baseline",P2/"rules.jsonl")
        for options in [("--max-regressions","0"),("--min-strict-delta","0"),("--gate-on-ci",),
                        (*base,"--gate-on-ci"),(*base,"--min-strict-delta","0","--gate-on-ci","--bootstrap-samples","0"),
                        (*base,"--min-strict-delta","nan"),(*base,"--max-regressions","-1")]:
            invalid=self.p2(*options)
            self.assertEqual(invalid.returncode,2,options)
            self.assertEqual(invalid.stdout,"")

    def test_ci_gate_rejects_single_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for name in ("cases","rules","repaired"):
                dest=Path(tmp)/f"{name}.jsonl"
                dest.write_text((P2/f"{name}.jsonl").read_text().splitlines()[0]+"\n")
                paths.append(dest)
            result=self.cli(paths[0],paths[2],"--baseline",paths[1],"--gate-on-ci","--min-strict-delta","0")
            self.assertEqual(result.returncode,2)
            self.assertIn("at least two",result.stderr)
            self.assertEqual(result.stdout,"")

    def test_baseline_complete_grid_needed_for_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"base.jsonl"
            path.write_text("\n".join((REPEATED/"baseline.jsonl").read_text().splitlines()[:-1])+"\n")
            result=self.repeated("--baseline",path,"--min-strict-delta","0","--gate-on-ci")
            self.assertEqual(result.returncode,2)
            for part in ("baseline", "missing=1", "id=c", "trial=3"):
                self.assertIn(part,result.stderr)
            self.assertEqual(result.stdout,"")

    def test_field_location_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"private_filename_DO_NOT_EMIT.jsonl"
            rows=[json.loads(line) for line in (REPEATED/"baseline.jsonl").read_text().splitlines()]
            rows[1]["latency_ms"]="PRIVATE_PAYLOAD_DO_NOT_EMIT"
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            result=self.repeated("--baseline",path)
            self.assertEqual(result.returncode,2,result.stderr)
            for part in ("baseline","line 2","id=a","trial=2","latency_ms"):
                self.assertIn(part,result.stderr)
            self.assertNotIn("DO_NOT_EMIT",result.stderr)
            self.assertEqual(result.stdout,"")

    def test_invalid_ids_and_unexpected_fields_are_redacted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"cases.jsonl"
            rows=[json.loads(line) for line in (P2/"cases.jsonl").read_text().splitlines()]
            rows[0]["id"]="PRIVATE/INVALID_DO_NOT_EMIT"
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            result=self.cli(path,P2/"repaired.jsonl")
            self.assertEqual(result.returncode,2)
            self.assertIn("cases",result.stderr)
            self.assertIn("line 1",result.stderr)
            self.assertIn("id",result.stderr)
            self.assertNotIn("DO_NOT_EMIT",result.stderr)
            rows[0]["id"]="p2-01"
            rows[0]["PRIVATE_FIELD_DO_NOT_EMIT"]="PRIVATE_PAYLOAD_DO_NOT_EMIT"
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            result=self.cli(path,P2/"repaired.jsonl")
            self.assertEqual(result.returncode,2)
            self.assertIn("id=p2-01",result.stderr)
            self.assertIn("line 1",result.stderr)
            self.assertNotIn("DO_NOT_EMIT",result.stderr)

    def test_exact_point_and_ci_boundary(self):
        self.report(self.p2("--baseline",P2/"rules.jsonl","--min-strict-delta",str(2/48)),0)
        self.report(self.repeated("--baseline",REPEATED/"baseline.jsonl","--gate-on-ci",
                                  "--min-strict-delta",str(-1/3)),0)
        self.report(self.repeated("--baseline",REPEATED/"candidate.jsonl","--gate-on-ci",
                                  "--min-strict-delta","0"),0)

    def test_candidate_duplicate_and_cli_value_privacy(self):
        r = self.p2("--max-regressions","PRIVATE_PAYLOAD_DO_NOT_EMIT")
        self.assertEqual(r.returncode,2)
        self.assertIn("--max-regressions",r.stderr)
        self.assertNotIn("DO_NOT_EMIT",r.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"candidate.jsonl"
            rows = (REPEATED/"candidate.jsonl").read_text().splitlines()
            path.write_text("\n".join(rows + [rows[0]])+"\n")
            r=self.repeated(candidate=path)
            self.assertEqual(r.returncode,2)
            for part in ("candidate","line 10","id=a","trial=1","duplicate id/trial"):
                self.assertIn(part,r.stderr)
            path.write_text("{" + '"private-field": "PRIVATE_PAYLOAD_DO_NOT_EMIT"')
            r=self.repeated(candidate=path)
            self.assertEqual(r.returncode,2)
            self.assertIn("candidate line 1",r.stderr)
            self.assertNotIn("DO_NOT_EMIT",r.stderr)

    def test_version_public_api(self):
        from agent_tool_eval import InputError, build_report, read_rows
        result=subprocess.run([sys.executable,"-m","agent_tool_eval","--version"],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0)
        self.assertIn("0.3.0",result.stdout)


if __name__ == "__main__":
    unittest.main()
