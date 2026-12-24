import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from agent_tool_eval.evaluator import InputError, build_report, read_rows

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT/"examples/repeated"


def inputs():
    return (read_rows(EXAMPLES/"cases.jsonl"),
            read_rows(EXAMPLES/"candidate.jsonl", trials=3),
            read_rows(EXAMPLES/"baseline.jsonl", trials=3))


class Stability(unittest.TestCase):
    def test_paired_summary(self):
        cases, candidate, baseline = inputs()
        result = build_report(cases, candidate, baseline, trials=3)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["overall"]["n"], 9)
        st = result["stability"]
        self.assertEqual(st["pass_at_1"], 4/9)
        self.assertEqual(st["first_trial_strict_rate"], 2/3)
        self.assertEqual(st["k_all_correct_rate"], 0)
        self.assertEqual(st["per_case_strict_counts"], {"a":2,"b":2,"c":0})
        comp = result["comparison"]
        self.assertEqual(comp["strict_delta"], 0)
        self.assertEqual(comp["paired_cases"], {"win":1,"loss":1,"tie":1,"win_ids":["a"],"loss_ids":["b"]})
        self.assertEqual(comp["paired_trials"], {"win":1,"loss":1,"tie":7})
        self.assertEqual(comp["baseline_stability"]["k_all_correct_rate"], 1/3)
        self.assertEqual(comp["k_all_correct_delta"], -1/3)

    def test_repeat_gate(self):
        cases, candidate, baseline = inputs()
        result = build_report(cases,candidate,baseline,trials=3,min_all_correct=0.1)
        self.assertEqual(result["gate"]["violations"], ["minimum_k_all_correct_rate"])
        with self.assertRaises(InputError):
            build_report(cases,candidate,min_all_correct=0.1)

    def test_complete_grid_for_both_arms(self):
        cases, candidate, baseline = inputs()
        incomplete = dict(candidate)
        incomplete.pop(("c",3))
        with self.assertRaisesRegex(InputError, "missing=1"):
            build_report(cases,incomplete,baseline,trials=3)
        with self.assertRaisesRegex(InputError,"missing=1"):
            build_report(cases,candidate,incomplete,trials=3)
        unexpected = dict(candidate)
        unexpected[("extra",1)] = candidate[("c",1)]
        with self.assertRaisesRegex(InputError,"unexpected=1"):
            build_report(cases,unexpected,trials=3)

    def test_no_substitution_by_duplicate(self):
        p = EXAMPLES/"candidate.jsonl"
        rows = p.read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"traces.jsonl"
            for bad in [rows + [rows[0]], [*rows[:-1], rows[0]]]:
                f.write_text("\n".join(bad)+"\n")
                with self.assertRaisesRegex(InputError,"duplicate id/trial"):
                    read_rows(f,trials=3)
            for invalid in [True, 0, 4, 1.0, "1", None]:
                row = dict(json.loads(rows[0]),trial=invalid)
                f.write_text(json.dumps(row)+"\n")
                with self.assertRaisesRegex(InputError,"invalid trial"):
                    read_rows(f,trials=3)
            row = json.loads(rows[0]); row.pop("trial")
            f.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(InputError,"invalid trial"):
                read_rows(f,trials=3)

    def test_bootstrap_reproducibility_and_cluster_count(self):
        cases, candidate, baseline = inputs()
        r1 = build_report(cases,candidate,baseline,trials=3,bootstrap_samples=2000,bootstrap_seed=42)
        r2 = build_report(dict(reversed(list(cases.items()))),dict(reversed(list(candidate.items()))),
                          baseline,trials=3,bootstrap_samples=2000,bootstrap_seed=42)
        self.assertEqual(r1["comparison"]["strict_delta_ci"],r2["comparison"]["strict_delta_ci"])
        ci = r1["comparison"]["strict_delta_ci"]
        self.assertEqual(ci["case_count"],3)
        self.assertAlmostEqual(ci["lower"],-1/3)
        self.assertAlmostEqual(ci["upper"],1/3)
        tie = build_report(cases,candidate,candidate,trials=3)
        self.assertEqual(tie["comparison"]["strict_delta_ci"]["lower"],0)
        self.assertEqual(tie["comparison"]["strict_delta_ci"]["upper"],0)

    def test_explicit_operational_failures(self):
        cases,candidate,_ = inputs()
        r = build_report(cases,candidate,trials=3)
        self.assertEqual(r["overall"]["errors"]["timeout"],1)
        self.assertEqual(r["overall"]["errors"]["tool_error"],1)
        self.assertEqual(r["overall"]["errors"]["omission"],1)
        # Even an otherwise coincidentally matching trace may contain a timeout.
        row = dict(candidate[("a",1)],execution_error="timeout")
        candidate[("a",1)] = row
        r = build_report(cases,candidate,trials=3)
        first = next(d for d in r["cases"] if d["id"]=="a" and d["trial"]==1)
        self.assertTrue(first["outcome_ok"])
        self.assertFalse(first["strict"])
        candidate[("a",1)] = dict(row,execution_error="omission")
        with self.assertRaises(InputError):
            build_report(cases,candidate,trials=3)

    def test_cli_good_bad_and_gate(self):
        base=[sys.executable,"-m","agent_tool_eval", str(EXAMPLES/"cases.jsonl"),str(EXAMPLES/"candidate.jsonl")]
        def run(*args):
            return subprocess.run([*base,*args],cwd=ROOT,capture_output=True,text=True)
        good = run("--trials","3","--baseline",str(EXAMPLES/"baseline.jsonl"))
        self.assertEqual(good.returncode,0,good.stderr)
        self.assertEqual(json.loads(good.stdout)["stability"]["total_trials"],9)
        gate = run("--trials","3","--min-all-correct-rate","0.5")
        self.assertEqual(gate.returncode,1)
        self.assertEqual(json.loads(gate.stdout)["gate"]["violations"],["minimum_k_all_correct_rate"])
        for args in [("--trials","4"),("--trials","2"),(),("--trials","0"),("--trials","3","--bootstrap-samples","0")]:
            bad = run(*args)
            self.assertEqual(bad.returncode,2,args)
            self.assertEqual(bad.stdout,"")


if __name__ == "__main__":
    unittest.main()
