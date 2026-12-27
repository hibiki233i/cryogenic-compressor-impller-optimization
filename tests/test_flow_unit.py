"""Mass flow is exported in g/s whatever unit system the case was solved in."""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import cfx_runner
import NN_NSGA2_ActiveLearning_refactored as legacy_al
import review_records
from cfx_convergence import ReviewPolicy, digest, reject_result
from impeller_app.config import AppConfig, RuntimeSettings, SolverPaths, WorkspacePaths
from impeller_app.runner.external import RunnerAPI
from tests.test_review_tier import out_text
from tests.test_tip_slip_integration import SAMPLE

SHIPPED_CSE = Path(cfx_runner.DEFAULT_TEMPLATE_CSE)
#: One passage of the 9-blade SAMPLE; 3.78 g/s for the wheel, above the 3.6 g/s limit.
PASSAGE_KG_S = 0.00042


def fake_cfx_post(cmd, cwd, cancel_event=None, **_):
    """CFX-Post's unit rule: evaluate() answers in the case's own solution units
    unless the expression divides them out."""
    cse, res = Path(cmd[2]), Path(cmd[4])
    expression = re.search(r'\$massFlow\s*=\s*get_num\(evaluate\("(.+?)"\)\)', cse.read_text(encoding="utf-8"))[1]
    solved_in = re.search(r"Mass Units = \[(\w+)\]", res.with_suffix(".out").read_text(encoding="utf-8"))[1]
    flow = PASSAGE_KG_S * (1000 if "[g s^-1]" in expression or solved_in == "g" else 1)
    (Path(cwd) / "CFX_Results.txt").write_text(f"0.8,1.9,10,{flow:f},2.0", encoding="utf-8")
    return 0


class FlowUnitCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "Runs" / "Run_000"
        self.run_dir.mkdir(parents=True)
        self.register = self.root / "review_records.csv"

    def outdated_cse(self) -> Path:
        """The workspace copy made before the export named its unit."""
        text = SHIPPED_CSE.read_text(encoding="utf-8")
        path = self.root / "Extract_Results.cse"
        path.write_text(re.sub(r'(\$massFlow = .*R1 Outlet)[^"]*"', r'\1"', text), encoding="utf-8")
        return path

    def solved(self, mass_unit, rms=5e-5) -> Path:
        out = self.run_dir / "CFX_initial.out"
        out.write_text(f"   SOLUTION UNITS:\n     Mass Units = [{mass_unit}]\n   END\n" + out_text(rms), encoding="utf-8")
        out.with_suffix(".res").write_bytes(b"res")
        return out

    def extracted(self, mass_unit, schema_version, rms=5e-5, **classification) -> Path:
        """A solved run whose CFX_Results.txt was written by the given result version."""
        out = self.solved(mass_unit, rms)
        res = out.with_suffix(".res")
        result = self.run_dir / "CFX_Results.txt"
        result.write_text(f"0.8,1.9,0,{PASSAGE_KG_S:f},2.0", encoding="utf-8")
        later = time.time() + 5
        os.utime(result, (later, later))
        (self.run_dir / cfx_runner.RESULT_METADATA_FILENAME).write_text(json.dumps({
            "schema_version": schema_version, "total_pressure_frame": "stationary",
            "total_pressure_averaging": "massFlowAve",
            "convergence": {"out_sha256": digest(out), "res_name": res.name, "res_size": res.stat().st_size,
                            "res_mtime_ns": res.stat().st_mtime_ns, **classification}}), encoding="utf-8")
        return result

    def runner(self, cse, **runtime) -> RunnerAPI:
        (self.run_dir / "input_parameters.json").write_text(json.dumps(SAMPLE), encoding="utf-8")
        return RunnerAPI(AppConfig(
            solver=SolverPaths(powershell_exe=self.root / "pwsh.exe", geometry_script_path=self.root / "g.ps1",
                               cfx_bin_dir=self.root, template_cfx=self.root / "Base.cfx", template_cse=cse),
            workspace=WorkspacePaths(project_root=self.root), runtime=RuntimeSettings(**runtime)).resolved())


class ResultVersionTests(FlowUnitCase):
    def test_older_result_solved_in_kg_is_stale(self):
        self.assertIsNone(cfx_runner.cfx_result_status(self.extracted("kg", 2)))

    def test_older_result_solved_in_grams_is_still_valid(self):
        self.assertEqual(cfx_runner.cfx_result_status(self.extracted("g", 2)), "success")

    def test_current_result_is_valid_in_either_unit(self):
        for unit in ("kg", "g"):
            result = self.extracted(unit, cfx_runner.RESULT_SCHEMA_VERSION)
            self.assertEqual(cfx_runner.cfx_result_status(result), "success", unit)


class RecoveryTests(FlowUnitCase):
    def recover(self, **runtime):
        with mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_cfx_post) as tools, \
                mock.patch("cfx_runner._run_monitored_solver") as solver:
            result = self.runner(SHIPPED_CSE, **runtime).recover_runs()
        solver.assert_not_called()
        self.assertEqual([Path(call.args[0][0]).name for call in tools.call_args_list], ["cfx5post.exe"])
        self.assertEqual(result.status, "succeeded")

    def test_converged_kg_result_is_reextracted_in_grams(self):
        self.extracted("kg", 2)
        self.recover()
        row = pd.read_csv(self.root / "Compressor_Training_Data.csv").iloc[0]
        self.assertAlmostEqual(row.MassFlow, 3.78)
        self.assertEqual(row.is_boundary, 0)
        archived = {path.name for path in self.run_dir.glob("replaced_results/*/*")}
        self.assertEqual(archived, {"CFX_Results.txt", cfx_runner.RESULT_METADATA_FILENAME})

    def reviewed(self):
        """A kg/s result kept for review after its whole restart budget of 1500 iterations."""
        self.extracted("kg", 2, rms=3e-4, classification="review", review={"max_rms": 3e-4})
        (self.run_dir / "cfx_convergence_state.json").write_text(json.dumps(
            {"policy_version": 1, "extra_iterations_reserved": 1500, "attempts": []}), encoding="utf-8")

    def forget_unit(self):
        """Leave the register as written by a program version that did not name the flow unit."""
        pd.read_csv(self.register).drop(columns="flow_unit", errors="ignore").to_csv(self.register, index=False)

    def usable(self, status):
        """(flow, is_boundary) of the rows that training and the Pareto front take from the register."""
        rows = review_records.rows_with_status(self.register, list(SAMPLE), status)
        return [(round(row.MassFlow, 6), row.is_boundary) for row in rows.itertuples()]

    def accepted(self):
        """The same result, accepted by a person while the program still took its flow for g/s."""
        self.reviewed()
        with mock.patch("cfx_runner.solved_in_grams", return_value=True):
            runner = self.runner(SHIPPED_CSE)
            runner.recover_runs()
            runner.review_decision("doe", "Run_000", "accepted", "flow is steady")
        self.forget_unit()

    def assert_accepted_in_grams(self):
        self.assertEqual(cfx_runner.cfx_result_status(self.run_dir / "CFX_Results.txt"), "success")
        trained = pd.read_csv(self.root / "Compressor_Training_Data.csv")
        self.assertEqual([(round(row.MassFlow, 6), row.is_boundary) for row in trained.itertuples()], [(3.78, 0)])
        decided = pd.read_csv(self.register)[["review_status", "decision_reason"]].values.tolist()
        self.assertEqual(decided, [["accepted", "flow is steady"]])
        self.assertEqual(self.usable("accepted"), [])

    def test_accepted_kg_result_stays_accepted_in_grams(self):
        self.accepted()
        self.recover()
        self.assert_accepted_in_grams()

    def test_acceptance_survives_a_failed_canceled_or_killed_extraction(self):
        self.accepted()
        for post in ({"return_value": 1}, {"return_value": -999}, {"side_effect": SystemExit}):
            with mock.patch("cfx_runner._run_cancellable_process", **post), contextlib.suppress(SystemExit):
                self.runner(SHIPPED_CSE).recover_runs()
            self.assertEqual(self.usable("accepted"), [], post)
        self.recover()
        self.assert_accepted_in_grams()

    def test_larger_restart_budget_does_not_solve_a_reviewed_result_again(self):
        self.reviewed()
        self.recover(cfx_max_extra_iterations=2000)
        self.assertEqual(self.usable("pending"), [(3.78, 0)])

    def test_review_kg_result_is_reextracted_in_grams(self):
        self.reviewed()
        self.recover()
        self.assertTrue(pd.read_csv(self.root / "Compressor_Training_Data.csv").empty)
        self.assertEqual(self.usable("pending"), [(3.78, 0)])

    def test_older_register_rows_count_only_if_their_case_was_solved_in_grams(self):
        """Recovery does not visit active-learning cases, so nothing rewrites their rows."""
        row = {**SAMPLE, "Efficiency": 0.8, "Power": 90.0, "MassFlow": 3.78, "totalpressureratio": 2.0, "is_boundary": 0}
        for unit, expected in (("kg", []), ("g", [(3.78, 0)])):
            self.solved(unit, rms=3e-4)
            review_records.record_review(self.register, list(SAMPLE), row, source="active_learning", run_id="AL_001",
                                         case_dir=self.run_dir, review={})
            self.forget_unit()
            self.assertEqual(self.usable("pending"), expected, unit)


class OutdatedTemplateTests(FlowUnitCase):
    """A workspace keeps its own CSE copy; an outdated one must not produce results marked as current."""

    def test_pipeline_refuses_it_before_touching_the_run(self):
        result = self.extracted("kg", 2)
        before = result.read_text(encoding="utf-8")
        with mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_cfx_post) as tools, \
                mock.patch("cfx_runner._run_monitored_solver") as solver, \
                self.assertRaisesRegex(ValueError, "g/s"):
            cfx_runner.run_cfx_pipeline(str(self.run_dir), "Run_000", p_out=12.0, n_blades=9,
                                        cfx_bin_dir=str(self.root), template_cse=str(self.outdated_cse()))
        tools.assert_not_called()
        solver.assert_not_called()
        self.assertEqual(result.read_text(encoding="utf-8"), before)

    def test_pipeline_refuses_it_before_a_new_solve(self):
        with mock.patch("cfx_runner._run_cancellable_process") as tools, \
                mock.patch("cfx_runner._run_monitored_solver") as solver, \
                self.assertRaisesRegex(ValueError, "g/s"):
            cfx_runner.run_cfx_pipeline(str(self.run_dir), "Run_000", p_out=12.0, n_blades=9,
                                        cfx_bin_dir=str(self.root), template_cse=str(self.outdated_cse()))
        tools.assert_not_called()
        solver.assert_not_called()

    def test_reassessment_refuses_it(self):
        out = self.solved("kg", rms=3e-4)
        time.sleep(0.01)
        reject_result(self.run_dir, "CFX residual_unconverged: extra iteration budget 1500 exhausted", {"out": str(out)})
        with mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_cfx_post) as tools, \
                self.assertRaisesRegex(ValueError, "g/s"):
            cfx_runner.reassess_unconverged_case(self.run_dir, "Run_000", n_blades=9, cfx_bin_dir=str(self.root),
                                                 template_cse=str(self.outdated_cse()), review_policy=ReviewPolicy())
        tools.assert_not_called()

    def test_environment_check_reports_it(self):
        missing = self.runner(self.outdated_cse()).validate_environment().metrics["missing"]
        self.assertIn("g/s", missing.get("template_cse", ""))
        self.assertNotIn("template_cse", self.runner(SHIPPED_CSE).validate_environment().metrics["missing"])

    def test_active_learning_does_not_start_with_it(self):
        with mock.patch.multiple(legacy_al, CFX_POST_TEMPLATE=str(self.outdated_cse()),
                                 TRAINING_CSV=str(self.root / "absent.csv"),
                                 CHECKPOINT_META_PATH=str(self.root / "absent.json")), \
                self.assertRaisesRegex(ValueError, "g/s"):
            legacy_al.main_multiobjective_active_learning()


if __name__ == "__main__":
    unittest.main()
