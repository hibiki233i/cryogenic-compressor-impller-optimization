"""Mass flow is exported in g/s whatever unit system the case was solved in."""
from __future__ import annotations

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

    def runner(self, cse) -> RunnerAPI:
        (self.run_dir / "input_parameters.json").write_text(json.dumps(SAMPLE), encoding="utf-8")
        return RunnerAPI(AppConfig(
            solver=SolverPaths(powershell_exe=self.root / "pwsh.exe", geometry_script_path=self.root / "g.ps1",
                               cfx_bin_dir=self.root, template_cfx=self.root / "Base.cfx", template_cse=cse),
            workspace=WorkspacePaths(project_root=self.root), runtime=RuntimeSettings()).resolved())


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
    def recover(self):
        with mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_cfx_post) as tools, \
                mock.patch("cfx_runner._run_monitored_solver") as solver:
            result = self.runner(SHIPPED_CSE).recover_runs()
        solver.assert_not_called()
        self.assertEqual([Path(call.args[0][0]).name for call in tools.call_args_list], ["cfx5post.exe"])
        self.assertEqual(result.status, "succeeded")

    def test_converged_kg_result_is_reextracted_in_grams(self):
        self.extracted("kg", 2)
        self.recover()
        row = pd.read_csv(self.root / "Compressor_Training_Data.csv").iloc[0]
        self.assertAlmostEqual(row.MassFlow, 3.78)
        self.assertEqual(row.is_boundary, 0)

    def test_review_kg_result_is_reextracted_in_grams(self):
        self.extracted("kg", 2, rms=3e-4, classification="review", review={"max_rms": 3e-4})
        (self.run_dir / "cfx_convergence_state.json").write_text(json.dumps(
            {"policy_version": 1, "extra_iterations_reserved": 1500, "attempts": []}), encoding="utf-8")
        self.recover()
        self.assertTrue(pd.read_csv(self.root / "Compressor_Training_Data.csv").empty)
        row = pd.read_csv(self.root / "review_records.csv").iloc[0]
        self.assertEqual(row.review_status, "pending")
        self.assertAlmostEqual(row.MassFlow, 3.78)
        self.assertEqual(row.is_boundary, 0)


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
