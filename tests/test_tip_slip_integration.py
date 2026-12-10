"""Tip-slip wiring through cfx_runner, RunnerAPI, AppConfig and the AL module."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import cfx_runner
import NN_NSGA2_ActiveLearning_refactored as legacy_al
from failure_records import classify_cfx_failure_stage
from impeller_app.config import AppConfig, RuntimeSettings, SolverPaths, TipSlipSettings, WorkspacePaths
from impeller_app.runner.external import RunnerAPI
from tests.test_convergence_policy import make_pair
from tests.test_tip_clearance import TST
from tip_clearance import TipSlipOptions
from tip_clearance.pipeline import REPORT_NAME, TipSlipError

SAMPLE = {
    "d1s": 0.42, "dH": 0.046, "beta1hb": 70.4, "beta1sb": 20.2, "d2": 0.525, "b2": 0.044, "beta2hb": 53.5,
    "beta2sb": 40.3, "Lz": 0.185, "t": 0.0015, "TipClear": 0.000813, "nBl": 9, "rake_te_s": -15.0, "P_out": 12.0,
}


def write_result(directory: Path, tip_report=None) -> Path:
    """Converged OUT/RES + CFX_Results.txt + metadata, as left by a finished run."""
    make_pair(directory)
    result = directory / "CFX_Results.txt"
    result.write_text("0.8,1.9,100,0.4,2.0", encoding="utf-8")
    later = time.time() + 5
    os.utime(result, (later, later))
    cfx_runner._write_result_metadata(str(result), None, tip_slip_report=tip_report)
    return result


class CfxRunnerTipSlipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)

    def run_pipeline(self, tip_slip):
        return cfx_runner.run_cfx_pipeline(str(self.work), "T", p_out=11.5, cfx_bin_dir=str(self.work),
                                           template_cfx=str(self.work / "Base.cfx"), tip_slip=tip_slip)

    def test_result_reuse_respects_boundary_model(self):
        default_dir = self.work / "default"
        default_dir.mkdir()
        result = write_result(default_dir)
        metadata = json.loads((default_dir / cfx_runner.RESULT_METADATA_FILENAME).read_text(encoding="utf-8"))
        self.assertNotIn("boundary_model", metadata)  # unchanged legacy metadata
        self.assertTrue(cfx_runner.is_current_cfx_result(str(result)))
        self.assertTrue(cfx_runner.is_current_cfx_result(str(result), boundary_model="default"))
        self.assertFalse(cfx_runner.is_current_cfx_result(str(result), boundary_model="tip_slip"))

        tip_dir = self.work / "tip"
        tip_dir.mkdir()
        report = {"htip": {"value_mm": 0.813, "source": "design"}, "layers": {"measured_max": 10},
                  "accommodation": {"sigma_v": 0.8, "sigma_t": 0.8}, "operating_point": {"rpm": 10000.0}}
        tip_result = write_result(tip_dir, tip_report=report)
        metadata = json.loads((tip_dir / cfx_runner.RESULT_METADATA_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(metadata["boundary_model"], "tip_slip")
        self.assertEqual(metadata["tip_slip"]["htip_mm"], 0.813)
        self.assertTrue(cfx_runner.is_current_cfx_result(str(tip_result), boundary_model="tip_slip"))
        self.assertFalse(cfx_runner.is_current_cfx_result(str(tip_result), boundary_model="default"))

    @mock.patch("cfx_runner._solve_to_convergence", return_value=(None, None, "stop after setup"))
    @mock.patch("cfx_runner._run_cancellable_process")
    @mock.patch("cfx_runner.build_tip_slip_case")
    def test_enabled_builds_tip_slip_def_instead_of_cfx_pre(self, build, pre, solve):
        ok, payload, message = self.run_pipeline({"enabled": True, "rpm": 10500.0, "design_tip_clearance_m": 0.0008})
        self.assertEqual((ok, payload, message), (False, None, "stop after setup"))
        pre.assert_not_called()
        args = build.call_args.args
        self.assertEqual(Path(args[1]).name, "Impeller_Mesh.gtm")
        self.assertEqual(Path(args[2]).name, "Impeller.def")
        self.assertIsInstance(args[3], TipSlipOptions)
        self.assertEqual((args[3].rpm, args[3].design_tip_clearance_m, args[4]), (10500.0, 0.0008, 11.5))
        self.assertIn("MyBackPressure = 11.5 [Pa]", (self.work / "update_bc.ccl").read_text(encoding="utf-8"))
        solve.assert_called_once()

    @mock.patch("cfx_runner._run_cancellable_process")
    @mock.patch("cfx_runner.build_tip_slip_case", side_effect=TipSlipError("template lacks hJump"))
    def test_build_failure_is_classified_as_solver_setup(self, build, pre):
        ok, _, message = self.run_pipeline({"enabled": True})
        self.assertFalse(ok)
        self.assertIn("template lacks hJump", message)
        self.assertEqual(classify_cfx_failure_stage(message), "solver_setup")
        pre.assert_not_called()

    @mock.patch("cfx_runner._run_cancellable_process", return_value=0)
    @mock.patch("cfx_runner.build_tip_slip_case")
    def test_disabled_keeps_cfx_pre_path(self, build, pre):
        (self.work / REPORT_NAME).write_text("{}", encoding="utf-8")  # stale report from an aborted tip run
        for tip_slip in (None, {"enabled": False, "tip_layers_mode": "manual"}):
            ok, _, message = self.run_pipeline(tip_slip)
            self.assertFalse(ok)
            self.assertIn("未找到 .def", message)
        build.assert_not_called()
        self.assertIn("cfx5pre", pre.call_args.args[0][0])
        self.assertFalse((self.work / REPORT_NAME).exists())

    @mock.patch("cfx_runner._solve_to_convergence")
    @mock.patch("cfx_runner.build_tip_slip_case")
    def test_existing_solution_from_other_model_is_not_mixed(self, build, solve):
        make_pair(self.work)
        ok, _, message = self.run_pipeline({"enabled": True})
        self.assertFalse(ok)
        self.assertIn("boundary-model mismatch", message)
        self.assertEqual(classify_cfx_failure_stage(message), "infrastructure")
        (self.work / REPORT_NAME).write_text("{}", encoding="utf-8")
        ok, _, message = self.run_pipeline(None)
        self.assertIn("boundary-model mismatch", message)
        build.assert_not_called()
        solve.assert_not_called()


class ConfigTipSlipTests(unittest.TestCase):
    def test_defaults_disabled_and_old_configs_load(self):
        config = AppConfig.from_dict({"runtime": {"rpm": 9500.0}})
        self.assertFalse(config.tip_slip.enabled)
        options = config.legacy_overrides()["TIP_SLIP_SETTINGS"]
        self.assertEqual((options["enabled"], options["rpm"]), (False, 9500.0))
        self.assertIsNone(TipSlipOptions.from_value(options))

    def test_round_trip_and_path_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = AppConfig(
                workspace=WorkspacePaths(project_root=root),
                runtime=RuntimeSettings(rpm=10500.0),
                tip_slip=TipSlipSettings(enabled=True, ccl_template="templates/slip.def", tip_layers_mode="manual",
                                         tip_layers=12, htip_source="manual", htip_mm=0.75, sigma_v=0.9, sigma_t=0.6,
                                         shroud_twall_profile_csv="profiles/Twall.csv"),
            )
            target = config.save(root / "config.json")
            restored = AppConfig.load(target)
            self.assertEqual(restored.tip_slip, config.tip_slip)
            options = restored.tip_slip_options()
            self.assertEqual(Path(options["ccl_template"]), root / "templates" / "slip.def")
            self.assertEqual(Path(options["shroud_twall_profile_csv"]), root / "profiles" / "Twall.csv")
            self.assertEqual((options["split_python"], options["rpm"]), ("", 10500.0))
            self.assertEqual(TipSlipOptions.from_value(options).layer_override(), 12)


class RunnerTipSlipTests(unittest.TestCase):
    def make_config(self, root: Path, **tip) -> AppConfig:
        template = root / "new_base.tst"
        template.write_bytes(TST.encode())
        return AppConfig(
            solver=SolverPaths(powershell_exe=root / "pwsh.exe", geometry_script_path=root / "Run-GeometryMeshing.ps1",
                               cfx_bin_dir=root / "cfx-bin", template_cfx=root / "BaseModel.cfx",
                               template_cse=root / "Extract_Results.cse", turbogrid_template=template),
            workspace=WorkspacePaths(project_root=root),
            runtime=RuntimeSettings(rpm=10000.0),
            tip_slip=TipSlipSettings(**tip),
        ).resolved()

    def test_geometry_command_uses_patched_template_only_when_overriding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "Runs" / "Run_000"
            run.mkdir(parents=True)
            for tip, expected in (({}, root / "new_base.tst"),
                                  ({"enabled": True}, root / "new_base.tst"),
                                  ({"enabled": True, "tip_layers_mode": "manual", "tip_layers": 12},
                                   run / "turbogrid_template_tip12L.tst")):
                cmd = RunnerAPI(self.make_config(root, **tip)).build_geometry_command(run, SAMPLE)
                self.assertEqual(Path(cmd[cmd.index("-TurboGridTemplate") + 1]), expected)
            self.assertIn("Number Of Shroud Tip Elements = 12", expected.read_text())

    def test_invalid_layer_override_fails_geometry_as_infrastructure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.make_config(root, enabled=True, tip_layers_mode="manual", tip_layers=200)
            result = RunnerAPI(config).run_geometry_generation(root / "Runs" / "Run_000", SAMPLE, run_id="Run_000")
            self.assertEqual(result.status, "failed")
            self.assertIn("infrastructure", result.message)

    @mock.patch("impeller_app.runner.external.run_cfx_pipeline", return_value=(False, None, "stop"))
    def test_cfx_case_receives_case_specific_options(self, run_cfx):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            RunnerAPI(self.make_config(root)).run_cfx_case(root, "Run_000", 12.0, 9, sample=SAMPLE)
            self.assertIsNone(run_cfx.call_args.kwargs["tip_slip"])
            RunnerAPI(self.make_config(root, enabled=True, sigma_v=0.85)).run_cfx_case(root, "Run_000", 12.0, 9, sample=SAMPLE)
            options = run_cfx.call_args.kwargs["tip_slip"]
            self.assertEqual((options.design_tip_clearance_m, options.sigma_v, options.rpm), (0.000813, 0.85, 10000.0))

    def test_validate_environment_lists_tip_slip_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.make_config(root, enabled=True, ccl_template="missing.ccl", shroud_twall_profile_csv="none.csv",
                                      split_python="nopython.exe", tip_layers_mode="manual", tip_layers=8)
            missing = RunnerAPI(config).validate_environment().metrics["missing"]
            for key in ("tip_slip_ccl_template", "tip_slip_profile_csv", "tip_slip_split_python", "tip_slip_cfx5gtmconv"):
                self.assertIn(key, missing)
            self.assertNotIn("tip_slip_turbogrid_layers", missing)
            disabled = RunnerAPI(self.make_config(root)).validate_environment().metrics["missing"]
            self.assertFalse([k for k in disabled if k.startswith("tip_slip")])


class ActiveLearningTipSlipTests(unittest.TestCase):
    def test_single_cfd_passes_layers_and_case_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "new_base.tst"
            template.write_bytes(TST.encode())
            settings = {"enabled": True, "tip_layers_mode": "manual", "tip_layers": 7, "rpm": 10000.0}
            x = (np.asarray(legacy_al.L_BOUNDS) + np.asarray(legacy_al.U_BOUNDS)) / 2.0
            capture = mock.Mock(return_value=SimpleNamespace(returncode=0, stdout="", stderr=""))
            with mock.patch.multiple(legacy_al, TIP_SLIP_SETTINGS=settings, TURBOGRID_TEMPLATE=str(template),
                                     AL_WORKING_BASE=str(root), _run_cancellable_capture=capture), \
                    mock.patch.object(legacy_al, "run_cfx_pipeline", return_value=(False, None, "stop")) as run_cfx:
                success, *_ = legacy_al.run_single_cfd(x, "AL_001")
            self.assertFalse(success)
            cmd = capture.call_args.args[0]
            self.assertEqual(Path(cmd[cmd.index("-TurboGridTemplate") + 1]), root / "AL_001" / "turbogrid_template_tip7L.tst")
            options = run_cfx.call_args.kwargs["tip_slip"]
            tip_index = legacy_al.VAR_NAMES.index("TipClear")
            self.assertAlmostEqual(options.design_tip_clearance_m, float(x[tip_index]))

            with mock.patch.multiple(legacy_al, TIP_SLIP_SETTINGS={"enabled": False}, TURBOGRID_TEMPLATE=str(template),
                                     AL_WORKING_BASE=str(root), _run_cancellable_capture=capture), \
                    mock.patch.object(legacy_al, "run_cfx_pipeline", return_value=(False, None, "stop")) as run_cfx:
                legacy_al.run_single_cfd(x, "AL_002")
            cmd = capture.call_args.args[0]
            self.assertEqual(Path(cmd[cmd.index("-TurboGridTemplate") + 1]), template)
            self.assertIsNone(run_cfx.call_args.kwargs["tip_slip"])


if __name__ == "__main__":
    unittest.main()
