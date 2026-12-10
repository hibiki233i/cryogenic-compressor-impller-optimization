"""Review tier: nearly converged results train the surrogate but never enter a front."""
from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import cfx_runner
import review_records
import NN_NSGA2_ActiveLearning_refactored as legacy_al
from cfx_convergence import REQUIRED, ReviewPolicy, inspect_out, reject_result, review_evidence
from failure_records import classify_cfx_failure_stage, load_run_outcome
from impeller_app.config import AppConfig, RuntimeSettings, SolverPaths, WorkspacePaths, review_policy_dict
from impeller_app.core.pareto import ParetoService
from impeller_app.models import TaskResult
from impeller_app.runner.external import RunnerAPI

EQUATIONS = sorted(REQUIRED)


def out_text(rms, iterations=(1, 2, 3), limit_stop=True, finished=True, spike=None):
    lines = ["FLOW: Flow Analysis 1"]
    for index, iteration in enumerate(iterations):
        lines.append(f" OUTER LOOP ITERATION = {iteration} ( {index + 1})    CPU SECONDS = 1.0E+00")
        lines.append(" | Equation | Rate | RMS Res | Max Res | Linear Solution |")
        value = spike if spike is not None and index == 0 else rms
        for equation in EQUATIONS:
            lines.append(f" | {equation} | 0.95 | {value:.2E} | 1.0E-02 | 5.0E-02 OK|")
    if limit_stop:
        lines.append(" CFD Solver: Run duration reached (Maximum number of outer iterations)")
    if finished:
        lines.append(" This run of the ANSYS CFX Solver has finished.")
    return "\n".join(lines) + "\n"


class FakeSolver:
    """Stands in for cfx5solve: each call writes the OUT/RES of the next residual level."""

    def __init__(self, levels):
        self.levels = list(levels)
        self.calls = []

    def __call__(self, cmd, working_dir, out_file, cancel_event=None):
        self.calls.append(cmd)
        out = Path(out_file)
        out.write_text(out_text(self.levels.pop(0)), encoding="utf-8")
        out.with_suffix(".res").write_bytes(b"res-" + out.name.encode())
        return True, "Success"


def fake_tools(cmd, cwd, cancel_event=None, **_):
    """CFX-Pre writes the .def; CFX-Post writes the five-value result file."""
    exe = Path(cmd[0]).name
    if exe == "cfx5pre.exe":
        script = Path(cmd[-1]).read_text(encoding="utf-8")
        Path(re.search(r"writeCaseFile filename=(\S+),", script).group(1)).write_text("def", encoding="utf-8")
    elif exe == "cfx5post.exe":
        time.sleep(0.01)
        (Path(cwd) / "CFX_Results.txt").write_text("0.8,1.9,10,0.45,2.0", encoding="utf-8")
    return 0


class ReviewPolicyTests(unittest.TestCase):
    def evidence(self, tmp, rms, **kwargs):
        out = Path(tmp) / "case.out"
        out.write_text(out_text(rms, **kwargs), encoding="utf-8")
        return inspect_out(out, 1e-4)

    def test_tiers_by_final_rms(self):
        with tempfile.TemporaryDirectory() as tmp:
            converged = self.evidence(tmp, 5e-5)
            self.assertTrue(converged["accepted"])
            self.assertIsNone(review_evidence(converged, ReviewPolicy()))
            near = self.evidence(tmp, 4e-4)
            self.assertFalse(near["accepted"])
            self.assertTrue(near["iteration_limit_stop"])
            review = review_evidence(near, ReviewPolicy())
            self.assertEqual(set(review["equations_above_threshold"]), REQUIRED)
            self.assertEqual(review["rms_limit"], 1e-3)
            self.assertIsNone(review_evidence(self.evidence(tmp, 2e-3), ReviewPolicy()))
            self.assertIsNone(review_evidence(near, ReviewPolicy(enabled=False)))
            self.assertIsNone(review_evidence(near, None))

    def test_unfinished_run_is_never_reviewed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(review_evidence(self.evidence(tmp, 4e-4, finished=False), ReviewPolicy()))

    def test_spike_and_missing_limit_stop_are_warnings_not_blockers(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = self.evidence(tmp, 4e-4, spike=5e-3, limit_stop=False)
            self.assertEqual(evidence["history"]["count"], 3)
            self.assertEqual(evidence["history"]["max_rms"]["max"], 5e-3)
            review = review_evidence(evidence, ReviewPolicy())
            self.assertTrue(any("history window" in w for w in review["warnings"]))
            self.assertTrue(any("iteration-limit" in w for w in review["warnings"]))

    def test_policy_only_tightens(self):
        for bad in ({"rms_limit": 2e-3}, {"rms_limit": 0}, {"train_weight": 0}, {"train_weight": 1.5},
                    {"history_window": 1}, {"enabled": "yes"}):
            with self.assertRaises(ValueError):
                ReviewPolicy(**bad)
        self.assertEqual(ReviewPolicy.from_value(review_policy_dict(RuntimeSettings())), ReviewPolicy())

    def test_review_message_is_its_own_failure_stage(self):
        self.assertEqual(classify_cfx_failure_stage("CFX residual_review: RMS ..."), "residual_review")
        self.assertEqual(classify_cfx_failure_stage("review_rejected: backflow"), "review_rejected")


class SolveToConvergenceTests(unittest.TestCase):
    def solve(self, root, levels, policy=ReviewPolicy()):
        solver = FakeSolver(levels)
        with mock.patch("cfx_runner._run_monitored_solver", solver):
            result = cfx_runner._solve_to_convergence(root, root / "Impeller.def", root / "bc.ccl", "cfx5solve", 2,
                                                       1e-4, 1500, 500, review_policy=policy)
        return result, solver

    def test_exhausted_budget_within_limit_is_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            (res, evidence, message), solver = self.solve(Path(tmp), [5e-4, 4e-4, 3e-4, 2e-4])
            self.assertEqual(message, "Review")
            self.assertEqual(len(solver.calls), 4)
            self.assertEqual(evidence["classification"], "review")
            self.assertEqual(evidence["review"]["max_rms"], 2e-4)
            self.assertFalse((Path(tmp) / "CFX_INVALID.json").exists())

    def test_exhausted_budget_above_limit_is_discarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            (res, _, message), _ = self.solve(Path(tmp), [5e-3, 4e-3, 3e-3, 2e-3])
            self.assertIsNone(res)
            self.assertIn("residual_unconverged", message)
            self.assertIn("review limit", message)
            self.assertTrue((Path(tmp) / "CFX_INVALID.json").exists())

    def test_strict_policy_when_review_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            (res, _, message), _ = self.solve(Path(tmp), [5e-4, 4e-4, 3e-4, 2e-4], policy=None)
            self.assertIsNone(res)
            self.assertIn("review disabled", message)

    def test_converged_restart_is_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            (res, evidence, message), solver = self.solve(Path(tmp), [5e-4, 5e-5])
            self.assertEqual(message, "Success")
            self.assertEqual(evidence["classification"], "converged")
            self.assertEqual(len(solver.calls), 2)


class PipelineAndDecisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.case = self.root / "Run_000"
        self.case.mkdir()
        (self.root / "Base.cfx").write_text("cfx", encoding="utf-8")

    def pipeline(self, levels):
        solver = FakeSolver(levels)
        with mock.patch("cfx_runner._run_monitored_solver", solver), \
                mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_tools):
            result = cfx_runner.run_cfx_pipeline(str(self.case), "Run_000", p_out=12.0, n_blades=10,
                                                 cfx_bin_dir=str(self.root), template_cfx=str(self.root / "Base.cfx"),
                                                 review_policy=ReviewPolicy())
        return result, solver

    def test_review_result_is_post_processed_reused_and_never_current(self):
        (ok, payload, message), solver = self.pipeline([5e-4, 4e-4, 3e-4, 2e-4])
        self.assertFalse(ok)
        self.assertEqual(payload["cfd_status"], "review")
        self.assertAlmostEqual(payload["MassFlow"], 4.5)
        self.assertIn("residual_review", message)
        result = self.case / "CFX_Results.txt"
        self.assertEqual(cfx_runner.cfx_result_status(result), "review")
        self.assertFalse(cfx_runner.is_current_cfx_result(str(result)))
        (ok, again, _), solver2 = self.pipeline([])
        self.assertFalse(ok)
        self.assertEqual(again["cfd_status"], "review")
        self.assertEqual(solver2.calls, [])

    def record(self, payload):
        names = list(legacy_al.VAR_NAMES)
        row = {name: 1.0 for name in names}
        row.update({k: payload[k] for k in ("Efficiency", "PressureRatio", "Power", "MassFlow", "totalpressureratio")})
        row["is_boundary"] = 0.0
        metadata = json.loads((self.case / cfx_runner.RESULT_METADATA_FILENAME).read_text(encoding="utf-8"))
        review_records.record_review(self.root / "review_records.csv", names, row, source="doe", run_id="Run_000",
                                     case_dir=self.case, review=payload["review"],
                                     out_sha256=metadata["convergence"]["out_sha256"])
        return names

    def decide(self, decision, reason="checked"):
        return review_records.decide_review(self.root / "review_records.csv", self.root / "review_decisions.json",
                                            source="doe", run_id="Run_000", decision=decision, reason=reason)

    def test_accept_makes_success_and_repeat_is_idempotent(self):
        (_, payload, _), _ = self.pipeline([5e-4, 4e-4, 3e-4, 2e-4])
        names = self.record(payload)
        self.assertEqual(len(review_records.pending_training_rows(self.root / "review_records.csv", names)), 1)
        with self.assertRaises(ValueError):
            self.decide("accepted", reason="  ")
        self.decide("accepted")
        self.assertTrue(cfx_runner.is_current_cfx_result(str(self.case / "CFX_Results.txt")))
        self.decide("accepted")  # finishing an interrupted decision is allowed
        with self.assertRaises(ValueError):
            self.decide("rejected")
        self.assertEqual(review_records.summary(self.root / "review_records.csv"),
                         {"pending": 0, "accepted": 1, "rejected": 0})
        self.assertEqual(len(json.loads((self.root / "review_decisions.json").read_text())["decisions"]), 1)

    def test_reject_removes_from_training_and_blocks_resolve(self):
        (_, payload, _), _ = self.pipeline([5e-4, 4e-4, 3e-4, 2e-4])
        names = self.record(payload)
        self.decide("rejected", "backflow grows")
        self.assertIsNone(cfx_runner.cfx_result_status(self.case / "CFX_Results.txt"))
        self.assertTrue(review_records.pending_training_rows(self.root / "review_records.csv", names).empty)
        res, _, message = cfx_runner._solve_to_convergence(self.case, self.case / "x.def", self.case / "bc.ccl",
                                                           "cfx5solve", 2, 1e-4, 1500, 500, review_policy=ReviewPolicy())
        self.assertIsNone(res)
        self.assertIn("review_rejected", message)

    def test_changed_evidence_refuses_decision(self):
        (_, payload, _), _ = self.pipeline([5e-4, 4e-4, 3e-4, 2e-4])
        self.record(payload)
        out, _ = cfx_runner.latest_pair(self.case)
        with out.open("a", encoding="utf-8") as stream:
            stream.write("tampered\n")
        with self.assertRaises(ValueError):
            self.decide("accepted")

    def test_reassess_historical_discard_post_only(self):
        out = self.case / "CFX_resume_old.out"
        out.write_text(out_text(3e-4), encoding="utf-8")
        out.with_suffix(".res").write_bytes(b"res")
        time.sleep(0.01)
        reject_result(self.case, "CFX residual_unconverged: extra iteration budget 1500 exhausted; point discarded",
                      {"out": str(out)})
        with mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_tools) as tools, \
                mock.patch("cfx_runner._run_monitored_solver") as solver:
            ok, payload, message = cfx_runner.reassess_unconverged_case(
                self.case, "Run_000", n_blades=10, cfx_bin_dir=str(self.root), template_cse="x.cse",
                review_policy=ReviewPolicy())
        solver.assert_not_called()
        self.assertEqual([Path(c.args[0][0]).name for c in tools.call_args_list], ["cfx5post.exe"])
        self.assertFalse(ok)
        self.assertEqual(payload["cfd_status"], "review")
        self.assertFalse((self.case / "CFX_INVALID.json").exists())
        self.assertEqual(len(list((self.case / "reassessed_rejections").rglob("CFX_INVALID.json"))), 1)
        self.assertEqual(cfx_runner.cfx_result_status(self.case / "CFX_Results.txt"), "review")

    def test_reassess_keeps_discard_outside_policy(self):
        out = self.case / "CFX_resume_old.out"
        out.write_text(out_text(3e-3), encoding="utf-8")
        out.with_suffix(".res").write_bytes(b"res")
        time.sleep(0.01)
        reject_result(self.case, "CFX residual_unconverged: extra iteration budget 1500 exhausted", {"out": str(out)})
        with mock.patch("cfx_runner._run_cancellable_process") as tools:
            ok, payload, message = cfx_runner.reassess_unconverged_case(self.case, "Run_000", review_policy=ReviewPolicy())
        tools.assert_not_called()
        self.assertIsNone(payload)
        self.assertTrue((self.case / "CFX_INVALID.json").exists())


class RunnerReviewTests(unittest.TestCase):
    def make_config(self, root: Path) -> AppConfig:
        return AppConfig(
            solver=SolverPaths(powershell_exe=root / "pwsh.exe", geometry_script_path=root / "g.ps1",
                               cfx_bin_dir=root, template_cfx=root / "Base.cfx", template_cse=root / "x.cse"),
            workspace=WorkspacePaths(project_root=root),
            runtime=RuntimeSettings(),
        ).resolved()

    @mock.patch.object(RunnerAPI, "run_geometry_generation",
                       return_value=TaskResult(status="succeeded", message="geometry ok"))
    def test_doe_review_is_neither_success_nor_failure_until_decided(self, _geometry):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Base.cfx").write_text("cfx", encoding="utf-8")
            config = self.make_config(root)
            runner = RunnerAPI(config)
            sample = runner.generate_lhs_samples(1)[0]
            with mock.patch("cfx_runner._run_monitored_solver", FakeSolver([5e-4, 4e-4, 3e-4, 2e-4])), \
                    mock.patch("cfx_runner._run_cancellable_process", side_effect=fake_tools):
                result = runner.run_doe_sample(0, sample)
            self.assertEqual(result.status, "review")
            training = config.workspace.training_csv
            self.assertTrue(not training.exists() or pd.read_csv(training).empty)
            outcome = load_run_outcome(config.workspace.failure_records_csv, source="doe", run_id="Run_000")
            self.assertEqual(outcome["status"], "review")
            self.assertEqual(review_records.summary(config.workspace.review_records_csv)["pending"], 1)

            # Recovery keeps it as review: not a training row, not retried.
            with mock.patch("cfx_runner._run_monitored_solver") as solver:
                recovery = runner._recover_doe_progress()
            solver.assert_not_called()
            self.assertEqual(recovery["review_runs"], 1)
            self.assertEqual(recovery["rows"], [])
            self.assertNotIn(0, recovery["retry_indices"])

            decided = runner.review_decision("doe", "Run_000", "accepted", "P-Mass flat, monitors steady")
            self.assertEqual(decided.status, "succeeded")
            self.assertEqual(len(pd.read_csv(training)), 1)
            runner.review_decision("doe", "Run_000", "accepted", "again")  # idempotent, no duplicate row
            self.assertEqual(len(pd.read_csv(training)), 1)
            self.assertEqual(load_run_outcome(config.workspace.failure_records_csv, source="doe",
                                              run_id="Run_000")["status"], "succeeded")
            with mock.patch("cfx_runner._run_monitored_solver") as solver:
                self.assertEqual(len(runner._recover_doe_progress()["rows"]), 1)
            solver.assert_not_called()


class SurrogateAndFrontTests(unittest.TestCase):
    def test_pending_reviews_train_with_reduced_weight_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review_records.csv"
            names = list(legacy_al.VAR_NAMES)
            mid = (legacy_al.L_BOUNDS + legacy_al.U_BOUNDS) / 2.0
            row = dict(zip(names, mid))
            row.update(Efficiency=0.8, PressureRatio=1.9, Power=100.0, MassFlow=4.0, totalpressureratio=2.0,
                       is_boundary=0.0)
            review_records.record_review(path, names, row, source="active_learning", run_id="AL_001",
                                         case_dir=tmp, review={"max_rms": 2e-4})
            scaler_x = legacy_al.make_categorical_nbl_scaler(names, legacy_al.L_BOUNDS, legacy_al.U_BOUNDS)
            scaler_x.fit(np.vstack([legacy_al.L_BOUNDS, legacy_al.U_BOUNDS]))
            from sklearn.preprocessing import MinMaxScaler
            scaler_y = MinMaxScaler().fit(np.array([[0.5, 1.5, 3.0], [0.9, 2.5, 5.0]]))
            X_tr = scaler_x.transform(np.vstack([legacy_al.L_BOUNDS, legacy_al.U_BOUNDS]))  # one-hot nBl widens rows
            Y_tr = np.zeros((2, 3))
            with mock.patch.object(legacy_al, "REVIEW_RECORDS_CSV", str(path)):
                out = legacy_al.augment_with_review_labels(X_tr, Y_tr, np.zeros(2), np.ones(2), scaler_x, scaler_y,
                                                           exclude=(np.empty((0, len(names))),))
                self.assertEqual(out[4], 1)
                self.assertEqual(out[0].shape[0], 3)
                np.testing.assert_allclose(out[3], [1.0, 1.0, 0.25])
                # Already a verified pool point: never duplicated as a provisional label.
                again = legacy_al.augment_with_review_labels(X_tr, Y_tr, np.zeros(2), None, scaler_x, scaler_y,
                                                             exclude=(mid[None, :],))
                self.assertEqual(again[4], 0)
                with mock.patch.object(legacy_al, "CFX_REVIEW_POLICY", {"enabled": False}):
                    self.assertEqual(legacy_al.augment_with_review_labels(
                        X_tr, Y_tr, np.zeros(2), None, scaler_x, scaler_y, exclude=())[4], 0)

    def test_pareto_service_adds_accepted_and_never_pending_reviews(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = AppConfig(workspace=WorkspacePaths(project_root=root)).resolved()
            service = ParetoService(config)
            names = list(service.pareto.VAR_NAMES)
            base = pd.DataFrame([{**{n: 1.0 for n in names}, "Efficiency": 0.7, "totalpressureratio": 2.0,
                                  "Power": 90.0, "MassFlow": 4.0, "is_boundary": 0.0}])
            path = config.workspace.review_records_csv
            for run_id, value in (("Run_001", 2.0), ("Run_002", 3.0)):
                row = {**{n: value for n in names}, "Efficiency": 0.9, "PressureRatio": 1.9, "Power": 99.0,
                       "MassFlow": 4.2, "totalpressureratio": 2.4, "is_boundary": 0.0}
                review_records.record_review(path, names, row, source="doe", run_id=run_id, case_dir=root,
                                             review={})
            frame = review_records.load_review_records(path)
            frame.loc[frame.run_id == "Run_002", "review_status"] = "accepted"
            frame.to_csv(path, index=False)
            merged, added = service._with_accepted_reviews(base)
            self.assertEqual(added, 1)
            self.assertEqual(sorted(merged[names[0]].tolist()), [1.0, 3.0])


if __name__ == "__main__":
    unittest.main()
