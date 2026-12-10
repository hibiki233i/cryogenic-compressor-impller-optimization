"""Offscreen checks: cheap live-results refresh, review actions and convergence settings."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication, QDialogButtonBox
    from impeller_app.gui.main import MainWindow
except ImportError:
    QApplication = None


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class ReviewAndLiveGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from impeller_app.config import AppConfig, WorkspacePaths
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        loader = patch("impeller_app.gui.main.AppConfig.load",
                       return_value=AppConfig(workspace=WorkspacePaths(project_root=self.root)))
        loader.start()
        self.addCleanup(loader.stop)
        starter = patch("impeller_app.gui.live_results.LiveResultsPage.start")
        starter.start()
        self.addCleanup(starter.stop)
        self.window = MainWindow()
        self.addCleanup(self._close)

    def _close(self):
        with patch.object(self.window, "_persist_current_config"):
            self.window.close()

    def test_chart_reuses_series_and_skips_identical_data(self):
        chart = self.window.live_results.scatter
        cloud = [(0.7 + i * 1e-5, 1.4 + (i % 50) * 1e-3) for i in range(5000)]
        self.assertTrue(chart.render_series("t", "x", "y", [("a", "#ffffff", cloud)], scatter=True))
        series = list(chart._series)
        self.assertEqual(series[0].count(), 5000)
        self.assertFalse(chart.render_series("t", "x", "y", [("a", "#ffffff", cloud)], scatter=True))
        self.assertTrue(chart.render_series("t", "x", "y", [("a", "#ffffff", cloud[:10]), ("b", "#000000", [(0.8, 1.5)])],
                                            scatter=True))
        self.assertIs(chart._series[0], series[0])  # same object, points swapped in place
        self.assertEqual([s.count() for s in chart._series], [10, 1])
        chart.render_series("t", "x", "y", [], scatter=True)
        self.assertEqual(chart._series, [])

    def test_unchanged_snapshot_is_not_redrawn(self):
        from impeller_app.core.live_results import ResultsSnapshot, SampleSnapshot
        page = self.window.live_results
        rows = [(0.8, 1.4, 3.6, 100, 12, 10, 0)] * 200
        first = ResultsSnapshot(samples={"doe": SampleSnapshot(source="f", count=200, points=[(0.8, 1.4)], rows=rows)},
                                signature=("same",))
        page._snapshot = first
        page._render()
        self.assertEqual(page.table.rowCount(), 200)
        second = ResultsSnapshot(samples=first.samples, signature=("same",))
        page._job_generation = page._generation

        class Done:
            def deleteLater(self):
                pass
        page._job = Done()
        with patch.object(page.scatter, "render_series") as redraw, patch.object(page.table, "set_rows") as rows_set:
            page._received(second)
        redraw.assert_not_called()
        rows_set.assert_not_called()
        self.assertIs(page._snapshot, second)

    def test_task_output_bursts_are_coalesced(self):
        from impeller_app.models import TaskUpdate
        page = self.window.live_results
        page.show_event(TaskUpdate("running", "line 1", progress=0.1))
        self.assertIn("line 1", page.message.text())
        page.show_event(TaskUpdate("running", "line 2", progress=0.2))
        self.assertIn("line 1", page.message.text())  # deferred, not dropped
        self.assertTrue(page._event_timer.isActive())
        deadline = time.monotonic() + 2
        while page._event_timer.isActive() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIn("line 2", page.message.text())
        self.assertEqual(page.progress.value(), 200)

    def test_polling_only_while_visible(self):
        page = self.window.live_results
        page._stopped = False
        page._sync_timer()
        self.assertFalse(page.timer.isActive())  # window never shown
        self.window.show()
        self.window.navigation.setCurrentRow(self.window._tab_indexes["tab_results"])
        self.app.processEvents()
        with patch.object(page, "refresh_now"):
            page._sync_timer()
            self.assertTrue(page.timer.isActive())
            self.window.navigation.setCurrentRow(self.window._tab_indexes["tab_environment"])
            self.app.processEvents()
        self.assertFalse(page.timer.isActive())

    def test_convergence_settings_round_trip_and_validation(self):
        window = self.window
        window.cfx_residual_threshold.setValue(5e-5)
        window.cfx_max_extra_iterations.setValue(2000)
        window.cfx_review_rms_limit.setValue(5e-4)
        window.cfx_review_train_weight.setValue(0.5)
        runtime = window._current_config().runtime
        self.assertEqual((runtime.cfx_residual_threshold, runtime.cfx_max_extra_iterations), (5e-5, 2000))
        self.assertEqual((runtime.cfx_review_rms_limit, runtime.cfx_review_train_weight), (5e-4, 0.5))
        window.cfx_review_rms_limit.setValue(1e-5)
        with self.assertRaises(ValueError):
            window._current_config()
        window.cfx_review_enabled.setChecked(False)
        self.assertFalse(window.cfx_review_rms_limit.isEnabled())
        self.assertFalse(window._current_config().runtime.cfx_review_enabled)

    def test_review_button_only_for_review_cases_in_task_workspace(self):
        from impeller_app.core.cases import CaseDetail, CaseRecord
        from impeller_app.gui.cases import CasesPage
        page = CasesPage(self.window.config)  # standalone: no main-window handler or modal dialog
        self.addCleanup(page.stop)
        record = CaseRecord("doe", "Run_007", self.root, status="review", exists=True)
        page.detail = CaseDetail(record, result_state="review")
        page._render_detail()
        self.assertFalse(page.review_button.isHidden())
        self.assertTrue(page.review_button.isEnabled())
        self.assertIn("略未收敛", page.notice.text())
        emitted = []
        page.review_requested.connect(lambda source, run: emitted.append((source, run)))
        page._request_review()
        self.assertEqual(emitted, [("doe", "Run_007")])
        page.decisions_enabled = False
        page._render_detail()
        self.assertFalse(page.review_button.isEnabled())
        page.detail = CaseDetail(CaseRecord("doe", "Run_008", self.root, status="succeeded"), result_state="verified")
        page._render_detail()
        self.assertTrue(page.review_button.isHidden())

    def test_review_dialog_requires_choice_and_reason(self):
        from impeller_app.gui.review_dialog import ReviewDecisionDialog
        dialog = ReviewDecisionDialog({"source": "doe", "run_id": "Run_007", "max_rms": 3e-4, "threshold": 1e-4,
                                       "rms_limit": 1e-3, "equations_above_threshold": '{"P-Mass": 0.0003}',
                                       "warnings": '["Residuals exceeded the review limit"]',
                                       "Efficiency": 0.81, "totalpressureratio": 2.1, "MassFlow": 3.9, "Power": 95})
        ok = dialog.buttons.button(QDialogButtonBox.Ok)
        self.assertFalse(ok.isEnabled())
        dialog.reject_choice.setChecked(True)
        self.assertFalse(ok.isEnabled())
        dialog.reason.setPlainText("出口回流持续扩大")
        self.assertTrue(ok.isEnabled())
        self.assertEqual((dialog.decision(), dialog.reason_text()), ("rejected", "出口回流持续扩大"))


if __name__ == "__main__":
    unittest.main()
