"""Offscreen checks for the tip-clearance correction panel on the Environment page."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
    from impeller_app.gui.main import MainWindow
except ImportError:
    QApplication = None

from impeller_app.config import AppConfig, SolverPaths, TipSlipSettings, WorkspacePaths
from tests.test_tip_clearance import TST


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class TipSlipPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def open_window(self, **tip) -> MainWindow:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.template = self.root / "new_base.tst"
        self.template.write_bytes(TST.encode())
        config = AppConfig(
            solver=SolverPaths(turbogrid_template=self.template),
            workspace=WorkspacePaths(project_root=self.root),
            tip_slip=TipSlipSettings(**tip),
        )
        for target in ("impeller_app.gui.main.AppConfig.load", "impeller_app.gui.live_results.LiveResultsPage.start"):
            patcher = patch(target, return_value=config) if target.endswith("load") else patch(target)
            patcher.start()
            self.addCleanup(patcher.stop)
        window = MainWindow()

        def close():
            with patch.object(window, "_persist_current_config"):
                window.close()

        self.addCleanup(close)
        return window

    def test_panel_is_collapsed_until_enabled(self):
        window = self.open_window()
        self.assertFalse(window.tip_slip_enabled.isChecked())
        self.assertTrue(window.tip_slip_details.isHidden())
        self.assertTrue(window.tip_slip_hint.isHidden())
        window.tip_slip_enabled.setChecked(True)
        self.assertFalse(window.tip_slip_details.isHidden())
        self.assertFalse(window.tip_slip_form.isRowVisible(window.tip_layers))
        self.assertFalse(window.tip_slip_form.isRowVisible(window.htip_mm))
        window.tip_layers_mode.setCurrentIndex(window.tip_layers_mode.findData("manual"))
        window.htip_source.setCurrentIndex(window.htip_source.findData("manual"))
        self.assertTrue(window.tip_slip_form.isRowVisible(window.tip_layers))
        self.assertTrue(window.tip_slip_form.isRowVisible(window.htip_mm))

    def test_template_layer_count_is_shown_and_tracks_the_template_path(self):
        window = self.open_window(enabled=True)
        self.assertIn("8", window.tip_layers_template_label.text())
        self.assertIn("Element Count and Size", window.tip_layers_template_label.text())
        self.assertEqual(window.tip_layers_template_label.property("state"), "")
        other = self.root / "twelve.tst"
        other.write_bytes(TST.replace("Shroud Tip Elements = 8", "Shroud Tip Elements = 12").encode())
        window.turbogrid_template.edit.setText(str(other))
        self.assertIn("12", window.tip_layers_template_label.text())
        window.turbogrid_template.edit.setText(str(self.root / "missing.tst"))
        self.assertEqual(window.tip_layers_template_label.property("state"), "error")

    def test_current_config_persists_tip_settings(self):
        window = self.open_window()
        window.tip_slip_enabled.setChecked(True)
        window.tip_layers_mode.setCurrentIndex(window.tip_layers_mode.findData("manual"))
        window.tip_layers.setValue(12)
        window.htip_source.setCurrentIndex(window.htip_source.findData("mesh"))
        window.sigma_v.setValue(0.9)
        window.sigma_t.setValue(0.65)
        window.tip_slip_profile_csv.edit.setText(str(self.root / "Twall.csv"))
        config = window._current_config()
        restored = AppConfig.from_dict(json.loads(json.dumps(config.to_dict())))
        self.assertEqual(restored.tip_slip, TipSlipSettings(
            enabled=True, ccl_template="", tip_layers_mode="manual", tip_layers=12, htip_source="mesh", htip_mm=0.7,
            sigma_v=0.9, sigma_t=0.65, shroud_twall_profile_csv=str(self.root / "Twall.csv"), split_python="",
            verify_split=True))

    def test_saved_settings_populate_the_panel(self):
        window = self.open_window(enabled=True, tip_layers_mode="manual", tip_layers=14, htip_source="manual",
                                  htip_mm=0.95, sigma_v=0.7, sigma_t=0.75)
        self.assertTrue(window.tip_slip_enabled.isChecked())
        self.assertFalse(window.tip_slip_details.isHidden())
        self.assertEqual(window.tip_layers_mode.currentData(), "manual")
        self.assertEqual(window.tip_layers.value(), 14)
        self.assertEqual(window.htip_source.currentData(), "manual")
        self.assertAlmostEqual(window.htip_mm.value(), 0.95)
        self.assertAlmostEqual(window.sigma_v.value(), 0.7)

    def test_language_switch_translates_panel(self):
        window = self.open_window(enabled=True)
        self.assertEqual(window.tip_slip_group.title(), "叶顶间隙滑移 / 温度跳跃修正")
        self.assertIn("模板值", window.tip_layers_template_label.text())
        window._on_language_changed(1)
        self.assertEqual(window.tip_slip_group.title(), "Tip-clearance slip / temperature-jump correction")
        self.assertEqual(window.tip_layers_mode.itemText(0), "Use the TurboGrid template value")
        self.assertIn("Template: 8 layers", window.tip_layers_template_label.text())
        self.assertIn("bundled template", window.tip_slip_ccl_template.edit.placeholderText())


if __name__ == "__main__":
    unittest.main()
