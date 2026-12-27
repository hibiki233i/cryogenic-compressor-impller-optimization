"""Cross-validation measures the surrogate; it must never replace the model saved for use."""
from __future__ import annotations

import dataclasses
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import NN_NSGA2_ActiveLearning_refactored as legacy_al
from design_variables import write_performance_data_metadata
from impeller_app.config import AppConfig, WorkspacePaths
from impeller_app.core.active_learning import ActiveLearningService
from impeller_app.core.artifacts import validate_model_bundle


def synthetic_doe(rows=80):
    """Smooth made-up responses on random designs, on both sides of the 3.6 g/s limit."""
    rng = np.random.default_rng(7)
    low, high = np.array(legacy_al.L_BOUNDS, float), np.array(legacy_al.U_BOUNDS, float)
    unit = rng.random((rows, len(low)))
    x = legacy_al.snap_discrete_vars(low + unit * (high - low))
    return x, 0.60 + 0.15 * unit[:, 0], 1.6 + 0.4 * unit[:, 1], 3.2 + 0.8 * unit[:, 2]


class ModelFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The service configures the shared AL module and one environment variable.
        module_state = dict(vars(legacy_al))
        self.addCleanup(lambda: vars(legacy_al).update(module_state))
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        legacy_al.CFG = dataclasses.replace(legacy_al.CFG, cv_max_epochs=2)

    def test_cross_validation_leaves_the_saved_model_alone(self):
        saved = self.root / "best_regressor.pth"
        saved.write_bytes(b"the production model")
        legacy_al.BEST_REG_PATH = str(saved)
        x, eff, pr, flow = synthetic_doe()
        folds, summary = legacy_al.run_kfold_surrogate_validation(
            x, np.column_stack([eff, pr, flow]), (flow < 3.6).astype(float), al_iter=0, cfg=legacy_al.CFG)
        self.assertEqual((summary["cv_status"], len(folds)), ("completed", 5))
        self.assertEqual(saved.read_bytes(), b"the production model")

    def test_training_without_a_path_saves_to_the_configured_model(self):
        # Resolved when called: the default must not freeze the path known at import.
        legacy_al.BEST_REG_PATH = str(self.root / "configured.pth")
        x, y, w = np.zeros((4, 3)), np.zeros((4, 3)), np.zeros(4)
        legacy_al.train_regressor(x, y, w, x, y, w, max_epochs=1, random_seed=1)
        self.assertTrue((self.root / "configured.pth").exists())

    def test_trained_model_is_accepted_with_its_manifest(self):
        x, eff, pr, flow = synthetic_doe()
        frame = pd.DataFrame(x, columns=legacy_al.VAR_NAMES)
        frame["Efficiency"], frame["totalpressureratio"], frame["Power"], frame["MassFlow"] = eff, pr, 100.0, flow
        frame["is_boundary"] = (flow < 3.6).astype(float)
        config = AppConfig(workspace=WorkspacePaths(project_root=self.root)).resolved()
        ws = config.workspace
        frame.to_csv(ws.training_csv, index=False)
        write_performance_data_metadata(ws.training_csv)

        result = ActiveLearningService(config).train_surrogate()

        self.assertEqual(result.status, "succeeded", result.message)
        held_out = pd.read_csv(self.root / "fixed_test_set.csv")
        pool = frame[~frame["d2"].round(10).isin(held_out["d2"].round(10))]
        validate_model_bundle(ws.best_regressor_pth, ws.scaler_x_pkl, ws.scaler_y_pkl, pool,
                              legacy_al.VAR_NAMES, legacy_al.SURROGATE_OUTPUT_NAMES)


if __name__ == "__main__":
    unittest.main()
