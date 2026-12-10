from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from dataclasses import fields
from pathlib import Path


@dataclass
class SolverPaths:
    powershell_exe: Path = Path(r"C:\Program Files\PowerShell\7\pwsh.exe")
    geometry_script_path: Path = Path("Run-GeometryMeshing.ps1")
    cfturbo_exe: Path = Path(r"C:\Program Files\CFturbo 2025.2.2\CFturbo.exe")
    turbogrid_exe: Path = Path(r"D:\ANSYS Inc\v251\TurboGrid\bin\cfxtg.exe")
    cfx_bin_dir: Path = Path(r"D:\ANSYS Inc\v251\CFX\bin")
    template_cfx: Path = Path("Templates/BaseModel.cfx")
    template_cse: Path = Path("cfx_post/Extract_Results.cse")
    base_cft: Path = Path("Templates/0908-2.cft")
    cft_batch_template: Path = Path("Templates/BaseModel.cft-batch")
    # First-launch default only. Once the GUI saves its Environment settings,
    # that persisted value is passed explicitly to Run-GeometryMeshing.ps1.
    turbogrid_template: Path = Path("Templates/new_base.tst")


@dataclass
class WorkspacePaths:
    project_root: Path = Path.cwd()
    doe_runs_dir: Path = Path("Runs")
    active_learning_runs_dir: Path = Path("ActiveLearning_Runs")
    training_csv: Path = Path("Compressor_Training_Data.csv")
    design_variables_json: Path = Path("design_variables.json")
    extra_samples_json: Path = Path("extra_samples.json")
    pool_checkpoint_csv: Path = Path("al_training_pool_checkpoint.csv")
    checkpoint_meta_json: Path = Path("al_checkpoint_meta.json")
    failed_points_npy: Path = Path("failed_points.npy")
    failure_records_csv: Path = Path("failure_records.csv")
    # Results that missed the strict RMS target by a small margin (status=review):
    # provisional, down-weighted training labels kept apart from every front.
    review_records_csv: Path = Path("review_records.csv")
    review_decisions_json: Path = Path("review_decisions.json")
    hv_history_csv: Path = Path("hv_history.csv")
    hv_plot_png: Path = Path("hv_convergence.png")
    surrogate_metrics_csv: Path = Path("surrogate_validation_history.csv")
    cv_fold_metrics_csv: Path = Path("surrogate_cv_fold_history.csv")
    fixed_test_predictions_csv: Path = Path("fixed_test_predictions_history.csv")
    al_query_validation_csv: Path = Path("al_query_validation.csv")
    scaler_x_pkl: Path = Path("scaler_X.pkl")
    scaler_y_pkl: Path = Path("scaler_Y.pkl")
    best_regressor_pth: Path = Path("best_regressor.pth")
    geom_warn_clf_pkl: Path = Path("geometry_warning_clf.pkl")
    geometry_feas_clf_pkl: Path = Path("geometry_feasibility_clf.pkl")
    pareto_front_csv: Path = Path("pareto_front_points.csv")
    pareto_plot_png: Path = Path("pareto_front.png")
    pareto_selection_json: Path = Path("pareto_selected_point.json")
    pareto_engineering_csv: Path = Path("pareto_engineering_ranked.csv")
    pareto_engineering_json: Path = Path("pareto_engineering_report.json")
    pareto_export_dir: Path = Path("pareto_cft_cases")
    nsga2_surrogate_pareto_csv: Path = Path("nsga2_surrogate_pareto.csv")
    nsga2_surrogate_summary_json: Path = Path("nsga2_surrogate_summary.json")

    def resolve_all(self) -> "WorkspacePaths":
        root = self.project_root.resolve()
        return WorkspacePaths(
            project_root=root,
            doe_runs_dir=_resolve(root, self.doe_runs_dir),
            active_learning_runs_dir=_resolve(root, self.active_learning_runs_dir),
            training_csv=_resolve(root, self.training_csv),
            design_variables_json=_resolve(root, self.design_variables_json),
            extra_samples_json=_resolve(root, self.extra_samples_json),
            pool_checkpoint_csv=_resolve(root, self.pool_checkpoint_csv),
            checkpoint_meta_json=_resolve(root, self.checkpoint_meta_json),
            failed_points_npy=_resolve(root, self.failed_points_npy),
            failure_records_csv=_resolve(root, self.failure_records_csv),
            review_records_csv=_resolve(root, self.review_records_csv),
            review_decisions_json=_resolve(root, self.review_decisions_json),
            hv_history_csv=_resolve(root, self.hv_history_csv),
            hv_plot_png=_resolve(root, self.hv_plot_png),
            surrogate_metrics_csv=_resolve(root, self.surrogate_metrics_csv),
            cv_fold_metrics_csv=_resolve(root, self.cv_fold_metrics_csv),
            fixed_test_predictions_csv=_resolve(root, self.fixed_test_predictions_csv),
            al_query_validation_csv=_resolve(root, self.al_query_validation_csv),
            scaler_x_pkl=_resolve(root, self.scaler_x_pkl),
            scaler_y_pkl=_resolve(root, self.scaler_y_pkl),
            best_regressor_pth=_resolve(root, self.best_regressor_pth),
            geom_warn_clf_pkl=_resolve(root, self.geom_warn_clf_pkl),
            geometry_feas_clf_pkl=_resolve(root, self.geometry_feas_clf_pkl),
            pareto_front_csv=_resolve(root, self.pareto_front_csv),
            pareto_plot_png=_resolve(root, self.pareto_plot_png),
            pareto_selection_json=_resolve(root, self.pareto_selection_json),
            pareto_engineering_csv=_resolve(root, self.pareto_engineering_csv),
            pareto_engineering_json=_resolve(root, self.pareto_engineering_json),
            pareto_export_dir=_resolve(root, self.pareto_export_dir),
            nsga2_surrogate_pareto_csv=_resolve(root, self.nsga2_surrogate_pareto_csv),
            nsga2_surrogate_summary_json=_resolve(root, self.nsga2_surrogate_summary_json),
        )


@dataclass
class RuntimeSettings:
    cfx_cores: int = 8
    cfx_residual_threshold: float = 1e-4
    cfx_max_extra_iterations: int = 1500
    cfx_restart_chunk: int = 500
    # Review tier: after the whole restart budget, a normally finished run whose
    # every reported RMS stays within cfx_review_rms_limit is post-processed and
    # kept as status=review (training only, down-weighted; never in a front).
    cfx_review_enabled: bool = True
    cfx_review_rms_limit: float = 1e-3
    cfx_review_train_weight: float = 0.25
    cfx_review_history_window: int = 200
    rpm: float = 10000.0
    mass_flow: float = 0.0036
    alpha0: float = 0.0
    optimization_outlet_static_pressure_pa: float = 12.0
    operating_point_pressure_tolerance_pa: float = 0.25
    default_invalid_flow_g_s: float = 0.1
    default_discard_flow_g_s: float = 0.0001
    default_boundary_flow_g_s: float = 3.6
    default_min_efficiency: float = 0.60
    default_min_power: float = 60.0
    default_min_d2_d1s_gap: float = 0.070
    default_max_le_sweep_diff: float = 52.0
    default_max_exit_angle_diff: float = 13.5
    default_min_rake_te_s_nbl_9: float = -18.0
    default_min_rake_te_s_nbl_10: float = -19.0
    default_min_rake_te_s_nbl_11: float = -20.0
    default_min_rake_te_s_nbl_12: float = -21.0
    doe_initial_samples: int = 300
    doe_target_samples: int = 300
    active_learning_additional_iters: int = 1
    pareto_geom_safe_threshold: float = 0.45
    sobol_fixed_nbl: int = 10
    sobol_base_n: int = 2048
    sobol_use_al_samples: bool = False
    sobol_tag: str = "default"


@dataclass
class TipSlipSettings:
    """Tip-clearance slip / temperature-jump correction (off by default).

    Optional paths are plain strings: "" means "use the default" (bundled CCL
    template, the template's own wall-temperature profile, auto-detected Python).
    """

    enabled: bool = False
    ccl_template: str = ""
    tip_layers_mode: str = "template"
    tip_layers: int = 10
    htip_source: str = "design"
    htip_mm: float = 0.7
    sigma_v: float = 0.8
    sigma_t: float = 0.8
    shroud_twall_profile_csv: str = ""
    split_python: str = ""
    verify_split: bool = True

    def resolved(self, root: Path) -> "TipSlipSettings":
        def path_or_empty(value: str) -> str:
            text = str(value or "").strip()
            return str(_resolve(root, Path(text))) if text else ""

        return TipSlipSettings(
            enabled=bool(self.enabled),
            ccl_template=path_or_empty(self.ccl_template),
            tip_layers_mode=self.tip_layers_mode,
            tip_layers=int(self.tip_layers),
            htip_source=self.htip_source,
            htip_mm=float(self.htip_mm),
            sigma_v=float(self.sigma_v),
            sigma_t=float(self.sigma_t),
            shroud_twall_profile_csv=path_or_empty(self.shroud_twall_profile_csv),
            split_python=path_or_empty(self.split_python),
            verify_split=bool(self.verify_split),
        )


@dataclass
class AppConfig:
    solver: SolverPaths = field(default_factory=SolverPaths)
    workspace: WorkspacePaths = field(default_factory=WorkspacePaths)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    tip_slip: TipSlipSettings = field(default_factory=TipSlipSettings)

    def tip_slip_options(self) -> dict:
        """JSON-friendly runtime options for cfx_runner / the legacy AL module.

        Always a dict (``{"enabled": False, ...}`` when off) so a cached legacy
        module never keeps a stale enabled setting.
        """
        cfg = self.resolved()
        payload = _dataclass_to_dict(cfg.tip_slip)
        payload["rpm"] = float(cfg.runtime.rpm)
        return payload

    def resolved(self) -> "AppConfig":
        return AppConfig(
            solver=SolverPaths(
                powershell_exe=self.solver.powershell_exe,
                geometry_script_path=_resolve(self.workspace.project_root, self.solver.geometry_script_path),
                cfturbo_exe=self.solver.cfturbo_exe,
                turbogrid_exe=self.solver.turbogrid_exe,
                cfx_bin_dir=self.solver.cfx_bin_dir,
                template_cfx=_resolve(self.workspace.project_root, self.solver.template_cfx),
                template_cse=_resolve(self.workspace.project_root, self.solver.template_cse),
                base_cft=_resolve(self.workspace.project_root, self.solver.base_cft),
                cft_batch_template=_resolve(self.workspace.project_root, self.solver.cft_batch_template),
                turbogrid_template=_resolve(self.workspace.project_root, self.solver.turbogrid_template),
            ),
            workspace=self.workspace.resolve_all(),
            runtime=self.runtime,
            tip_slip=self.tip_slip.resolved(self.workspace.project_root),
        )

    def legacy_overrides(self) -> dict:
        cfg = self.resolved()
        ws = cfg.workspace
        runtime = cfg.runtime
        return {
            "CFX_RESIDUAL_THRESHOLD": float(runtime.cfx_residual_threshold),
            "CFX_MAX_EXTRA_ITERATIONS": int(runtime.cfx_max_extra_iterations),
            "CFX_RESTART_CHUNK": int(runtime.cfx_restart_chunk),
            "CFX_REVIEW_POLICY": review_policy_dict(runtime),
            "REVIEW_RECORDS_CSV": str(ws.review_records_csv),
            "CFX_CORES": int(runtime.cfx_cores),
            "CFX_BIN_DIR": str(cfg.solver.cfx_bin_dir),
            "CFX_TEMPLATE": str(cfg.solver.template_cfx),
            "CFX_POST_TEMPLATE": str(cfg.solver.template_cse),
            "PS_SCRIPT_PATH": str(cfg.solver.geometry_script_path),
            "TURBOGRID_TEMPLATE": str(cfg.solver.turbogrid_template),
            "AL_WORKING_BASE": str(ws.active_learning_runs_dir),
            "TRAINING_CSV": str(ws.training_csv),
            "SCALER_X_PATH": str(ws.scaler_x_pkl),
            "SCALER_Y_PATH": str(ws.scaler_y_pkl),
            "BEST_REG_PATH": str(ws.best_regressor_pth),
            "GEOM_FEAS_CLF_PATH": str(ws.geometry_feas_clf_pkl),
            "HV_CSV_PATH": str(ws.hv_history_csv),
            "HV_PLOT_PATH": str(ws.hv_plot_png),
            "SURROGATE_METRICS_CSV": str(ws.surrogate_metrics_csv),
            "CV_FOLD_METRICS_CSV": str(ws.cv_fold_metrics_csv),
            "TEST_SET_CSV": str(ws.project_root / "fixed_test_set.csv"),
            "FIXED_TEST_PREDICTIONS_CSV": str(ws.fixed_test_predictions_csv),
            "AL_QUERY_VALIDATION_CSV": str(ws.al_query_validation_csv),
            "FAILED_POINTS_PATH": str(ws.failed_points_npy),
            "FAILURE_RECORDS_CSV": str(ws.failure_records_csv),
            "POOL_CHECKPOINT_CSV": str(ws.pool_checkpoint_csv),
            "CHECKPOINT_META_PATH": str(ws.checkpoint_meta_json),
            "DESIGN_VARIABLES_PATH": str(ws.design_variables_json),
            "MIN_VALID_FLOW_G_S": float(runtime.default_invalid_flow_g_s),
            "MIN_DISCARD_FLOW_G_S": float(runtime.default_discard_flow_g_s),
            "BOUNDARY_FLOW_G_S": float(runtime.default_boundary_flow_g_s),
            "MIN_EFFICIENCY": float(runtime.default_min_efficiency),
            "MIN_POWER": float(runtime.default_min_power),
            "OPTIMIZATION_P_OUT": float(runtime.optimization_outlet_static_pressure_pa),
            "OPERATING_POINT_P_OUT_TOLERANCE": float(runtime.operating_point_pressure_tolerance_pa),
            "MIN_D2_D1S_GAP": float(runtime.default_min_d2_d1s_gap),
            "MAX_LE_SWEEP_DIFF": float(runtime.default_max_le_sweep_diff),
            "MAX_EXIT_ANGLE_DIFF": float(runtime.default_max_exit_angle_diff),
            "MIN_RAKE_TE_S_BY_NBL": {
                9: float(runtime.default_min_rake_te_s_nbl_9),
                10: float(runtime.default_min_rake_te_s_nbl_10),
                11: float(runtime.default_min_rake_te_s_nbl_11),
                12: float(runtime.default_min_rake_te_s_nbl_12),
            },
            "TIP_SLIP_SETTINGS": self.tip_slip_options(),
        }

    def to_dict(self) -> dict:
        return {
            "solver": _dataclass_to_dict(self.solver),
            "workspace": _dataclass_to_dict(self.workspace),
            "runtime": _dataclass_to_dict(self.runtime),
            "tip_slip": _dataclass_to_dict(self.tip_slip),
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = default_config_path() if path is None else Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        target = default_config_path() if path is None else Path(path)
        if not target.exists():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict | None) -> "AppConfig":
        payload = payload or {}
        return cls(
            solver=_merge_dataclass(SolverPaths, payload.get("solver", {})),
            workspace=_merge_dataclass(WorkspacePaths, payload.get("workspace", {})),
            runtime=_merge_dataclass(RuntimeSettings, payload.get("runtime", {})),
            tip_slip=_merge_dataclass(TipSlipSettings, payload.get("tip_slip", {})),
        )


def review_policy_dict(runtime: RuntimeSettings) -> dict:
    """The review tier settings in the shape ``cfx_convergence.ReviewPolicy`` takes."""
    return {
        "enabled": bool(runtime.cfx_review_enabled),
        "rms_limit": float(runtime.cfx_review_rms_limit),
        "train_weight": float(runtime.cfx_review_train_weight),
        "history_window": int(runtime.cfx_review_history_window),
    }


def default_config_path() -> Path:
    override = os.environ.get("IMPELLER_APP_CONFIG")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        root = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(root) / "BOUNDYR" / "impeller-app-config.json"
    return Path.home() / ".boundyr" / "impeller-app-config.json"


def _resolve(root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else (root / candidate)


def _coerce_value(field_type, value):
    if field_type is Path or field_type == Path or field_type == "Path":
        return Path(value)
    return value


def _merge_dataclass(cls, payload: dict):
    kwargs = {}
    for item in fields(cls):
        if item.name in payload:
            kwargs[item.name] = _coerce_value(item.type, payload[item.name])
    return cls(**kwargs)


def _dataclass_to_dict(instance) -> dict:
    result = {}
    for item in fields(instance):
        value = getattr(instance, item.name)
        result[item.name] = str(value) if isinstance(value, Path) else value
    return result
