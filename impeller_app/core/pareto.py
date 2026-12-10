from __future__ import annotations

import json
import os
import joblib
from cfx_convergence import digest
from .artifacts import validate_model_bundle
from pathlib import Path

from design_variables import is_current_performance_data, write_performance_data_metadata
from ..config import AppConfig
from ..legacy import export_module, pareto_module
from ..models import TaskResult
from ..runner import RunnerAPI
import review_records
from tip_clearance import case_options
from tip_clearance.pipeline import TipSlipError, build_tip_slip_case

TIP_SLIP_DEF_NAME = "Impeller_TipSlip.def"


class ParetoService:
    def __init__(self, config: AppConfig):
        self.config = config.resolved()
        os.environ["IMPELLER_DESIGN_VARIABLES_PATH"] = str(self.config.workspace.design_variables_json)
        self.pareto = pareto_module()
        if hasattr(self.pareto, "configure_runtime"):
            self.pareto.configure_runtime(str(self.config.workspace.design_variables_json), **self.config.legacy_overrides())
        self.exporter = export_module()

    def _with_accepted_reviews(self, df):
        """Add results a person accepted after review; pending review results never enter a front."""
        names = list(self.pareto.VAR_NAMES)
        accepted = review_records.accepted_rows(self.config.workspace.review_records_csv, names)
        if accepted.empty:
            return df, 0
        columns = list(df.columns)
        known = {tuple(row) for row in df[names].to_numpy(float).round(10)}
        fresh = accepted.loc[[tuple(row) not in known for row in accepted[names].to_numpy(float).round(10)], columns]
        if fresh.empty:
            return df, 0
        merged = self.pareto.pd.concat([df, fresh], ignore_index=True)
        return merged, int(len(fresh))

    def compute_pareto_front(self) -> TaskResult:
        cfg = self.config
        source_csv = (
            cfg.workspace.pool_checkpoint_csv
            if is_current_performance_data(cfg.workspace.pool_checkpoint_csv)
            else cfg.workspace.training_csv
        )
        df, accepted_reviews = self._with_accepted_reviews(self.pareto.load_dataset(str(source_csv)))
        geom_warn_clf = self.pareto.load_geometry_warning_classifier(
            str(cfg.workspace.geometry_feas_clf_pkl)
        )
        front = self.pareto.build_front_dataframe(df, geom_warn_clf=geom_warn_clf, geom_safe_threshold=cfg.runtime.pareto_geom_safe_threshold)
        if len(front) == 0:
            return TaskResult(status="failed", message="No feasible Pareto front could be extracted.")
        ranked = self.pareto.compute_engineering_front_scores(front, df, geom_warn_clf=geom_warn_clf)
        front.to_csv(cfg.workspace.pareto_front_csv, index=False)
        ranked.to_csv(cfg.workspace.pareto_engineering_csv, index=False)
        write_performance_data_metadata(cfg.workspace.pareto_front_csv)
        write_performance_data_metadata(cfg.workspace.pareto_engineering_csv)
        self.pareto.save_pareto_plot(front, str(cfg.workspace.pareto_plot_png))
        report = {
            "source_csv": str(source_csv),
            "source_sha256": digest(source_csv),
            "front_sha256": digest(cfg.workspace.pareto_front_csv),
            "engineering_sha256": digest(cfg.workspace.pareto_engineering_csv),
            "runtime": cfg.to_dict()["runtime"],
            "front_size": int(len(front)),
            "accepted_review_rows_added": accepted_reviews,
            "pending_review_rows_excluded": review_records.summary(cfg.workspace.review_records_csv)["pending"],
            "recommended_front_index": int(ranked.iloc[0]["front_index"]),
            "recommended_engineering_rank": int(ranked.iloc[0]["engineering_rank"]),
        }
        cfg.workspace.pareto_engineering_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            status="succeeded",
            message=f"Computed Pareto front with {len(front)} points.",
            metrics=report,
            artifacts={
                "front_csv": str(cfg.workspace.pareto_front_csv),
                "engineering_csv": str(cfg.workspace.pareto_engineering_csv),
                "plot": str(cfg.workspace.pareto_plot_png),
                "report": str(cfg.workspace.pareto_engineering_json),
            },
        )

    def query_front(self, selection: dict) -> TaskResult:
        cfg = self.config
        result = self.compute_pareto_front()
        if result.status != "succeeded":
            return result
        source_csv = (
            cfg.workspace.pool_checkpoint_csv
            if is_current_performance_data(cfg.workspace.pool_checkpoint_csv)
            else cfg.workspace.training_csv
        )
        df, _ = self._with_accepted_reviews(self.pareto.load_dataset(str(source_csv)))
        front = self.pareto.load_dataset(str(cfg.workspace.pareto_front_csv))
        if selection.get("front_index") is not None:
            ranked = self.pareto.pd.read_csv(cfg.workspace.pareto_engineering_csv)
            payload = self.pareto.exact_front_selection(ranked, int(selection["front_index"]))
        elif selection.get("target_eff") is not None and selection.get("target_pr") is not None:
            validate_model_bundle(cfg.workspace.best_regressor_pth, cfg.workspace.scaler_x_pkl,
                                  cfg.workspace.scaler_y_pkl, df, self.pareto.VAR_NAMES,
                                  self.pareto.SURROGATE_OUTPUT_NAMES)
            model = self.pareto.load_surrogate_model(str(cfg.workspace.best_regressor_pth))
            scaler_x = joblib.load(cfg.workspace.scaler_x_pkl)
            scaler_y = joblib.load(cfg.workspace.scaler_y_pkl)
            payload = self.pareto.inverse_design_search(
                model=model,
                scaler_x=scaler_x,
                scaler_y=scaler_y,
                target_eff=float(selection["target_eff"]),
                target_pr=float(selection["target_pr"]),
                front=front,
                df_all=df,
            )
        else:
            frac = float(selection.get("curve_frac", 0.5))
            payload = self.pareto.polyline_fraction_point(front, frac)
            payload["selection_mode"] = "curve_fraction"
            payload["curve_fraction"] = frac
        cfg.workspace.pareto_selection_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return TaskResult(
            status="succeeded",
            message="Pareto query completed.",
            metrics=payload,
            artifacts={"selection_json": str(cfg.workspace.pareto_selection_json)},
        )

    def export_cases(
        self,
        top_n: int = 1,
        force: bool = False,
        base_cft: str | None = None,
        cft_batch_template: str | None = None,
        progress_callback=None,
    ) -> TaskResult:
        cfg = self.config
        source_csv = (cfg.workspace.pool_checkpoint_csv if is_current_performance_data(cfg.workspace.pool_checkpoint_csv)
                      else cfg.workspace.training_csv)
        if not cfg.workspace.pareto_engineering_json.exists():
            return TaskResult(status="failed", message="Pareto provenance missing. Recompute the front before export.")
        provenance = json.loads(cfg.workspace.pareto_engineering_json.read_text(encoding="utf-8"))
        files = [(source_csv,"source_sha256"),(cfg.workspace.pareto_front_csv,"front_sha256"),
                 (cfg.workspace.pareto_engineering_csv,"engineering_sha256")]
        if any(not path.exists() or digest(path) != provenance.get(key) for path,key in files) or provenance.get("runtime") != cfg.to_dict()["runtime"]:
            return TaskResult(status="failed", message="Pareto results are stale. Recompute the front before export.")
        resolved_base_cft = base_cft or str(cfg.solver.base_cft)
        resolved_batch_template = cft_batch_template or str(cfg.solver.cft_batch_template)
        engineering_df = self.exporter.load_csv(str(cfg.workspace.pareto_engineering_csv))
        front_df = self.exporter.load_csv(str(cfg.workspace.pareto_front_csv))
        runner = RunnerAPI(cfg)
        args = type(
            "Args",
            (),
            {
                "top_n": top_n,
                "front_indices": None,
                "curve_fractions": None,
                "case_prefix": "ParetoCase",
                "base_cft": resolved_base_cft,
                "cft_batch_template": resolved_batch_template,
                "force": force,
            },
        )()
        rows = self.exporter.select_rows(args, engineering_df, front_df)
        cfg.workspace.pareto_export_dir.mkdir(parents=True, exist_ok=True)
        exported = []
        failed = []
        for i, row in enumerate(rows, start=1):
            case_dir = cfg.workspace.pareto_export_dir / f"ParetoCase_{i:02d}_F{int(row['front_index']):02d}"
            if case_dir.exists() and force:
                self.exporter.shutil.rmtree(case_dir)
            if progress_callback:
                progress_callback(
                    f"Exporting case {i}/{len(rows)}: {case_dir.name} and generating geometry/mesh..."
                )
            # The geometry runner invokes Run-GeometryMeshing.ps1, which generates
            # run_cfturbo.cft-batch from the configured template and runtime values.
            # Do not pre-generate the same file here, otherwise rpm/mFlow can drift.
            summary = self.exporter.write_case_files(case_dir, row, resolved_base_cft, None)
            sample = dict(summary["geometry"])
            sample["P_out"] = float(cfg.runtime.optimization_outlet_static_pressure_pa)
            summary["operating_condition"] = {
                "P_out": float(cfg.runtime.optimization_outlet_static_pressure_pa)
            }
            geometry_result = runner.run_geometry_generation(case_dir, sample, run_id=case_dir.name)
            tip_options = case_options(cfg.tip_slip_options(), tip_clearance_m=sample.get("TipClear"))
            if geometry_result.status == "succeeded" and tip_options is not None:
                summary["mesh_generated"] = True
                if progress_callback:
                    progress_callback(f"{case_dir.name}: building tip-slip case (Shroud_TipBand)...")
                try:
                    report = build_tip_slip_case(
                        case_dir, case_dir / "Impeller_Mesh.gtm", case_dir / TIP_SLIP_DEF_NAME, tip_options,
                        float(cfg.runtime.optimization_outlet_static_pressure_pa), cfg.solver.cfx_bin_dir,
                        log=progress_callback or print,
                    )
                except (TipSlipError, OSError, ValueError) as exc:
                    summary["tip_slip_error"] = str(exc)
                    failed.append(summary)
                else:
                    summary["tip_slip"] = {
                        "def": TIP_SLIP_DEF_NAME,
                        "htip_mm": report["htip"]["value_mm"],
                        "htip_source": report["htip"]["source"],
                        "tip_layers": report["layers"]["measured_max"],
                        "n_shroud_tipband": report["split"]["n_shroud_tipband"],
                    }
                    exported.append(summary)
            elif geometry_result.status == "succeeded":
                summary["mesh_generated"] = True
                exported.append(summary)
            else:
                summary["mesh_generated"] = False
                summary["mesh_error"] = geometry_result.message
                failed.append(summary)
        report_path = cfg.workspace.pareto_export_dir / "export_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "count": len(exported),
                    "failed_count": len(failed),
                    "cases": exported,
                    "failed_cases": failed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        status = "succeeded" if not failed else ("failed" if not exported else "partial")
        return TaskResult(
            status=status,
            message=f"Exported {len(exported)} Pareto case folders and generated mesh for them." if not failed else f"Exported {len(exported)} Pareto case folders; {len(failed)} mesh generations failed.",
            metrics={"case_count": len(exported), "failed_case_count": len(failed)},
            artifacts={"export_dir": str(cfg.workspace.pareto_export_dir), "report": str(report_path)},
        )
