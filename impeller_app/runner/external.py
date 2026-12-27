from __future__ import annotations

from datetime import datetime
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.stats import qmc

from ..config import AppConfig, review_policy_dict
from ..models import TaskResult, TaskUpdate
from cfx_convergence import ReviewPolicy
from cfx_runner import (RESULT_METADATA_FILENAME, cfx_result_status, is_current_cfx_result, read_result_values,
                        reassess_unconverged_case, require_g_s_export, run_cfx_pipeline)
import review_records
from tip_clearance import (
    BOUNDARY_MODEL as TIP_SLIP_MODEL,
    DEFAULT_BOUNDARY_MODEL,
    TipSlipOptions,
    case_options,
    turbogrid_template_for_case,
)
from tip_clearance.pipeline import TipSlipError, cfx_tool, find_split_python
from tip_clearance.tst import TstError, read_tip_layers_file, validate_tip_layers
from design_variables import (
    ensure_training_csv,
    geometry_variable_names,
    load_variable_specs,
    lower_bounds,
    require_current_performance_data,
    training_csv_columns,
    upper_bounds,
    variable_names,
    write_performance_data_metadata,
)
from geometry_constraints import (
    GeometryConstraintConfig,
    explicit_geometry_safe_mask,
)
from failure_records import (
    GEOMETRY_FAILURE_STAGES,
    OPERATING_FAILURE_STAGES,
    classify_cfx_failure_stage,
    classify_geometry_failure_stage,
    load_run_outcome,
    load_structured_failure_status,
    record_run_outcome,
)

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _emit(progress_callback, message: str, progress=None, metrics=None):
    if progress_callback:
        progress_callback(TaskUpdate(status="running", message=message, progress=progress, metrics=metrics or {}))


def _is_cancelled(cancel_event=None) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


def _kill_process_tree(pid: int) -> None:
    try:
        root = psutil.Process(pid)
        targets = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return
    for proc in targets:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


class RunnerAPI:
    def __init__(self, config: AppConfig):
        self.config = config.resolved()
        self.variable_specs = load_variable_specs(self.config.workspace.design_variables_json)
        self.variable_names = variable_names(self.variable_specs)
        self.geometry_names = geometry_variable_names(self.variable_specs)
        self.l_bounds = lower_bounds(self.variable_specs)
        self.u_bounds = upper_bounds(self.variable_specs)
        self.geometry_indices = np.array(
            [self.variable_names.index(name) for name in self.geometry_names],
            dtype=int,
        )
        self.fixed_doe_p_out = float(
            self.config.runtime.optimization_outlet_static_pressure_pa
        )
        self.geometry_constraint_config = GeometryConstraintConfig(
            min_d2_d1s_gap=float(self.config.runtime.default_min_d2_d1s_gap),
            max_le_sweep_diff=float(self.config.runtime.default_max_le_sweep_diff),
            max_exit_angle_diff=float(self.config.runtime.default_max_exit_angle_diff),
            min_rake_te_s_by_nbl={
                9: float(self.config.runtime.default_min_rake_te_s_nbl_9),
                10: float(self.config.runtime.default_min_rake_te_s_nbl_10),
                11: float(self.config.runtime.default_min_rake_te_s_nbl_11),
                12: float(self.config.runtime.default_min_rake_te_s_nbl_12),
            },
        )
        self.min_discard_flow_g_s = float(self.config.runtime.default_discard_flow_g_s)
        self.boundary_flow_g_s = float(self.config.runtime.default_boundary_flow_g_s)
        self.tip_slip = self.config.tip_slip_options()
        self.boundary_model = (
            TIP_SLIP_MODEL if TipSlipOptions.from_value(self.tip_slip) is not None else DEFAULT_BOUNDARY_MODEL
        )
        self.review_policy = ReviewPolicy.from_value(review_policy_dict(self.config.runtime))

    def _is_current_result(self, result_txt: Path) -> bool:
        return is_current_cfx_result(
            result_txt, self.config.runtime.cfx_residual_threshold, boundary_model=self.boundary_model
        )

    def _result_status(self, result_txt: Path) -> str | None:
        return cfx_result_status(
            result_txt, self.config.runtime.cfx_residual_threshold, boundary_model=self.boundary_model
        )

    def _record_review(self, sample: dict, run_id: str, working_dir: Path, metrics: dict, message: str,
                       source: str = "doe") -> dict | None:
        """Keep a nearly converged result as a provisional training label (never a front result)."""
        row = self._result_row_from_cfx_metrics(sample, metrics)
        if row is None:
            record_run_outcome(self.config.workspace.failure_records_csv, self.variable_names, sample,
                               source=source, run_id=run_id, status="failed", failure_stage="physical_invalid",
                               reason="Review result has MassFlow below the discard threshold.")
            return None
        metadata_path = working_dir / RESULT_METADATA_FILENAME
        try:
            convergence = json.loads(metadata_path.read_text(encoding="utf-8")).get("convergence", {})
        except (OSError, ValueError):
            convergence = {}
        review_records.record_review(
            self.config.workspace.review_records_csv, self.variable_names, row,
            source=source, run_id=run_id, case_dir=working_dir,
            review=metrics.get("review") or convergence.get("review") or {},
            out_sha256=str(convergence.get("out_sha256", "")),
        )
        previous = load_run_outcome(self.config.workspace.failure_records_csv, source=source, run_id=run_id)
        if previous is None or previous["status"] != "review":  # recovery re-reads it; not a new attempt
            record_run_outcome(self.config.workspace.failure_records_csv, self.variable_names, sample,
                               source=source, run_id=run_id, status="review", reason=message)
        return row

    def validate_tip_slip(self) -> tuple[dict, dict]:
        """Return (checked, problems) for the tip-slip correction (empty when disabled)."""
        options = TipSlipOptions.from_value(self.tip_slip)
        if options is None:
            return {}, {}
        checked: dict = {}
        problems: dict = {}
        if options.validate():
            problems["tip_slip_settings"] = "; ".join(options.validate())
        template = options.template_path()
        checked["tip_slip_ccl_template"] = str(template)
        if not template.is_file():
            problems["tip_slip_ccl_template"] = str(template)
        if options.shroud_twall_profile_csv:
            checked["tip_slip_profile_csv"] = options.shroud_twall_profile_csv
            if not Path(options.shroud_twall_profile_csv).is_file():
                problems["tip_slip_profile_csv"] = options.shroud_twall_profile_csv
        for tool in ("cfx5gtmconv", "cfx5export", "cfx5cmds"):
            path = Path(cfx_tool(self.config.solver.cfx_bin_dir, tool))
            checked[f"tip_slip_{tool}"] = str(path)
            if not path.exists():
                problems[f"tip_slip_{tool}"] = str(path)
        try:
            checked["tip_slip_split_python"] = find_split_python(options.split_python, self.config.solver.cfx_bin_dir)
        except TipSlipError as exc:
            problems["tip_slip_split_python"] = str(exc)
        tst = self.config.solver.turbogrid_template
        try:
            info = read_tip_layers_file(tst)
            checked["tip_slip_template_layers"] = info.layers
            if options.layer_override() is not None:
                validate_tip_layers(options.layer_override(), info)
        except (OSError, TstError) as exc:
            if options.layer_override() is not None:
                problems["tip_slip_turbogrid_layers"] = str(exc)
            else:
                checked["tip_slip_template_layers"] = f"unreadable ({exc})"
        return checked, problems

    def _case_tip_slip(self, sample: dict | None):
        tip_clearance = None if sample is None else sample.get("TipClear")
        return case_options(self.tip_slip, tip_clearance_m=tip_clearance)

    def _record_doe_outcome(
        self,
        sample: dict,
        run_id: str,
        status: str,
        failure_stage: str = "",
        reason: str = "",
    ) -> dict:
        return record_run_outcome(
            self.config.workspace.failure_records_csv,
            self.variable_names,
            sample,
            source="doe",
            run_id=run_id,
            status=status,
            failure_stage=failure_stage,
            reason=reason,
        )

    def _write_run_sample(self, working_dir: Path, sample: dict) -> None:
        payload = {name: float(sample[name]) for name in self.variable_names}
        (working_dir / "input_parameters.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _read_run_sample(self, working_dir: Path) -> dict | None:
        path = working_dir / "input_parameters.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return {name: float(payload[name]) for name in self.variable_names}
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def validate_environment(self) -> TaskResult:
        cfg = self.config
        checks = {
            "powershell_exe": cfg.solver.powershell_exe,
            "geometry_script": cfg.solver.geometry_script_path,
            "cfturbo_exe": cfg.solver.cfturbo_exe,
            "turbogrid_exe": cfg.solver.turbogrid_exe,
            "template_cfx": cfg.solver.template_cfx,
            "template_cse": cfg.solver.template_cse,
            "base_cft": cfg.solver.base_cft,
            "cft_batch_template": cfg.solver.cft_batch_template,
            "turbogrid_template": cfg.solver.turbogrid_template,
        }
        cfx_execs = [
            cfg.solver.cfx_bin_dir / "cfx5pre.exe",
            cfg.solver.cfx_bin_dir / "cfx5solve.exe",
            cfg.solver.cfx_bin_dir / "cfx5post.exe",
        ]
        for idx, exe in enumerate(cfx_execs, start=1):
            checks[f"cfx_exe_{idx}"] = exe

        missing = {name: str(path) for name, path in checks.items() if not Path(path).exists()}
        try:
            require_g_s_export(cfg.solver.template_cse)
        except ValueError as exc:
            missing["template_cse"] = str(exc)
        tip_checked, tip_problems = self.validate_tip_slip()
        missing.update(tip_problems)
        if missing:
            return TaskResult(status="failed", message="Environment validation failed.", metrics={"missing": missing})

        created_training_csv = False
        training_csv = cfg.workspace.training_csv
        try:
            if not training_csv.exists():
                ensure_training_csv(training_csv, self.variable_specs)
                created_training_csv = True
            ensure_training_csv(training_csv, self.variable_specs)
            require_current_performance_data(training_csv)
        except Exception as exc:
            return TaskResult(
                status="failed",
                message="Environment validation failed while preparing training CSV.",
                metrics={"training_csv": str(training_csv), "error": str(exc)},
            )

        checked = {k: str(v) for k, v in checks.items()}
        checked.update({k: str(v) for k, v in tip_checked.items()})
        checked["training_csv"] = str(training_csv)
        checked["design_variables_json"] = str(cfg.workspace.design_variables_json)
        return TaskResult(
            status="succeeded",
            message="Environment validation passed.",
            metrics={"checked": checked, "created_training_csv": created_training_csv},
        )

    def recover_runs(self, progress_callback=None, cancel_event=None) -> TaskResult:
        recovery = self._recover_doe_progress(progress_callback=progress_callback, cancel_event=cancel_event)
        if recovery.get("canceled"):
            return TaskResult(
                status="canceled",
                message="DOE run recovery canceled.",
                metrics={
                    "run_dirs": recovery["run_dirs"],
                    "completed_runs": len(recovery["rows"]),
                    "partial_runs": recovery["partial_runs"],
                    "reposted_runs": recovery["reposted_runs"],
                    "repost_failed_runs": recovery["repost_failed_runs"],
                    "review_runs": recovery["review_runs"],
                    "retry_runs": len(recovery["retry_indices"]),
                    "training_csv_backup": recovery["training_csv_backup"],
                    "next_index": recovery["next_index"],
                },
            )
        return TaskResult(
            status="succeeded",
            message="DOE run recovery scan completed.",
            metrics={
                "run_dirs": recovery["run_dirs"],
                "completed_runs": len(recovery["rows"]),
                "partial_runs": recovery["partial_runs"],
                "reposted_runs": recovery["reposted_runs"],
                "repost_failed_runs": recovery["repost_failed_runs"],
                    "review_runs": recovery["review_runs"],
                "retry_runs": len(recovery["retry_indices"]),
                "training_csv_backup": recovery["training_csv_backup"],
                "next_index": recovery["next_index"],
            },
        )

    def generate_lhs_samples(self, count: int, seed: int = 42) -> list[dict]:
        accepted: list[dict] = []
        rng = np.random.default_rng(seed)
        geom_lower = self.l_bounds[self.geometry_indices]
        geom_upper = self.u_bounds[self.geometry_indices]
        while len(accepted) < count:
            batch_size = max(32, count - len(accepted))
            sampler = qmc.LatinHypercube(
                d=len(self.geometry_names),
                seed=int(rng.integers(0, 2**32 - 1)),
            )
            values = qmc.scale(
                sampler.random(n=batch_size), geom_lower, geom_upper
            )
            for row in values:
                sample = dict(zip(self.geometry_names, row))
                sample["P_out"] = self.fixed_doe_p_out
                if self._geometry_safe(sample):
                    accepted.append(sample)
                    if len(accepted) >= count:
                        break
        return accepted

    def _geometry_safe(self, sample: dict) -> bool:
        row = np.array(
            [[float(sample[name]) for name in self.variable_names]], dtype=float
        )
        return bool(
            explicit_geometry_safe_mask(
                row,
                self.variable_names,
                self.l_bounds,
                self.u_bounds,
                config=self.geometry_constraint_config,
            )[0]
        )

    def _columns(self) -> list[str]:
        return training_csv_columns(self.variable_specs)

    def _load_extra_samples(self) -> list[dict]:
        path = self.config.workspace.extra_samples_json
        if path.exists():
            extras = json.loads(path.read_text(encoding="utf-8"))
            for sample in extras:
                sample["P_out"] = self.fixed_doe_p_out
            return extras
        return []

    def _save_extra_samples(self, payload: list[dict]) -> None:
        self.config.workspace.extra_samples_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _backup_training_csv(self) -> str | None:
        training_csv = self.config.workspace.training_csv
        if not training_csv.exists() or training_csv.stat().st_size == 0:
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = training_csv.with_name(f"{training_csv.stem}.before_recover_{stamp}{training_csv.suffix}")
        shutil.copy2(training_csv, backup)
        return str(backup)

    def _new_extra_sample(self) -> dict:
        sample = self.generate_lhs_samples(
            1, seed=int(np.random.default_rng().integers(0, 2**32 - 1))
        )[0]
        extras = self._load_extra_samples()
        extras.append(sample)
        self._save_extra_samples(extras)
        return sample

    def _result_row_from_sample(self, sample: dict, raw_values: list[str]) -> dict | None:
        row = dict(sample)
        nbl = int(round(float(row["nBl"])))
        mass_flow = float(raw_values[3]) * nbl
        if mass_flow < self.min_discard_flow_g_s:
            return None
        row["nBl"] = nbl
        row["Efficiency"] = float(raw_values[0])
        row["PressureRatio"] = float(raw_values[1])
        row["Power"] = float(raw_values[2]) * nbl
        row["MassFlow"] = mass_flow
        row["totalpressureratio"] = float(raw_values[4])
        row["is_boundary"] = 1 if mass_flow < self.boundary_flow_g_s else 0
        return row

    def _read_result_file(self, result_txt: Path, sample: dict) -> dict | None:
        data = result_txt.read_text(encoding="utf-8").strip().split(",")
        return self._result_row_from_sample(sample, data)

    def _result_row_from_cfx_metrics(self, sample: dict, metrics: dict) -> dict | None:
        row = dict(sample)
        row["nBl"] = int(round(float(row["nBl"])))
        row["Efficiency"] = float(metrics["Efficiency"])
        row["PressureRatio"] = float(metrics["PressureRatio"])
        row["Power"] = float(metrics["Power"])
        row["MassFlow"] = float(metrics["MassFlow"])
        row["totalpressureratio"] = float(metrics["totalpressureratio"])
        if float(row["MassFlow"]) < self.min_discard_flow_g_s:
            return None
        row["is_boundary"] = 1 if float(row["MassFlow"]) < self.boundary_flow_g_s else 0
        return row

    def _sample_for_index(self, index: int, base_samples: list[dict], extra_samples: list[dict]) -> dict | None:
        if index < len(base_samples):
            return dict(base_samples[index])
        extra_index = index - len(base_samples)
        if 0 <= extra_index < len(extra_samples):
            return dict(extra_samples[extra_index])
        return None

    def _recover_doe_progress(self, progress_callback=None, cancel_event=None) -> dict:
        runs_dir = self.config.workspace.doe_runs_dir
        runs_dir.mkdir(parents=True, exist_ok=True)
        base_samples = self.generate_lhs_samples(self.config.runtime.doe_initial_samples)
        extra_samples = self._load_extra_samples()
        rows: list[dict] = []
        partial_runs = 0
        reposted_runs = 0
        repost_failed_runs = 0
        review_runs = 0
        retry_indices: list[int] = []
        max_run_idx = -1
        run_dirs = sorted([p for p in runs_dir.glob("Run_*") if p.is_dir()], key=lambda p: int(p.name.split("_")[1]))
        for run_dir in run_dirs:
            if _is_cancelled(cancel_event):
                break
            idx = int(run_dir.name.split("_")[1])
            max_run_idx = max(max_run_idx, idx)
            sample = self._read_run_sample(run_dir)
            if sample is None:
                sample = self._sample_for_index(idx, base_samples, extra_samples)
            if sample is None:
                continue
            previous_outcome = load_run_outcome(
                self.config.workspace.failure_records_csv,
                source="doe",
                run_id=run_dir.name,
            )
            terminal_failure_stages = (
                GEOMETRY_FAILURE_STAGES | OPERATING_FAILURE_STAGES
            )
            is_terminal_failure = (
                previous_outcome is not None
                and previous_outcome["status"] == "failed"
                and bool(previous_outcome["confirmed"])
                and previous_outcome["failure_stage"] in terminal_failure_stages
            )
            result_txt = run_dir / "CFX_Results.txt"
            result_status = self._result_status(result_txt)
            if result_status == "review":
                try:
                    metrics = read_result_values(result_txt, int(round(float(sample["nBl"]))))
                    metadata = json.loads((run_dir / RESULT_METADATA_FILENAME).read_text(encoding="utf-8"))
                    convergence = metadata.get("convergence", {})
                    self._record_review(sample, run_dir.name, run_dir, {**metrics, "review": convergence.get("review")},
                                        "CFX residual_review: recovered result awaiting review")
                    review_runs += 1
                except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                    partial_runs += 1
                    _emit(progress_callback, f"{run_dir.name}: review result unreadable ({exc}); left untouched.")
                continue
            if result_status == "success":
                try:
                    row = self._read_result_file(result_txt, sample)
                    if row is not None:
                        rows.append(row)
                        self._record_doe_outcome(sample, run_dir.name, "succeeded")
                    else:
                        partial_runs += 1
                        retry_indices.append(idx)
                        self._record_doe_outcome(
                            sample,
                            run_dir.name,
                            "failed",
                            "physical_invalid",
                            "Recovered result has MassFlow below the discard threshold.",
                        )
                except Exception:
                    partial_runs += 1
                    retry_indices.append(idx)
            elif is_terminal_failure or (previous_outcome is not None and previous_outcome.get("failure_stage")
                                         in {"residual_unconverged", "review_rejected"}):
                # Numerical discard is terminal for scheduling, never a physical negative label.
                partial_runs += 1
                _emit(
                    progress_callback,
                    f"{run_dir.name}: skipping confirmed terminal failure "
                    f"({previous_outcome['failure_stage']}); a new DOE point will be used.",
                )
            elif list(run_dir.glob("*.res")):
                _emit(
                    progress_callback,
                    f"{run_dir.name}: result is missing or outdated (total-pressure definition or flow unit); "
                    "checking final RMS and resuming from RES if needed before CFX-Post...",
                )
                cfx_result = self.run_cfx_case(
                    run_dir,
                    f"Recovery-{run_dir.name}",
                    float(sample["P_out"]),
                    int(round(float(sample["nBl"]))),
                    cancel_event=cancel_event,
                    sample=sample,
                )
                if cfx_result.status == "canceled":
                    break
                if cfx_result.status == "review":
                    partial_runs += 1
                    if self._record_review(sample, run_dir.name, run_dir, cfx_result.metrics, cfx_result.message):
                        review_runs += 1
                    continue
                if cfx_result.status == "succeeded":
                    row = self._result_row_from_cfx_metrics(sample, cfx_result.metrics)
                    if row is not None:
                        rows.append(row)
                        reposted_runs += 1
                        self._record_doe_outcome(sample, run_dir.name, "succeeded")
                    else:
                        partial_runs += 1
                        retry_indices.append(idx)
                        self._record_doe_outcome(
                            sample,
                            run_dir.name,
                            "failed",
                            "physical_invalid",
                            "Recovered result has MassFlow below the discard threshold.",
                        )
                else:
                    partial_runs += 1
                    repost_failed_runs += 1
                    if classify_cfx_failure_stage(cfx_result.message) != "residual_unconverged":
                        retry_indices.append(idx)
                    self._record_doe_outcome(
                        sample,
                        run_dir.name,
                        "failed",
                        classify_cfx_failure_stage(cfx_result.message),
                        cfx_result.message,
                    )
            else:
                partial_runs += 1
                retry_indices.append(idx)
        backup_path = self._backup_training_csv()
        df = pd.DataFrame(rows, columns=self._columns()) if rows else pd.DataFrame(columns=self._columns())
        df.to_csv(self.config.workspace.training_csv, index=False)
        write_performance_data_metadata(self.config.workspace.training_csv)
        return {
            "canceled": _is_cancelled(cancel_event),
            "rows": rows,
            "run_dirs": len(run_dirs),
            "partial_runs": partial_runs,
            "reposted_runs": reposted_runs,
            "repost_failed_runs": repost_failed_runs,
            "review_runs": review_runs,
            "retry_indices": retry_indices,
            "training_csv_backup": backup_path,
            "next_index": max_run_idx + 1,
            "base_samples": base_samples,
            "extra_samples": extra_samples,
        }

    def _append_training_row(self, row: dict) -> None:
        training_csv = self.config.workspace.training_csv
        frame = pd.DataFrame([row], columns=self._columns())
        if training_csv.exists():
            require_current_performance_data(training_csv)
            frame.to_csv(training_csv, mode="a", header=False, index=False)
        else:
            frame.to_csv(training_csv, index=False)
            write_performance_data_metadata(training_csv)

    def build_geometry_command(self, working_dir: Path, sample: dict) -> list[str]:
        cmd = [
            str(self.config.solver.powershell_exe),
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(self.config.solver.geometry_script_path),
            "-WorkingDir",
            str(working_dir),
            "-CFturboExe",
            str(self.config.solver.cfturbo_exe),
            "-TurboGridExe",
            str(self.config.solver.turbogrid_exe),
            "-CftBatchTemplate",
            str(self.config.solver.cft_batch_template),
            "-BaseCft",
            str(self.config.solver.base_cft),
            "-TurboGridTemplate",
            str(turbogrid_template_for_case(self.config.solver.turbogrid_template, working_dir, self.tip_slip)),
        ]
        for name in self.variable_names:
            if name == "P_out":
                continue
            value = int(round(float(sample[name]))) if name == "nBl" else sample[name]
            cmd.extend([f"-{name}", str(value)])
        cmd.extend(["-mFlow", str(self.config.runtime.mass_flow), "-N_rpm", str(self.config.runtime.rpm), "-alpha0", str(self.config.runtime.alpha0)])
        return cmd

    def run_cfx_case(self, working_dir: Path, run_id: str, p_out: float, n_blades: int, cancel_event=None,
                     sample: dict | None = None) -> TaskResult:
        success, payload, message = run_cfx_pipeline(
            str(working_dir),
            run_id,
            p_out=p_out,
            cores=self.config.runtime.cfx_cores,
            n_blades=n_blades,
            cfx_bin_dir=str(self.config.solver.cfx_bin_dir),
            template_cfx=str(self.config.solver.template_cfx),
            template_cse=str(self.config.solver.template_cse),
            residual_threshold=self.config.runtime.cfx_residual_threshold,
            max_extra_iterations=self.config.runtime.cfx_max_extra_iterations,
            restart_chunk=self.config.runtime.cfx_restart_chunk,
            cancel_event=cancel_event,
            tip_slip=self._case_tip_slip(sample),
            review_policy=self.review_policy,
        )
        if not success and (payload or {}).get("cfd_status") == "review":
            status = "review"
        else:
            status = "succeeded" if success else ("canceled" if message == "canceled" else "failed")
        return TaskResult(status=status, message=message, metrics=payload or {}, artifacts={"working_dir": str(working_dir)})

    def _run_streamed_command(self, cmd: list[str], working_dir: Path, progress_callback=None, cancel_event=None) -> tuple[str, str, int]:
        proc = subprocess.Popen(
            cmd,
            cwd=str(working_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            bufsize=1,
            creationflags=CREATE_NO_WINDOW,
        )
        lines: list[str] = []
        line_queue: queue.Queue[str | None] = queue.Queue()

        def read_output():
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line_queue.put(line.rstrip())
            finally:
                line_queue.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        reader_done = False

        while proc.poll() is None:
            while True:
                try:
                    line = line_queue.get_nowait()
                except queue.Empty:
                    break
                if line is None:
                    reader_done = True
                    continue
                if line:
                    lines.append(line)
                    _emit(progress_callback, line)
            if _is_cancelled(cancel_event):
                _kill_process_tree(proc.pid)
                reader.join(timeout=2)
                return "\n".join(lines), "", -999
            time.sleep(0.2)

        reader.join(timeout=2)
        while not reader_done:
            try:
                line = line_queue.get_nowait()
            except queue.Empty:
                break
            if line is None:
                reader_done = True
            elif line:
                lines.append(line)
                _emit(progress_callback, line)
        return "\n".join(lines), "", int(proc.returncode or 0)

    def run_geometry_generation(self, working_dir: Path, sample: dict, run_id: str | None = None, progress_callback=None, cancel_event=None) -> TaskResult:
        working_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{run_id}: " if run_id else ""
        try:
            cmd = self.build_geometry_command(working_dir, sample)
        except (OSError, TstError) as exc:
            return TaskResult(
                status="failed",
                message=f"{prefix}TurboGrid tip-layer override failed (infrastructure): {exc}",
                metrics={"stdout": "", "stderr": str(exc)},
                artifacts={"working_dir": str(working_dir)},
            )
        stdout, stderr, returncode = self._run_streamed_command(cmd, working_dir, progress_callback=progress_callback, cancel_event=cancel_event)
        if returncode == -999:
            return TaskResult(
                status="canceled",
                message=f"{prefix}geometry generation canceled.",
                metrics={"stdout": stdout, "stderr": stderr},
                artifacts={"working_dir": str(working_dir)},
            )
        if returncode != 0:
            return TaskResult(
                status="failed",
                message=f"{prefix}geometry generation failed with exit code {returncode}.",
                metrics={"stdout": stdout, "stderr": stderr},
                artifacts={"working_dir": str(working_dir)},
            )
        return TaskResult(
            status="succeeded",
            message=f"{prefix}geometry and mesh generated.",
            metrics={"stdout": stdout, "stderr": stderr},
            artifacts={"working_dir": str(working_dir)},
        )

    def run_doe_sample(self, index: int, sample: dict, progress_callback=None, cancel_event=None, force: bool = False) -> TaskResult:
        sample = dict(sample)
        sample["P_out"] = self.fixed_doe_p_out
        run_id = f"Run_{index:03d}"
        working_dir = self.config.workspace.doe_runs_dir / run_id
        working_dir.mkdir(parents=True, exist_ok=True)
        if not self._geometry_safe(sample):
            return TaskResult(
                status="failed",
                message=f"{run_id}: rejected by shared geometry constraints before execution.",
                artifacts={"working_dir": str(working_dir)},
            )
        self._write_run_sample(working_dir, sample)
        if _is_cancelled(cancel_event):
            return TaskResult(status="canceled", message=f"{run_id}: canceled before start.", artifacts={"working_dir": str(working_dir)})
        result_txt = working_dir / "CFX_Results.txt"
        if not force and self._result_status(result_txt) == "review":
            cfx_result = self.run_cfx_case(working_dir, run_id, float(sample["P_out"]),
                                           int(round(float(sample["nBl"]))), cancel_event=cancel_event, sample=sample)
            if cfx_result.status == "review":
                self._record_review(sample, run_id, working_dir, cfx_result.metrics, cfx_result.message)
                return TaskResult(status="review", message=f"{run_id}: {cfx_result.message}",
                                  metrics=cfx_result.metrics, artifacts={"working_dir": str(working_dir)})
        if not force and self._is_current_result(result_txt):
            row = self._read_result_file(result_txt, sample)
            if row is None:
                self._record_doe_outcome(
                    sample,
                    run_id,
                    "failed",
                    "physical_invalid",
                    "Existing result has MassFlow below the discard threshold.",
                )
                return TaskResult(status="failed", message=f"{run_id}: existing result diverged and was discarded.", artifacts={"working_dir": str(working_dir)})
            self._record_doe_outcome(sample, run_id, "succeeded")
            return TaskResult(status="succeeded", message=f"{run_id}: reused existing result.", metrics=row, artifacts={"working_dir": str(working_dir)})
        _emit(progress_callback, f"{run_id}: generating geometry and mesh...")
        geometry_result = self.run_geometry_generation(working_dir, sample, run_id=run_id, progress_callback=progress_callback, cancel_event=cancel_event)
        if geometry_result.status != "succeeded":
            if geometry_result.status == "failed":
                structured_failure = load_structured_failure_status(working_dir)
                self._record_doe_outcome(
                    sample,
                    run_id,
                    "failed",
                    (
                        structured_failure["stage"]
                        if structured_failure is not None
                        else classify_geometry_failure_stage(
                            geometry_result.message,
                            "\n".join(
                                str(geometry_result.metrics.get(key, ""))
                                for key in ("stdout", "stderr")
                            ),
                        )
                    ),
                    (
                        structured_failure["reason"]
                        if structured_failure is not None
                        else geometry_result.message
                    ),
                )
            return geometry_result
        if _is_cancelled(cancel_event):
            return TaskResult(status="canceled", message=f"{run_id}: canceled before CFX.", artifacts={"working_dir": str(working_dir)})
        _emit(progress_callback, f"{run_id}: geometry done, launching CFX...")
        cfx_result = self.run_cfx_case(working_dir, run_id, float(sample["P_out"]), int(round(float(sample["nBl"]))),
                                       cancel_event=cancel_event, sample=sample)
        if cfx_result.status == "review":
            # Not a success (does not count toward the DOE target, never in the
            # training CSV) and not a failure (no retry, no negative label).
            row = self._record_review(sample, run_id, working_dir, cfx_result.metrics, cfx_result.message)
            if row is None:
                return TaskResult(status="failed", message=f"{run_id}: divergent MassFlow, discarded.",
                                  artifacts={"working_dir": str(working_dir)})
            return TaskResult(status="review", message=f"{run_id}: {cfx_result.message}", metrics=row,
                              artifacts={"working_dir": str(working_dir)})
        if cfx_result.status != "succeeded":
            if cfx_result.status == "failed":
                failure_stage = classify_cfx_failure_stage(cfx_result.message)
                failure_record = self._record_doe_outcome(
                    sample,
                    run_id,
                    "failed",
                    failure_stage,
                    cfx_result.message,
                )
                cfx_result.metrics.update(
                    {
                        "failure_stage": failure_stage,
                        "failure_confirmed": bool(failure_record["confirmed"]),
                    }
                )
            return cfx_result
        row = self._result_row_from_cfx_metrics(sample, cfx_result.metrics)
        if row is None:
            self._record_doe_outcome(
                sample,
                run_id,
                "failed",
                "physical_invalid",
                "MassFlow is below the discard threshold.",
            )
            return TaskResult(status="failed", message=f"{run_id}: divergent MassFlow, discarded.", artifacts={"working_dir": str(working_dir)})
        self._append_training_row(row)
        self._record_doe_outcome(sample, run_id, "succeeded")
        return TaskResult(status="succeeded", message=f"{run_id}: DOE sample completed.", metrics=row, artifacts={"working_dir": str(working_dir)})

    def _run_doe_sample_with_failure_confirmation(
        self,
        index: int,
        sample: dict,
        progress_callback=None,
        cancel_event=None,
        force: bool = False,
    ) -> TaskResult:
        result = self.run_doe_sample(
            index,
            sample,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            force=force,
        )
        if result.status != "failed" or "diverged" in result.message.lower():
            return result
        if result.metrics.get("failure_stage") == "residual_unconverged" or "residual_unconverged" in result.message:
            return result
        if bool(result.metrics.get("failure_confirmed")):
            _emit(
                progress_callback,
                f"Run_{index:03d}: confirmed terminal failure "
                f"({result.metrics.get('failure_stage', 'unknown')}); skipping retry.",
            )
            return result
        _emit(
            progress_callback,
            f"Run_{index:03d}: repeating the same point once to confirm the failure stage...",
        )
        return self.run_doe_sample(
            index,
            sample,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            force=True,
        )

    def run_doe_batch(self, progress_callback=None, cancel_event=None) -> TaskResult:
        self.config.workspace.doe_runs_dir.mkdir(parents=True, exist_ok=True)
        recovery = self._recover_doe_progress(
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        if recovery.get("canceled"):
            return TaskResult(
                status="canceled",
                message="DOE batch canceled during recovery.",
                metrics={
                    "completed_runs": len(recovery["rows"]),
                    "target_runs": int(self.config.runtime.doe_target_samples),
                },
            )
        samples = recovery["base_samples"]
        extra_samples = recovery["extra_samples"]
        current_index = int(recovery["next_index"])
        retry_indices = list(recovery["retry_indices"])
        target = int(self.config.runtime.doe_target_samples)
        completed = len(recovery["rows"])
        extra_ptr = max(0, current_index - len(samples))
        for retry_index in retry_indices:
            if completed >= target:
                break
            if _is_cancelled(cancel_event):
                return TaskResult(status="canceled", message="DOE batch canceled.", metrics={"completed_runs": completed, "target_runs": target})
            sample = self._sample_for_index(retry_index, samples, extra_samples)
            if sample is None:
                continue
            _emit(
                progress_callback,
                f"Run_{retry_index:03d}: retrying existing failed DOE sample...",
                progress=completed / max(1, target),
            )
            result = self._run_doe_sample_with_failure_confirmation(
                retry_index,
                sample,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                force=True,
            )
            if result.status == "canceled":
                return TaskResult(status="canceled", message=result.message, metrics={"completed_runs": completed, "target_runs": target}, artifacts=result.artifacts)
            if result.status == "succeeded":
                completed += 1
                _emit(progress_callback, result.message, progress=completed / max(1, target), metrics={"completed_runs": completed, "target_runs": target})
            else:
                _emit(progress_callback, result.message, progress=completed / max(1, target))
        while completed < target:
            if _is_cancelled(cancel_event):
                return TaskResult(status="canceled", message="DOE batch canceled.", metrics={"completed_runs": completed, "target_runs": target})
            if current_index < len(samples):
                sample = dict(samples[current_index])
            elif extra_ptr < len(extra_samples):
                sample = dict(extra_samples[extra_ptr])
                extra_ptr += 1
            else:
                sample = self._new_extra_sample()
                extra_samples.append(sample)
                extra_ptr += 1
            result = self._run_doe_sample_with_failure_confirmation(
                current_index,
                sample,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            current_index += 1
            if result.status == "canceled":
                return TaskResult(status="canceled", message=result.message, metrics={"completed_runs": completed, "target_runs": target}, artifacts=result.artifacts)
            if result.status == "succeeded":
                completed += 1
                _emit(progress_callback, result.message, progress=completed / max(1, target), metrics={"completed_runs": completed, "target_runs": target})
            else:
                _emit(progress_callback, result.message, progress=completed / max(1, target))
        pending = review_records.summary(self.config.workspace.review_records_csv)["pending"]
        return TaskResult(status="succeeded", message="DOE batch finished." + (
            f" {pending} result(s) await review (training only, not in the Pareto front)." if pending else ""),
            metrics={"completed_runs": completed, "target_runs": target, "pending_review": pending})

    # ------------------------------------------------------------------ review
    def _case_root(self, source: str) -> Path:
        if source == "doe":
            return self.config.workspace.doe_runs_dir
        if source == "active_learning":
            return self.config.workspace.active_learning_runs_dir
        raise ValueError(f"Unknown case source: {source}")

    def _sample_from_records(self, source: str, run_id: str, working_dir: Path) -> dict | None:
        sample = self._read_run_sample(working_dir)
        if sample is not None:
            return sample
        outcome = load_run_outcome(self.config.workspace.failure_records_csv, source=source, run_id=run_id)
        if outcome is None:
            return None
        try:
            return {name: float(outcome[name]) for name in self.variable_names}
        except (KeyError, TypeError, ValueError):
            return None

    def review_decision(self, source: str, run_id: str, decision: str, reason: str) -> TaskResult:
        """Accept (becomes a success, may enter the fronts) or reject (out of training) one review result."""
        ws = self.config.workspace
        record = review_records.decide_review(
            ws.review_records_csv, ws.review_decisions_json, source=source, run_id=run_id,
            decision=decision, reason=reason, residual_threshold=self.config.runtime.cfx_residual_threshold,
            boundary_model=self.boundary_model,
        )
        frame = review_records.load_review_records(ws.review_records_csv)
        row = frame[(frame.source == source) & (frame.run_id == run_id)].iloc[-1].to_dict()
        sample = {name: float(row[name]) for name in self.variable_names}
        if record["decision"] == review_records.ACCEPTED:
            record_run_outcome(ws.failure_records_csv, self.variable_names, sample, source=source, run_id=run_id,
                               status="succeeded", reason=f"Accepted after review: {record['reason']}")
            if source == "doe":
                self._append_training_row_once({name: row[name] for name in self._columns()})
        else:
            record_run_outcome(ws.failure_records_csv, self.variable_names, sample, source=source, run_id=run_id,
                               status="failed", failure_stage="review_rejected", confirmed=True,
                               reason=f"review_rejected: {record['reason']}")
        return TaskResult(status="succeeded", message=f"{source}/{run_id}: {record['decision']} after review.",
                          metrics=record)

    def _append_training_row_once(self, row: dict) -> None:
        training_csv = self.config.workspace.training_csv
        if training_csv.exists() and training_csv.stat().st_size:
            require_current_performance_data(training_csv)
            frame = pd.read_csv(training_csv)
            if len(frame):
                key = np.round(np.array([float(row[name]) for name in self.variable_names]), 10)
                existing = np.round(frame[self.variable_names].to_numpy(float), 10)
                if (existing == key).all(axis=1).any():
                    return
        self._append_training_row(row)

    def reassess_unconverged_runs(self, progress_callback=None, cancel_event=None) -> TaskResult:
        """Post-process historical budget-exhausted discards that the review policy now keeps.

        Never runs the solver; every reassessed case becomes ``review`` (training
        only), never a success.
        """
        reviewed, skipped, failed = [], 0, []
        for source, prefix in (("doe", "Run_"), ("active_learning", "AL_")):
            root = self._case_root(source)
            if not root.is_dir():
                continue
            for working_dir in sorted(p for p in root.glob(prefix + "*") if p.is_dir()):
                if _is_cancelled(cancel_event):
                    return TaskResult(status="canceled", message="Reassessment canceled.",
                                      metrics={"reviewed": reviewed, "skipped": skipped, "failed": failed})
                marker = working_dir / "CFX_INVALID.json"
                if not marker.exists() or "residual_unconverged" not in marker.read_text(encoding="utf-8", errors="replace"):
                    continue
                sample = self._sample_from_records(source, working_dir.name, working_dir)
                if sample is None:
                    failed.append(f"{source}/{working_dir.name}: design variables unavailable")
                    continue
                _emit(progress_callback, f"{source}/{working_dir.name}: checking the recorded discard against the review policy...")
                ok, payload, message = reassess_unconverged_case(
                    working_dir, working_dir.name, n_blades=int(round(float(sample["nBl"]))),
                    cfx_bin_dir=str(self.config.solver.cfx_bin_dir), template_cse=str(self.config.solver.template_cse),
                    residual_threshold=self.config.runtime.cfx_residual_threshold,
                    review_policy=self.review_policy, cancel_event=cancel_event,
                )
                if message == "canceled":
                    return TaskResult(status="canceled", message="Reassessment canceled.",
                                      metrics={"reviewed": reviewed, "skipped": skipped, "failed": failed})
                if (payload or {}).get("cfd_status") == "review":
                    if self._record_review(sample, working_dir.name, working_dir, payload, message, source=source):
                        reviewed.append(f"{source}/{working_dir.name}")
                        _emit(progress_callback, f"{source}/{working_dir.name}: {message}")
                elif "CFX-Post" in message or "结果文件" in message:
                    failed.append(f"{source}/{working_dir.name}: {message}")
                else:
                    skipped += 1
        return TaskResult(
            status="succeeded",
            message=f"Reassessment finished: {len(reviewed)} case(s) now await review; {skipped} stay discarded.",
            metrics={"reviewed": reviewed, "skipped": skipped, "failed": failed},
        )
