"""Build a runnable tip-slip CFX case from a TurboGrid GTM (zero GUI).

1. split ``Shroud_TipBand`` out of the GTM (``split_tipband.py`` run by a Python
   that has h5py, normally the one shipped with ANSYS);
2. rewrite the template CCL for the split regions and the current case
   (hTip, P_out, rpm, accommodation coefficients, shroud wall profile);
3. ``cfx5gtmconv -o split.gtm case.def case.ccl``;
4. read the CCL back from the new ``.def`` with ``cfx5cmds -read`` and verify it.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

from . import ccl
from .settings import BOUNDARY_MODEL, TipSlipOptions
from .tst import read_shroud_tip_clearance_m, read_tip_layers_file, TstError

SPLIT_SCRIPT = Path(__file__).resolve().with_name("split_tipband.py")
SPLIT_GTM_NAME = "Impeller_Mesh_ShroudTipBand.gtm"
CASE_CCL_NAME = "tip_slip_case.ccl"
READBACK_CCL_NAME = "tip_slip_readback.ccl"
SPLIT_REPORT_NAME = "tip_slip_split.json"
REPORT_NAME = "tip_slip_report.json"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
HTIP_WARN_RELATIVE = 0.25


class TipSlipError(RuntimeError):
    """The tip-slip case could not be built (classified as solver setup)."""


class TipSlipCancelled(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Environment discovery
# --------------------------------------------------------------------------
def cfx_tool(cfx_bin_dir, name: str) -> str:
    base = Path(cfx_bin_dir) if cfx_bin_dir else None
    if base is not None:
        for candidate in (name + ".exe", name):
            if (base / candidate).is_file():
                return str(base / candidate)
        return str(base / (name + (".exe" if os.name == "nt" else "")))
    return name


def ansys_python_candidates(cfx_bin_dir) -> list:
    """Pythons bundled with the ANSYS release that owns ``cfx_bin_dir``."""
    if not cfx_bin_dir:
        return []
    release = Path(cfx_bin_dir).resolve().parent.parent  # .../v251/CFX/bin -> .../v251
    root = release / "commonfiles" / "CPython"
    patterns = ("*/winx64/Release/python/python.exe", "*/linx64/Release/python/bin/python3")
    found = []
    for pattern in patterns:
        found.extend(sorted(root.glob(pattern), reverse=True))
    return found


def find_split_python(explicit: str = "", cfx_bin_dir=None) -> str:
    if str(explicit or "").strip():
        if not Path(explicit).is_file():
            raise TipSlipError(f"Configured split Python not found: {explicit}")
        return str(explicit)
    for candidate in ansys_python_candidates(cfx_bin_dir):
        if candidate.is_file():
            return str(candidate)
    if not getattr(sys, "frozen", False) and find_spec("h5py") is not None:
        return sys.executable
    raise TipSlipError(
        "No Python with h5py found for Shroud_TipBand splitting. Set the split Python "
        "(e.g. <ANSYS>/commonfiles/CPython/3_10/winx64/Release/python/python.exe)."
    )


# --------------------------------------------------------------------------
# Process helpers
# --------------------------------------------------------------------------
def _kill_tree(pid: int) -> None:
    try:
        import psutil

        root = psutil.Process(pid)
        for proc in root.children(recursive=True) + [root]:
            try:
                proc.kill()
            except psutil.Error:
                pass
    except Exception:
        pass


def run_tool(cmd: list, cwd, cancel_event=None, timeout: float = 3600.0) -> str:
    try:
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, errors="replace", creationflags=CREATE_NO_WINDOW)
    except OSError as exc:
        raise TipSlipError(f"Cannot start {cmd[0]}: {exc}") from exc
    started = time.time()
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if cancel_event is not None and cancel_event.is_set():
                _kill_tree(proc.pid)
                proc.communicate()
                raise TipSlipCancelled("canceled")
            if time.time() - started > timeout:
                _kill_tree(proc.pid)
                proc.communicate()
                raise TipSlipError(f"Timed out after {timeout:.0f}s: {Path(str(cmd[0])).name}")
    if proc.returncode != 0:
        raise TipSlipError(
            f"{Path(str(cmd[0])).name} failed (rc={proc.returncode}): "
            f"{(stderr or stdout or '').strip()[-1200:]}"
        )
    return stdout


def read_template_ccl(template: Path, cfx_bin_dir, workdir: Path, cancel_event=None) -> str:
    if not template.is_file():
        raise TipSlipError(f"Tip-slip CCL template not found: {template}")
    if template.suffix.lower() == ".def":
        target = workdir / "tip_slip_template_readback.ccl"
        run_tool([cfx_tool(cfx_bin_dir, "cfx5cmds"), "-read", "-def", template, "-text", target], workdir, cancel_event)
        return target.read_text(encoding="utf-8", errors="replace")
    return template.read_text(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------
# Case quantities
# --------------------------------------------------------------------------
def resolve_htip(options: TipSlipOptions, split_stats: dict, tst_clearance_m: float | None) -> dict:
    measured = float(split_stats["h_tip_mean_mm"])
    design_mm = options.design_tip_clearance_m * 1000.0 if options.design_tip_clearance_m else None
    tst_mm = tst_clearance_m * 1000.0 if tst_clearance_m else None
    if options.htip_source == "manual":
        value, used = float(options.htip_mm), "manual"
    elif options.htip_source == "mesh":
        value, used = measured, "mesh"
    elif design_mm is not None:
        value, used = design_mm, "design"
    elif tst_mm is not None:
        value, used = tst_mm, "turbogrid_tst"
    else:
        value, used = measured, "mesh_fallback"
    result = {
        "value_mm": value,
        "source": used,
        "requested_source": options.htip_source,
        "design_mm": design_mm,
        "turbogrid_tst_mm": tst_mm,
        "mesh_mean_mm": measured,
        "mesh_min_mm": float(split_stats["h_tip_min_mm"]),
        "mesh_max_mm": float(split_stats["h_tip_max_mm"]),
        "warnings": [],
    }
    if abs(value - measured) > HTIP_WARN_RELATIVE * value:
        result["warnings"].append(
            f"hTip={value:.4g} mm differs from the measured mesh gap {measured:.4g} mm by more than "
            f"{HTIP_WARN_RELATIVE:.0%}"
        )
    return result


def check_profile_csv(path: str) -> dict:
    target = Path(path)
    if not target.is_file():
        raise TipSlipError(f"Shroud wall temperature profile not found: {path}")
    header = target.read_text(encoding="utf-8", errors="replace").splitlines()[:40]
    lines = [line.strip() for line in header]
    name = lines[lines.index("[Name]") + 1] if "[Name]" in lines and lines.index("[Name]") + 1 < len(lines) else None
    data_header = lines[lines.index("[Data]") + 1] if "[Data]" in lines and lines.index("[Data]") + 1 < len(lines) else ""
    if "temperature" not in data_header.lower():
        raise TipSlipError(f"Profile {path} has no Temperature column in its [Data] header")
    return {"file": str(target), "profile_name": name, "columns": data_header}


def _material_tables(root: ccl.Block) -> list:
    tables = []
    library = root.block("LIBRARY")
    for material in (library.blocks("MATERIAL") if library is not None else []):
        properties = material.block("PROPERTIES")
        if properties is not None and properties.get("Table Name"):
            tables.append(properties.get("Table Name"))
    return tables


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tip_slip_report_path(working_dir) -> Path:
    return Path(working_dir) / REPORT_NAME


def load_report(working_dir) -> dict | None:
    path = tip_slip_report_path(working_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def build_tip_slip_case(working_dir, gtm_in, def_out, options: TipSlipOptions, p_out_pa: float,
                        cfx_bin_dir, cancel_event=None, log=print) -> dict:
    """Split the mesh, write the case CCL and a verified runnable ``def_out``."""
    options = TipSlipOptions.from_value(options)
    if options is None:
        raise TipSlipError("Tip-slip correction is not enabled")
    problems = options.validate()
    if problems:
        raise TipSlipError("Invalid tip-slip settings: " + "; ".join(problems))
    work = Path(working_dir)
    gtm_in, def_out = Path(gtm_in), Path(def_out)
    if not gtm_in.is_file():
        raise TipSlipError(f"Mesh not found: {gtm_in}")
    started = time.time()
    warnings: list = []

    # 1. split Shroud_TipBand -------------------------------------------------
    python = find_split_python(options.split_python, cfx_bin_dir)
    split_gtm = work / SPLIT_GTM_NAME
    split_json = work / SPLIT_REPORT_NAME
    cmd = [python, SPLIT_SCRIPT, "--gtm", gtm_in, "--out-gtm", split_gtm, "--report", split_json]
    if cfx_bin_dir:
        cmd += ["--cfx-bin-dir", cfx_bin_dir]
    if options.verify_split:
        cmd.append("--verify")
    log(f"[TipSlip] Splitting Shroud_TipBand from {gtm_in.name} ...")
    run_tool(cmd, work, cancel_event)
    split = json.loads(split_json.read_text(encoding="utf-8"))
    log(f"[TipSlip] {split['n_shroud_tipband']} tip-band faces = {split['n_btip']} blade-tip faces, "
        f"{split['tip_layers_min']}-{split['tip_layers_max']} gap layers, "
        f"h_tip mean {split['h_tip_mean_mm']:.4f} mm")
    if split["n_shroud_tipband"] != split["n_btip"]:
        raise TipSlipError("Shroud_TipBand and BLD_SHROUD_TIP face counts differ")

    # 2. TurboGrid layer consistency + hTip -----------------------------------
    tst = work / "run_turbogrid.tst"
    turbogrid: dict = {"tst": str(tst) if tst.is_file() else None}
    tst_clearance = None
    if tst.is_file():
        text = tst.read_text(encoding="utf-8", errors="replace")
        tst_clearance = read_shroud_tip_clearance_m(text)
        try:
            info = read_tip_layers_file(tst)
            turbogrid.update(configured_layers=info.layers, distribution=info.distribution)
        except TstError as exc:
            warnings.append(f"Could not read tip layers from run_turbogrid.tst: {exc}")
        turbogrid["tip_clearance_m"] = tst_clearance
    measured = (split["tip_layers_min"], split["tip_layers_max"])
    requested = options.layer_override()
    if requested is not None and measured != (requested, requested):
        raise TipSlipError(f"Mesh has {measured[0]}-{measured[1]} tip-gap layers but {requested} were requested")
    configured = turbogrid.get("configured_layers")
    if configured is not None and measured != (configured, configured):
        warnings.append(f"run_turbogrid.tst lists {configured} tip layers but the mesh has {measured[0]}-{measured[1]}")
    htip = resolve_htip(options, split, tst_clearance)
    warnings.extend(htip.pop("warnings"))

    # 3. CCL for this case ---------------------------------------------------
    template = options.template_path()
    template_text = read_template_ccl(template, cfx_bin_dir, work, cancel_event)
    profile_csv = str(Path(options.shroud_twall_profile_csv).resolve()) if options.shroud_twall_profile_csv else None
    try:
        case_text, build_info = ccl.build_tip_slip_ccl(
            template_text,
            regions=list(split["regions_2d"]),
            htip_mm=htip["value_mm"],
            p_out_pa=float(p_out_pa),
            rpm=float(options.rpm),
            sigma_v=float(options.sigma_v),
            sigma_t=float(options.sigma_t),
            profile_csv=profile_csv,
            solver_input_file=str(def_out.resolve()),
            tipband_name=split["tipband_name"],
        )
    except ccl.CclError as exc:
        raise TipSlipError(f"Template {template.name}: {exc}") from exc
    warnings.extend(build_info.pop("warnings"))
    profiles = [check_profile_csv(item["file"]) for item in build_info["profile_files"]]
    for item, profile in zip(build_info["profile_files"], profiles):
        if profile["profile_name"] and profile["profile_name"] != item["function"]:
            warnings.append(f"Profile [Name] '{profile['profile_name']}' differs from CCL function '{item['function']}'")
    for table in _material_tables(ccl.parse_ccl(case_text)):
        if Path(table).is_absolute() and not Path(table).is_file():
            raise TipSlipError(f"Material table referenced by the template is missing: {table}")
    case_ccl = work / CASE_CCL_NAME
    case_ccl.write_text(case_text, encoding="utf-8")

    # 4. runnable .def + readback verification --------------------------------
    if def_out.exists():
        def_out.unlink()
    run_tool([cfx_tool(cfx_bin_dir, "cfx5gtmconv"), "-o", split_gtm, def_out, case_ccl], work, cancel_event)
    if not def_out.is_file():
        raise TipSlipError("cfx5gtmconv did not write the tip-slip .def")
    readback = work / READBACK_CCL_NAME
    run_tool([cfx_tool(cfx_bin_dir, "cfx5cmds"), "-read", "-def", def_out, "-text", readback], work, cancel_event)
    verification = ccl.verify_tip_slip_ccl(
        readback.read_text(encoding="utf-8", errors="replace"),
        htip_mm=htip["value_mm"], p_out_pa=float(p_out_pa), rpm=float(options.rpm),
        tipband_name=split["tipband_name"],
    )
    if not verification["ok"]:
        raise TipSlipError("Tip-slip .def readback check failed: " + "; ".join(verification["problems"]))

    report = {
        "boundary_model": BOUNDARY_MODEL,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "template": str(template),
        "template_sha256": _sha256(template),
        "options": options.to_dict(),
        "split": split,
        "split_python": python,
        "turbogrid": turbogrid,
        "layers": {"requested": requested, "measured_min": measured[0], "measured_max": measured[1]},
        "htip": htip,
        "operating_point": {"p_out_pa": float(p_out_pa), "rpm": float(options.rpm)},
        "accommodation": {"sigma_v": float(options.sigma_v), "sigma_t": float(options.sigma_t)},
        "profiles": profiles,
        "ccl_build": build_info,
        "readback": verification,
        "files": {"split_gtm": split_gtm.name, "def": def_out.name, "case_ccl": case_ccl.name,
                  "readback_ccl": readback.name},
        "warnings": warnings,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    tip_slip_report_path(work).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for message in warnings:
        log(f"[TipSlip] WARNING: {message}")
    log(f"[TipSlip] {def_out.name} ready: hTip={htip['value_mm']:.5g} mm ({htip['source']}), "
        f"P_out={float(p_out_pa):g} Pa, {float(options.rpm):g} rpm")
    return report
