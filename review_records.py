"""Registry of CFD results kept for review (``status=review``) and the decisions on them.

A review result missed the strict final RMS threshold after the whole restart
budget but stayed within ``cfx_review.rms_limit``. Its CFX-Post metrics are
real, yet it is not an accepted result:

* it may train the performance surrogate as a provisional label with a reduced
  sample weight (``train_weight``);
* it never enters the training CSV, the AL pool checkpoint, the verified HV or
  any Pareto front, so no reader that predates this file can mistake it for a
  success;
* a person accepts it (it becomes a success and may enter the fronts) or
  rejects it (it leaves training and is never re-solved). The reason is
  mandatory, and the decision is refused when the recorded OUT/RES evidence
  changed since the solver wrote it. Decisions are final and appended, with
  their evidence, to ``review_decisions.json``.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from cfx_convergence import atomic_json, latest_pair, solved_in_grams
from cfx_runner import RESULT_METADATA_FILENAME, cfx_result_status

PENDING, ACCEPTED, REJECTED = "pending", "accepted", "rejected"
DECISIONS = {ACCEPTED, REJECTED}
OUTPUT_COLUMNS = ["Efficiency", "PressureRatio", "Power", "MassFlow", "totalpressureratio", "is_boundary"]
#: Outputs a usable training label needs; PressureRatio (static) is recorded for review only.
LABEL_COLUMNS = ["Efficiency", "totalpressureratio", "Power", "MassFlow", "is_boundary"]
FLOW_UNIT = "g/s"
META_COLUMNS = ["source", "run_id", "review_status", "case_dir", "max_rms", "rms_limit", "threshold",
                "equations_above_threshold", "warnings", "out_sha256", "recorded_at_utc",
                "decided_at_utc", "decision_reason", "flow_unit"]


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_review_records(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=META_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=META_COLUMNS)
    if not {"source", "run_id", "review_status"}.issubset(frame.columns):
        return pd.DataFrame(columns=META_COLUMNS)
    frame["source"] = frame["source"].astype(str)
    frame["run_id"] = frame["run_id"].astype(str)
    frame["review_status"] = frame["review_status"].astype(str).str.lower()
    return frame


def _write(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def record_review(
    csv_path: str | Path,
    variable_names: Sequence[str],
    row: Mapping,
    *,
    source: str,
    run_id: str,
    case_dir: str | Path,
    review: Mapping,
    out_sha256: str = "",
) -> dict:
    """Upsert one review result. A decision on the same evidence is kept; new evidence resets it."""
    path = Path(csv_path)
    existing = load_review_records(path)
    record = {
        "source": str(source),
        "run_id": str(run_id),
        "review_status": PENDING,
        "case_dir": str(case_dir),
        "max_rms": float(review.get("max_rms", float("nan"))),
        "rms_limit": float(review.get("rms_limit", float("nan"))),
        "threshold": float(review.get("threshold", float("nan"))),
        "equations_above_threshold": json.dumps(review.get("equations_above_threshold", {}), ensure_ascii=False),
        "warnings": json.dumps(list(review.get("warnings", [])), ensure_ascii=False),
        "out_sha256": str(out_sha256 or ""),
        "recorded_at_utc": _timestamp(),
        "decided_at_utc": "",
        "decision_reason": "",
        "flow_unit": FLOW_UNIT,
        **{name: float(row[name]) for name in variable_names},
        **{name: float(row.get(name, float("nan"))) for name in OUTPUT_COLUMNS},
    }
    if not existing.empty:
        same = existing[(existing.source == record["source"]) & (existing.run_id == record["run_id"])]
        if not same.empty:
            previous = same.iloc[-1]
            if str(previous.get("out_sha256", "")) == record["out_sha256"] and previous.review_status in DECISIONS:
                return previous.to_dict()
    merged = pd.concat([existing, pd.DataFrame([record])], ignore_index=True, sort=False)
    merged = merged.drop_duplicates(subset=["source", "run_id"], keep="last")
    _write(path, merged)
    return record


def _flow_is_in_g_s(row: Mapping) -> bool:
    """A row written before the unit was named holds whatever unit its case was solved in."""
    if row.get("flow_unit") == FLOW_UNIT:
        return True
    out, _ = latest_pair(str(row["case_dir"]))
    return out is not None and solved_in_grams(out)


def _finite_rows(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    if frame.empty or not set(columns).issubset(frame.columns):
        return frame.iloc[0:0]
    numeric = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    keep = numeric.apply(lambda col: col.map(lambda v: math.isfinite(v) if v == v else False)).all(axis=1)
    out = frame.loc[keep].copy()
    out[list(columns)] = numeric.loc[keep]
    return out


def rows_with_status(
    csv_path: str | Path,
    variable_names: Sequence[str],
    status: str,
    sources: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Rows in one review state with a flow in g/s and finite variables and outputs (newest record per run)."""
    frame = load_review_records(csv_path)
    if frame.empty:
        return frame
    frame = frame[frame.review_status == status]
    if sources is not None:
        frame = frame[frame.source.isin(list(sources))]
    frame = frame.loc[[_flow_is_in_g_s(row) for row in frame.to_dict("records")]]
    return _finite_rows(frame, list(variable_names) + LABEL_COLUMNS)


def pending_training_rows(csv_path, variable_names, sources=None) -> pd.DataFrame:
    """Provisional labels: train the surrogate with a reduced weight, never a front."""
    return rows_with_status(csv_path, variable_names, PENDING, sources)


def accepted_rows(csv_path, variable_names, sources=None) -> pd.DataFrame:
    return rows_with_status(csv_path, variable_names, ACCEPTED, sources)


def summary(csv_path: str | Path) -> dict:
    frame = load_review_records(csv_path)
    counts = frame.review_status.value_counts().to_dict() if not frame.empty else {}
    return {status: int(counts.get(status, 0)) for status in (PENDING, ACCEPTED, REJECTED)}


def decide_review(
    csv_path: str | Path,
    decisions_json: str | Path,
    *,
    source: str,
    run_id: str,
    decision: str,
    reason: str,
    residual_threshold: float = 1e-4,
    boundary_model: str | None = None,
) -> dict:
    """Record ``accepted`` or ``rejected`` for one result awaiting review.

    Accepting writes the decision into the case's result metadata so the result
    reads as a success from then on; rejecting additionally writes
    ``CFX_INVALID.json`` (reason ``review_rejected``) so it is never re-solved or
    reused. Repeating the same decision finishes an interrupted one; the opposite
    decision is refused.
    """
    decision = str(decision).strip().lower()
    if decision not in DECISIONS:
        raise ValueError(f"Unknown review decision: {decision}")
    reason = str(reason or "").strip()
    if not reason:
        raise ValueError("A review decision needs a reason.")
    path = Path(csv_path)
    frame = load_review_records(path)
    match = frame.index[(frame.source == str(source)) & (frame.run_id == str(run_id))] if not frame.empty else []
    if len(match) != 1:
        raise ValueError(f"{source}/{run_id}: expected one review record, found {len(match)}.")
    index = match[0]
    status = frame.at[index, "review_status"]
    registry_path = Path(decisions_json)
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"decisions": []}
    earlier = [d for d in registry["decisions"] if d["source"] == str(source) and d["run_id"] == str(run_id)
               and d.get("out_sha256") == str(frame.at[index, "out_sha256"])]
    if earlier and earlier[-1]["decision"] != decision:
        raise ValueError(f"{source}/{run_id} was already {earlier[-1]['decision']} at "
                         f"{earlier[-1]['decided_at_utc']} ({earlier[-1]['reason']}); that decision stands.")
    if status in DECISIONS and status != decision:
        raise ValueError(f"{source}/{run_id} is not awaiting review (status={status}).")
    case_dir = Path(str(frame.at[index, "case_dir"]))
    result_txt = case_dir / "CFX_Results.txt"
    metadata_path = case_dir / RESULT_METADATA_FILENAME
    if earlier:
        record = earlier[-1]
    else:
        if status != PENDING:
            raise ValueError(f"{source}/{run_id} is not awaiting review (status={status}).")
        state = cfx_result_status(result_txt, residual_threshold, boundary_model=boundary_model)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        convergence = metadata.get("convergence", {})
        if state != "review" or convergence.get("out_sha256") != str(frame.at[index, "out_sha256"]):
            raise ValueError(f"{source}/{run_id}: the case's OUT/RES or result no longer match the recorded "
                             "review evidence; a decision cannot be based on changed evidence.")
        record = {"source": str(source), "run_id": str(run_id), "decision": decision, "reason": reason,
                  "decided_at_utc": _timestamp(), "case_dir": str(case_dir),
                  "out_sha256": convergence.get("out_sha256"), "review": convergence.get("review"),
                  "objectives": {name: float(frame.at[index, name]) for name in OUTPUT_COLUMNS
                                 if name in frame.columns}}
        registry["decisions"].append(record)
        atomic_json(registry_path, registry)
    # Apply (idempotently) to the case, then to the registry row.
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("review_decision") or {}).get("decision") != record["decision"]:
            metadata["review_decision"] = {key: record[key] for key in ("decision", "reason", "decided_at_utc")}
            atomic_json(metadata_path, metadata)
    if record["decision"] == REJECTED and not (case_dir / "CFX_INVALID.json").exists():
        atomic_json(case_dir / "CFX_INVALID.json", {
            "policy_version": 1,
            "reason": f"review_rejected: {record['reason']}",
            "evidence": {"out_sha256": record.get("out_sha256"), "decided_at_utc": record["decided_at_utc"]},
        })
    for column in ("review_status", "decided_at_utc", "decision_reason"):
        frame[column] = frame[column].astype(object)
    frame.at[index, "review_status"] = record["decision"]
    frame.at[index, "decided_at_utc"] = record["decided_at_utc"]
    frame.at[index, "decision_reason"] = record["reason"]
    _write(path, frame)
    return record
