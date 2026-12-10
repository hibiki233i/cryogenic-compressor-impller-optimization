"""Accept or reject one result kept for review. The reason is required and never remembered."""
from __future__ import annotations

import json
import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QMessageBox, QPlainTextEdit, QRadioButton, QVBoxLayout,
    QButtonGroup, QHBoxLayout,
)

TEXT = {
    "zh": {
        "title": "审核送审结果", "accept": "接受：记为成功，可进入 Pareto 前沿",
        "reject": "否决：记为失败，移出训练，不再重算",
        "reason": "理由（必填，不会被记住）：", "placeholder": "例如：P-Mass 4e-4 已走平，进出口质量守恒、效率监测稳定",
        "guide": "接受前请打开该算例的 .out，检查残差曲线是否走平、进出口质量是否守恒、效率/流量监测是否稳定、进出口回流是否严重。决定写入 review_decisions.json，之后不能更改。",
        "evidence": "送审依据", "objectives": "CFX-Post 性能（整机）", "missing_reason": "请填写理由。",
        "confirm": "确认将 {case} 记为“{decision}”？此决定不能撤销。", "accepted": "接受", "rejected": "否决",
        "max_rms": "最终最大 RMS", "limit": "送审上限", "threshold": "严格阈值", "above": "未达严格阈值的方程",
        "warnings": "提示",
    },
    "en": {
        "title": "Review a nearly converged result", "accept": "Accept: becomes a success and may enter the Pareto front",
        "reject": "Reject: becomes a failure, leaves training, never re-solved",
        "reason": "Reason (required, never remembered):", "placeholder": "e.g. P-Mass 4e-4 flat, mass balanced, efficiency monitor steady",
        "guide": "Before accepting, open the case .out: check that residuals are flat, inlet/outlet mass balances, efficiency/flow monitors are steady and backflow is limited. The decision is written to review_decisions.json and cannot be changed.",
        "evidence": "Review evidence", "objectives": "CFX-Post performance (full impeller)", "missing_reason": "Please enter a reason.",
        "confirm": "Record {case} as \"{decision}\"? This cannot be undone.", "accepted": "accepted", "rejected": "rejected",
        "max_rms": "Final max RMS", "limit": "Review limit", "threshold": "Strict threshold", "above": "Equations at/above the strict threshold",
        "warnings": "Warnings",
    },
}


def _json_list(value):
    try:
        loaded = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return value
    return loaded


class ReviewDecisionDialog(QDialog):
    def __init__(self, record: dict, language: str = "zh", parent=None):
        super().__init__(parent)
        self.language = language
        self.record = record
        self.setWindowTitle(self.tr("title"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        case = f"{record.get('source')}/{record.get('run_id')}"
        header = QLabel(case)
        header.setObjectName("sectionTitle")
        layout.addWidget(header)
        guide = QLabel(self.tr("guide"))
        guide.setWordWrap(True)
        guide.setObjectName("subtitle")
        layout.addWidget(guide)
        evidence = QLabel(self._evidence_text())
        evidence.setTextFormat(Qt.PlainText)
        evidence.setTextInteractionFlags(Qt.TextSelectableByMouse)
        evidence.setWordWrap(True)
        layout.addWidget(evidence)
        choices = QHBoxLayout()
        self.accept_choice = QRadioButton(self.tr("accept"))
        self.reject_choice = QRadioButton(self.tr("reject"))
        group = QButtonGroup(self)
        for button in (self.accept_choice, self.reject_choice):
            group.addButton(button)
            choices.addWidget(button)
        layout.addLayout(choices)
        layout.addWidget(QLabel(self.tr("reason")))
        self.reason = QPlainTextEdit()
        self.reason.setPlaceholderText(self.tr("placeholder"))
        self.reason.setMaximumHeight(90)
        layout.addWidget(self.reason)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._confirm)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
        group.buttonToggled.connect(self._update_ok)
        self.reason.textChanged.connect(self._update_ok)

    def tr(self, key):
        return TEXT[self.language][key]

    def _evidence_text(self):
        r = self.record

        def number(key, fmt="{:.3g}"):
            value = r.get(key)
            try:
                return fmt.format(float(value)) if value is not None and math.isfinite(float(value)) else "—"
            except (TypeError, ValueError):
                return "—"

        above = _json_list(r.get("equations_above_threshold", "{}")) or {}
        warnings = _json_list(r.get("warnings", "[]")) or []
        lines = [
            f"{self.tr('evidence')}: {self.tr('max_rms')} {number('max_rms')} · {self.tr('threshold')} "
            f"{number('threshold', '{:g}')} · {self.tr('limit')} {number('rms_limit', '{:g}')}",
            f"{self.tr('above')}: " + (", ".join(f"{k} {float(v):.2g}" for k, v in sorted(above.items()))
                                       if isinstance(above, dict) and above else "—"),
            f"{self.tr('objectives')}: Eff {number('Efficiency', '{:.5f}')} · PR(t-t) "
            f"{number('totalpressureratio', '{:.4f}')} · MassFlow {number('MassFlow', '{:.4f}')} g/s · "
            f"Power {number('Power', '{:.3f}')} W",
        ]
        if isinstance(warnings, list) and warnings:
            lines.append(f"{self.tr('warnings')}:\n  - " + "\n  - ".join(str(w) for w in warnings))
        return "\n".join(lines)

    def _update_ok(self, *_):
        chosen = self.accept_choice.isChecked() or self.reject_choice.isChecked()
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(chosen and bool(self.reason.toPlainText().strip()))

    def decision(self) -> str:
        return "accepted" if self.accept_choice.isChecked() else "rejected"

    def reason_text(self) -> str:
        return self.reason.toPlainText().strip()

    def _confirm(self):
        if not self.reason_text():
            QMessageBox.warning(self, self.tr("title"), self.tr("missing_reason"))
            return
        case = f"{self.record.get('source')}/{self.record.get('run_id')}"
        question = self.tr("confirm").format(case=case, decision=self.tr(self.decision()))
        if QMessageBox.question(self, self.tr("title"), question) == QMessageBox.StandardButton.Yes:
            self.accept()
