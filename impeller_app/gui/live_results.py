"""Live results page. Background reads; all Qt updates stay on the GUI thread.

Kept cheap under auto-refresh with large result files:

* the reader is reused, so unchanged files are not parsed again, and an
  unchanged snapshot (same file signature) is not redrawn;
* charts keep their series and axes and swap points in one ``replace`` call
  (no per-point appends, no axis rebuilds); antialiasing is off for big clouds;
* the table is a model/view with column widths computed once, not per refresh;
* task output events are coalesced to at most four label updates per second;
* polling runs only while the page is visible.
"""
from __future__ import annotations

from datetime import datetime
import math
import threading
import time

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QPointF, Signal, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QScatterSeries, QValueAxis
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QBoxLayout, QGridLayout, QLabel,
    QComboBox, QPushButton, QCheckBox, QProgressBar, QTableView,
    QHeaderView, QAbstractItemView, QGroupBox,
)

from ..core.live_results import LiveResultsReader, ResultsSnapshot, ResultIssue, DISPLAY_COLUMNS
from .theme import PALETTE


TEXT = {
    "zh": {
        "intro": "每 3 秒读取已落盘结果。CFD 性能在算例完成并写入结果表后更新；HV 在迭代提交后更新。",
        "auto": "自动刷新 · 3 秒", "refresh": "立即刷新", "doe": "DOE 结果", "pool": "主动学习训练池",
        "count": "有效记录", "eff": "最高效率", "pr": "最高总压比", "excluded": "未纳入记录",
        "scatter": "已记录 CFD 样本 · 效率 / 总压比", "hv": "主动学习 · HV 历史",
        "eff_axis": "效率", "pr_axis": "总压比（total-to-total）", "iteration": "迭代",
        "true": "真实 CFD HV", "predicted": "代理预测 HV", "samples": "CFD 样本",
        "empty": "暂无可展示的数据", "missing": "文件或来源元数据尚未生成",
        "unavailable": "数据暂不可用：读取中、格式不完整或来源校验未通过",
        "source": "来源", "modified": "文件更新", "checked": "最近检查", "stage": "阶段",
        "note": "统计包含边界样本，不等同于工程可行前沿。过滤非有限值、无效边界标志和固定 P_out 压力带外记录；同一设计保留最后一条。散点最多显示 5,000 条，表格显示文件末尾 200 条（倒序，非完成时间排序）。",
        "waiting": "等待任务输出", "task": "当前任务输出", "progress_unknown": "进度未提供",
        "succeeded": "已完成", "failed": "失败", "canceled": "已取消", "running": "运行中",
        "pressure": "监视固定出口静压", "dedup": "去重", "reading": "正在读取结果…",
        "table": "最近写入的记录", "boundary": "边界标志", "flow": "流量 (g/s)", "power": "功率 (W)",
        "review": "待审核（仅训练）", "review_points": "送审点（仅训练，不进前沿）",
        "review_detail": "已接受 {accepted} · 已否决 {rejected}。待审核结果以降低权重参与代理模型训练，不计入上方统计、前沿和真实 HV；在「算例浏览」中审核。",
    },
    "en": {
        "intro": "Reads saved results every 3 seconds. CFD performance updates after a case is saved; HV updates after an iteration is committed.",
        "auto": "Auto refresh · 3 s", "refresh": "Refresh now", "doe": "DOE results", "pool": "Active-learning pool",
        "count": "Valid records", "eff": "Highest efficiency", "pr": "Highest total PR", "excluded": "Excluded records",
        "scatter": "Recorded CFD samples · Efficiency / Total PR", "hv": "Active learning · HV history",
        "eff_axis": "Efficiency", "pr_axis": "Total-to-total pressure ratio", "iteration": "Iteration",
        "true": "Verified CFD HV", "predicted": "Surrogate HV", "samples": "CFD samples",
        "empty": "No verified data to display", "missing": "File or provenance metadata not available yet",
        "unavailable": "Data unavailable: incomplete write, read error, or provenance validation failed",
        "source": "Source", "modified": "File updated", "checked": "Last checked", "stage": "Stage",
        "note": "Includes boundary samples; this is not an engineering-feasible front. Nonfinite values, invalid boundary flags and records outside the fixed P_out band are excluded. Duplicate designs keep the last row. Charts show up to 5,000 points; the table shows the last 200 file rows in reverse order, not completion-time order.",
        "waiting": "Waiting for task output", "task": "Current task output", "progress_unknown": "Progress not provided",
        "succeeded": "Finished", "failed": "Failed", "canceled": "Canceled", "running": "Running",
        "pressure": "Monitored fixed outlet pressure", "dedup": "Duplicates", "reading": "Reading results…",
        "table": "Recently written records", "boundary": "Boundary flag", "flow": "Mass flow (g/s)", "power": "Power (W)",
        "review": "Awaiting review (training only)", "review_points": "Review results (training only, not in front)",
        "review_detail": "Accepted {accepted} · rejected {rejected}. Results awaiting review train the surrogate with a reduced weight and are excluded from the statistics above, the front and the verified HV; review them in Case browser.",
    },
}


class SnapshotJob(QObject):
    finished = Signal(object)

    def __init__(self, reader):
        super().__init__()
        self.reader = reader

    def start(self):
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            snapshot = self.reader.read()
        except Exception as exc:
            snapshot = ResultsSnapshot(issues=[ResultIssue("monitor", "unavailable", str(exc))])
        self.finished.emit(snapshot)


class _RowsModel(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.rows: list[tuple] = []
        self.headers: list[str] = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(DISPLAY_COLUMNS)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.DisplayRole:
            return f"{self.rows[index.row()][index.column()]:.6g}"
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and section < len(self.headers):
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = list(rows)
        self.endResetModel()


class RowsTable(QTableView):
    """Read-only table whose column widths are sized once, not on every refresh."""

    def __init__(self):
        super().__init__()
        self._model = _RowsModel()
        self.setModel(self._model)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setAlternatingRowColors(True)
        self.setWordWrap(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().setDefaultSectionSize(24)
        self._sized = False

    def rowCount(self):
        return self._model.rowCount()

    def set_headers(self, headers):
        self._model.headers = list(headers)
        self._model.headerDataChanged.emit(Qt.Horizontal, 0, len(headers) - 1)
        self._sized = False
        self._size_columns()

    def set_rows(self, rows):
        if rows == self._model.rows:
            return
        scroll = self.verticalScrollBar().value()
        self._model.set_rows(rows)
        self._size_columns()
        self.verticalScrollBar().setValue(scroll)

    def _size_columns(self):
        if not self._sized and self._model.rows:
            self.resizeColumnsToContents()
            self._sized = True


class ResultsChart(QChartView):
    #: Above this many points the cloud is drawn without antialiasing.
    ANTIALIAS_LIMIT = 1500

    def __init__(self):
        chart = QChart()
        super().__init__(chart)
        self.setBackgroundBrush(QColor(PALETTE["bg"]))
        chart.setBackgroundRoundness(6)
        chart.setBackgroundBrush(QColor(PALETTE["panel"]))
        chart.setTitleBrush(QColor(PALETTE["text"]))
        chart.legend().setLabelColor(QColor(PALETTE["muted"]))
        chart.legend().setAlignment(Qt.AlignBottom)
        chart.setAnimationOptions(QChart.NoAnimation)
        self.setRenderHint(QPainter.Antialiasing)
        self.setMinimumSize(260, 290)
        self._axes = {}
        for orientation, alignment in ((Qt.Horizontal, Qt.AlignBottom), (Qt.Vertical, Qt.AlignLeft)):
            axis = QValueAxis()
            axis.setLabelsColor(QColor(PALETTE["muted"]))
            axis.setTitleBrush(QColor(PALETTE["muted"]))
            axis.setGridLinePen(QPen(QColor(PALETTE["border"])))
            axis.setLabelFormat("%.3g")
            chart.addAxis(axis, alignment)
            self._axes[orientation] = axis
        self._series = []
        self._rendered = None

    def _series_at(self, index, scatter):
        kind = QScatterSeries if scatter else QLineSeries
        if index < len(self._series) and isinstance(self._series[index], kind):
            return self._series[index]
        series = kind()
        self.chart().addSeries(series)
        for axis in self._axes.values():
            series.attachAxis(axis)
        if index < len(self._series):
            self.chart().removeSeries(self._series[index])
            self._series[index].deleteLater()
            self._series[index] = series
        else:
            self._series.append(series)
        return series

    def render_series(self, title, x_label, y_label, series_data, scatter=False):
        shown = [(name, color, points) for name, color, points in series_data if points]
        key = (title, x_label, y_label, scatter, tuple((n, c, hash(tuple(p))) for n, c, p in shown))
        if key == self._rendered:
            return False
        self._rendered = key
        chart = self.chart()
        chart.setTitle(title)
        xs, ys = [], []
        for index, (name, color, points) in enumerate(shown):
            series = self._series_at(index, scatter)
            series.setName(name)
            series.setColor(QColor(color))
            if scatter:
                series.setMarkerSize(6)
                series.setBorderColor(QColor(color))
            else:
                series.setPen(QPen(QColor(color), 2, Qt.DashLine if color == PALETTE["blue"] else Qt.SolidLine))
                series.setPointsVisible(len(points) <= 200)
            series.replace([QPointF(float(x), float(y)) for x, y in points])
            xs.extend(float(x) for x, _ in points)
            ys.extend(float(y) for _, y in points)
        for stale in self._series[len(shown):]:
            chart.removeSeries(stale)
            stale.deleteLater()
        del self._series[len(shown):]
        for orientation, values, label in ((Qt.Horizontal, xs, x_label), (Qt.Vertical, ys, y_label)):
            axis = self._axes[orientation]
            axis.setTitleText(label)
            low, high = (min(values), max(values)) if values else (0.0, 1.0)
            pad = (high - low) * 0.05 or max(abs(high) * 0.05, 1e-6)
            axis.setRange(low - pad, high + pad)
            axis.applyNiceNumbers()  # round tick labels (iterations show as 0, 2, 4 …)
            axis.setVisible(bool(values))
        self.setRenderHint(QPainter.Antialiasing, len(xs) <= self.ANTIALIAS_LIMIT)
        chart.legend().setVisible(bool(shown))
        return True


class LiveResultsPage(QWidget):
    def __init__(self, config):
        super().__init__()
        self._language = "zh"
        self._config = config.resolved()
        self._generation = 0
        self._job = None
        self._job_generation = 0
        self._stopped = False
        self._snapshot = None
        self._event = None
        self._final = False
        self._reader = LiveResultsReader(self._config)
        self._rendered_key = None
        self._wide = None
        self._last_event_render = 0.0
        self._event_timer = QTimer(self)
        self._event_timer.setSingleShot(True)
        self._event_timer.timeout.connect(self._render_event)
        root = QVBoxLayout(self)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        self.intro.setObjectName("pageIntro")
        root.addWidget(self.intro)
        controls = QHBoxLayout()
        self.source = QComboBox()
        self.source.setMinimumWidth(180)
        self.source.addItems(["", ""])
        self.source.currentIndexChanged.connect(self._render)
        controls.addWidget(self.source)
        self.auto = QCheckBox()
        self.auto.setChecked(True)
        self.auto.toggled.connect(self._auto_changed)
        controls.addWidget(self.auto)
        controls.addStretch()
        self.refresh = QPushButton()
        self.refresh.clicked.connect(self.refresh_now)
        controls.addWidget(self.refresh)
        root.addLayout(controls)
        self.context = QLabel()
        self.context.setWordWrap(True)
        root.addWidget(self.context)
        self.task_group = QGroupBox()
        self.task_group.setObjectName("liveTaskGroup")
        task_layout = QVBoxLayout(self.task_group)
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        task_layout.addWidget(self.message)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        task_layout.addWidget(self.progress)
        root.addWidget(self.task_group)
        self.cards = QGridLayout()
        self._cards = []
        self.labels, self.values = {}, {}
        for index, key in enumerate(("count", "eff", "pr", "excluded", "review")):
            card = QGroupBox()
            card.setObjectName("statCard")
            body = QVBoxLayout(card)
            label, value = QLabel(), QLabel("—")
            label.setObjectName("subtitle")
            value.setObjectName("pageTitle")
            body.addWidget(label)
            body.addWidget(value)
            self.cards.addWidget(card, index // 2, index % 2)
            self._cards.append(card)
            self.labels[key], self.values[key] = label, value
        root.addLayout(self.cards)
        self.issues = QLabel()
        self.issues.setTextFormat(Qt.PlainText)
        self.issues.setWordWrap(True)
        self.issues.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.issues)
        self.charts = QBoxLayout(QBoxLayout.LeftToRight)
        self.scatter, self.hv_chart = ResultsChart(), ResultsChart()
        self.charts.addWidget(self.scatter, 1)
        self.charts.addWidget(self.hv_chart, 1)
        root.addLayout(self.charts)
        self.provenance = QLabel()
        self.provenance.setTextFormat(Qt.PlainText)
        self.provenance.setWordWrap(True)
        self.provenance.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.provenance)
        self.note = QLabel()
        self.note.setObjectName("subtitle")
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        self.table_title = QLabel()
        root.addWidget(self.table_title)
        self.table = RowsTable()
        self.table.setMinimumHeight(240)
        root.addWidget(self.table)
        self.timer = QTimer(self)
        self.timer.setInterval(3000)
        self.timer.timeout.connect(self.refresh_now)
        self.set_language("zh")

    def tr(self, key):
        return TEXT[self._language][key]

    def start(self):
        self._stopped = False
        self._sync_timer()
        self.refresh_now()

    def stop(self):
        self._stopped = True
        self.timer.stop()
        self._event_timer.stop()
        self._generation += 1

    def _sync_timer(self):
        # Poll only while someone can see the page; a finished task still refreshes once.
        if self.auto.isChecked() and not self._stopped and self.isVisible():
            if not self.timer.isActive():
                self.timer.start()
        else:
            self.timer.stop()

    def _auto_changed(self, enabled):
        self._sync_timer()
        if enabled and not self._stopped:
            self.refresh_now()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._stopped:
            self._sync_timer()
            if self.auto.isChecked():
                self.refresh_now()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def set_config(self, config):
        resolved = config.resolved()
        if resolved.to_dict() == self._config.to_dict():
            return
        self._config = resolved
        self._reader = LiveResultsReader(resolved)
        self._generation += 1
        self._snapshot = None
        self._render()
        self.refresh_now()

    def refresh_now(self):
        if self._stopped or self._job is not None:
            return
        self.refresh.setEnabled(False)
        self.refresh.setText(self.tr("reading"))
        self._job_generation = self._generation
        self._job = SnapshotJob(self._reader)
        self._job.finished.connect(self._received)
        self._job.start()

    def _received(self, snapshot):
        generation = self._job_generation
        self._job.deleteLater()
        self._job = None
        self.refresh.setEnabled(True)
        self.refresh.setText(self.tr("refresh"))
        if self._stopped:
            return
        if generation != self._generation:
            self.refresh_now()
            return
        previous = self._snapshot
        self._snapshot = snapshot
        if (previous is not None and snapshot.signature is not None and snapshot.signature == previous.signature
                and snapshot.issues == previous.issues):
            # Nothing on disk changed: only the "last checked" time moves.
            self._render_provenance()
            return
        self._render()

    def set_language(self, language):
        self._language = language
        self.intro.setText(self.tr("intro"))
        self.auto.setText(self.tr("auto"))
        self.refresh.setText(self.tr("refresh") if self._job is None else self.tr("reading"))
        self.source.setItemText(0, self.tr("doe"))
        self.source.setItemText(1, self.tr("pool"))
        self.task_group.setTitle(self.tr("task"))
        for key, label in self.labels.items():
            label.setText(self.tr(key))
        self.note.setText(self.tr("note"))
        self.table_title.setText(self.tr("table"))
        self.table.set_headers([
            self.tr("eff_axis"), self.tr("pr_axis"), self.tr("flow"), self.tr("power"),
            "P_out (Pa)", "nBl", self.tr("boundary"),
        ])
        self._render_event()
        self._rendered_key = None
        self._render()

    #: Minimum seconds between two task-output label updates (streams of log lines coalesce).
    EVENT_INTERVAL = 0.25

    def show_event(self, event, final=False):
        self._event, self._final = event, final
        wait = self.EVENT_INTERVAL - (time.monotonic() - self._last_event_render)
        if final or wait <= 0:
            self._event_timer.stop()
            self._render_event()
        elif not self._event_timer.isActive():
            self._event_timer.start(max(1, int(wait * 1000)))
        if final:
            self.refresh_now()

    def _render_event(self):
        event = self._event
        if event is None:
            self.message.setText(self.tr("waiting"))
            self.progress.setFormat(self.tr("progress_unknown"))
            return
        self._last_event_render = time.monotonic()
        message = getattr(event, "message", str(event))
        metrics = getattr(event, "metrics", {})
        scalars = [f"{key}: {value}" for key, value in metrics.items()
                   if isinstance(value, (int, float, bool)) and not isinstance(value, complex)]
        self.message.setText(str(message)[-1200:] + ("\n" + " · ".join(scalars[:8]) if scalars else ""))
        progress = getattr(event, "progress", None)
        if self._final:
            status = getattr(event, "status", "")
            self.progress.setRange(0, 1000)
            self.progress.setValue(1000 if status == "succeeded" else 0)
            self.progress.setFormat(TEXT[self._language].get(status, status))
        elif isinstance(progress, (int, float)) and math.isfinite(progress) and 0 <= progress <= 1:
            self.progress.setRange(0, 1000)
            self.progress.setValue(round(progress * 1000))
            self.progress.setFormat("%p%")
        else:
            self.progress.setRange(0, 0)
            self.progress.setFormat(self.tr("progress_unknown"))

    @staticmethod
    def _time(value):
        return datetime.fromtimestamp(value).astimezone().strftime("%Y-%m-%d %H:%M:%S") if value else "—"

    def _render(self):
        if not hasattr(self, "table"):
            return
        snapshot = self._snapshot
        render_key = (id(snapshot), getattr(snapshot, "signature", None), self.source.currentIndex(), self._language)
        if snapshot is not None and render_key == self._rendered_key:
            self._render_provenance()
            return
        self._rendered_key = render_key
        runtime = self._config.runtime
        self.context.setText(f"{self.tr('pressure')}: {runtime.optimization_outlet_static_pressure_pa:g} ± {runtime.operating_point_pressure_tolerance_pa:g} Pa")
        key = "doe" if self.source.currentIndex() == 0 else "pool"
        samples = snapshot.samples.get(key) if snapshot else None
        for value in self.values.values():
            value.setText("—")
        if samples and samples.count is not None:
            self.values["count"].setText(str(samples.count))
            self.values["excluded"].setText(str(samples.excluded))
            if samples.best_efficiency is not None:
                self.values["eff"].setText(f"{samples.best_efficiency:.5f}")
                self.values["pr"].setText(f"{samples.best_pressure_ratio:.5f}")
        review = snapshot.review if snapshot else None
        if review is not None:
            self.values["review"].setText(str(review.pending))
            self.values["review"].setToolTip(self.tr("review_detail").format(accepted=review.accepted,
                                                                               rejected=review.rejected))
        points = samples.points if samples else []
        title = self.tr("scatter") + ("" if points else " · " + self.tr("empty"))
        self.scatter.render_series(title, self.tr("eff_axis"), "总压比" if self._language == "zh" else "Total PR",
                                   [(self.tr("samples"), PALETTE["accent"], points),
                                    (self.tr("review_points"), PALETTE["warning"], review.points if review else [])],
                                   scatter=True)
        # Missing HV values split curves instead of bridging unknown rounds.
        series = []
        for column, name, color in ((1, "true", "accent"), (2, "predicted", "blue")):
            segment = []
            previous = None
            for row in (snapshot.hv if snapshot else []):
                if previous is not None and row[0] > previous + 1 and segment:
                    series.append((self.tr(name), PALETTE[color], segment))
                    segment = []
                previous = row[0]
                if row[column] is None:
                    if segment:
                        series.append((self.tr(name), PALETTE[color], segment))
                        segment = []
                else:
                    segment.append((row[0], row[column]))
            if segment:
                series.append((self.tr(name), PALETTE[color], segment))
        self.hv_chart.render_series(self.tr("hv") + ("" if series else " · " + self.tr("empty")), self.tr("iteration"), "HV", series)
        issues = [issue for issue in snapshot.issues if issue.source in (key, "hv", "review", "monitor")] if snapshot else []
        self.issues.setText("\n".join(f"{TEXT[self._language].get(i.source, i.source)}: {self.tr(i.code)}" for i in issues))
        self.issues.setToolTip("\n".join(i.detail for i in issues))
        self.issues.setVisible(bool(issues))
        self._render_provenance()
        self.table.set_rows(samples.rows if samples else [])

    def _render_provenance(self):
        snapshot = self._snapshot
        key = "doe" if self.source.currentIndex() == 0 else "pool"
        samples = snapshot.samples.get(key) if snapshot else None
        provenance = []
        if samples:
            provenance.append(f"{self.tr('source')}: {samples.source}\n{self.tr('modified')}: {self._time(samples.modified)} · {self.tr('dedup')}: {samples.duplicates}")
        if snapshot:
            provenance.append(f"HV: {snapshot.hv_source}\n{self.tr('stage')}: {snapshot.stage or '—'} · {self.tr('modified')}: {self._time(snapshot.hv_modified)}\n{self.tr('checked')}: {datetime.fromisoformat(snapshot.checked_at).astimezone().strftime('%Y-%m-%d %H:%M:%S')}")
        self.provenance.setText("\n".join(provenance))

    def resizeEvent(self, event):
        wide = self.width() >= 900
        if wide != self._wide:
            # Re-flow only when crossing the breakpoint, not on every resize step.
            self._wide = wide
            self.charts.setDirection(QBoxLayout.LeftToRight if wide else QBoxLayout.TopToBottom)
            for card in self._cards:
                self.cards.removeWidget(card)
            for index, card in enumerate(self._cards):
                self.cards.addWidget(card, 0 if wide else index // 3, index if wide else index % 3)
        super().resizeEvent(event)
