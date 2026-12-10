from __future__ import annotations

import os
import sys
import threading
import traceback
from pathlib import Path

os.environ.setdefault("QT_LOGGING_RULES", "qt.text.font.db=false")

from design_variables import load_variable_specs, save_variable_specs
from ..config import AppConfig, RuntimeSettings, SolverPaths, TipSlipSettings, WorkspacePaths, review_policy_dict
from cfx_convergence import ReviewPolicy
from tip_clearance.tst import MAX_LAYERS, MIN_LAYERS, TstError, read_tip_layers_file
from ..core import ActiveLearningService, ParetoService, SobolService
from ..models import TaskResult, TaskUpdate
from ..runner import RunnerAPI
from .theme import build_palette, build_stylesheet
from .live_results import LiveResultsPage
from .analytics import AnalyticsPage
from .cases import CasesPage
from .review_dialog import ReviewDecisionDialog
import review_records
from ..core.review_config import load_review_config

try:
    from PySide6.QtCore import QObject, Signal, Qt, QUrl, QSize
    from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase, QKeySequence, QShortcut
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QPlainTextEdit,
        QScrollArea,
        QSpinBox,
        QSplitter,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PySide6 is required to launch the desktop GUI. Install requirements-gui.txt first.") from exc


APP_VERSION = "version1.0"


TEXTS = {
    "en": {
        "window_title": f"Cryogenic Centrifugal Compressor Geometry Parameter Optimization {APP_VERSION}",
        "app_title": f"Geometry Parameter Active Learning / NSGA-2 Optimization {APP_VERSION}",
        "log_placeholder": "Task logs and structured updates will appear here...",
        "log_title": "Task activity",
        "show_log": "Show activity",
        "hide_log": "Hide activity",
        "status_ready": "Ready to run",
        "status_running": "Task running",
        "status_stopping": "Stopping task...",
        "status_done": "Task finished",
        "status_failed": "Task failed",
        "status_canceled": "Task canceled",
        "tab_results": "Live results",
        "tab_analytics": "Data analysis",
        "tab_cases": "Case browser",
        "review_config": "Open results config…",
        "review_current": "View current workspace",
        "review_source": "Read-only inspection workspace",
        "review_error": "Cannot open results configuration",
        "review_auto": "Auto refresh · 15 s",
        "app_subtitle": "Configure → Sample → Learn → Explore → Export",
        "environment_intro": "Set project paths and check external tools before launching a run.",
        "doe_intro": "Choose a sample count and geometry bounds. Engineering thresholds are available below.",
        "active_learning_intro": "Train, compare, and continue optimization from the current workspace.",
        "pareto_intro": "Compute a front, then select a point by index, target, or curve position.",
        "sobol_intro": "Measure sensitivity at a fixed blade count using the current surrogate.",
        "export_intro": "Export selected cases to a reviewable directory.",
        "show_advanced": "Show engineering thresholds",
        "hide_advanced": "Hide engineering thresholds",
        "language": "Language",
        "language_zh": "Chinese",
        "language_en": "English",
        "browse": "Browse",
        "select_file": "Select file",
        "select_folder": "Select folder",
        "tab_environment": "Environment",
        "tab_doe": "DOE",
        "tab_active_learning": "Active Learning",
        "tab_pareto": "Pareto",
        "tab_export": "Export",
        "environment_group": "Environment Configuration",
        "solver_group": "Solver and templates",
        "project_root": "Project Root",
        "powershell": "PowerShell",
        "geometry_script": "Geometry Script",
        "cfturbo_exe": "CFturbo Executable",
        "turbogrid_exe": "TurboGrid Executable",
        "cfx_bin_dir": "CFX Bin Dir",
        "template_cfx": "BaseModel.cfx",
        "template_cse": "Extract_Results.cse",
        "base_cft": "Base .cft",
        "batch_template": "CFturbo Batch Template",
        "turbogrid_template": "TurboGrid State Template",
        "tip_slip_group": "Tip-clearance slip / temperature-jump correction",
        "convergence_group": "CFX convergence, restart and review",
        "cfx_residual_threshold": "Strict RMS threshold",
        "cfx_max_extra_iterations": "Restart budget (iterations)",
        "cfx_restart_chunk": "Iterations per restart",
        "cfx_review_enabled": "Keep nearly converged results for review",
        "cfx_review_rms_limit": "Review RMS limit",
        "cfx_review_train_weight": "Review training weight",
        "cfx_review_history_window": "Residual history window",
        "convergence_hint": "Final RMS of every equation below the strict threshold: success. Otherwise the run restarts from its .res until the budget is used. If it then finished normally with every RMS within the review limit, it is post-processed and kept as \"review\": it trains the surrogate with the reduced weight but never enters the Pareto front or the verified HV until you accept it in Case browser. Anything else is discarded.",
        "reassess_runs": "Reassess past discards",
        "reassess_confirm": "Re-check every case discarded as residual_unconverged against the current review policy? Only CFX-Post runs (never the solver); qualifying cases become \"review\" (training only).",
        "tip_slip_enabled": "Apply tip-clearance correction (Shroud_TipBand + slip / jump walls)",
        "tip_slip_hint": "Each TurboGrid mesh is split into SHROUD_Passage and Shroud_TipBand; the blade tip and the opposite shroud band get Beskok–Karniadakis velocity slip, thermal creep and temperature jump. The main shroud stays a counter-rotating no-slip rough wall.",
        "tip_slip_ccl_template": "Slip CCL template (.ccl / .def)",
        "tip_slip_ccl_placeholder": "Empty = bundled template verified on CFX 25.1",
        "tip_layers_mode": "Tip-gap layers (TurboGrid)",
        "tip_layers_mode_template": "Use the TurboGrid template value",
        "tip_layers_mode_manual": "Set manually",
        "tip_layers": "Manual layer count",
        "tip_layers_template_value": "Template: {layers} layers · {option}",
        "tip_layers_template_error": "Cannot read the template layer count: {error}",
        "htip_source": "Gap height hTip",
        "htip_source_design": "Design variable TipClear (recommended)",
        "htip_source_mesh": "Measured mesh column height (mean)",
        "htip_source_manual": "Manual value",
        "htip_mm": "Manual hTip (mm)",
        "sigma_v": "Momentum accommodation σv",
        "sigma_t": "Thermal accommodation σT",
        "tip_slip_profile_csv": "Shroud wall temperature profile (CSV)",
        "tip_slip_profile_placeholder": "Empty = keep the template's profile file",
        "tip_slip_split_python": "Python with h5py (mesh split)",
        "tip_slip_python_placeholder": "Empty = auto-detect the ANSYS bundled Python",
        "training_csv": "Training CSV",
        "cfx_cores": "CFX Cores",
        "validate_environment": "Validate Environment",
        "doe_group": "DOE Sampling and Execution",
        "doe_initial_samples": "Initial LHS Samples",
        "doe_target_samples": "Target Samples",
        "doe_runs_dir": "DOE Runs Dir",
        "engineering_defaults_group": "Default Engineering Parameters",
        "default_invalid_flow_g_s": "Invalid Flow (g/s)",
        "default_discard_flow_g_s": "Discard Flow (g/s)",
        "default_boundary_flow_g_s": "Boundary Flow (g/s)",
        "default_min_efficiency": "Minimum Efficiency",
        "default_min_power": "Minimum Power",
        "optimization_outlet_static_pressure_pa": "DOE / Active Learning Fixed Outlet Static Pressure (Pa)",
        "operating_point_pressure_tolerance_pa": "Observed-Data Pressure Band (Pa)",
        "default_min_d2_d1s_gap": "Minimum d2-d1s Gap",
        "default_max_le_sweep_diff": "Maximum LE Sweep Diff",
        "default_max_exit_angle_diff": "Maximum Exit Angle Diff",
        "default_min_rake_te_s_nbl_9": "Minimum rake_te_s (nBl=9)",
        "default_min_rake_te_s_nbl_10": "Minimum rake_te_s (nBl=10)",
        "default_min_rake_te_s_nbl_11": "Minimum rake_te_s (nBl=11)",
        "default_min_rake_te_s_nbl_12": "Minimum rake_te_s (nBl=12)",
        "variable_ranges_group": "Geometry Variable Ranges",
        "variable_name": "Variable",
        "lower_bound": "Lower",
        "upper_bound": "Upper",
        "recover_runs": "Recover Runs",
        "start_doe": "Start DOE",
        "active_learning_group": "Active Learning Optimization",
        "al_runs_dir": "ActiveLearning Runs Dir",
        "al_iters": "Additional Iterations",
        "resume_checkpoint": "Resume Checkpoint",
        "train_surrogate": "Train Surrogate",
        "run_nsga2_only": "Run DOE-only NSGA-II baseline",
        "run_active_learning": "Run Active Learning",
        "pareto_group": "Pareto Front Query and Inverse Design",
        "geom_safe": "Geom Safe Threshold",
        "front_index": "Front Index (-1 disables)",
        "curve_frac": "Curve Fraction",
        "target_eff": "Target Efficiency (0 disables)",
        "target_pr": "Target Pressure Ratio (0 disables)",
        "compute_pareto": "Compute Pareto Front",
        "run_query": "Run Query",
        "export_group": "Case Export and Artifact Review",
        "export_top_n": "Top N Cases",
        "export_dir": "Export Dir",
        "export_cases": "Export Cases",
        "tab_sobol": "Sobol",
        "sobol_group": "Sobol Sensitivity Analysis",
        "sobol_fixed_nbl": "Fixed nBl",
        "sobol_base_n": "Base Samples (N)",
        "sobol_use_al_samples": "Include active-learning samples",
        "sobol_tag": "Output Tag",
        "run_sobol": "Run Sobol Analysis",
        "stop_task": "Stop Current Task",
        "task_failed": "Task Failed",
        "unhandled_error": "Unhandled Error",
        "invalid_ranges": "Invalid variable ranges",
    },
    "zh": {
        "window_title": f"低温离心压缩机几何参数优化 {APP_VERSION}",
        "app_title": f"几何参数主动学习/NSGA-2优化 {APP_VERSION}",
        "log_placeholder": "任务日志和结构化更新会显示在这里……",
        "log_title": "任务动态",
        "show_log": "展开动态",
        "hide_log": "收起动态",
        "status_ready": "等待任务",
        "status_running": "任务运行中",
        "status_stopping": "正在停止任务……",
        "status_done": "任务已完成",
        "status_failed": "任务失败",
        "status_canceled": "任务已取消",
        "tab_results": "实时结果",
        "tab_analytics": "数据分析",
        "tab_cases": "算例浏览",
        "review_config": "打开结果配置…",
        "review_current": "查看当前工程",
        "review_source": "只读查看工程",
        "review_error": "无法打开结果配置",
        "review_auto": "自动刷新 · 15 秒",
        "app_subtitle": "配置环境 → DOE 采样 → 主动学习 → 结果分析 → 导出",
        "environment_intro": "先设置工程路径并校验外部工具，再启动计算任务。",
        "doe_intro": "设置样本量和几何变量范围；工程阈值可在下方展开。",
        "active_learning_intro": "在当前工作区训练、对照并继续优化。",
        "pareto_intro": "计算前沿后，可按索引、目标值或曲线位置选点。",
        "sobol_intro": "基于当前代理模型，在固定叶片数下分析灵敏度。",
        "export_intro": "将选定案例导出到便于检查的目录。",
        "show_advanced": "展开工程阈值",
        "hide_advanced": "收起工程阈值",
        "language": "语言",
        "language_zh": "中文",
        "language_en": "英文",
        "browse": "浏览",
        "select_file": "选择文件",
        "select_folder": "选择文件夹",
        "tab_environment": "环境",
        "tab_doe": "DOE",
        "tab_active_learning": "主动学习",
        "tab_pareto": "帕累托",
        "tab_export": "导出",
        "environment_group": "环境配置",
        "solver_group": "求解器与模板",
        "project_root": "项目根目录",
        "powershell": "PowerShell",
        "geometry_script": "几何脚本",
        "cfturbo_exe": "CFturbo 可执行文件",
        "turbogrid_exe": "TurboGrid 可执行文件",
        "cfx_bin_dir": "CFX 可执行目录",
        "template_cfx": "BaseModel.cfx",
        "template_cse": "Extract_Results.cse",
        "base_cft": "基础 .cft",
        "batch_template": "CFturbo 批处理模板",
        "turbogrid_template": "TurboGrid 状态模板",
        "tip_slip_group": "叶顶间隙滑移 / 温度跳跃修正",
        "convergence_group": "CFX 收敛判定、续算与送审",
        "cfx_residual_threshold": "严格残差阈值 (RMS)",
        "cfx_max_extra_iterations": "续算总预算（步）",
        "cfx_restart_chunk": "每批续算步数",
        "cfx_review_enabled": "略未收敛结果送审（参与训练）",
        "cfx_review_rms_limit": "送审残差上限 (RMS)",
        "cfx_review_train_weight": "送审样本训练权重",
        "cfx_review_history_window": "末段残差统计窗口（步）",
        "convergence_hint": "最终每个方程的 RMS 都低于严格阈值：成功。否则从 .res 续算直到用完预算；续算后正常结束、且所有方程 RMS 都不超过送审上限的结果照常后处理，记为“送审”：以降低的权重参与代理模型训练，但在你于「算例浏览」中人工接受之前，不进入 Pareto 前沿和真实 HV。其余情况丢弃。",
        "reassess_runs": "复核历史未收敛算例",
        "reassess_confirm": "按当前送审政策，复核所有因 residual_unconverged 被丢弃的算例？只运行 CFX-Post（不会启动求解器）；符合条件的算例记为“送审”（仅参与训练）。",
        "tip_slip_enabled": "套用叶顶间隙修正（拆分 Shroud_TipBand + 滑移 / 温度跳跃壁面）",
        "tip_slip_hint": "每个 TurboGrid 网格自动拆分为 SHROUD_Passage 与 Shroud_TipBand；叶顶与对侧机匣带施加 Beskok–Karniadakis 速度滑移、热蠕变与温度跳跃，主流道机匣保持反转无滑移粗糙壁。",
        "tip_slip_ccl_template": "滑移 CCL 模板 (.ccl / .def)",
        "tip_slip_ccl_placeholder": "留空 = 使用已在 CFX 25.1 验证的内置模板",
        "tip_layers_mode": "叶顶间隙层数 (TurboGrid)",
        "tip_layers_mode_template": "沿用 TurboGrid 模板值",
        "tip_layers_mode_manual": "手动设置",
        "tip_layers": "手动层数",
        "tip_layers_template_value": "模板值：{layers} 层 · {option}",
        "tip_layers_template_error": "无法读取模板层数：{error}",
        "htip_source": "间隙高度 hTip",
        "htip_source_design": "设计变量 TipClear（推荐）",
        "htip_source_mesh": "网格实测柱高均值",
        "htip_source_manual": "手动指定",
        "htip_mm": "手动 hTip (mm)",
        "sigma_v": "动量调节系数 σv",
        "sigma_t": "热调节系数 σT",
        "tip_slip_profile_csv": "Shroud 壁温 Profile (CSV)",
        "tip_slip_profile_placeholder": "留空 = 沿用模板中的 Profile 文件",
        "tip_slip_split_python": "拆分用 Python（需 h5py）",
        "tip_slip_python_placeholder": "留空 = 自动探测 ANSYS 自带 Python",
        "training_csv": "训练数据 CSV",
        "cfx_cores": "CFX 核心数",
        "validate_environment": "校验环境",
        "doe_group": "DOE 采样与执行",
        "doe_initial_samples": "初始 LHS 样本数",
        "doe_target_samples": "目标样本数",
        "doe_runs_dir": "DOE 运行目录",
        "engineering_defaults_group": "默认工程参数",
        "default_invalid_flow_g_s": "无效流量阈值 (g/s)",
        "default_discard_flow_g_s": "丢弃流量阈值 (g/s)",
        "default_boundary_flow_g_s": "边界流量阈值 (g/s)",
        "default_min_efficiency": "最低效率",
        "default_min_power": "最低功率",
        "optimization_outlet_static_pressure_pa": "DOE / 主动学习固定出口静压 (Pa)",
        "operating_point_pressure_tolerance_pa": "观测数据工况压力带宽 (Pa)",
        "default_min_d2_d1s_gap": "最小 d2-d1s 差值",
        "default_max_le_sweep_diff": "最大前缘角差",
        "default_max_exit_angle_diff": "最大出口角差",
        "default_min_rake_te_s_nbl_9": "最小 rake_te_s (nBl=9)",
        "default_min_rake_te_s_nbl_10": "最小 rake_te_s (nBl=10)",
        "default_min_rake_te_s_nbl_11": "最小 rake_te_s (nBl=11)",
        "default_min_rake_te_s_nbl_12": "最小 rake_te_s (nBl=12)",
        "variable_ranges_group": "几何变量范围",
        "variable_name": "变量",
        "lower_bound": "下界",
        "upper_bound": "上界",
        "recover_runs": "恢复运行结果",
        "start_doe": "启动 DOE",
        "active_learning_group": "主动学习优化",
        "al_runs_dir": "主动学习运行目录",
        "al_iters": "额外迭代次数",
        "resume_checkpoint": "恢复检查点",
        "train_surrogate": "训练代理模型",
        "run_nsga2_only": "仅 DOE 的 NSGA-II 基准",
        "run_active_learning": "运行主动学习",
        "pareto_group": "帕累托前沿查询与逆向设计",
        "geom_safe": "几何安全阈值",
        "front_index": "前沿索引（-1 表示禁用）",
        "curve_frac": "曲线分数",
        "target_eff": "目标效率（0 表示禁用）",
        "target_pr": "目标压比（0 表示禁用）",
        "compute_pareto": "计算帕累托前沿",
        "run_query": "执行查询",
        "export_group": "案例导出与产物查看",
        "export_top_n": "导出前 N 个案例",
        "export_dir": "导出目录",
        "export_cases": "导出案例",
        "tab_sobol": "Sobol 分析",
        "sobol_group": "Sobol 灵敏度分析",
        "sobol_fixed_nbl": "固定叶片数 (nBl)",
        "sobol_base_n": "基础样本数 (N)",
        "sobol_use_al_samples": "纳入后续主动学习样本",
        "sobol_tag": "输出标签",
        "run_sobol": "运行 Sobol 分析",
        "stop_task": "停止当前任务",
        "task_failed": "任务失败",
        "unhandled_error": "未处理异常",
        "invalid_ranges": "变量范围无效",
    },
}


def translate(language: str, key: str) -> str:
    return TEXTS.get(language, {}).get(key) or TEXTS["en"].get(key, key)


class Worker(QObject):
    update = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn
        self.cancel_event = threading.Event()
        self.done = False

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.cancel_event.set()

    def _run(self):
        try:
            result = self._fn(self.update.emit, self.cancel_event)
            self.done = True
            self.finished.emit(result)
        except Exception:
            self.done = True
            self.failed.emit(traceback.format_exc())


class PathField(QWidget):
    def __init__(self, text: str, dialog_title_key: str = "select_file"):
        super().__init__()
        self._language = "zh"
        self._dialog_title_key = dialog_title_key
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(text)
        self.browse_button = QPushButton()
        self.browse_button.clicked.connect(self._browse)
        layout.addWidget(self.edit)
        layout.addWidget(self.browse_button)
        self.set_language(self._language)

    def set_language(self, language: str):
        self._language = language
        self.browse_button.setText(translate(language, "browse"))

    def _dialog_title(self) -> str:
        return translate(self._language, self._dialog_title_key)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, self._dialog_title())
        if path:
            self.edit.setText(path)

    def text(self) -> str:
        return self.edit.text().strip()


class DirectoryField(PathField):
    def __init__(self, text: str):
        super().__init__(text, dialog_title_key="select_folder")

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, self._dialog_title())
        if path:
            self.edit.setText(path)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._configure_font()
        self.config_path = None
        self.config = AppConfig.load().resolved()
        self._review_config = self.config
        self._review_path = None
        self.variable_specs = load_variable_specs(self.config.workspace.design_variables_json)
        self._workers = []
        self._language = "zh"
        self._form_labels: dict[str, QLabel] = {}
        self._tab_indexes: dict[str, int] = {}
        self._translatable_fields: list[PathField] = []
        self._range_spinboxes: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}

        root = QWidget()
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(196)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 26, 14, 18)
        brand = QLabel("BOUNDYR")
        brand.setObjectName("brand")
        sidebar_layout.addWidget(brand)
        self.brand_caption = QLabel()
        self.brand_caption.setObjectName("subtitle")
        sidebar_layout.addWidget(self.brand_caption)
        sidebar_layout.addSpacing(24)
        shell.addWidget(sidebar)
        content = QWidget()
        shell.addWidget(content, 1)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 22, 24, 16)
        layout.setSpacing(12)
        self.resize(1260, 850)
        self.setMinimumSize(860, 600)
        self.setPalette(build_palette())
        self.setStyleSheet(self._style_sheet())

        self.title_label = QLabel()
        self.title_label.setObjectName("pageTitle")
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        self.subtitle_label = QLabel()
        self.subtitle_label.setObjectName("subtitle")
        self.subtitle_label.setWordWrap(True)
        layout.addWidget(self.subtitle_label)
        self.review_bar = QWidget()
        review_layout = QVBoxLayout(self.review_bar)
        review_layout.setContentsMargins(0, 0, 0, 0)
        review_controls = QHBoxLayout()
        self.review_open = QPushButton()
        self.review_open.clicked.connect(self._choose_review_config)
        self.review_current = QPushButton()
        self.review_current.clicked.connect(self._review_current_workspace)
        review_controls.addWidget(self.review_open)
        review_controls.addWidget(self.review_current)
        self.review_auto = QCheckBox()
        self.review_auto.setChecked(True)
        review_controls.addWidget(self.review_auto)
        review_controls.addStretch(1)
        review_layout.addLayout(review_controls)
        self.review_label = QLabel()
        self.review_label.setWordWrap(True)
        self.review_label.setTextFormat(Qt.PlainText)
        self.review_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        review_layout.addWidget(self.review_label)
        layout.addWidget(self.review_bar)
        self.review_bar.hide()

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        workflow = QWidget()
        workflow_layout = QHBoxLayout(workflow)
        workflow_layout.setContentsMargins(0, 0, 0, 0)
        workflow_layout.setSpacing(0)
        self.navigation = QListWidget()
        self.navigation.setObjectName("workflowNavigation")
        self.navigation.setMinimumWidth(160)
        self.navigation.setSpacing(4)
        self.pages = QStackedWidget()
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        sidebar_layout.addWidget(self.navigation, 1)
        self.sidebar_footer = QLabel()
        self.sidebar_footer.setObjectName("sidebarFooter")
        self.sidebar_footer.setWordWrap(True)
        sidebar_layout.addWidget(self.sidebar_footer)
        self.navigation.currentRowChanged.connect(self._update_page_heading)
        workflow_layout.addWidget(self.pages, 1)
        self.splitter.addWidget(workflow)

        activity = QWidget()
        self.activity_panel = activity
        activity.setObjectName("activityPanel")
        activity_layout = QVBoxLayout(activity)
        activity_layout.setContentsMargins(14, 10, 14, 12)
        activity_layout.setSpacing(8)
        activity_header = QHBoxLayout()
        self.activity_label = QLabel()
        self.activity_label.setObjectName("sectionTitle")
        activity_header.addWidget(self.activity_label)
        activity_header.addStretch(1)
        self.log_toggle = QPushButton()
        self.log_toggle.setObjectName("quietButton")
        self.log_toggle.clicked.connect(self._toggle_log)
        activity_header.addWidget(self.log_toggle)
        activity_layout.addLayout(activity_header)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        activity_layout.addWidget(self.log)
        self.splitter.addWidget(activity)
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 1)
        layout.addWidget(self.splitter, 1)

        task_row = QHBoxLayout()
        self.status_label = QLabel()
        self.status_label.setObjectName("statusLabel")
        task_row.addWidget(self.status_label)
        self.stop_button = QPushButton()
        self.stop_button.setObjectName("stopButton")
        self.stop_button.clicked.connect(self._stop_current_tasks)
        self.stop_button.setEnabled(False)
        task_row.addStretch(1)
        task_row.addWidget(self.stop_button)
        layout.addLayout(task_row)

        self._build_environment_tab()
        self._build_doe_tab()
        self._build_active_learning_tab()
        self._build_pareto_tab()
        self._build_sobol_tab()
        self._build_export_tab()
        self.live_results = LiveResultsPage(self.config)
        self._add_page(self.live_results, "tab_results")
        self.analytics_page = AnalyticsPage(self.config)
        self.cases_page = CasesPage(self.config)
        self._add_page(self.analytics_page, "tab_analytics")
        self._add_page(self.cases_page, "tab_cases")
        self.analytics_page.case_requested.connect(self._show_case)
        self.cases_page.review_requested.connect(self._review_case)
        self.review_auto.toggled.connect(self.analytics_page.set_auto_refresh)
        self.review_auto.toggled.connect(self.cases_page.set_auto_refresh)
        for button in (self.validate_button, self.start_doe_button,
                       self.run_active_learning_button, self.compute_pareto_button,
                       self.run_sobol_button, self.export_button):
            button.setProperty("role", "primary")
            button.style().unpolish(button)
            button.style().polish(button)
        for index in range(self.pages.count()):
            QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self,
                      activated=lambda i=index: self.navigation.setCurrentRow(i))
        self._apply_language()
        self._set_status("status_ready")
        self.splitter.setSizes([620, 150])

    @staticmethod
    def _style_sheet() -> str:
        return build_stylesheet()

    def _update_page_heading(self, index: int):
        keys = list(self._tab_indexes)
        if 0 <= index < len(keys):
            self.title_label.setText(self.tr(keys[index]))
            self.subtitle_label.setText(self.tr("app_subtitle"))
            self.review_bar.setVisible(keys[index] in {"tab_analytics", "tab_cases"})

    def _choose_review_config(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("review_config"), str(self._review_config.workspace.project_root), "JSON (*.json)")
        if not path:
            return
        try:
            config = load_review_config(Path(path))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, self.tr("review_error"), str(exc))
            return
        self._set_review_config(config, Path(path))

    def _set_review_config(self, config, path=None):
        self._review_config, self._review_path = config.resolved(), path
        # Review decisions write to the task workspace only, never to an inspected one.
        self.cases_page.decisions_enabled = (
            self._review_config.workspace.project_root == self.config.resolved().workspace.project_root)
        self.analytics_page.set_config(self._review_config)
        self.cases_page.set_config(self._review_config)
        self._update_review_label()

    def _review_current_workspace(self):
        self._set_review_config(self.config)

    def _update_review_label(self):
        self.review_label.setText(f"{self.tr('review_source')}: {self._review_config.workspace.project_root}" + (f"\n{self._review_path}" if self._review_path else ""))

    def _review_case(self, source, run_id):
        try:
            config = self._persist_current_config()
        except ValueError as exc:
            QMessageBox.warning(self, self.tr("invalid_ranges"), str(exc))
            return
        frame = review_records.load_review_records(config.workspace.review_records_csv)
        rows = frame[(frame.source == source) & (frame.run_id == run_id)] if not frame.empty else frame
        if rows.empty:
            QMessageBox.warning(self, self.tr("task_failed"), f"{source}/{run_id}: no review record in "
                                f"{config.workspace.review_records_csv}")
            return
        dialog = ReviewDecisionDialog(rows.iloc[-1].to_dict(), self._language, self)
        if dialog.exec() != ReviewDecisionDialog.DialogCode.Accepted:
            return
        try:
            result = RunnerAPI(config).review_decision(source, run_id, dialog.decision(), dialog.reason_text())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, self.tr("task_failed"), str(exc))
            return
        self.log.appendPlainText(f"[{result.status}] {result.message}")
        self.cases_page.refresh()
        self.live_results.refresh_now()

    def _show_case(self, source, run_id):
        self.navigation.setCurrentRow(self._tab_indexes["tab_cases"])
        self.cases_page.select_case(source, run_id)

    def _add_page(self, page: QWidget, key: str):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        page.layout().setContentsMargins(2, 4, 12, 16)
        page.layout().setSpacing(16)
        scroll.setWidget(page)
        self._tab_indexes[key] = self.pages.addWidget(scroll)
        self.navigation.addItem("")
        self.navigation.item(self.navigation.count() - 1).setSizeHint(QSize(150, 46))
        if self.navigation.currentRow() < 0:
            self.navigation.setCurrentRow(0)

    @staticmethod
    def _configure_font():
        if sys.platform != "win32":
            return
        font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
        if font_file.is_file():
            QFontDatabase.addApplicationFont(str(font_file))
            QApplication.instance().setFont(QFont("Microsoft YaHei UI", 10))

    def _page_intro(self, layout: QVBoxLayout, key: str) -> QLabel:
        label = QLabel()
        label.setObjectName("pageIntro")
        label.setWordWrap(True)
        layout.addWidget(label)
        self._form_labels[key] = label
        return label

    def _toggle_log(self):
        self.log.setHidden(not self.log.isHidden())
        self.log_toggle.setText(self.tr("show_log") if self.log.isHidden() else self.tr("hide_log"))
        self.activity_panel.setMaximumHeight(58 if self.log.isHidden() else 16777215)
        if not self.log.isHidden():
            self.splitter.setSizes([max(300, self.height() - 270), 150])

    def _toggle_advanced(self):
        self.engineering_defaults_group.setHidden(not self.engineering_defaults_group.isHidden())
        self.advanced_button.setText(
            self.tr("show_advanced") if self.engineering_defaults_group.isHidden()
            else self.tr("hide_advanced")
        )

    def _set_status(self, key: str):
        self._status_key = key
        self.status_label.setText(self.tr(key))
        self.status_label.setProperty("state", key)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def tr(self, key: str) -> str:
        return translate(self._language, key)

    def _register_field(self, field: PathField) -> PathField:
        self._translatable_fields.append(field)
        return field

    def _add_form_row(self, form: QFormLayout, key: str, field: QWidget):
        label = QLabel()
        self._form_labels[key] = label
        label.setWordWrap(True)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(12)
        form.addRow(label, field)

    def _double_spin(self, value: float, decimals: int, minimum: float, maximum: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _build_environment_tab(self):
        page = QWidget()
        wrapper = QVBoxLayout(page)
        self._page_intro(wrapper, "environment_intro")

        self.environment_group = QGroupBox()
        workspace_form = QFormLayout(self.environment_group)
        self.solver_group = QGroupBox()
        solver_form = QFormLayout(self.solver_group)
        self.language_selector = QComboBox()
        self.language_selector.addItem("")
        self.language_selector.addItem("")
        self.language_selector.currentIndexChanged.connect(self._on_language_changed)
        self.project_root = self._register_field(DirectoryField(str(self.config.workspace.project_root)))
        self.powershell = self._register_field(PathField(str(self.config.solver.powershell_exe)))
        self.geometry_script = self._register_field(PathField(str(self.config.solver.geometry_script_path)))
        self.cfturbo_exe = self._register_field(PathField(str(self.config.solver.cfturbo_exe)))
        self.turbogrid_exe = self._register_field(PathField(str(self.config.solver.turbogrid_exe)))
        self.cfx_bin_dir = self._register_field(DirectoryField(str(self.config.solver.cfx_bin_dir)))
        self.template_cfx = self._register_field(PathField(str(self.config.solver.template_cfx)))
        self.template_cse = self._register_field(PathField(str(self.config.solver.template_cse)))
        self.base_cft = self._register_field(PathField(str(self.config.solver.base_cft)))
        self.batch_template = self._register_field(PathField(str(self.config.solver.cft_batch_template)))
        self.turbogrid_template = self._register_field(PathField(str(self.config.solver.turbogrid_template)))
        self.training_csv = self._register_field(PathField(str(self.config.workspace.training_csv)))
        self.cfx_cores = QSpinBox()
        self.cfx_cores.setRange(1, 128)
        self.cfx_cores.setValue(self.config.runtime.cfx_cores)

        self._add_form_row(workspace_form, "language", self.language_selector)
        self._add_form_row(workspace_form, "project_root", self.project_root)
        self._add_form_row(workspace_form, "training_csv", self.training_csv)
        self._add_form_row(workspace_form, "cfx_cores", self.cfx_cores)
        self._add_form_row(solver_form, "powershell", self.powershell)
        self._add_form_row(solver_form, "geometry_script", self.geometry_script)
        self._add_form_row(solver_form, "cfturbo_exe", self.cfturbo_exe)
        self._add_form_row(solver_form, "turbogrid_exe", self.turbogrid_exe)
        self._add_form_row(solver_form, "cfx_bin_dir", self.cfx_bin_dir)
        self._add_form_row(solver_form, "template_cfx", self.template_cfx)
        self._add_form_row(solver_form, "template_cse", self.template_cse)
        self._add_form_row(solver_form, "base_cft", self.base_cft)
        self._add_form_row(solver_form, "batch_template", self.batch_template)
        self._add_form_row(solver_form, "turbogrid_template", self.turbogrid_template)
        wrapper.addWidget(self.environment_group)
        wrapper.addWidget(self.solver_group)
        self._build_tip_slip_group(wrapper)
        self._build_convergence_group(wrapper)

        self.validate_button = QPushButton()
        self.validate_button.clicked.connect(self._validate_environment)
        wrapper.addWidget(self.validate_button, alignment=Qt.AlignmentFlag.AlignLeft)
        wrapper.addStretch(1)
        self._add_page(page, "tab_environment")

    def _build_convergence_group(self, wrapper: QVBoxLayout):
        runtime = self.config.runtime
        self.convergence_group = QGroupBox()
        layout = QVBoxLayout(self.convergence_group)
        self.convergence_hint = QLabel()
        self.convergence_hint.setObjectName("subtitle")
        self.convergence_hint.setWordWrap(True)
        layout.addWidget(self.convergence_hint)
        form = QFormLayout()
        layout.addLayout(form)
        self.cfx_residual_threshold = self._double_spin(runtime.cfx_residual_threshold, 7, 1e-7, 1e-2, 1e-5)
        self.cfx_max_extra_iterations = QSpinBox()
        self.cfx_max_extra_iterations.setRange(0, 2000)
        self.cfx_max_extra_iterations.setSingleStep(100)
        self.cfx_max_extra_iterations.setValue(runtime.cfx_max_extra_iterations)
        self.cfx_restart_chunk = QSpinBox()
        self.cfx_restart_chunk.setRange(1, 2000)
        self.cfx_restart_chunk.setSingleStep(100)
        self.cfx_restart_chunk.setValue(runtime.cfx_restart_chunk)
        self.cfx_review_enabled = QCheckBox()
        self.cfx_review_enabled.setChecked(bool(runtime.cfx_review_enabled))
        self.cfx_review_rms_limit = self._double_spin(runtime.cfx_review_rms_limit, 6, 1e-6, 1e-3, 1e-4)
        self.cfx_review_train_weight = self._double_spin(runtime.cfx_review_train_weight, 2, 0.05, 1.0, 0.05)
        self.cfx_review_history_window = QSpinBox()
        self.cfx_review_history_window.setRange(2, 10000)
        self.cfx_review_history_window.setValue(runtime.cfx_review_history_window)
        for widget in (self.cfx_review_rms_limit, self.cfx_review_train_weight, self.cfx_review_history_window):
            self.cfx_review_enabled.toggled.connect(widget.setEnabled)
            widget.setEnabled(self.cfx_review_enabled.isChecked())
        self._add_form_row(form, "cfx_residual_threshold", self.cfx_residual_threshold)
        self._add_form_row(form, "cfx_max_extra_iterations", self.cfx_max_extra_iterations)
        self._add_form_row(form, "cfx_restart_chunk", self.cfx_restart_chunk)
        self._add_form_row(form, "cfx_review_enabled", self.cfx_review_enabled)
        self._add_form_row(form, "cfx_review_rms_limit", self.cfx_review_rms_limit)
        self._add_form_row(form, "cfx_review_train_weight", self.cfx_review_train_weight)
        self._add_form_row(form, "cfx_review_history_window", self.cfx_review_history_window)
        wrapper.addWidget(self.convergence_group)

    def _build_tip_slip_group(self, wrapper: QVBoxLayout):
        tip = self.config.tip_slip
        self.tip_slip_group = QGroupBox()
        group_layout = QVBoxLayout(self.tip_slip_group)
        group_layout.setSpacing(10)
        self.tip_slip_enabled = QCheckBox()
        self.tip_slip_enabled.setChecked(bool(tip.enabled))
        group_layout.addWidget(self.tip_slip_enabled)
        self.tip_slip_hint = QLabel()
        self.tip_slip_hint.setObjectName("fieldHint")
        self.tip_slip_hint.setWordWrap(True)
        group_layout.addWidget(self.tip_slip_hint)

        self.tip_slip_details = QWidget()
        self.tip_slip_form = QFormLayout(self.tip_slip_details)
        self.tip_slip_form.setContentsMargins(0, 6, 0, 0)
        self.tip_slip_ccl_template = self._register_field(PathField(str(tip.ccl_template or "")))
        self.tip_layers_mode = QComboBox()
        self.tip_layers_mode.addItem("", "template")
        self.tip_layers_mode.addItem("", "manual")
        self.tip_layers_mode.setCurrentIndex(max(0, self.tip_layers_mode.findData(tip.tip_layers_mode)))
        self.tip_layers_template_label = QLabel()
        self.tip_layers_template_label.setObjectName("fieldHint")
        self.tip_layers_template_label.setWordWrap(True)
        layers_mode_row = QWidget()
        layers_mode_layout = QVBoxLayout(layers_mode_row)
        layers_mode_layout.setContentsMargins(0, 0, 0, 0)
        layers_mode_layout.setSpacing(4)
        layers_mode_layout.addWidget(self.tip_layers_mode)
        layers_mode_layout.addWidget(self.tip_layers_template_label)
        self.tip_layers = QSpinBox()
        self.tip_layers.setRange(MIN_LAYERS, MAX_LAYERS)
        self.tip_layers.setValue(min(MAX_LAYERS, max(MIN_LAYERS, int(tip.tip_layers))))
        self.htip_source = QComboBox()
        for source in ("design", "mesh", "manual"):
            self.htip_source.addItem("", source)
        self.htip_source.setCurrentIndex(max(0, self.htip_source.findData(tip.htip_source)))
        self.htip_mm = self._double_spin(float(tip.htip_mm), 4, 0.001, 50.0, 0.01)
        self.sigma_v = self._double_spin(float(tip.sigma_v), 3, 0.001, 1.0, 0.05)
        self.sigma_t = self._double_spin(float(tip.sigma_t), 3, 0.001, 1.0, 0.05)
        self.tip_slip_profile_csv = self._register_field(PathField(str(tip.shroud_twall_profile_csv or "")))
        self.tip_slip_split_python = self._register_field(PathField(str(tip.split_python or "")))
        self._add_form_row(self.tip_slip_form, "tip_slip_ccl_template", self.tip_slip_ccl_template)
        self._add_form_row(self.tip_slip_form, "tip_layers_mode", layers_mode_row)
        self._add_form_row(self.tip_slip_form, "tip_layers", self.tip_layers)
        self._add_form_row(self.tip_slip_form, "htip_source", self.htip_source)
        self._add_form_row(self.tip_slip_form, "htip_mm", self.htip_mm)
        self._add_form_row(self.tip_slip_form, "sigma_v", self.sigma_v)
        self._add_form_row(self.tip_slip_form, "sigma_t", self.sigma_t)
        self._add_form_row(self.tip_slip_form, "tip_slip_profile_csv", self.tip_slip_profile_csv)
        self._add_form_row(self.tip_slip_form, "tip_slip_split_python", self.tip_slip_split_python)
        group_layout.addWidget(self.tip_slip_details)
        wrapper.addWidget(self.tip_slip_group)

        self.tip_slip_enabled.toggled.connect(self._update_tip_slip_visibility)
        self.tip_layers_mode.currentIndexChanged.connect(self._update_tip_slip_visibility)
        self.htip_source.currentIndexChanged.connect(self._update_tip_slip_visibility)
        self.turbogrid_template.edit.textChanged.connect(self._refresh_tip_layer_hint)
        self.project_root.edit.textChanged.connect(self._refresh_tip_layer_hint)
        self._update_tip_slip_visibility()

    def _update_tip_slip_visibility(self, *_):
        enabled = self.tip_slip_enabled.isChecked()
        self.tip_slip_hint.setVisible(enabled)
        self.tip_slip_details.setVisible(enabled)
        self.tip_slip_form.setRowVisible(self.tip_layers, self.tip_layers_mode.currentData() == "manual")
        self.tip_slip_form.setRowVisible(self.htip_mm, self.htip_source.currentData() == "manual")
        self._refresh_tip_layer_hint()

    def _template_tip_layers(self):
        """(TipLayerInfo | None, error text | None) for the configured TurboGrid template."""
        raw = self.turbogrid_template.text()
        if not raw:
            return None, "—"
        path = Path(raw)
        if not path.is_absolute():
            path = Path(self.project_root.text() or ".") / path
        try:
            return read_tip_layers_file(path), None
        except (OSError, TstError) as exc:
            return None, str(exc)

    def _refresh_tip_layer_hint(self, *_):
        info, error = self._template_tip_layers()
        if info is not None:
            text = self.tr("tip_layers_template_value").format(layers=info.layers, option=info.distribution or "?")
            state = ""
        else:
            text = self.tr("tip_layers_template_error").format(error=error)
            state = "error"
        self.tip_layers_template_label.setText(text)
        self.tip_layers_template_label.setProperty("state", state)
        self.tip_layers_template_label.style().unpolish(self.tip_layers_template_label)
        self.tip_layers_template_label.style().polish(self.tip_layers_template_label)

    def _current_tip_slip_settings(self) -> TipSlipSettings:
        return TipSlipSettings(
            enabled=self.tip_slip_enabled.isChecked(),
            ccl_template=self.tip_slip_ccl_template.text(),
            tip_layers_mode=self.tip_layers_mode.currentData() or "template",
            tip_layers=self.tip_layers.value(),
            htip_source=self.htip_source.currentData() or "design",
            htip_mm=self.htip_mm.value(),
            sigma_v=self.sigma_v.value(),
            sigma_t=self.sigma_t.value(),
            shroud_twall_profile_csv=self.tip_slip_profile_csv.text(),
            split_python=self.tip_slip_split_python.text(),
            verify_split=bool(self.config.tip_slip.verify_split),
        )

    def _build_doe_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self._page_intro(layout, "doe_intro")
        self.doe_group = QGroupBox()
        form = QFormLayout(self.doe_group)
        self.doe_initial_samples = QSpinBox()
        self.doe_initial_samples.setRange(1, 10000)
        self.doe_initial_samples.setValue(self.config.runtime.doe_initial_samples)
        self.doe_target_samples = QSpinBox()
        self.doe_target_samples.setRange(1, 10000)
        self.doe_target_samples.setValue(self.config.runtime.doe_target_samples)
        self.doe_runs_dir = self._register_field(DirectoryField(str(self.config.workspace.doe_runs_dir)))
        self._add_form_row(form, "doe_initial_samples", self.doe_initial_samples)
        self._add_form_row(form, "doe_target_samples", self.doe_target_samples)
        self._add_form_row(form, "doe_runs_dir", self.doe_runs_dir)
        layout.addWidget(self.doe_group)

        row = QHBoxLayout()
        self.recover_button = QPushButton()
        self.recover_button.clicked.connect(self._recover_doe_runs)
        self.start_doe_button = QPushButton()
        self.start_doe_button.clicked.connect(self._start_doe)
        self.reassess_button = QPushButton()
        self.reassess_button.clicked.connect(self._reassess_unconverged)
        row.addWidget(self.recover_button)
        row.addWidget(self.start_doe_button)
        row.addWidget(self.reassess_button)
        row.addStretch(1)
        layout.addLayout(row)

        self.engineering_defaults_group = QGroupBox()
        defaults_form = QFormLayout(self.engineering_defaults_group)
        runtime = self.config.runtime
        self.default_invalid_flow_g_s = self._double_spin(runtime.default_invalid_flow_g_s, 4, 0.0, 1_000_000.0, 0.1)
        self.default_discard_flow_g_s = self._double_spin(runtime.default_discard_flow_g_s, 6, 0.0, 1_000_000.0, 0.0001)
        self.default_boundary_flow_g_s = self._double_spin(runtime.default_boundary_flow_g_s, 4, 0.0, 1_000_000.0, 0.1)
        self.default_min_efficiency = self._double_spin(runtime.default_min_efficiency, 4, 0.0, 1.0, 0.01)
        self.default_min_power = self._double_spin(runtime.default_min_power, 4, 0.0, 1_000_000.0, 1.0)
        self.optimization_outlet_static_pressure_pa = self._double_spin(runtime.optimization_outlet_static_pressure_pa, 4, 0.0, 1_000_000.0, 0.1)
        self.operating_point_pressure_tolerance_pa = self._double_spin(runtime.operating_point_pressure_tolerance_pa, 4, 0.0, 1_000_000.0, 0.05)
        self.default_min_d2_d1s_gap = self._double_spin(runtime.default_min_d2_d1s_gap, 6, -1_000.0, 1_000.0, 0.001)
        self.default_max_le_sweep_diff = self._double_spin(runtime.default_max_le_sweep_diff, 3, 0.0, 180.0, 1.0)
        self.default_max_exit_angle_diff = self._double_spin(runtime.default_max_exit_angle_diff, 3, 0.0, 180.0, 1.0)
        self.default_min_rake_te_s_nbl_9 = self._double_spin(runtime.default_min_rake_te_s_nbl_9, 3, -180.0, 180.0, 1.0)
        self.default_min_rake_te_s_nbl_10 = self._double_spin(runtime.default_min_rake_te_s_nbl_10, 3, -180.0, 180.0, 1.0)
        self.default_min_rake_te_s_nbl_11 = self._double_spin(runtime.default_min_rake_te_s_nbl_11, 3, -180.0, 180.0, 1.0)
        self.default_min_rake_te_s_nbl_12 = self._double_spin(runtime.default_min_rake_te_s_nbl_12, 3, -180.0, 180.0, 1.0)
        self._add_form_row(form, "optimization_outlet_static_pressure_pa", self.optimization_outlet_static_pressure_pa)
        self._add_form_row(defaults_form, "default_invalid_flow_g_s", self.default_invalid_flow_g_s)
        self._add_form_row(defaults_form, "default_discard_flow_g_s", self.default_discard_flow_g_s)
        self._add_form_row(defaults_form, "default_boundary_flow_g_s", self.default_boundary_flow_g_s)
        self._add_form_row(defaults_form, "default_min_efficiency", self.default_min_efficiency)
        self._add_form_row(defaults_form, "default_min_power", self.default_min_power)
        self._add_form_row(defaults_form, "operating_point_pressure_tolerance_pa", self.operating_point_pressure_tolerance_pa)
        self._add_form_row(defaults_form, "default_min_d2_d1s_gap", self.default_min_d2_d1s_gap)
        self._add_form_row(defaults_form, "default_max_le_sweep_diff", self.default_max_le_sweep_diff)
        self._add_form_row(defaults_form, "default_max_exit_angle_diff", self.default_max_exit_angle_diff)
        self._add_form_row(defaults_form, "default_min_rake_te_s_nbl_9", self.default_min_rake_te_s_nbl_9)
        self._add_form_row(defaults_form, "default_min_rake_te_s_nbl_10", self.default_min_rake_te_s_nbl_10)
        self._add_form_row(defaults_form, "default_min_rake_te_s_nbl_11", self.default_min_rake_te_s_nbl_11)
        self._add_form_row(defaults_form, "default_min_rake_te_s_nbl_12", self.default_min_rake_te_s_nbl_12)
        self.advanced_button = QPushButton()
        self.advanced_button.setObjectName("quietButton")
        self.advanced_button.clicked.connect(self._toggle_advanced)
        layout.addWidget(self.advanced_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.engineering_defaults_group)
        self.engineering_defaults_group.setVisible(False)

        self.variable_ranges_group = QGroupBox()
        range_layout = QGridLayout(self.variable_ranges_group)
        self.range_header_name = QLabel()
        self.range_header_min = QLabel()
        self.range_header_max = QLabel()
        range_layout.addWidget(self.range_header_name, 0, 0)
        range_layout.addWidget(self.range_header_min, 0, 1)
        range_layout.addWidget(self.range_header_max, 0, 2)

        geometry_specs = [
            spec for spec in self.variable_specs if spec.get("role") == "geometry"
        ]
        for row_idx, spec in enumerate(geometry_specs, start=1):
            name_label = QLabel(spec["name"])
            min_spin = QDoubleSpinBox()
            max_spin = QDoubleSpinBox()
            decimals = int(spec.get("decimals", 4))
            min_spin.setDecimals(decimals)
            max_spin.setDecimals(decimals)
            min_spin.setRange(-1_000_000.0, 1_000_000.0)
            max_spin.setRange(-1_000_000.0, 1_000_000.0)
            if spec.get("is_integer"):
                min_spin.setSingleStep(1.0)
                max_spin.setSingleStep(1.0)
            min_spin.setValue(float(spec["lower"]))
            max_spin.setValue(float(spec["upper"]))
            range_layout.addWidget(name_label, row_idx, 0)
            range_layout.addWidget(min_spin, row_idx, 1)
            range_layout.addWidget(max_spin, row_idx, 2)
            self._range_spinboxes[spec["name"]] = (min_spin, max_spin)
        layout.addWidget(self.variable_ranges_group)

        layout.addStretch(1)
        self._add_page(page, "tab_doe")

    def _build_active_learning_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self._page_intro(layout, "active_learning_intro")
        self.active_learning_group = QGroupBox()
        form = QFormLayout(self.active_learning_group)
        self.al_runs_dir = self._register_field(DirectoryField(str(self.config.workspace.active_learning_runs_dir)))
        self.al_iters = QSpinBox()
        self.al_iters.setRange(1, 100)
        self.al_iters.setValue(self.config.runtime.active_learning_additional_iters)
        self._add_form_row(form, "al_runs_dir", self.al_runs_dir)
        self._add_form_row(form, "al_iters", self.al_iters)
        layout.addWidget(self.active_learning_group)

        row = QGridLayout()
        self.resume_button = QPushButton()
        self.resume_button.clicked.connect(self._resume_checkpoint)
        self.train_button = QPushButton()
        self.train_button.clicked.connect(self._train_surrogate)
        self.run_nsga2_button = QPushButton()
        self.run_nsga2_button.clicked.connect(self._run_nsga2_only)
        self.run_active_learning_button = QPushButton()
        self.run_active_learning_button.clicked.connect(self._run_active_learning)
        row.addWidget(self.resume_button, 0, 0)
        row.addWidget(self.train_button, 0, 1)
        row.addWidget(self.run_nsga2_button, 1, 0)
        row.addWidget(self.run_active_learning_button, 1, 1)
        layout.addLayout(row)
        layout.addStretch(1)
        self._add_page(page, "tab_active_learning")

    def _build_pareto_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self._page_intro(layout, "pareto_intro")
        self.pareto_group = QGroupBox()
        form = QFormLayout(self.pareto_group)
        self.geom_safe = QDoubleSpinBox()
        self.geom_safe.setDecimals(2)
        self.geom_safe.setRange(0.0, 1.0)
        self.geom_safe.setSingleStep(0.05)
        self.geom_safe.setValue(self.config.runtime.pareto_geom_safe_threshold)
        self.front_index = QSpinBox()
        self.front_index.setRange(-1, 9999)
        self.front_index.setValue(-1)
        self.curve_frac = QDoubleSpinBox()
        self.curve_frac.setDecimals(2)
        self.curve_frac.setRange(0.0, 1.0)
        self.curve_frac.setValue(0.5)
        self.target_eff = QDoubleSpinBox()
        self.target_eff.setDecimals(4)
        self.target_eff.setRange(0.0, 5.0)
        self.target_eff.setValue(0.0)
        self.target_pr = QDoubleSpinBox()
        self.target_pr.setDecimals(4)
        self.target_pr.setRange(0.0, 10.0)
        self.target_pr.setValue(0.0)
        self._add_form_row(form, "geom_safe", self.geom_safe)
        self._add_form_row(form, "front_index", self.front_index)
        self._add_form_row(form, "curve_frac", self.curve_frac)
        self._add_form_row(form, "target_eff", self.target_eff)
        self._add_form_row(form, "target_pr", self.target_pr)
        layout.addWidget(self.pareto_group)

        row = QHBoxLayout()
        self.compute_pareto_button = QPushButton()
        self.compute_pareto_button.clicked.connect(self._compute_pareto)
        self.query_button = QPushButton()
        self.query_button.clicked.connect(self._query_pareto)
        row.addWidget(self.compute_pareto_button)
        row.addWidget(self.query_button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        self._add_page(page, "tab_pareto")

    def _build_sobol_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self._page_intro(layout, "sobol_intro")
        self.sobol_group = QGroupBox()
        form = QFormLayout(self.sobol_group)
        self.sobol_fixed_nbl = QSpinBox()
        nbl_spec = next((spec for spec in self.variable_specs if spec["name"] == "nBl"), {"lower": 9, "upper": 12})
        self.sobol_fixed_nbl.setRange(int(round(float(nbl_spec["lower"]))), int(round(float(nbl_spec["upper"]))))
        self.sobol_fixed_nbl.setValue(self.config.runtime.sobol_fixed_nbl)
        self.sobol_base_n = QSpinBox()
        self.sobol_base_n.setRange(128, 100000)
        self.sobol_base_n.setSingleStep(128)
        self.sobol_base_n.setValue(self.config.runtime.sobol_base_n)
        self.sobol_use_al_samples = QCheckBox()
        self.sobol_use_al_samples.setChecked(self.config.runtime.sobol_use_al_samples)
        self.sobol_tag = QLineEdit(self.config.runtime.sobol_tag)
        self._add_form_row(form, "sobol_fixed_nbl", self.sobol_fixed_nbl)
        self._add_form_row(form, "sobol_base_n", self.sobol_base_n)
        self._add_form_row(form, "sobol_use_al_samples", self.sobol_use_al_samples)
        self._add_form_row(form, "sobol_tag", self.sobol_tag)
        layout.addWidget(self.sobol_group)

        self.run_sobol_button = QPushButton()
        self.run_sobol_button.clicked.connect(self._run_sobol)
        layout.addWidget(self.run_sobol_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self._add_page(page, "tab_sobol")

    def _build_export_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self._page_intro(layout, "export_intro")
        self.export_group = QGroupBox()
        form = QFormLayout(self.export_group)
        self.export_top_n = QSpinBox()
        self.export_top_n.setRange(1, 100)
        self.export_top_n.setValue(3)
        self.export_dir = self._register_field(DirectoryField(str(self.config.workspace.pareto_export_dir)))
        self._add_form_row(form, "export_top_n", self.export_top_n)
        self._add_form_row(form, "export_dir", self.export_dir)
        layout.addWidget(self.export_group)

        self.export_button = QPushButton()
        self.export_button.clicked.connect(self._export_cases)
        layout.addWidget(self.export_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self._add_page(page, "tab_export")

    def _apply_language(self):
        self.setWindowTitle(self.tr("window_title"))
        self.title_label.setText(self.tr("app_title"))
        self.subtitle_label.setText(self.tr("app_subtitle"))
        self.log.setPlaceholderText(self.tr("log_placeholder"))
        self.activity_label.setText(self.tr("log_title"))
        self.log_toggle.setText(self.tr("show_log") if self.log.isHidden() else self.tr("hide_log"))
        self.advanced_button.setText(
            self.tr("show_advanced") if self.engineering_defaults_group.isHidden()
            else self.tr("hide_advanced")
        )
        if hasattr(self, "_status_key"):
            self.status_label.setText(self.tr(self._status_key))

        self.language_selector.blockSignals(True)
        self.language_selector.setItemText(0, self.tr("language_zh"))
        self.language_selector.setItemText(1, self.tr("language_en"))
        self.language_selector.setCurrentIndex(0 if self._language == "zh" else 1)
        self.language_selector.blockSignals(False)

        for key, label in self._form_labels.items():
            label.setText(self.tr(key))

        for field in self._translatable_fields:
            field.set_language(self._language)

        self.environment_group.setTitle(self.tr("environment_group"))
        self.solver_group.setTitle(self.tr("solver_group"))
        self.tip_slip_group.setTitle(self.tr("tip_slip_group"))
        self.convergence_group.setTitle(self.tr("convergence_group"))
        self.convergence_hint.setText(self.tr("convergence_hint"))
        self.reassess_button.setText(self.tr("reassess_runs"))
        self.tip_slip_enabled.setText(self.tr("tip_slip_enabled"))
        self.tip_slip_hint.setText(self.tr("tip_slip_hint"))
        self.tip_layers_mode.setItemText(0, self.tr("tip_layers_mode_template"))
        self.tip_layers_mode.setItemText(1, self.tr("tip_layers_mode_manual"))
        for index, source in enumerate(("design", "mesh", "manual")):
            self.htip_source.setItemText(index, self.tr(f"htip_source_{source}"))
        self.tip_slip_ccl_template.edit.setPlaceholderText(self.tr("tip_slip_ccl_placeholder"))
        self.tip_slip_profile_csv.edit.setPlaceholderText(self.tr("tip_slip_profile_placeholder"))
        self.tip_slip_split_python.edit.setPlaceholderText(self.tr("tip_slip_python_placeholder"))
        self._refresh_tip_layer_hint()
        self.doe_group.setTitle(self.tr("doe_group"))
        self.engineering_defaults_group.setTitle(self.tr("engineering_defaults_group"))
        self.variable_ranges_group.setTitle(self.tr("variable_ranges_group"))
        self.active_learning_group.setTitle(self.tr("active_learning_group"))
        self.pareto_group.setTitle(self.tr("pareto_group"))
        self.sobol_group.setTitle(self.tr("sobol_group"))
        self.export_group.setTitle(self.tr("export_group"))

        self.range_header_name.setText(self.tr("variable_name"))
        self.range_header_min.setText(self.tr("lower_bound"))
        self.range_header_max.setText(self.tr("upper_bound"))

        self.validate_button.setText(self.tr("validate_environment"))
        self.recover_button.setText(self.tr("recover_runs"))
        self.start_doe_button.setText(self.tr("start_doe"))
        self.resume_button.setText(self.tr("resume_checkpoint"))
        self.train_button.setText(self.tr("train_surrogate"))
        self.run_nsga2_button.setText(self.tr("run_nsga2_only"))
        self.run_active_learning_button.setText(self.tr("run_active_learning"))
        self.compute_pareto_button.setText(self.tr("compute_pareto"))
        self.query_button.setText(self.tr("run_query"))
        self.run_sobol_button.setText(self.tr("run_sobol"))
        self.export_button.setText(self.tr("export_cases"))
        self.stop_button.setText(self.tr("stop_task"))

        for key, index in self._tab_indexes.items():
            self.navigation.item(index).setText(self.tr(key))
            self.navigation.item(index).setToolTip(f"{self.tr(key)} · Ctrl+{index + 1}")
        self.brand_caption.setText("低温叶轮优化工作台" if self._language == "zh" else "Cryogenic impeller studio")
        self.sidebar_footer.setText(
            "几何优化 / 13 个变量\nDOE · CFD · NSGA-II\n\nCtrl + 1–9 切换工作区"
            if self._language == "zh" else
            "Geometry / 13 variables\nDOE · CFD · NSGA-II\n\nCtrl + 1–9 to navigate")
        self.live_results.set_language(self._language)
        self.analytics_page.set_language(self._language)
        self.cases_page.set_language(self._language)
        self.review_open.setText(self.tr("review_config"))
        self.review_current.setText(self.tr("review_current"))
        self.review_auto.setText(self.tr("review_auto"))
        self._update_review_label()
        self._update_page_heading(self.navigation.currentRow())

    def _on_language_changed(self, index: int):
        self._language = "zh" if index == 0 else "en"
        self._apply_language()

    def _serialize_variable_specs(self) -> list[dict]:
        serialized = []
        for spec in self.variable_specs:
            if spec.get("role") != "geometry":
                # Operating conditions such as P_out are configured as one
                # fixed runtime value, not edited as DOE design ranges.
                serialized.append(dict(spec))
                continue
            min_spin, max_spin = self._range_spinboxes[spec["name"]]
            lower = float(min_spin.value())
            upper = float(max_spin.value())
            if spec.get("is_integer"):
                lower = float(round(lower))
                upper = float(round(upper))
            if lower >= upper:
                raise ValueError(f"{spec['name']}: {lower} >= {upper}")
            serialized.append(
                {
                    **spec,
                    "lower": lower,
                    "upper": upper,
                }
            )
        return serialized

    def _current_config(self) -> AppConfig:
        serialized_specs = self._serialize_variable_specs()
        root = Path(self.project_root.text() or ".")
        workspace = WorkspacePaths(
            project_root=root,
            doe_runs_dir=Path(self.doe_runs_dir.text() or "Runs"),
            active_learning_runs_dir=Path(self.al_runs_dir.text() or "ActiveLearning_Runs"),
            training_csv=Path(self.training_csv.text() or "Compressor_Training_Data.csv"),
            design_variables_json=Path("design_variables.json"),
            extra_samples_json=Path("extra_samples.json"),
            pool_checkpoint_csv=Path("al_training_pool_checkpoint.csv"),
            checkpoint_meta_json=Path("al_checkpoint_meta.json"),
            failed_points_npy=Path("failed_points.npy"),
            hv_history_csv=Path("hv_history.csv"),
            hv_plot_png=Path("hv_convergence.png"),
            scaler_x_pkl=Path("scaler_X.pkl"),
            scaler_y_pkl=Path("scaler_Y.pkl"),
            best_regressor_pth=Path("best_regressor.pth"),
            geom_warn_clf_pkl=Path("geometry_warning_clf.pkl"),
            pareto_front_csv=Path("pareto_front_points.csv"),
            pareto_plot_png=Path("pareto_front.png"),
            pareto_selection_json=Path("pareto_selected_point.json"),
            pareto_engineering_csv=Path("pareto_engineering_ranked.csv"),
            pareto_engineering_json=Path("pareto_engineering_report.json"),
            pareto_export_dir=Path(self.export_dir.text() or "pareto_cft_cases"),
            nsga2_surrogate_pareto_csv=Path("nsga2_surrogate_pareto.csv"),
            nsga2_surrogate_summary_json=Path("nsga2_surrogate_summary.json"),
        )
        solver = SolverPaths(
            powershell_exe=Path(self.powershell.text()),
            geometry_script_path=Path(self.geometry_script.text()),
            cfturbo_exe=Path(self.cfturbo_exe.text()),
            turbogrid_exe=Path(self.turbogrid_exe.text()),
            cfx_bin_dir=Path(self.cfx_bin_dir.text()),
            template_cfx=Path(self.template_cfx.text()),
            template_cse=Path(self.template_cse.text()),
            base_cft=Path(self.base_cft.text()),
            cft_batch_template=Path(self.batch_template.text()),
            turbogrid_template=Path(self.turbogrid_template.text()),
        )
        runtime = RuntimeSettings(
            cfx_cores=self.cfx_cores.value(),
            cfx_residual_threshold=self.cfx_residual_threshold.value(),
            cfx_max_extra_iterations=self.cfx_max_extra_iterations.value(),
            cfx_restart_chunk=self.cfx_restart_chunk.value(),
            cfx_review_enabled=self.cfx_review_enabled.isChecked(),
            cfx_review_rms_limit=self.cfx_review_rms_limit.value(),
            cfx_review_train_weight=self.cfx_review_train_weight.value(),
            cfx_review_history_window=self.cfx_review_history_window.value(),
            rpm=self.config.runtime.rpm,
            mass_flow=self.config.runtime.mass_flow,
            alpha0=self.config.runtime.alpha0,
            optimization_outlet_static_pressure_pa=self.optimization_outlet_static_pressure_pa.value(),
            operating_point_pressure_tolerance_pa=self.operating_point_pressure_tolerance_pa.value(),
            default_invalid_flow_g_s=self.default_invalid_flow_g_s.value(),
            default_discard_flow_g_s=self.default_discard_flow_g_s.value(),
            default_boundary_flow_g_s=self.default_boundary_flow_g_s.value(),
            default_min_efficiency=self.default_min_efficiency.value(),
            default_min_power=self.default_min_power.value(),
            default_min_d2_d1s_gap=self.default_min_d2_d1s_gap.value(),
            default_max_le_sweep_diff=self.default_max_le_sweep_diff.value(),
            default_max_exit_angle_diff=self.default_max_exit_angle_diff.value(),
            default_min_rake_te_s_nbl_9=self.default_min_rake_te_s_nbl_9.value(),
            default_min_rake_te_s_nbl_10=self.default_min_rake_te_s_nbl_10.value(),
            default_min_rake_te_s_nbl_11=self.default_min_rake_te_s_nbl_11.value(),
            default_min_rake_te_s_nbl_12=self.default_min_rake_te_s_nbl_12.value(),
            doe_initial_samples=self.doe_initial_samples.value(),
            doe_target_samples=self.doe_target_samples.value(),
            active_learning_additional_iters=self.al_iters.value(),
            pareto_geom_safe_threshold=self.geom_safe.value(),
            sobol_fixed_nbl=self.sobol_fixed_nbl.value(),
            sobol_base_n=self.sobol_base_n.value(),
            sobol_use_al_samples=self.sobol_use_al_samples.isChecked(),
            sobol_tag=self.sobol_tag.text().strip(),
        )
        if runtime.default_discard_flow_g_s > runtime.default_boundary_flow_g_s:
            raise ValueError("default_discard_flow_g_s must not exceed default_boundary_flow_g_s")
        if runtime.cfx_review_enabled and runtime.cfx_review_rms_limit <= runtime.cfx_residual_threshold:
            raise ValueError("cfx_review_rms_limit must exceed cfx_residual_threshold (otherwise nothing can be reviewed)")
        ReviewPolicy.from_value(review_policy_dict(runtime))
        return AppConfig(solver=solver, workspace=workspace, runtime=runtime,
                         tip_slip=self._current_tip_slip_settings())

    def _persist_current_config(self) -> AppConfig:
        self.config = self._current_config()
        resolved = self.config.resolved()
        serialized_specs = self._serialize_variable_specs()
        save_variable_specs(serialized_specs, resolved.workspace.design_variables_json)
        self.variable_specs = load_variable_specs(resolved.workspace.design_variables_json)
        self.config_path = self.config.save()
        self.live_results.set_config(resolved)
        if self._review_path is None:
            self._set_review_config(resolved)
        return resolved

    def _run_worker(self, fn):
        worker = Worker(fn)
        worker.update.connect(self._handle_update)
        worker.finished.connect(self._handle_result)
        worker.failed.connect(self._handle_failure)
        self._workers.append(worker)
        self.stop_button.setEnabled(True)
        self._set_status("status_running")
        self.log.setVisible(True)
        self.activity_panel.setMaximumHeight(16777215)
        self.log_toggle.setText(self.tr("hide_log"))
        self.live_results.show_event(TaskUpdate(status="running", message=self.tr("status_running")))
        self.navigation.setCurrentRow(self._tab_indexes["tab_results"])
        worker.start()

    def _cleanup_workers(self):
        self._workers = [worker for worker in self._workers if not worker.done]
        self.stop_button.setEnabled(bool(self._workers))

    def _stop_current_tasks(self):
        for worker in self._workers:
            if not worker.done:
                worker.stop()
        self.log.appendPlainText("[running] Stop requested; waiting for external processes to terminate...")
        self.stop_button.setEnabled(False)
        self._set_status("status_stopping")

    def _handle_update(self, payload):
        self.live_results.show_event(payload)
        if isinstance(payload, TaskUpdate):
            line = f"[{payload.status}] {payload.message}"
            if payload.metrics:
                line += f" | {payload.metrics}"
        else:
            line = str(payload)
        self.log.appendPlainText(line)

    def _handle_result(self, result):
        self._cleanup_workers()
        if hasattr(self, "live_results"):
            self.live_results.show_event(result, final=True)
        if isinstance(result, TaskResult):
            if hasattr(self, "_set_status"):
                self._set_status({"failed": "status_failed", "canceled": "status_canceled"}.get(result.status, "status_done"))
            self.log.appendPlainText(f"[{result.status}] {result.message}")
            if result.metrics:
                self.log.appendPlainText(str(result.metrics))
            if result.artifacts:
                self.log.appendPlainText(str(result.artifacts))
            if result.status == "succeeded" and result.artifacts.get("hv_plot"):
                plot = Path(result.artifacts["hv_plot"])
                if plot.is_file():
                    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(plot.resolve()))):
                        self.log.appendPlainText(f"HV 图片已保存，请手动打开：{plot}")
                else:
                    self.log.appendPlainText(f"HV 图片未生成，请检查日志：{plot}")
            if result.status == "failed":
                QMessageBox.warning(self, self.tr("task_failed"), result.message)
        else:
            self.log.appendPlainText(str(result))

    def _handle_failure(self, text):
        self._cleanup_workers()
        self.live_results.show_event(TaskResult(status="failed", message=text), final=True)
        self._set_status("status_failed")
        self.log.appendPlainText(text)
        QMessageBox.critical(self, self.tr("unhandled_error"), text)

    def _with_config(self, fn):
        try:
            return fn(self._persist_current_config())
        except ValueError as exc:
            QMessageBox.warning(self, self.tr("invalid_ranges"), str(exc))
            return None

    def _validate_environment(self):
        result = self._with_config(lambda config: RunnerAPI(config).validate_environment())
        if result is not None:
            self._handle_result(result)

    def _recover_doe_runs(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self._run_worker(lambda callback, cancel_event: RunnerAPI(config).recover_runs(progress_callback=callback, cancel_event=cancel_event))

    def _reassess_unconverged(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        if QMessageBox.question(self, self.tr("reassess_runs"), self.tr("reassess_confirm")) != QMessageBox.StandardButton.Yes:
            return
        self._run_worker(lambda callback, cancel_event: RunnerAPI(config).reassess_unconverged_runs(
            progress_callback=callback, cancel_event=cancel_event))

    def _start_doe(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self.live_results.source.setCurrentIndex(0)
        self._run_worker(lambda callback, cancel_event: RunnerAPI(config).run_doe_batch(progress_callback=callback, cancel_event=cancel_event))

    def _resume_checkpoint(self):
        result = self._with_config(lambda config: ActiveLearningService(config).resume_from_checkpoint())
        if result is not None:
            self._handle_result(result)

    def _train_surrogate(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self._run_worker(lambda callback, cancel_event: ActiveLearningService(config).train_surrogate(progress_callback=callback))

    def _run_nsga2_only(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self._run_worker(lambda callback, cancel_event: ActiveLearningService(config).run_nsga2_only(progress_callback=callback))

    def _run_active_learning(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self.live_results.source.setCurrentIndex(1)
        self._run_worker(
            lambda callback, cancel_event: ActiveLearningService(config).run_active_learning_iteration(
                config.runtime.active_learning_additional_iters,
                progress_callback=callback,
                cancel_event=cancel_event,
            )
        )

    def _compute_pareto(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self._run_worker(
            lambda callback, cancel_event: (
                callback("Computing Pareto front..."),
                ParetoService(config).compute_pareto_front(),
            )[1]
        )

    def _query_pareto(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return

        def run(callback, cancel_event):
            selection = {}
            if self.front_index.value() >= 0:
                selection["front_index"] = self.front_index.value()
            elif self.target_eff.value() > 0 and self.target_pr.value() > 0:
                selection["target_eff"] = self.target_eff.value()
                selection["target_pr"] = self.target_pr.value()
            else:
                selection["curve_frac"] = self.curve_frac.value()
            callback("Computing Pareto front and running query...")
            return ParetoService(config).query_front(selection)

        self._run_worker(run)

    def _run_sobol(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self._run_worker(lambda callback, cancel_event: SobolService(config).run_analysis(progress_callback=callback))

    def _export_cases(self):
        config = self._with_config(lambda cfg: cfg)
        if config is None:
            return
        self._run_worker(
            lambda callback, cancel_event: ParetoService(config).export_cases(
                top_n=self.export_top_n.value(),
                force=True,
                base_cft=self.base_cft.text() or None,
                cft_batch_template=self.batch_template.text() or None,
                progress_callback=callback,
            )
        )

    def showEvent(self, event):
        super().showEvent(event)
        self.live_results.start()

    def closeEvent(self, event):
        self.live_results.stop()
        self.analytics_page.stop()
        self.cases_page.stop()
        for worker in self._workers:
            if not worker.done:
                worker.stop()
        try:
            self._persist_current_config()
        except Exception:
            self.log.appendPlainText(traceback.format_exc())
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
