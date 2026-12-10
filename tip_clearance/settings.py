"""Runtime options for the tip-clearance slip / temperature-jump correction."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from .tst import MAX_LAYERS, MIN_LAYERS

HTIP_SOURCES = ("design", "mesh", "manual")
LAYER_MODES = ("template", "manual")
BOUNDARY_MODEL = "tip_slip"
DEFAULT_BOUNDARY_MODEL = "default"
PACKAGE_DIR = Path(__file__).resolve().parent
BUNDLED_TEMPLATE = PACKAGE_DIR / "ccl_templates" / "shroud_tipband_slip.ccl"


@dataclass(frozen=True)
class TipSlipOptions:
    """Everything the CFX pipeline needs to build a tip-slip case.

    Plain JSON-friendly values so the options can travel through the legacy
    active-learning module globals and environment variables unchanged.
    """

    enabled: bool = False
    ccl_template: str = ""  # .ccl or .def; empty = bundled verified template
    tip_layers_mode: str = "template"  # "template" keeps the .tst value
    tip_layers: int = 10
    htip_source: str = "design"  # design TipClear | measured mesh column | manual
    htip_mm: float = 0.7
    sigma_v: float = 0.8
    sigma_t: float = 0.8
    shroud_twall_profile_csv: str = ""  # empty = keep the template's profile file
    split_python: str = ""  # empty = auto-detect a Python with h5py (ANSYS bundle)
    verify_split: bool = True
    rpm: float = 10000.0
    design_tip_clearance_m: float | None = None

    @classmethod
    def from_value(cls, value) -> "TipSlipOptions | None":
        """Normalise None / dict / options; returns None when disabled."""
        if value is None or value is False:
            return None
        if isinstance(value, TipSlipOptions):
            options = value
        elif isinstance(value, dict):
            known = {f.name for f in fields(cls)}
            options = cls(**{k: v for k, v in value.items() if k in known})
        else:
            raise TypeError(f"Unsupported tip-slip settings: {type(value).__name__}")
        return options if options.enabled else None

    def to_dict(self) -> dict:
        return asdict(self)

    def for_case(self, **changes) -> "TipSlipOptions":
        return replace(self, **changes)

    def template_path(self) -> Path:
        return Path(self.ccl_template) if str(self.ccl_template).strip() else BUNDLED_TEMPLATE

    def layer_override(self) -> int | None:
        return int(self.tip_layers) if self.enabled and self.tip_layers_mode == "manual" else None

    def validate(self) -> list:
        problems = []
        if self.tip_layers_mode not in LAYER_MODES:
            problems.append(f"tip_layers_mode must be one of {LAYER_MODES}")
        if self.tip_layers_mode == "manual" and not (MIN_LAYERS <= int(self.tip_layers) <= MAX_LAYERS):
            problems.append(f"tip_layers must be within [{MIN_LAYERS}, {MAX_LAYERS}]")
        if self.htip_source not in HTIP_SOURCES:
            problems.append(f"htip_source must be one of {HTIP_SOURCES}")
        if self.htip_source == "manual" and not (_finite(self.htip_mm) and 0.0 < float(self.htip_mm) <= 50.0):
            problems.append("htip_mm must be within (0, 50] mm")
        for name in ("sigma_v", "sigma_t"):
            value = getattr(self, name)
            if not (_finite(value) and 0.0 < float(value) <= 1.0):
                problems.append(f"{name} must be within (0, 1]")
        if not (_finite(self.rpm) and float(self.rpm) > 0.0):
            problems.append("rpm must be positive")
        if self.design_tip_clearance_m is not None and not (
            _finite(self.design_tip_clearance_m) and 0.0 < float(self.design_tip_clearance_m) < 0.05
        ):
            problems.append("design_tip_clearance_m must be within (0, 0.05) m")
        return problems


def case_options(settings, tip_clearance_m=None) -> TipSlipOptions | None:
    """Options for one CFD case (None when the correction is off)."""
    options = TipSlipOptions.from_value(settings)
    if options is None:
        return None
    if tip_clearance_m is not None and _finite(tip_clearance_m):
        options = options.for_case(design_tip_clearance_m=float(tip_clearance_m))
    return options


def turbogrid_template_for_case(template, working_dir, settings) -> Path:
    """TurboGrid template to pass to Run-GeometryMeshing.ps1 for this case."""
    from .tst import prepare_turbogrid_template

    options = TipSlipOptions.from_value(settings)
    return prepare_turbogrid_template(template, working_dir, options.layer_override() if options else None)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
