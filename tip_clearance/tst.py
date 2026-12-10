"""Read and override the TurboGrid shroud tip-gap layer count in a ``.tst`` state.

The count lives in the top-level ``MESH DATA:`` block as
``Number Of Shroud Tip Elements``.  TurboGrid 2025 R1 (``TGRules.ccl``) allows
``Shroud Tip Distribution Option`` = ``End Ratio`` | ``Element Count and Size`` |
``Uniform``; all three use that count.  Only the one physical line is rewritten,
so placeholders such as ``{TIP_CLEARANCE}`` and CRLF line endings survive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

LAYERS_KEY = "Number Of Shroud Tip Elements"
DISTRIBUTION_KEY = "Shroud Tip Distribution Option"
CONSTANT_KEY = "Number Of Constant Shroud Tip Elements"
COUNT_BASED_OPTIONS = frozenset({"End Ratio", "Element Count and Size", "Uniform"})
MIN_LAYERS = 2
MAX_LAYERS = 64
_LINE = re.compile(r"^(?P<lead>\s*" + re.escape(LAYERS_KEY) + r"\s*=\s*)(?P<value>[^\r\n]*?)(?P<tail>\s*)$")


class TstError(ValueError):
    """The TurboGrid state does not expose a usable shroud tip layer count."""


@dataclass(frozen=True)
class TipLayerInfo:
    layers: int
    distribution: str | None
    constant_layers: int | None
    line_index: int  # physical line index of the layer count

    def describe(self) -> str:
        option = self.distribution or "?"
        return f"{self.layers} 层 / layers · {option}"


def _mesh_data_params(lines: list) -> dict:
    """Map key -> (line index, value) for direct parameters of top-level MESH DATA."""
    params: dict = {}
    depth = 0
    inside = False
    i = 0
    while i < len(lines):
        start = i
        logical = lines[i].rstrip()
        while logical.endswith("\\") and i + 1 < len(lines):
            i += 1
            logical = logical[:-1] + lines[i].strip()
        i += 1
        stripped = logical.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "END":
            depth -= 1
            if inside and depth == 0:
                return params
            continue
        if "=" in stripped:
            if inside and depth == 1:
                key, _, value = stripped.partition("=")
                params[key.strip()] = (start, value.strip(), start == i - 1)
            continue
        if ":" in stripped:
            if depth == 0 and stripped.split(":", 1)[0].strip() == "MESH DATA":
                inside = True
            depth += 1
    if inside:
        raise TstError("MESH DATA block is not closed by END")
    return params


def read_tip_layers(text: str) -> TipLayerInfo:
    lines = text.splitlines()
    params = _mesh_data_params(lines)
    if not params:
        raise TstError("TurboGrid state has no top-level MESH DATA block")
    if LAYERS_KEY not in params:
        raise TstError(f"MESH DATA has no '{LAYERS_KEY}' entry")
    index, value, _ = params[LAYERS_KEY]
    try:
        layers = int(value)
    except ValueError as exc:
        raise TstError(f"'{LAYERS_KEY}' is not an integer: {value!r}") from exc
    distribution = params.get(DISTRIBUTION_KEY, (None, None, True))[1]
    constant_raw = params.get(CONSTANT_KEY, (None, None, True))[1]
    constant = int(constant_raw) if constant_raw not in (None, "") and constant_raw.lstrip("-").isdigit() else None
    return TipLayerInfo(layers=layers, distribution=distribution, constant_layers=constant, line_index=index)


def read_tip_layers_file(path: str | Path) -> TipLayerInfo:
    return read_tip_layers(Path(path).read_text(encoding="utf-8", errors="surrogateescape"))


_LENGTH_UNITS = {"": 1.0, "m": 1.0, "cm": 1e-2, "mm": 1e-3, "micron": 1e-6, "um": 1e-6}
_QUANTITY = re.compile(r"^\s*([-+0-9.eE]+)\s*(?:\[\s*([A-Za-z]*)\s*\])?\s*$")


def read_shroud_tip_clearance_m(text: str) -> float | None:
    """``Tip Clearance`` of the ``SHROUD TIP:`` block in metres (None if absent/placeholder)."""
    depth = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if depth is None:
            if stripped == "SHROUD TIP:":
                depth = 0
            continue
        if stripped == "END":
            if depth == 0:
                return None
            depth -= 1
        elif "=" in stripped:
            key, _, value = stripped.partition("=")
            if depth == 0 and key.strip() == "Tip Clearance":
                match = _QUANTITY.match(value)
                if not match or (match.group(2) or "") not in _LENGTH_UNITS:
                    return None
                return float(match.group(1)) * _LENGTH_UNITS[match.group(2) or ""]
        elif ":" in stripped and not stripped.startswith("#"):
            depth += 1
    return None


def validate_tip_layers(layers, info: TipLayerInfo | None = None) -> int:
    if isinstance(layers, bool) or int(layers) != layers:
        raise TstError(f"Tip-gap layer count must be an integer, got {layers!r}")
    layers = int(layers)
    if not MIN_LAYERS <= layers <= MAX_LAYERS:
        raise TstError(f"Tip-gap layer count {layers} is outside [{MIN_LAYERS}, {MAX_LAYERS}]")
    if info is not None:
        if info.distribution is not None and info.distribution not in COUNT_BASED_OPTIONS:
            raise TstError(
                f"{DISTRIBUTION_KEY} = {info.distribution!r} does not use {LAYERS_KEY}; "
                f"use one of {sorted(COUNT_BASED_OPTIONS)}"
            )
        if info.constant_layers is not None and info.constant_layers >= layers:
            raise TstError(
                f"{CONSTANT_KEY} = {info.constant_layers} must be smaller than the layer count {layers}"
            )
    return layers


def apply_tip_layers(text: str, layers: int) -> str:
    """Return ``text`` with the MESH DATA shroud tip layer count replaced."""
    info = read_tip_layers(text)
    layers = validate_tip_layers(layers, info)
    lines = text.splitlines(keepends=True)
    line = lines[info.line_index]
    body = line.rstrip("\r\n")
    ending = line[len(body):]
    match = _LINE.match(body)
    if match is None or body.rstrip().endswith("\\"):
        raise TstError(f"Unexpected '{LAYERS_KEY}' line layout: {body!r}")
    lines[info.line_index] = f"{match.group('lead')}{layers}{match.group('tail')}{ending}"
    return "".join(lines)


def prepare_turbogrid_template(template: str | Path, working_dir: str | Path, layers: int | None) -> Path:
    """Return the template to hand to Run-GeometryMeshing.ps1.

    With ``layers`` None the configured template is used untouched; otherwise a
    patched copy is written into the case directory (the PowerShell script then
    substitutes its placeholders as usual).
    """
    template = Path(template)
    if layers is None:
        return template
    raw = template.read_bytes()
    text = raw.decode("utf-8", errors="surrogateescape")
    patched = apply_tip_layers(text, layers)
    target = Path(working_dir) / f"turbogrid_template_tip{int(layers)}L.tst"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(patched.encode("utf-8", errors="surrogateescape"))
    return target
