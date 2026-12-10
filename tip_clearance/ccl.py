"""Minimal CFX Command Language (CCL) reader/writer and the tip-slip CCL builder.

Only what is needed to edit solver CCL read back from a ``.def`` (``cfx5cmds
-read``) or written by CFX-Pre: nested ``NAME: argument`` blocks closed by
``END``, ``Key = Value`` parameters (with ``\\`` line continuation) and comments.
Unmodified parameters are written back byte-for-byte; edited ones are emitted on
a single line, so long-line wrapping in the template can never hide a value
from the editor.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

INDENT = "  "


class CclError(ValueError):
    """Template CCL cannot be turned into a consistent tip-slip setup."""


@dataclass
class Param:
    key: str
    value: str
    raw: list | None = None  # original physical lines when unmodified

    def lines(self, depth: int) -> list:
        if self.raw is not None:
            return list(self.raw)
        return [f"{INDENT * depth}{self.key} = {self.value}"]


@dataclass
class Comment:
    text: str

    def lines(self, depth: int) -> list:
        return [self.text]


@dataclass
class Block:
    kind: str
    name: str | None = None
    children: list = field(default_factory=list)
    raw_header: list | None = None

    # -- navigation ------------------------------------------------------
    def blocks(self, kind: str | None = None) -> list:
        return [c for c in self.children if isinstance(c, Block) and (kind is None or c.kind == kind)]

    def block(self, kind: str, name: str | None = None) -> Block | None:
        for child in self.blocks(kind):
            if name is None or child.name == name:
                return child
        return None

    def ensure_block(self, kind: str, name: str | None = None, before: str | None = None) -> Block:
        found = self.block(kind, name)
        if found is not None:
            return found
        created = Block(kind, name)
        self.insert(created, before=before)
        return created

    def insert(self, node, before: str | None = None) -> None:
        if before is not None:
            for index, child in enumerate(self.children):
                if isinstance(child, Block) and child.kind == before:
                    self.children.insert(index, node)
                    return
        self.children.append(node)

    def param(self, key: str) -> Param | None:
        for child in self.children:
            if isinstance(child, Param) and child.key == key:
                return child
        return None

    def get(self, key: str, default: str | None = None) -> str | None:
        found = self.param(key)
        return found.value if found is not None else default

    def set(self, key: str, value: str) -> None:
        found = self.param(key)
        if found is None:
            index = next((i for i, c in enumerate(self.children) if isinstance(c, Block)), len(self.children))
            self.children.insert(index, Param(key, value))
        elif found.value != value:
            found.value, found.raw = value, None

    def remove_param(self, key: str) -> None:
        self.children = [c for c in self.children if not (isinstance(c, Param) and c.key == key)]

    def remove_block(self, block: "Block") -> None:
        self.children = [c for c in self.children if c is not block]

    def path(self, *kinds: str) -> Block | None:
        node: Block | None = self
        for kind in kinds:
            node = node.block(kind) if node is not None else None
        return node

    def walk(self):
        for child in self.blocks():
            yield child
            yield from child.walk()

    # -- serialisation ---------------------------------------------------
    def lines(self, depth: int) -> list:
        out = []
        if self.raw_header is not None:
            out.extend(self.raw_header)
        else:
            out.append(f"{INDENT * depth}{self.kind}:" + (f" {self.name}" if self.name else ""))
        for child in self.children:
            out.extend(child.lines(depth + 1))
        out.append(f"{INDENT * depth}END")
        return out


def parse_ccl(text: str) -> Block:
    root = Block("<root>")
    stack = [root]
    physical = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(physical):
        raw = [physical[i]]
        logical = physical[i].rstrip()
        while logical.endswith("\\") and i + 1 < len(physical):
            i += 1
            raw.append(physical[i])
            logical = logical[:-1] + physical[i].strip()
        i += 1
        stripped = logical.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(">"):
            stack[-1].children.append(Comment("\n".join(raw)))
            continue
        if stripped == "END":
            if len(stack) == 1:
                raise CclError("Unbalanced END in CCL")
            stack.pop()
            continue
        if "=" in stripped:
            key, _, value = stripped.partition("=")
            stack[-1].children.append(Param(key.strip(), value.strip(), raw))
            continue
        if ":" in stripped:
            kind, _, name = stripped.partition(":")
            block = Block(kind.strip(), name.strip() or None, raw_header=raw)
            stack[-1].children.append(block)
            stack.append(block)
            continue
        stack[-1].children.append(Comment("\n".join(raw)))
    if len(stack) != 1:
        raise CclError(f"CCL block '{stack[-1].kind}' is not closed by END")
    while root.children and isinstance(root.children[-1], Comment) and not root.children[-1].text.strip():
        root.children.pop()
    return root


def dump_ccl(root: Block) -> str:
    out = []
    for child in root.children:
        out.extend(child.lines(0))
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# Region name mapping (CFX-Pre / TurboGrid names -> split GTM names)
# --------------------------------------------------------------------------
_BLOCK_SUFFIXES = ("INBlock", "OUTBlock", "Passage")
_COMPOSITE_TAIL = re.compile(r"^(GEO_(HIGH|LOW)(_(INBlock|OUTBlock|Passage))?|INBlock|OUTBlock|Passage)$")
VOLUME_TOKENS = {"Inlet", "Outlet", "Passage Main", "Passage", "R1"}


def map_region(token: str, regions) -> list:
    """Map one template Location token to split-GTM region names."""
    token = token.strip()
    names = set(regions)
    under = token.replace(" ", "_")
    if under in names:
        return [under]
    match = re.match(r"^(INBlock|OUTBlock|Passage)\s+(.+)$", token)
    if match:
        candidate = f"{match.group(2).replace(' ', '_')}_{match.group(1)}"
        if candidate in names:
            return [candidate]
    prefix = under + "_"
    composite = sorted(r for r in names if r.startswith(prefix) and _COMPOSITE_TAIL.match(r[len(prefix):]))
    if composite:
        return composite
    raise CclError(f"Template region '{token}' has no counterpart in the split mesh ({', '.join(sorted(names))})")


def _split_location(value: str) -> list:
    return [t.strip() for t in value.split(",") if t.strip()]


# --------------------------------------------------------------------------
# Tip-slip builder
# --------------------------------------------------------------------------
REQUIRED_EXPRESSIONS = (
    "TipShearX", "TipShearY", "TipShearZ",
    "ShroudShearX", "ShroudShearY", "ShroudShearZ",
    "hJump", "TwallJump", "TwallJumpShroud", "hTip", "sigmaV", "sigmaT",
)


def fmt(value: float) -> str:
    return f"{float(value):.8g}"


def _norm(name: str | None) -> str:
    return re.sub(r"[\s_]", "", (name or "").lower())


def _wall_bc(heat_temp: str, shear_prefix: str) -> Block:
    bc = Block("BOUNDARY CONDITIONS")
    heat = Block("HEAT TRANSFER", children=[
        Param("Heat Transfer Coefficient", "hJump"),
        Param("Option", "Heat Transfer Coefficient"),
        Param("Outside Temperature", heat_temp),
    ])
    shear = Block("SHEAR STRESS", children=[
        Param("Option", "Cartesian Components"),
        Param("xValue", f"{shear_prefix}X"),
        Param("yValue", f"{shear_prefix}Y"),
        Param("zValue", f"{shear_prefix}Z"),
    ])
    momentum = Block("MASS AND MOMENTUM", children=[Param("Option", "Specified Shear"), shear])
    rough = Block("WALL ROUGHNESS", children=[Param("Option", "Smooth Wall")])
    bc.children = [heat, momentum, rough]
    return bc


def _set_slip_wall(boundary: Block, location: str, heat_temp: str, shear_prefix: str, coord_frame: bool) -> None:
    boundary.set("Boundary Type", "WALL")
    if coord_frame:
        boundary.set("Coord Frame", "Coord 0")
    boundary.set("Frame Type", "Rotating")
    boundary.set("Location", location)
    boundary.set("Use Profile Data", "False")
    existing = boundary.block("BOUNDARY CONDITIONS")
    replacement = _wall_bc(heat_temp, shear_prefix)
    if existing is None:
        boundary.children.append(replacement)
    else:
        boundary.children[boundary.children.index(existing)] = replacement


def _set_counter_rotating_no_slip(boundary: Block) -> None:
    bc = boundary.ensure_block("BOUNDARY CONDITIONS")
    momentum = bc.block("MASS AND MOMENTUM")
    replacement = Block("MASS AND MOMENTUM", children=[
        Param("Option", "No Slip Wall"),
        Block("WALL VELOCITY", children=[Param("Option", "Counter Rotating Wall")]),
    ])
    if momentum is None:
        bc.children.append(replacement)
    else:
        bc.children[bc.children.index(momentum)] = replacement


def _fluid_domain(root: Block) -> tuple[Block, Block]:
    flows = root.blocks("FLOW")
    if len(flows) != 1:
        raise CclError(f"Template must contain exactly one FLOW block, found {len(flows)}")
    domains = [d for d in flows[0].blocks("DOMAIN") if (d.get("Domain Type") or "Fluid") == "Fluid"]
    if len(domains) != 1:
        raise CclError(f"Template must contain exactly one fluid DOMAIN, found {len(domains)}")
    return flows[0], domains[0]


def _is_shroud_tip(boundary: Block, tipband: str) -> bool:
    return _norm(boundary.name) == "shroudtip" or tipband in _split_location(boundary.get("Location", ""))


def _is_blade_tip(boundary: Block, blade_tip_region: str, regions) -> bool:
    if _norm(boundary.name) == "bladetip":
        return True
    try:
        tokens = [m for t in _split_location(boundary.get("Location", "")) for m in map_region(t, regions)]
    except CclError:
        return False
    return tokens == [blade_tip_region]


def build_tip_slip_ccl(template_text: str, *, regions, htip_mm: float, p_out_pa: float, rpm: float,
                       sigma_v: float, sigma_t: float, profile_csv: str | None = None,
                       solver_input_file: str | None = None, tipband_name: str = "Shroud_TipBand",
                       blade_tip_region: str = "BLD_SHROUD_TIP", main_shroud_region: str = "SHROUD_Passage",
                       domain_region: str = "R1") -> tuple[str, dict]:
    """Return (solver CCL for the split mesh, build info).

    ``regions`` are the 2D region names of the split GTM.  Every one of them
    must end up in exactly one boundary, the blade tip and the tip band get
    the Beskok-Karniadakis slip + temperature-jump walls, and the main shroud
    stays a counter-rotating no-slip wall.
    """
    for name, value, low, high in (("hTip [mm]", htip_mm, 1e-6, 1e3), ("sigmaV", sigma_v, 1e-6, 1.0),
                                   ("sigmaT", sigma_t, 1e-6, 1.0), ("rpm", rpm, 0.0, 1e7)):
        if not (math.isfinite(float(value)) and low <= float(value) <= high):
            raise CclError(f"{name}={value} is outside [{low}, {high}]")
    if not math.isfinite(float(p_out_pa)):
        raise CclError("Back pressure must be finite")
    regions = list(regions)
    for required in (tipband_name, blade_tip_region, main_shroud_region):
        if required not in regions:
            raise CclError(f"Split mesh lacks region '{required}'")

    root = parse_ccl(template_text)
    info: dict = {"location_map": {}, "warnings": []}

    exprs = root.path("LIBRARY", "CEL", "EXPRESSIONS")
    if exprs is None:
        raise CclError("Template has no LIBRARY/CEL/EXPRESSIONS block")
    missing = [e for e in REQUIRED_EXPRESSIONS if exprs.param(e) is None]
    if missing:
        raise CclError("Template lacks tip-slip expressions: " + ", ".join(missing))
    exprs.set("hTip", f"{fmt(htip_mm)} [mm]")
    exprs.set("sigmaV", fmt(sigma_v))
    exprs.set("sigmaT", fmt(sigma_t))
    exprs.set("MyBackPressure", f"{fmt(p_out_pa)} [Pa]")
    exprs.set("MySpeed", f"{fmt(rpm)} [rev min^-1]")
    if exprs.param("omega") is not None:
        exprs.set("omega", "MySpeed")

    profile_files = []
    for function in (root.path("LIBRARY", "CEL") or Block("")).blocks("FUNCTION"):
        source = function.block("DATA SOURCE")
        if source is not None and source.param("File Name") is not None:
            if profile_csv:
                source.set("File Name", str(profile_csv).replace("\\", "/"))
            profile_files.append({"function": function.name, "file": source.get("File Name")})
    info["profile_files"] = profile_files

    _, domain = _fluid_domain(root)
    domain.set("Location", domain_region)
    motion = domain.path("DOMAIN MODELS", "DOMAIN MOTION")
    if motion is not None and motion.get("Option") == "Rotating":
        motion.set("Angular Velocity", "MySpeed")
    else:
        info["warnings"].append("Fluid domain is not rotating; Angular Velocity left unchanged")

    boundaries = domain.blocks("BOUNDARY")
    shroud_tip = next((b for b in boundaries if _is_shroud_tip(b, tipband_name)), None)
    blade_tip = next((b for b in boundaries if b is not shroud_tip and _is_blade_tip(b, blade_tip_region, regions)), None)
    special = {blade_tip_region, tipband_name}
    assigned: dict = {}
    for boundary in boundaries:
        if boundary is shroud_tip or boundary is blade_tip:
            continue
        original = boundary.get("Location", "")
        mapped = []
        for token in _split_location(original):
            for name in map_region(token, regions):
                if name not in mapped and name not in special:
                    mapped.append(name)
        if not mapped:
            raise CclError(f"Boundary '{boundary.name}' has no regions left after mapping '{original}'")
        boundary.set("Location", ",".join(mapped))
        info["location_map"][boundary.name] = {"from": original, "to": mapped}
        for name in mapped:
            if name in assigned:
                raise CclError(f"Region '{name}' is used by '{assigned[name]}' and '{boundary.name}'")
            assigned[name] = boundary.name

    main_shroud = [b for b in boundaries if main_shroud_region in _split_location(b.get("Location", ""))
                   and b is not shroud_tip]
    if len(main_shroud) != 1:
        raise CclError(f"Expected one boundary owning '{main_shroud_region}', found {len(main_shroud)}")
    _set_counter_rotating_no_slip(main_shroud[0])
    roughness = main_shroud[0].path("BOUNDARY CONDITIONS", "WALL ROUGHNESS")
    info["main_shroud"] = {
        "boundary": main_shroud[0].name,
        "wall_roughness": roughness.get("Option") if roughness is not None else None,
    }
    if roughness is None or roughness.get("Option") != "Rough Wall":
        info["warnings"].append(f"'{main_shroud[0].name}' is not a Rough Wall in the template")

    models_anchor = "DOMAIN MODELS"
    if blade_tip is None:
        blade_tip = Block("BOUNDARY", "bladetip")
        domain.insert(blade_tip, before=models_anchor)
        info["warnings"].append("Template had no blade-tip boundary; 'bladetip' was created")
    old_blade = blade_tip.get("Location", "")
    _set_slip_wall(blade_tip, blade_tip_region, "TwallJump", "TipShear", coord_frame=False)
    info["location_map"][blade_tip.name] = {"from": old_blade, "to": [blade_tip_region]}

    if shroud_tip is None:
        shroud_tip = Block("BOUNDARY", "shroudtip")
        domain.insert(shroud_tip, before=models_anchor)
        info["warnings"].append("Template had no shroud-tip boundary; 'shroudtip' was created")
    old_shroud = shroud_tip.get("Location", "")
    _set_slip_wall(shroud_tip, tipband_name, "TwallJumpShroud", "ShroudShear", coord_frame=True)
    info["location_map"][shroud_tip.name] = {"from": old_shroud, "to": [tipband_name]}
    for name, owner in ((blade_tip_region, blade_tip.name), (tipband_name, shroud_tip.name)):
        assigned[name] = owner

    unassigned = sorted(set(regions) - set(assigned))
    if unassigned:
        raise CclError("Template leaves split regions without a boundary (CFX would add a default wall): "
                       + ", ".join(unassigned))

    outlets = [b for b in domain.blocks("BOUNDARY") if b.get("Boundary Type") == "OUTLET"]
    bound_outlet = False
    for outlet in outlets:
        momentum = outlet.path("BOUNDARY CONDITIONS", "MASS AND MOMENTUM")
        if momentum is not None and momentum.get("Option") in {"Static Pressure", "Average Static Pressure"}:
            momentum.set("Relative Pressure", "MyBackPressure")
            bound_outlet = True
    if not bound_outlet:
        info["warnings"].append("No static-pressure OUTLET found; MyBackPressure is not bound to an outlet")

    if solver_input_file:
        run = root.path("SIMULATION CONTROL", "EXECUTION CONTROL", "RUN DEFINITION")
        if run is not None:
            run.set("Solver Input File", str(solver_input_file).replace("\\", "/"))

    info["boundaries"] = {
        "blade_tip": blade_tip.name,
        "shroud_tip": shroud_tip.name,
        "main_shroud": main_shroud[0].name,
    }
    return dump_ccl(root), info


# --------------------------------------------------------------------------
# Verification of CCL read back from the generated .def
# --------------------------------------------------------------------------
_QUANTITY = re.compile(r"^\s*([-+0-9.eE]+)\s*(\[.*\])?\s*$")


def _quantity(value: str | None) -> tuple[float | None, str | None]:
    match = _QUANTITY.match(value or "")
    if not match:
        return None, None
    return float(match.group(1)), (match.group(2) or "").strip("[] ") or None


def _close(a: float | None, b: float, rel: float = 1e-6) -> bool:
    return a is not None and abs(a - b) <= rel * max(1.0, abs(b))


def verify_tip_slip_ccl(text: str, *, htip_mm: float, p_out_pa: float, rpm: float,
                        tipband_name: str = "Shroud_TipBand", blade_tip_region: str = "BLD_SHROUD_TIP",
                        main_shroud_region: str = "SHROUD_Passage", domain_region: str = "R1") -> dict:
    """Check the solver CCL inside a built .def; returns {'ok': bool, 'problems': [...], ...}."""
    problems = []
    root = parse_ccl(text)
    exprs = root.path("LIBRARY", "CEL", "EXPRESSIONS") or Block("")
    checks = (("hTip", htip_mm, "mm"), ("MyBackPressure", p_out_pa, "Pa"), ("MySpeed", rpm, "rev min^-1"))
    values = {}
    for key, expected, unit in checks:
        number, found_unit = _quantity(exprs.get(key))
        values[key] = exprs.get(key)
        if not _close(number, expected) or found_unit != unit:
            problems.append(f"{key} = {exprs.get(key)!r}, expected {fmt(expected)} [{unit}]")
    try:
        _, domain = _fluid_domain(root)
    except CclError as exc:
        return {"ok": False, "problems": [str(exc)], "expressions": values}
    if domain.get("Location") != domain_region:
        problems.append(f"Domain Location = {domain.get('Location')!r}, expected {domain_region}")
    motion = domain.path("DOMAIN MODELS", "DOMAIN MOTION")
    if motion is not None and motion.get("Option") == "Rotating" and motion.get("Angular Velocity") != "MySpeed":
        problems.append("Angular Velocity is not bound to MySpeed")

    def by_location(region):
        return [b for b in domain.blocks("BOUNDARY") if region in _split_location(b.get("Location", ""))]

    def expect_slip(region, temp, prefix):
        owners = by_location(region)
        if len(owners) != 1 or _split_location(owners[0].get("Location", "")) != [region]:
            problems.append(f"'{region}' must be the only Location of exactly one boundary")
            return None
        b = owners[0]
        heat = b.path("BOUNDARY CONDITIONS", "HEAT TRANSFER")
        mm = b.path("BOUNDARY CONDITIONS", "MASS AND MOMENTUM")
        shear = mm.block("SHEAR STRESS") if mm is not None else None
        rough = b.path("BOUNDARY CONDITIONS", "WALL ROUGHNESS")
        ok = (heat is not None and heat.get("Option") == "Heat Transfer Coefficient"
              and heat.get("Heat Transfer Coefficient") == "hJump" and heat.get("Outside Temperature") == temp
              and mm is not None and mm.get("Option") == "Specified Shear" and shear is not None
              and [shear.get(k) for k in ("xValue", "yValue", "zValue")] == [f"{prefix}{a}" for a in "XYZ"]
              and rough is not None and rough.get("Option") == "Smooth Wall")
        if not ok:
            problems.append(f"Boundary '{b.name}' on {region} is not the {prefix}/{temp} slip wall")
        return b.name

    blade = expect_slip(blade_tip_region, "TwallJump", "TipShear")
    shroud = expect_slip(tipband_name, "TwallJumpShroud", "ShroudShear")
    main = by_location(main_shroud_region)
    if len(main) != 1:
        problems.append(f"Expected one boundary on {main_shroud_region}, found {len(main)}")
        main_name = None
    else:
        main_name = main[0].name
        mm = main[0].path("BOUNDARY CONDITIONS", "MASS AND MOMENTUM")
        velocity = mm.block("WALL VELOCITY") if mm is not None else None
        if not (mm is not None and mm.get("Option") == "No Slip Wall" and velocity is not None
                and velocity.get("Option") == "Counter Rotating Wall"):
            problems.append(f"'{main_name}' is not a No Slip / Counter Rotating Wall")
    rough = main[0].path("BOUNDARY CONDITIONS", "WALL ROUGHNESS") if len(main) == 1 else None
    outlet_pressures = [
        (b.path("BOUNDARY CONDITIONS", "MASS AND MOMENTUM") or Block("")).get("Relative Pressure")
        for b in domain.blocks("BOUNDARY") if b.get("Boundary Type") == "OUTLET"
    ]
    if "MyBackPressure" not in outlet_pressures:
        problems.append(f"No OUTLET uses Relative Pressure = MyBackPressure (found {outlet_pressures})")
    return {
        "ok": not problems,
        "problems": problems,
        "expressions": values,
        "blade_tip_boundary": blade,
        "shroud_tip_boundary": shroud,
        "main_shroud_boundary": main_name,
        "main_shroud_roughness": rough.get("Option") if rough is not None else None,
    }


def read_ccl_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")
