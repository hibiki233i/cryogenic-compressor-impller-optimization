#!/usr/bin/env python
"""Split ``Shroud_TipBand`` out of a TurboGrid ``.gtm`` by exact hex-column marching.

The shroud faces lying directly opposite ``BLD SHROUD TIP`` are found purely from
integer node IDs: starting at every blade-tip quad we step through the parent hex
to its opposite face, then into the neighbouring hex sharing that face, until the
column leaves the mesh on ``SHROUD Passage``.  The number of tip-gap layers is
discovered, never assumed.

Pipeline (all steps are zero-GUI ANSYS command line tools)::

    cfx5gtmconv -o in.gtm view.def
    cfx5export -cgns -HDF5 -geometry -boundaries-as-faces -name raw view.def
    (read CGNS with h5py, glue Inlet/Passage/Outlet, march, write split.cfx5)
    cfx5gtmconv -o -ig "-n -D" -icem split.cfx5 out.gtm

``-ig "-n -D"`` keeps the coincident ``SHROUD TIP GGI SIDE 1/2`` nodes apart
(and preserves region names when GetMesh splits disconnected 2D patches) and
``-icem`` keeps every named 2D region.

This file must stay standalone (stdlib + numpy, plus h5py for CGNS input) so it
can run under the Python shipped with ANSYS, e.g.::

    "D:\\ANSYS Inc\\v251\\commonfiles\\CPython\\3_10\\winx64\\Release\\python\\python.exe"
        split_tipband.py --gtm Impeller_Mesh.gtm --out-gtm Impeller_Mesh_ShroudTipBand.gtm
        --cfx-bin-dir "D:\\ANSYS Inc\\v251\\CFX\\bin" --report split_report.json --verify

Keep it compatible with Python 3.10 / numpy 1.23 (ANSYS 2025 R1 bundle).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

TIPBAND_NAME = "Shroud_TipBand"
DOMAIN_REGION = "R1"
BLADE_TIP_SECTION = "BLD SHROUD TIP"
SHROUD_SECTION = "SHROUD Passage"
MAIN_SHROUD_REGION = "SHROUD_Passage"
# Only the 1:1 Inlet/Passage/Outlet interfaces are glued.  The coincident
# SHROUD TIP GGI SIDE 1/2 nodes must stay separate (GGI interface).
GLUE_PAIRS = (
    ("INFLOW Passage", "OUTFLOW INBlock"),
    ("OUTFLOW Passage", "INFLOW OUTBlock"),
)
CGNS_QUAD_4 = 7
CGNS_HEXA_8 = 17
CFX5_MAGIC = "1128683573"
CFX5_VERSION = "Version number: 5.6D"

# CGNS HEXA_8 faces F1..F6 (0-based local nodes) and the matching CFX-5 face id
# once the nodes are permuted to tensor-product order [0, 1, 3, 2, 4, 5, 7, 6].
CGNS_HEX_FACES = np.array(
    [
        (0, 3, 2, 1),  # F1 -> CFX5 k0 = 5
        (0, 1, 5, 4),  # F2 -> CFX5 j0 = 3
        (1, 2, 6, 5),  # F3 -> CFX5 i1 = 2
        (2, 3, 7, 6),  # F4 -> CFX5 j1 = 4
        (3, 0, 4, 7),  # F5 -> CFX5 i0 = 1
        (4, 5, 6, 7),  # F6 -> CFX5 k1 = 6
    ],
    dtype=np.int64,
)
CFX5_FACE_IDS = np.array([5, 3, 2, 4, 1, 6], dtype=np.int64)
OPPOSITE_FACE = np.array([5, 3, 4, 1, 2, 0], dtype=np.int64)
CGNS_TO_CFX5_PERM = np.array([0, 1, 3, 2, 4, 5, 7, 6], dtype=np.int64)


class SplitError(RuntimeError):
    """Raised when the mesh cannot be split with an exact 1:1 topology."""


@dataclass
class Section:
    name: str
    element_type: int
    start: int
    connectivity: np.ndarray  # (n, nodes_per_element), 1-based node ids
    parents: np.ndarray | None = None  # (n,) 1-based global parent element id


@dataclass
class MeshData:
    coords: np.ndarray  # (n_nodes, 3)
    volumes: list = field(default_factory=list)  # list[Section] (HEXA_8)
    faces: list = field(default_factory=list)  # list[Section] (QUAD_4)

    def face(self, name: str) -> Section | None:
        for section in self.faces:
            if section.name == name:
                return section
        return None


@dataclass
class SplitResult:
    coords: np.ndarray
    hexes: np.ndarray  # (n_hex, 8) 1-based node ids, CGNS ordering
    regions_2d: list  # list[tuple[str, np.ndarray (n, 2) parent hex id / CFX5 face id]]
    stats: dict


# --------------------------------------------------------------------------
# CGNS input
# --------------------------------------------------------------------------
def _label(obj) -> str:
    raw = obj.attrs.get("label", b"")
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", "ignore")
    return str(raw).strip("\x00 ").strip()


def load_cgns(path: str) -> MeshData:
    """Read the unstructured zone written by ``cfx5export -cgns -HDF5``."""
    import h5py  # local import: only needed on the ANSYS side

    with h5py.File(path, "r") as handle:
        zones = []
        for base_name in handle:
            base = handle[base_name]
            if not isinstance(base, h5py.Group) or _label(base) != "CGNSBase_t":
                continue
            for zone_name in base:
                zone = base[zone_name]
                if isinstance(zone, h5py.Group) and _label(zone) == "Zone_t":
                    zones.append(zone)
        if len(zones) != 1:
            raise SplitError(f"Expected exactly one CGNS zone, found {len(zones)}")
        zone = zones[0]
        grid = zone["GridCoordinates"]
        coords = np.column_stack(
            [np.asarray(grid[axis][" data"][...], dtype=np.float64) for axis in ("CoordinateX", "CoordinateY", "CoordinateZ")]
        )
        mesh = MeshData(coords=coords)
        for name in zone:
            obj = zone[name]
            if not isinstance(obj, h5py.Group) or _label(obj) != "Elements_t":
                continue
            element_type = int(np.asarray(obj[" data"][...]).ravel()[0])
            start = int(np.asarray(obj["ElementRange"][" data"][...]).ravel()[0])
            conn = np.asarray(obj["ElementConnectivity"][" data"][...], dtype=np.int64)
            parents = None
            if "ParentElements" in obj:
                raw_par = np.asarray(obj["ParentElements"][" data"][...], dtype=np.int64)
                parents = _first_parent(raw_par)
            if element_type == CGNS_HEXA_8:
                mesh.volumes.append(Section(name, element_type, start, conn.reshape(-1, 8)))
            elif element_type == CGNS_QUAD_4:
                quads = conn.reshape(-1, 4)
                if parents is None or len(parents) != len(quads):
                    raise SplitError(f"2D section '{name}' has no usable ParentElements")
                mesh.faces.append(Section(name, element_type, start, quads, parents))
            else:
                raise SplitError(
                    f"Unsupported CGNS element type {element_type} in section '{name}'; "
                    "only all-hex TurboGrid meshes can be split"
                )
    mesh.volumes.sort(key=lambda s: s.start)
    mesh.faces.sort(key=lambda s: s.start)
    return mesh


def _first_parent(raw: np.ndarray) -> np.ndarray:
    if raw.ndim == 1:
        return raw[: len(raw) // 2]
    if raw.shape[0] == 2:
        return raw[0]
    if raw.shape[1] == 2:
        return raw[:, 0]
    raise SplitError(f"Unexpected ParentElements shape {raw.shape}")


# --------------------------------------------------------------------------
# Pure numpy core (unit-tested without h5py / ANSYS)
# --------------------------------------------------------------------------
def glue_node_map(mesh: MeshData, glue_pairs=GLUE_PAIRS, tol_m: float = 1e-6) -> np.ndarray:
    """Return old->kept node id map (1-based) after gluing the listed interfaces."""
    n_nodes = len(mesh.coords)
    node_map = np.arange(n_nodes + 1, dtype=np.int64)
    for keep_name, drop_name in glue_pairs:
        keep, drop = mesh.face(keep_name), mesh.face(drop_name)
        if keep is None and drop is None:
            continue
        if keep is None or drop is None:
            raise SplitError(f"Interface pair incomplete: '{keep_name}' / '{drop_name}'")
        n_keep = np.unique(keep.connectivity)
        n_drop = np.unique(drop.connectivity)
        if len(n_keep) != len(n_drop):
            raise SplitError(
                f"Node count mismatch gluing {keep_name} ({len(n_keep)}) vs {drop_name} ({len(n_drop)})"
            )
        k_xyz = np.round(mesh.coords[n_keep - 1] * 1e7).astype(np.int64)
        d_xyz = np.round(mesh.coords[n_drop - 1] * 1e7).astype(np.int64)
        k_ord = np.lexsort((k_xyz[:, 2], k_xyz[:, 1], k_xyz[:, 0]))
        d_ord = np.lexsort((d_xyz[:, 2], d_xyz[:, 1], d_xyz[:, 0]))
        max_err = float(
            np.linalg.norm(mesh.coords[n_keep[k_ord] - 1] - mesh.coords[n_drop[d_ord] - 1], axis=1).max()
        )
        if max_err > tol_m:
            raise SplitError(f"Coordinate mismatch gluing {keep_name}/{drop_name}: max_err={max_err:.3e} m")
        node_map[n_drop[d_ord]] = n_keep[k_ord]
    return node_map


def assemble_hexes(mesh: MeshData) -> tuple[np.ndarray, int]:
    """Stack hex sections in global element order; return (hexes, first global id)."""
    if not mesh.volumes:
        raise SplitError("Mesh has no HEXA_8 volume sections")
    expected = mesh.volumes[0].start
    for section in mesh.volumes:
        if section.start != expected:
            raise SplitError("Hex sections are not contiguous in the global element numbering")
        expected += len(section.connectivity)
    return np.vstack([s.connectivity for s in mesh.volumes]), mesh.volumes[0].start


def _sorted_face_keys(hexes: np.ndarray) -> np.ndarray:
    """(n, 6, 4) sorted node ids of every local face."""
    return np.sort(hexes[:, CGNS_HEX_FACES], axis=2)


def local_face_index(hexes: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Local CGNS face index (0..5) of each quad within its parent hex row."""
    keys = _sorted_face_keys(hexes)
    target = np.sort(quads, axis=1)[:, None, :]
    match = np.all(keys == target, axis=2)
    hits = match.sum(axis=1)
    if np.any(hits != 1):
        bad = int(np.nonzero(hits != 1)[0][0])
        raise SplitError(f"Boundary quad #{bad} does not match exactly one face of its parent hex")
    return match.argmax(axis=1)


class _NodeHexIndex:
    """CSR node -> incident hex rows, used to find the hex across a face."""

    def __init__(self, hexes: np.ndarray, n_nodes: int):
        flat = hexes.ravel()
        owner = np.repeat(np.arange(len(hexes), dtype=np.int64), hexes.shape[1])
        order = np.argsort(flat, kind="stable")
        self._owner = owner[order]
        self._ptr = np.searchsorted(flat[order], np.arange(n_nodes + 2, dtype=np.int64))

    def incident(self, node: int) -> np.ndarray:
        return self._owner[self._ptr[node]:self._ptr[node + 1]]

    def across(self, face_nodes, current_hex: int) -> list:
        common = set(self.incident(int(face_nodes[0])).tolist())
        for node in face_nodes[1:]:
            common &= set(self.incident(int(node)).tolist())
            if not common:
                break
        common.discard(int(current_hex))
        return sorted(common)


def march_tip_columns(hexes: np.ndarray, coords: np.ndarray, tip_quads: np.ndarray,
                      tip_parent_rows: np.ndarray, shroud_quads: np.ndarray,
                      max_layers: int = 500) -> tuple[np.ndarray, list, list]:
    """March each blade-tip column to the shroud.

    Returns (tip_mask over shroud_quads, layers per column, column heights [m]).
    """
    index = _NodeHexIndex(hexes, len(coords))
    shroud_lookup = {tuple(row): i for i, row in enumerate(np.sort(shroud_quads, axis=1).tolist())}
    start_faces = local_face_index(hexes[tip_parent_rows], tip_quads)
    tip_mask = np.zeros(len(shroud_quads), dtype=bool)
    layers: list = []
    heights: list = []
    for col, (quad, hex_row, face) in enumerate(zip(tip_quads, tip_parent_rows, start_faces)):
        hex_row, face = int(hex_row), int(face)
        start_centre = coords[np.asarray(quad) - 1].mean(axis=0)
        steps = 0
        while True:
            steps += 1
            if steps > max_layers:
                raise SplitError(f"Column from {BLADE_TIP_SECTION}[{col}] exceeded {max_layers} layers")
            nodes = hexes[hex_row, CGNS_HEX_FACES[OPPOSITE_FACE[face]]]
            neighbours = index.across(nodes, hex_row)
            if not neighbours:
                key = tuple(sorted(int(n) for n in nodes))
                shroud_idx = shroud_lookup.get(key)
                if shroud_idx is None:
                    raise SplitError(
                        f"Column from {BLADE_TIP_SECTION}[{col}] left the mesh after {steps} layer(s) "
                        f"but not on {SHROUD_SECTION}"
                    )
                if tip_mask[shroud_idx]:
                    raise SplitError(f"Two blade-tip columns landed on the same shroud face #{shroud_idx}")
                tip_mask[shroud_idx] = True
                end_centre = coords[np.asarray(nodes) - 1].mean(axis=0)
                heights.append(float(np.linalg.norm(end_centre - start_centre)))
                layers.append(steps)
                break
            if len(neighbours) != 1:
                raise SplitError(f"Non-manifold face met while marching {BLADE_TIP_SECTION}[{col}]")
            next_row = neighbours[0]
            key = np.sort(nodes)
            next_keys = _sorted_face_keys(hexes[next_row:next_row + 1])[0]
            hit = np.nonzero(np.all(next_keys == key, axis=1))[0]
            if len(hit) != 1:
                raise SplitError(f"Shared face lookup failed while marching {BLADE_TIP_SECTION}[{col}]")
            hex_row, face = next_row, int(hit[0])
    return tip_mask, layers, heights


def cfx5_face_pairs(hexes: np.ndarray, quads: np.ndarray, parent_rows: np.ndarray, first_hex_id: int = 1) -> np.ndarray:
    """(n, 2) array of [1-based parent hex id, CFX-5 face id] for .cfx5 regions."""
    faces = local_face_index(hexes[parent_rows], quads)
    return np.column_stack([parent_rows + first_hex_id, CFX5_FACE_IDS[faces]]).astype(np.int64)


def split_mesh(mesh: MeshData, tipband_name: str = TIPBAND_NAME) -> SplitResult:
    started = time.time()
    tip = mesh.face(BLADE_TIP_SECTION)
    shroud = mesh.face(SHROUD_SECTION)
    if tip is None or shroud is None:
        names = ", ".join(s.name for s in mesh.faces)
        raise SplitError(f"Mesh lacks '{BLADE_TIP_SECTION}' or '{SHROUD_SECTION}'. 2D regions: {names}")

    node_map = glue_node_map(mesh)
    n_nodes = len(mesh.coords)
    kept = node_map[1:] == np.arange(1, n_nodes + 1)
    new_id = np.zeros(n_nodes + 1, dtype=np.int64)
    new_id[np.nonzero(kept)[0] + 1] = np.arange(1, int(kept.sum()) + 1, dtype=np.int64)
    full_map = new_id[node_map]
    coords = mesh.coords[kept]

    raw_hexes, first_hex_id = assemble_hexes(mesh)
    hexes = full_map[raw_hexes]

    def rows(section: Section) -> np.ndarray:
        rows_ = section.parents - first_hex_id
        if np.any(rows_ < 0) or np.any(rows_ >= len(hexes)):
            raise SplitError(f"Section '{section.name}' references a non-hex parent element")
        return rows_

    tip_quads = full_map[tip.connectivity]
    shroud_quads = full_map[shroud.connectivity]
    tip_mask, layers, heights = march_tip_columns(hexes, coords, tip_quads, rows(tip), shroud_quads)
    n_tip = int(tip_mask.sum())
    if n_tip != len(tip_quads):
        raise SplitError(f"Matched shroud faces ({n_tip}) != {BLADE_TIP_SECTION} faces ({len(tip_quads)})")

    dropped = {name for pair in GLUE_PAIRS for name in pair}
    regions_2d = []
    for section in mesh.faces:
        if section.name in dropped:
            continue
        quads = full_map[section.connectivity]
        parent_rows = rows(section)
        if section.name == SHROUD_SECTION:
            regions_2d.append((MAIN_SHROUD_REGION, cfx5_face_pairs(hexes, quads[~tip_mask], parent_rows[~tip_mask], first_hex_id=1)))
            regions_2d.append((tipband_name, cfx5_face_pairs(hexes, quads[tip_mask], parent_rows[tip_mask], first_hex_id=1)))
        else:
            regions_2d.append((section.name.replace(" ", "_"), cfx5_face_pairs(hexes, quads, parent_rows, first_hex_id=1)))
    names = [name for name, _ in regions_2d]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates or DOMAIN_REGION in names:
        raise SplitError(f"Region name collision after split: {duplicates or [DOMAIN_REGION]}")

    layer_hist = Counter(layers)
    stats = {
        "n_nodes_input": int(n_nodes),
        "n_nodes": int(len(coords)),
        "n_nodes_glued": int(n_nodes - len(coords)),
        "n_hex": int(len(hexes)),
        "domain_region": DOMAIN_REGION,
        "tipband_name": tipband_name,
        "n_btip": int(len(tip_quads)),
        "n_shroud_tipband": n_tip,
        "n_shroud_passage_main": int(len(shroud_quads) - n_tip),
        "tip_layers_min": int(min(layers)),
        "tip_layers_max": int(max(layers)),
        "tip_layers_histogram": {str(k): int(v) for k, v in sorted(layer_hist.items())},
        "h_tip_min_mm": float(min(heights) * 1000.0),
        "h_tip_mean_mm": float(np.mean(heights) * 1000.0),
        "h_tip_max_mm": float(max(heights) * 1000.0),
        "glued_interfaces": [list(pair) for pair in GLUE_PAIRS if mesh.face(pair[0]) is not None],
        "regions_2d": {name: int(len(pairs)) for name, pairs in regions_2d},
        "split_seconds": round(time.time() - started, 3),
    }
    return SplitResult(coords=coords, hexes=hexes, regions_2d=regions_2d, stats=stats)


def _write_ids(out, values: np.ndarray) -> None:
    flat = np.asarray(values, dtype=np.int64).ravel()
    full = (len(flat) // 10) * 10
    if full:
        np.savetxt(out, flat[:full].reshape(-1, 10), fmt=" %d")
    if full < len(flat):
        out.write(" " + " ".join(str(int(v)) for v in flat[full:]) + "\n")


def write_cfx5(path: str, result: SplitResult) -> None:
    """Write CFX-5/ICEM ASCII mesh with one 3D region and all named 2D regions."""
    n_hex = len(result.hexes)
    with open(path, "w", newline="\n") as out:
        out.write(CFX5_MAGIC + "\n")
        out.write(CFX5_VERSION + "\n")
        out.write(f"{len(result.coords)} 0 0 {n_hex} 0 1 {len(result.regions_2d)}\n")
        np.savetxt(out, result.coords, fmt="%.16g")
        np.savetxt(out, result.hexes[:, CGNS_TO_CFX5_PERM], fmt=" %d")
        out.write(f"{n_hex} {DOMAIN_REGION}\n")
        _write_ids(out, np.arange(1, n_hex + 1, dtype=np.int64))
        for name, pairs in result.regions_2d:
            out.write(f"{len(pairs)} {name}\n")
            _write_ids(out, pairs)


# --------------------------------------------------------------------------
# ANSYS command line orchestration
# --------------------------------------------------------------------------
def cfx_tool(cfx_bin_dir: str | None, name: str) -> str:
    if cfx_bin_dir:
        for candidate in (name + ".exe", name):
            path = os.path.join(cfx_bin_dir, candidate)
            if os.path.isfile(path):
                return path
    return name


def _run(cmd: list, cwd: str | None = None) -> None:
    flags = 0x08000000 if os.name == "nt" else 0
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", creationflags=flags)
    if proc.returncode != 0:
        raise SplitError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )


def gtm_to_cgns(gtm: str, workdir: str, cfx_bin_dir: str | None) -> str:
    view_def = os.path.join(workdir, "view.def")
    _run([cfx_tool(cfx_bin_dir, "cfx5gtmconv"), "-o", gtm, view_def], cwd=workdir)
    base = os.path.join(workdir, "raw")
    _run([cfx_tool(cfx_bin_dir, "cfx5export"), "-cgns", "-HDF5", "-geometry", "-boundaries-as-faces",
          "-name", base, view_def], cwd=workdir)
    if not os.path.isfile(base + ".cgns"):
        raise SplitError("cfx5export did not produce a CGNS file")
    return base + ".cgns"


def _collapse_split_primitives(faces, expected: dict) -> tuple[dict, dict]:
    """Fold ``GetMesh -D`` disconnected 2D sub-primitives (``<NAME> A``, ``<NAME> B``) into their composite."""
    regions: dict = {}
    composites: dict = {}
    for sec in faces:
        owner = sec.name.replace(" ", "_")
        if owner not in expected:
            match = re.fullmatch(r"(.+) ([A-Z]+)", sec.name)
            if match and match.group(1).replace(" ", "_") in expected:
                owner = match.group(1).replace(" ", "_")
                composites.setdefault(owner, []).append(sec.name)
        regions[owner] = regions.get(owner, 0) + len(sec.connectivity)
    return regions, composites


def verify_split_gtm(gtm: str, stats: dict, cfx_bin_dir: str | None, workdir: str) -> dict:
    """Re-import the written GTM and confirm nodes/regions survived unchanged."""
    mesh = load_cgns(gtm_to_cgns(gtm, workdir, cfx_bin_dir))
    regions, composites = _collapse_split_primitives(mesh.faces, stats["regions_2d"])
    problems = []
    if len(mesh.coords) != stats["n_nodes"]:
        problems.append(f"node count {len(mesh.coords)} != {stats['n_nodes']} (GGI nodes merged?)")
    n_hex = sum(len(s.connectivity) for s in mesh.volumes)
    if n_hex != stats["n_hex"]:
        problems.append(f"hex count {n_hex} != {stats['n_hex']}")
    for name, count in stats["regions_2d"].items():
        if regions.get(name) != count:
            problems.append(f"region {name}: {regions.get(name)} faces != {count}")
    unexpected = sorted(set(regions) - set(stats["regions_2d"]))
    if unexpected:
        problems.append("unexpected regions: " + ", ".join(unexpected))
    if regions.get(stats["tipband_name"]) != regions.get(BLADE_TIP_SECTION.replace(" ", "_")):
        problems.append("Shroud_TipBand and BLD_SHROUD_TIP face counts differ")
    if problems:
        raise SplitError("Split GTM verification failed: " + "; ".join(problems))
    return {"verified": True, "n_nodes": int(len(mesh.coords)), "n_hex": int(n_hex),
            "regions_2d": regions, "split_composites": composites}


def split_gtm(gtm_in: str, gtm_out: str, cfx_bin_dir: str | None = None,
              tipband_name: str = TIPBAND_NAME, verify: bool = False, keep_temp: bool = False) -> dict:
    started = time.time()
    tmp = tempfile.mkdtemp(prefix="cfx_shroud_split_")
    try:
        mesh = load_cgns(gtm_to_cgns(os.path.abspath(gtm_in), tmp, cfx_bin_dir))
        result = split_mesh(mesh, tipband_name=tipband_name)
        cfx5_path = os.path.join(tmp, "split.cfx5")
        write_cfx5(cfx5_path, result)
        out_dir = os.path.dirname(os.path.abspath(gtm_out))
        os.makedirs(out_dir, exist_ok=True)
        if os.path.exists(gtm_out):
            os.remove(gtm_out)
        _run([cfx_tool(cfx_bin_dir, "cfx5gtmconv"), "-o", "-ig", "-n -D", "-icem", cfx5_path,
              os.path.abspath(gtm_out)], cwd=tmp)
        if not os.path.isfile(gtm_out):
            raise SplitError("cfx5gtmconv did not write the split GTM")
        stats = dict(result.stats)
        stats["input_gtm"] = os.path.abspath(gtm_in)
        stats["output_gtm"] = os.path.abspath(gtm_out)
        if verify:
            verify_dir = os.path.join(tmp, "verify")
            os.makedirs(verify_dir)
            stats["verification"] = verify_split_gtm(gtm_out, stats, cfx_bin_dir, verify_dir)
        stats["elapsed_seconds"] = round(time.time() - started, 3)
        return stats
    finally:
        if keep_temp:
            print(f"Temporary files kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Split Shroud_TipBand from a TurboGrid GTM (exact hex-column marching).")
    parser.add_argument("--gtm", required=True, help="Input TurboGrid .gtm")
    parser.add_argument("--out-gtm", required=True, help="Output split .gtm")
    parser.add_argument("--cfx-bin-dir", default=None, help="Directory containing cfx5gtmconv/cfx5export")
    parser.add_argument("--tipband-name", default=TIPBAND_NAME)
    parser.add_argument("--report", default=None, help="Write split statistics as JSON")
    parser.add_argument("--verify", action="store_true", help="Re-import the output GTM and check regions/nodes")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args(argv)
    try:
        stats = split_gtm(args.gtm, args.out_gtm, args.cfx_bin_dir, args.tipband_name, args.verify, args.keep_temp)
    except SplitError as exc:
        print(f"SPLIT FAILED: {exc}", file=sys.stderr)
        return 2
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)
    print("Split GTM summary:")
    for key in ("n_nodes", "n_hex", "n_btip", "n_shroud_tipband", "n_shroud_passage_main",
                "tip_layers_min", "tip_layers_max", "h_tip_min_mm", "h_tip_mean_mm", "h_tip_max_mm",
                "elapsed_seconds"):
        print(f"  {key}: {stats[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
