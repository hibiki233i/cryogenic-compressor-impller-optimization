"""Offline tests for the tip-clearance slip correction (no ANSYS, no h5py)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tip_clearance import BUNDLED_TEMPLATE, TipSlipOptions, case_options, turbogrid_template_for_case
from tip_clearance import ccl, pipeline, tst
from tip_clearance.split_tipband import (
    CFX5_MAGIC,
    MeshData,
    Section,
    SplitError,
    local_face_index,
    split_mesh,
    write_cfx5,
    CFX5_FACE_IDS,
    CGNS_HEX_FACES,
)

ROOT = Path(__file__).resolve().parents[1]
READBACK_CCL = ROOT / "sliptip_las_temre_readback.ccl"
# 2D regions of the split ParetoCase_02_F05 mesh (verified on CFX 25.1).
SPLIT_REGIONS = [
    "BLD_HIGH_GEO_HIGH", "BLD_HIGH_GEO_LOW", "BLD_LOW_GEO_HIGH", "BLD_LOW_GEO_LOW", "BLD_SHROUD_TIP",
    "HUB_INBlock", "HUB_OUTBlock", "HUB_Passage", "INFLOW_INBlock", "OUTFLOW_OUTBlock",
    "PER1_INBlock", "PER1_OUTBlock", "PER1_Passage", "PER2_INBlock", "PER2_OUTBlock", "PER2_Passage",
    "SHROUD_INBlock", "SHROUD_OUTBlock", "SHROUD_Passage", "Shroud_TipBand",
    "SHROUD_TIP_GGI_SIDE_1_Passage", "SHROUD_TIP_GGI_SIDE_2_Passage",
]


# --------------------------------------------------------------------------
# Synthetic TurboGrid-like mesh: inlet block + passage with a separate tip-gap
# block (own nodes, coincident with the passage on its GGI sides).
# --------------------------------------------------------------------------
def build_synthetic_mesh(gap_layers=4, nx=6, ny=5, blade_layers=3, ni=2, box=(2, 4, 2, 3),
                         dx=0.002, dy=0.002, dz=0.001, dz_gap=0.0002, inlet_shift=0.0):
    i0, i1, j0, j1 = box
    kb, nz = blade_layers, blade_layers + gap_layers
    coords: list = []
    ids: dict = {}

    def z_of(k):
        return k * dz if k <= kb else kb * dz + (k - kb) * dz_gap

    def node(block, i, j, k):
        key = (block, i, j, k)
        if key not in ids:
            x = i * dx + (inlet_shift if block == "I" and i == 0 else 0.0)
            coords.append((x, j * dy, z_of(k)))
            ids[key] = len(coords)
        return ids[key]

    def hexa(block, i, j, k):
        bottom = [node(block, i, j, k), node(block, i + 1, j, k), node(block, i + 1, j + 1, k), node(block, i, j + 1, k)]
        top = [node(block, i, j, k + 1), node(block, i + 1, j, k + 1), node(block, i + 1, j + 1, k + 1), node(block, i, j + 1, k + 1)]
        return bottom + top

    in_box = lambda i, j: i0 <= i < i1 and j0 <= j < j1  # noqa: E731
    inlet_cells = [("I", i, j, k) for i in range(-ni, 0) for j in range(ny) for k in range(nz)]
    passage_cells = [("P", i, j, k) for i in range(nx) for j in range(ny) for k in range(nz) if not in_box(i, j)]
    gap_cells = [("G", i, j, k) for i in range(i0, i1) for j in range(j0, j1) for k in range(kb, nz)]
    gid: dict = {}
    inlet_conn = []
    for cell in inlet_cells:
        gid[cell] = len(gid) + 1
        inlet_conn.append(hexa(*cell))
    main_conn = []
    for cell in passage_cells + gap_cells:
        gid[cell] = len(gid) + 1
        main_conn.append(hexa(*cell))
    n_hex = len(gid)

    def section(name, cells, face, start):
        quads = [np.asarray(hexa(*c))[CGNS_HEX_FACES[face]] for c in cells]
        return Section(name, 7, start, np.asarray(quads, dtype=np.int64),
                       np.asarray([gid[c] for c in cells], dtype=np.int64))

    face_specs = [
        ("OUTFLOW INBlock", [c for c in inlet_cells if c[1] == -1], 2),
        ("INFLOW Passage", [c for c in passage_cells if c[1] == 0], 4),
        ("HUB Passage", [c for c in passage_cells if c[3] == 0], 0),
        ("BLD SHROUD TIP", [c for c in gap_cells if c[3] == kb], 0),
        ("SHROUD Passage", [c for c in passage_cells + gap_cells if c[3] == nz - 1], 5),
        ("SHROUD TIP GGI SIDE 1 Passage", [c for c in gap_cells if c[2] == j0], 1),
        ("SHROUD TIP GGI SIDE 2 Passage", [c for c in passage_cells if c[2] == j0 - 1 and i0 <= c[1] < i1 and c[3] >= kb], 3),
    ]
    start = n_hex + 1
    faces = []
    for name, cells, face in face_specs:
        faces.append(section(name, cells, face, start))
        start += len(cells)
    mesh = MeshData(
        coords=np.asarray(coords, dtype=np.float64),
        volumes=[Section("Inlet", 17, 1, np.asarray(inlet_conn, dtype=np.int64)),
                 Section("Passage Main", 17, len(inlet_conn) + 1, np.asarray(main_conn, dtype=np.int64))],
        faces=faces,
    )
    return mesh, {"ny": ny, "nz": nz, "box_faces": (i1 - i0) * (j1 - j0), "dz_gap": dz_gap}


class HexFaceConventionTests(unittest.TestCase):
    def test_cgns_faces_map_to_cfx5_tensor_face_ids(self):
        # unit cube in CGNS HEXA_8 order; CFX-5 ids: 1=i0 2=i1 3=j0 4=j1 5=k0 6=k1
        cube = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
        expected = {(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4, (2, 0): 5, (2, 1): 6}
        for face, cfx_id in zip(CGNS_HEX_FACES, CFX5_FACE_IDS):
            pts = cube[face]
            axis = next(a for a in range(3) if len(set(pts[:, a])) == 1)
            self.assertEqual(expected[(axis, int(pts[0, axis]))], int(cfx_id))

    def test_local_face_index_rejects_foreign_quad(self):
        hexes = np.arange(1, 9, dtype=np.int64)[None, :]
        self.assertEqual(int(local_face_index(hexes, np.array([[5, 6, 7, 8]]))[0]), 5)
        with self.assertRaises(SplitError):
            local_face_index(hexes, np.array([[1, 2, 7, 8]]))


class SplitMeshTests(unittest.TestCase):
    def test_marches_any_number_of_gap_layers(self):
        for layers in (1, 3, 7, 12):
            mesh, info = build_synthetic_mesh(gap_layers=layers)
            result = split_mesh(mesh)
            stats = result.stats
            self.assertEqual((stats["tip_layers_min"], stats["tip_layers_max"]), (layers, layers))
            self.assertEqual(stats["n_btip"], info["box_faces"])
            self.assertEqual(stats["n_shroud_tipband"], stats["n_btip"])
            self.assertAlmostEqual(stats["h_tip_mean_mm"], layers * info["dz_gap"] * 1000.0, places=9)
            regions = dict(result.regions_2d)
            self.assertEqual(len(regions["Shroud_TipBand"]), info["box_faces"])
            self.assertEqual(stats["regions_2d"]["SHROUD_Passage"] + info["box_faces"], 6 * 5)

    def test_glues_only_inlet_interface_and_keeps_ggi_nodes(self):
        mesh, info = build_synthetic_mesh()
        result = split_mesh(mesh)
        self.assertEqual(result.stats["n_nodes_glued"], (info["ny"] + 1) * (info["nz"] + 1))
        names = [name for name, _ in result.regions_2d]
        self.assertNotIn("OUTFLOW_INBlock", names)
        self.assertNotIn("INFLOW_Passage", names)
        self.assertIn("SHROUD_TIP_GGI_SIDE_1_Passage", names)
        # GGI sides: identical coordinates, disjoint node ids
        side = {n: mesh.face(n) for n in ("SHROUD TIP GGI SIDE 1 Passage", "SHROUD TIP GGI SIDE 2 Passage")}
        a, b = (np.unique(s.connectivity) for s in side.values())
        self.assertFalse(set(a) & set(b))
        key = lambda ids: sorted(map(tuple, np.round(mesh.coords[ids - 1] * 1e7).astype(int)))  # noqa: E731
        self.assertEqual(key(a), key(b))
        rounded = np.round(result.coords * 1e7).astype(np.int64)
        self.assertLess(len(np.unique(rounded, axis=0)), len(result.coords))

    def test_tipband_faces_are_top_faces_of_gap_columns(self):
        result = split_mesh(build_synthetic_mesh()[0])
        regions = dict(result.regions_2d)
        self.assertTrue(np.all(regions["Shroud_TipBand"][:, 1] == 6))
        self.assertTrue(np.all(regions["BLD_SHROUD_TIP"][:, 1] == 5))
        tip_cells = set(regions["BLD_SHROUD_TIP"][:, 0])
        self.assertFalse(tip_cells & set(regions["Shroud_TipBand"][:, 0]))  # different column ends

    def test_column_must_land_on_shroud(self):
        mesh, info = build_synthetic_mesh(gap_layers=2)
        shroud = mesh.face("SHROUD Passage")
        keep = shroud.parents <= len(mesh.volumes[0].connectivity) + len(mesh.volumes[1].connectivity) - info["box_faces"] * 2
        mesh.faces[mesh.faces.index(shroud)] = Section(shroud.name, 7, shroud.start, shroud.connectivity[keep], shroud.parents[keep])
        with self.assertRaisesRegex(SplitError, "not on SHROUD Passage"):
            split_mesh(mesh)

    def test_glue_requires_coincident_nodes(self):
        mesh, _ = build_synthetic_mesh(inlet_shift=1e-4)
        with self.assertRaisesRegex(SplitError, "Coordinate mismatch"):
            split_mesh(mesh)

    def test_writes_cfx5_with_single_volume_region(self):
        result = split_mesh(build_synthetic_mesh()[0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.cfx5"
            write_cfx5(str(path), result)
            lines = path.read_text().splitlines()
        n_nodes, n_hex, n_regions = len(result.coords), len(result.hexes), len(result.regions_2d)
        self.assertEqual(lines[0], CFX5_MAGIC)
        self.assertEqual(lines[1], "Version number: 5.6D")
        self.assertEqual(lines[2].split(), [str(n_nodes), "0", "0", str(n_hex), "0", "1", str(n_regions)])
        r1 = 3 + n_nodes + n_hex
        self.assertEqual(lines[r1], f"{n_hex} R1")
        cursor = r1 + 1 + -(-n_hex // 10)
        seen = []
        while cursor < len(lines):
            count, name = lines[cursor].split(" ", 1)
            seen.append(name)
            cursor += 1 + -(-2 * int(count) // 10)
        self.assertEqual(seen, [name for name, _ in result.regions_2d])

    def test_verify_split_gtm_folds_disconnected_getmesh_primitives(self):
        from tip_clearance import split_tipband as st
        faces = [
            Section("BLD_HIGH_GEO_LOW A", 7, 11, np.zeros((1077, 4), dtype=np.int64)),
            Section("BLD_HIGH_GEO_LOW B", 7, 1088, np.zeros((77, 4), dtype=np.int64)),
            Section("BLD_SHROUD_TIP", 7, 1165, np.zeros((10, 4), dtype=np.int64)),
            Section("Shroud_TipBand", 7, 1175, np.zeros((10, 4), dtype=np.int64)),
        ]
        expected = {"BLD_HIGH_GEO_LOW": 1154, "BLD_SHROUD_TIP": 10, "Shroud_TipBand": 10}
        regions, composites = st._collapse_split_primitives(faces, expected)
        self.assertEqual(regions, expected)
        self.assertEqual(composites, {"BLD_HIGH_GEO_LOW": ["BLD_HIGH_GEO_LOW A", "BLD_HIGH_GEO_LOW B"]})
        extra_regions, _ = st._collapse_split_primitives(
            faces + [Section("Primitive 2D", 7, 1185, np.zeros((3, 4), dtype=np.int64))], expected
        )
        self.assertIn("Primitive_2D", extra_regions)


# --------------------------------------------------------------------------
# CCL
# --------------------------------------------------------------------------
def _build(text, **overrides):
    kwargs = dict(regions=SPLIT_REGIONS, htip_mm=0.813374866, p_out_pa=11.5, rpm=10500.0, sigma_v=0.9, sigma_t=0.7,
                  solver_input_file="D:/runs/Run_001/Impeller.def")
    kwargs.update(overrides)
    return ccl.build_tip_slip_ccl(text, **kwargs)


def _boundary(text, name):
    root = ccl.parse_ccl(text)
    domain = root.block("FLOW").block("DOMAIN")
    return root, domain, domain.block("BOUNDARY", name)


def _orig_def_variant() -> str:
    """Like ParetoCase sliptip_las_temre.def: slip shear on the whole shroud, no shroudtip."""
    root, domain, shroud_tip = _boundary(READBACK_CCL.read_text(encoding="utf-8"), "shroudtip")
    domain.remove_block(shroud_tip)
    momentum = domain.block("BOUNDARY", "R1 Shroud").path("BOUNDARY CONDITIONS", "MASS AND MOMENTUM")
    momentum.children = [ccl.Param("Option", "Specified Shear"), ccl.Block("SHEAR STRESS", children=[
        ccl.Param("Option", "Cartesian Components"), ccl.Param("xValue", "ShroudShearX"),
        ccl.Param("yValue", "ShroudShearY"), ccl.Param("zValue", "ShroudShearZ")])]
    return ccl.dump_ccl(root)


class CclTests(unittest.TestCase):
    def test_round_trip_preserves_templates(self):
        for path in (BUNDLED_TEMPLATE, READBACK_CCL):
            text = path.read_text(encoding="utf-8")
            dumped = ccl.dump_ccl(ccl.parse_ccl(text))
            self.assertEqual([l for l in dumped.splitlines() if l.strip()], [l for l in text.splitlines() if l.strip()])

    def test_continuation_lines_are_joined(self):
        root = ccl.parse_ccl(BUNDLED_TEMPLATE.read_text(encoding="utf-8"))
        blade = root.block("FLOW").block("DOMAIN").block("BOUNDARY", "R1 Blade")
        self.assertEqual(blade.get("Location"), "BLD_HIGH_GEO_HIGH,BLD_HIGH_GEO_LOW,BLD_LOW_GEO_HIGH,BLD_LOW_GEO_LOW")

    def test_region_mapping_rules(self):
        self.assertEqual(ccl.map_region("INBlock HUB", SPLIT_REGIONS), ["HUB_INBlock"])
        self.assertEqual(ccl.map_region("Passage SHROUD", SPLIT_REGIONS), ["SHROUD_Passage"])
        self.assertEqual(ccl.map_region("SHROUD TIP GGI SIDE 2", SPLIT_REGIONS), ["SHROUD_TIP_GGI_SIDE_2_Passage"])
        self.assertEqual(ccl.map_region("BLD HIGH", SPLIT_REGIONS), ["BLD_HIGH_GEO_HIGH", "BLD_HIGH_GEO_LOW"])
        self.assertEqual(ccl.map_region("BLD SHROUD TIP", SPLIT_REGIONS), ["BLD_SHROUD_TIP"])
        self.assertEqual(ccl.map_region("Shroud_TipBand", SPLIT_REGIONS), ["Shroud_TipBand"])
        self.assertEqual(ccl.map_region("SHROUD", SPLIT_REGIONS), ["SHROUD_INBlock", "SHROUD_OUTBlock", "SHROUD_Passage"])
        with self.assertRaises(ccl.CclError):
            ccl.map_region("ShroudTwall", SPLIT_REGIONS)

    def assert_tip_slip_case(self, text, info):
        report = ccl.verify_tip_slip_ccl(text, htip_mm=0.813374866, p_out_pa=11.5, rpm=10500.0)
        self.assertTrue(report["ok"], report["problems"])
        root, domain, _ = _boundary(text, "shroudtip")
        self.assertEqual(domain.get("Location"), "R1")
        exprs = root.path("LIBRARY", "CEL", "EXPRESSIONS")
        self.assertEqual(exprs.get("hTip"), "0.81337487 [mm]")
        self.assertEqual((exprs.get("sigmaV"), exprs.get("sigmaT")), ("0.9", "0.7"))
        self.assertEqual(exprs.get("omega"), "MySpeed")
        shroud = domain.block("BOUNDARY", "R1 Shroud")
        self.assertEqual(shroud.get("Location"), "SHROUD_INBlock,SHROUD_OUTBlock,SHROUD_Passage")
        self.assertEqual(shroud.path("BOUNDARY CONDITIONS", "WALL ROUGHNESS").get("Option"), "Rough Wall")
        tip = domain.block("BOUNDARY", info["boundaries"]["shroud_tip"])
        self.assertEqual((tip.get("Location"), tip.get("Coord Frame")), ("Shroud_TipBand", "Coord 0"))
        run = root.path("SIMULATION CONTROL", "EXECUTION CONTROL", "RUN DEFINITION")
        self.assertEqual(run.get("Solver Input File"), "D:/runs/Run_001/Impeller.def")

    def test_hybrid_project_readback_is_normalised(self):
        # Project readback CCL mixes unsplit names with Shroud_TipBand and hard-codes hTip/omega/P_out.
        text, info = _build(READBACK_CCL.read_text(encoding="utf-8"))
        self.assert_tip_slip_case(text, info)
        self.assertEqual(info["location_map"]["R1 Blade"]["to"],
                         ["BLD_HIGH_GEO_HIGH", "BLD_HIGH_GEO_LOW", "BLD_LOW_GEO_HIGH", "BLD_LOW_GEO_LOW"])
        outlet = _boundary(text, "R1 Outlet")[2]
        self.assertEqual(outlet.path("BOUNDARY CONDITIONS", "MASS AND MOMENTUM").get("Relative Pressure"), "MyBackPressure")

    def test_whole_shroud_slip_template_gets_dedicated_tipband(self):
        text, info = _build(_orig_def_variant())
        self.assert_tip_slip_case(text, info)
        self.assertIn("'shroudtip' was created", " ".join(info["warnings"]))

    def test_cfx_pre_region_name_is_rebound(self):
        root, _, tip = _boundary(READBACK_CCL.read_text(encoding="utf-8"), "shroudtip")
        tip.set("Location", "ShroudTwall")
        text, info = _build(ccl.dump_ccl(root))
        self.assert_tip_slip_case(text, info)
        self.assertEqual(info["location_map"]["shroudtip"], {"from": "ShroudTwall", "to": ["Shroud_TipBand"]})

    def test_bundled_template_builds(self):
        text, info = _build(BUNDLED_TEMPLATE.read_text(encoding="utf-8"), profile_csv="E:\\data\\Twall.csv")
        self.assert_tip_slip_case(text, info)
        self.assertEqual(info["profile_files"], [{"function": "R1 Shroud", "file": "E:/data/Twall.csv"}])

    def test_template_errors_are_reported(self):
        base = READBACK_CCL.read_text(encoding="utf-8")
        with self.assertRaisesRegex(ccl.CclError, "without a boundary"):
            _build(base, regions=SPLIT_REGIONS + ["EXTRA_REGION"])
        with self.assertRaisesRegex(ccl.CclError, "TipShearX"):
            _build(base.replace("TipShearX = -1 * TipScaleFactor * SlipUTip\n", ""))
        with self.assertRaisesRegex(ccl.CclError, "no counterpart"):
            _build(base.replace("Location = INBlock HUB,", "Location = NOSUCH HUB,"))
        with self.assertRaises(ccl.CclError):
            _build(base, sigma_v=1.5)

    def test_verify_flags_wrong_walls(self):
        text, _ = _build(READBACK_CCL.read_text(encoding="utf-8"))
        broken = text.replace("Option = Counter Rotating Wall", "Option = Stationary Wall").replace(
            "hTip = 0.81337487 [mm]", "hTip = 0.7 [mm]")
        report = ccl.verify_tip_slip_ccl(broken, htip_mm=0.813374866, p_out_pa=11.5, rpm=10500.0)
        self.assertFalse(report["ok"])
        self.assertTrue(any("hTip" in p for p in report["problems"]))
        self.assertTrue(any("Counter Rotating" in p for p in report["problems"]))


# --------------------------------------------------------------------------
# TurboGrid state
# --------------------------------------------------------------------------
TST = (
    "BLADE SET:\r\n  SHROUD TIP:\r\n    Option = Normal Distance\r\n    Tip Clearance = {TIP_CLEARANCE} [m]\r\n"
    "  END\r\nEND\r\nMESH DATA:\r\n  Hub Tip Distribution Option = End Ratio\r\n"
    "  Number Of Constant Shroud Tip Elements = 0\r\n  Number Of Hub Tip Elements = 4\r\n"
    "  Number Of Shroud Tip Elements = 8\r\n  Shroud Tip Distribution Option = Element Count and Size\r\n"
    "  BLADE MESH DATA:Main blade\r\n    Number Of Leading Edge Shroud Tip Elements = 2\r\n"
    "    Override Shroud Tip Element Count Calculation = Off\r\n  END\r\nEND\r\n"
)


class TstTests(unittest.TestCase):
    def test_reads_mesh_data_layers(self):
        info = tst.read_tip_layers(TST)
        self.assertEqual((info.layers, info.distribution, info.constant_layers), (8, "Element Count and Size", 0))

    def test_override_changes_exactly_one_line(self):
        patched = tst.apply_tip_layers(TST, 12)
        diff = [(a, b) for a, b in zip(TST.splitlines(True), patched.splitlines(True)) if a != b]
        self.assertEqual(diff, [("  Number Of Shroud Tip Elements = 8\r\n", "  Number Of Shroud Tip Elements = 12\r\n")])
        self.assertIn("{TIP_CLEARANCE}", patched)
        self.assertEqual(tst.read_tip_layers(patched).layers, 12)

    def test_validation(self):
        for bad in (1, 65, 2.5):
            with self.assertRaises(tst.TstError):
                tst.apply_tip_layers(TST, bad)
        with self.assertRaisesRegex(tst.TstError, "does not use"):
            tst.apply_tip_layers(TST.replace("= Element Count and Size", "= Match Expansion"), 10)
        with self.assertRaisesRegex(tst.TstError, "smaller"):
            tst.apply_tip_layers(TST.replace("Constant Shroud Tip Elements = 0", "Constant Shroud Tip Elements = 6"), 5)
        with self.assertRaises(tst.TstError):
            tst.read_tip_layers("MESH DATA:\n  Number Of Hub Tip Elements = 4\nEND\n")

    def test_tip_clearance_from_shroud_tip_block(self):
        self.assertIsNone(tst.read_shroud_tip_clearance_m(TST))
        self.assertAlmostEqual(tst.read_shroud_tip_clearance_m(TST.replace("{TIP_CLEARANCE} [m]", "0.000813 [m]")), 0.000813)
        self.assertAlmostEqual(tst.read_shroud_tip_clearance_m(TST.replace("{TIP_CLEARANCE} [m]", "0.7 [mm]")), 0.0007)

    def test_prepare_template_only_when_overriding(self):
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "base.tst"
            template.write_bytes(TST.encode())
            run = Path(tmp) / "Run_001"
            self.assertEqual(turbogrid_template_for_case(template, run, {"enabled": False, "tip_layers_mode": "manual"}), template)
            self.assertEqual(turbogrid_template_for_case(template, run, {"enabled": True}), template)
            patched = turbogrid_template_for_case(template, run, {"enabled": True, "tip_layers_mode": "manual", "tip_layers": 6})
            self.assertEqual(patched, run / "turbogrid_template_tip6L.tst")
            self.assertEqual(tst.read_tip_layers_file(patched).layers, 6)
            self.assertEqual(template.read_bytes(), TST.encode())
            self.assertIn(b"\r\n", patched.read_bytes())


# --------------------------------------------------------------------------
# Options + orchestration (ANSYS tools faked)
# --------------------------------------------------------------------------
class OptionsTests(unittest.TestCase):
    def test_from_value_and_case_options(self):
        self.assertIsNone(TipSlipOptions.from_value(None))
        self.assertIsNone(TipSlipOptions.from_value({"enabled": False}))
        options = TipSlipOptions.from_value({"enabled": True, "rpm": 9000, "unknown": 1})
        self.assertEqual(options.rpm, 9000)
        self.assertEqual(options.template_path(), BUNDLED_TEMPLATE)
        self.assertIsNone(options.layer_override())
        case = case_options({"enabled": True, "tip_layers_mode": "manual", "tip_layers": 9}, tip_clearance_m=0.0008)
        self.assertEqual((case.design_tip_clearance_m, case.layer_override()), (0.0008, 9))
        self.assertIsNone(case_options({"enabled": False}, tip_clearance_m=0.0008))

    def test_validate(self):
        self.assertEqual(TipSlipOptions(enabled=True).validate(), [])
        problems = TipSlipOptions(enabled=True, tip_layers_mode="manual", tip_layers=1, sigma_v=0, htip_source="x").validate()
        self.assertEqual(len(problems), 3)

    def test_resolve_htip_sources(self):
        split = {"h_tip_mean_mm": 0.6895, "h_tip_min_mm": 0.669, "h_tip_max_mm": 0.6997}
        design = TipSlipOptions(enabled=True, design_tip_clearance_m=0.0007)
        self.assertEqual(pipeline.resolve_htip(design, split, 0.00071)["source"], "design")
        self.assertAlmostEqual(pipeline.resolve_htip(design, split, None)["value_mm"], 0.7)
        no_design = TipSlipOptions(enabled=True)
        self.assertEqual(pipeline.resolve_htip(no_design, split, 0.00071)["source"], "turbogrid_tst")
        self.assertEqual(pipeline.resolve_htip(no_design, split, None)["source"], "mesh_fallback")
        self.assertEqual(pipeline.resolve_htip(TipSlipOptions(enabled=True, htip_source="mesh"), split, None)["value_mm"], 0.6895)
        manual = pipeline.resolve_htip(TipSlipOptions(enabled=True, htip_source="manual", htip_mm=2.0), split, None)
        self.assertEqual(manual["source"], "manual")
        self.assertTrue(manual["warnings"])

    def test_split_python_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            release = Path(tmp) / "v251"
            bin_dir = release / "CFX" / "bin"
            bin_dir.mkdir(parents=True)
            python = release / "commonfiles" / "CPython" / "3_10" / "winx64" / "Release" / "python" / "python.exe"
            python.parent.mkdir(parents=True)
            python.write_text("")
            self.assertEqual(Path(pipeline.find_split_python("", bin_dir)).resolve(), python.resolve())
            with self.assertRaises(pipeline.TipSlipError):
                pipeline.find_split_python(str(Path(tmp) / "missing.exe"), bin_dir)


class FakeAnsys:
    """Stand-in for split_tipband.py / cfx5gtmconv / cfx5cmds."""

    def __init__(self, layers=10, n_tip=3779):
        self.calls = []
        self.split = {
            "n_btip": n_tip, "n_shroud_tipband": n_tip, "tip_layers_min": layers, "tip_layers_max": layers,
            "h_tip_min_mm": 0.79, "h_tip_mean_mm": 0.80, "h_tip_max_mm": 0.81, "tipband_name": "Shroud_TipBand",
            "regions_2d": {name: 1 for name in SPLIT_REGIONS},
        }
        self.case_ccl = None

    def __call__(self, cmd, cwd, cancel_event=None, timeout=3600.0):
        args = [str(c) for c in cmd]
        tool = Path(args[0]).name
        if len(args) > 1 and args[1].endswith("split_tipband.py"):
            self.calls.append("split")
            Path(args[args.index("--out-gtm") + 1]).write_text("split")
            Path(args[args.index("--report") + 1]).write_text(json.dumps(self.split))
            self.verify_flag = "--verify" in args
        elif tool.startswith("cfx5gtmconv"):
            self.calls.append("gtmconv")
            self.case_ccl = Path(args[4])
            Path(args[3]).write_text("def")
        elif tool.startswith("cfx5cmds"):
            self.calls.append("cmds")
            Path(args[args.index("-text") + 1]).write_text(self.case_ccl.read_text(encoding="utf-8"), encoding="utf-8")
        return ""


class BuildCaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        table = self.tmp / "He3.rgp"
        table.write_text("rgp")
        self.profile = self.tmp / "Twall.csv"
        self.profile.write_text("[Name]\nR1 Shroud\n\n[Spatial Fields]\nx, y, z\n\n[Data]\n"
                                "x [ m ], y [ m ], z [ m ], Temperature [ K ]\n0.1, 0.0, 0.0, 5.0\n")
        self.template = self.tmp / "template.ccl"
        self.template.write_text(BUNDLED_TEMPLATE.read_text(encoding="utf-8").replace(
            "D:/3Helium_gas_lowP_500Pa_500K.rgp", table.as_posix()), encoding="utf-8")
        self.work = self.tmp / "Run_007"
        self.work.mkdir()
        (self.work / "Impeller_Mesh.gtm").write_text("gtm")
        (self.work / "run_turbogrid.tst").write_text(TST.replace("{TIP_CLEARANCE} [m]", "0.000813 [m]"))
        self.fake = FakeAnsys()
        original = pipeline.run_tool
        pipeline.run_tool = self.fake
        self.addCleanup(setattr, pipeline, "run_tool", original)

    def options(self, **changes):
        base = dict(enabled=True, ccl_template=str(self.template), shroud_twall_profile_csv=str(self.profile),
                    split_python=sys.executable, rpm=10000.0, design_tip_clearance_m=0.000813374866)
        base.update(changes)
        return TipSlipOptions(**base)

    def build(self, options):
        return pipeline.build_tip_slip_case(self.work, self.work / "Impeller_Mesh.gtm", self.work / "Impeller.def",
                                            options, 12.0, None, log=lambda message: None)

    def test_builds_verified_def_and_report(self):
        report = self.build(self.options())
        self.assertEqual(self.fake.calls, ["split", "gtmconv", "cmds"])
        self.assertTrue(self.fake.verify_flag)
        self.assertTrue(report["readback"]["ok"])
        self.assertAlmostEqual(report["htip"]["value_mm"], 0.813374866)
        self.assertEqual(report["htip"]["source"], "design")
        self.assertAlmostEqual(report["htip"]["turbogrid_tst_mm"], 0.813)
        self.assertEqual(report["turbogrid"]["configured_layers"], 8)
        self.assertTrue(any("lists 8 tip layers" in w for w in report["warnings"]))
        saved = json.loads((self.work / pipeline.REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(saved["boundary_model"], "tip_slip")
        case = (self.work / pipeline.CASE_CCL_NAME).read_text(encoding="utf-8")
        self.assertIn(f"File Name = {self.profile.resolve().as_posix()}", case)
        self.assertIn("MyBackPressure = 12 [Pa]", case)

    def test_requested_layers_must_match_mesh(self):
        with self.assertRaisesRegex(pipeline.TipSlipError, "12 were requested"):
            self.build(self.options(tip_layers_mode="manual", tip_layers=12))
        report = self.build(self.options(tip_layers_mode="manual", tip_layers=10))
        self.assertEqual(report["layers"]["requested"], 10)

    def test_missing_profile_and_material_table_fail_early(self):
        with self.assertRaisesRegex(pipeline.TipSlipError, "profile not found"):
            self.build(self.options(shroud_twall_profile_csv=str(self.tmp / "none.csv")))
        self.template.write_text(self.template.read_text().replace("He3.rgp", "missing.rgp"))
        with self.assertRaisesRegex(pipeline.TipSlipError, "Material table"):
            self.build(self.options())
        self.assertNotIn("gtmconv", self.fake.calls)

    def test_disabled_options_are_rejected(self):
        with self.assertRaises(pipeline.TipSlipError):
            self.build(TipSlipOptions(enabled=False))


if __name__ == "__main__":
    unittest.main()
