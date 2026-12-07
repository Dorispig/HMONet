"""Regression tests for dataset catalog."""

from src.data.generation.dataset_naming import build_dataset_name, parse_dataset_name
from src.data.generation import (
    make_dataset_parametric_2d as generator_2d,
    make_dataset_parametric_2d as gen,
)
import pytest
import contextlib
import io
import tempfile
import numpy as np
import yaml
from pathlib import Path
from src.data.dataset import ParametricDataset2D, read_dataset_metadata
from src.data.mesh.sampling import sample_boundary, boundary_indices
from src.evaluation.configuration import create_geometry


class TestDatasetNaming:
    def test_round_trip_for_two_and_three_dimensions(self):
        cases = (
            ("air_t", "int", 1, 500, (21, 21)),
            ("swb_a", "extrapolation", 2, 500, (21, 21, 21)),
        )
        for boundary, split, version, size, grid in cases:
            name = build_dataset_name(boundary, split, version, size, *grid)
            parsed = parse_dataset_name(name, len(grid))
            assert (parsed["boundary"]) == (boundary)
            assert (parsed["version"]) == (version)
            assert (parsed["size"]) == (size)
            assert (parsed["grid_shape"]) == (grid)

    def test_invalid_components_are_rejected_without_silent_casts(self):
        invalid_calls = (
            ("bad/name", "int", 0, 10, 21, 20),
            ("air_t", "int", 0, 10, 21.5, 20),
            ("air_t", "int", 0, 10, True, 20),
            ("air_t", "int", 0, 10, 21),
            ("air_t", "int", 0, 10, 21, 20, 5, 4),
        )
        for arguments in invalid_calls:
            with pytest.raises(ValueError):
                build_dataset_name(*arguments)
        for dimension in (1, 4, 2.5, True):
            with pytest.raises(ValueError):
                parse_dataset_name("air_t_int_1_10_21_21", dimension)

    def test_airfoil_default_matches_current_training_grid(self):
        specification = generator_2d.DATASET_FAMILIES["circle_airfoil_t"]
        assert (specification["grid_shape"]) == ([41, 41])
        assert (
            generator_2d.build_dataset_name(
                "circle_airfoil_t",
                "interpolation",
                1,
                500,
                21,
                21,
            )
        ) == ("air_t_int_1_500_21_21")


class TestDatasetFamily:
    def test_default_selection_contains_nine_41_by_41_families(self):
        assert [item[0] for item in gen.SELECTED_DATASETS] == [
            "circle_airfoil_t", "eccentric_semiannulus", "rect_top_semiellipse",
            "rounded_u_notch_compact", "smooth_constricted_channel",
            "variable_width_s_channel", "symmetric_convex_tri", "gear_spline",
            "four_convex_arcs",
        ]
        assert all(item[1:] == ("extrapolation", 1, 41, 41) for item in gen.SELECTED_DATASETS)

    def test_family_defaults_and_endpoints(self):
        for family, prefix, grid in [
            ("rect_top_semiellipse", "rse", [41, 41]),
            ("eccentric_semiannulus", "esa", [41, 41]),
            ("symmetric_convex_tri", "tri_p", [41, 41]),
            ("gear_spline", "gsp_a", [41, 41]),
            ("four_convex_arcs", "fca_a", [41, 41]),
        ]:
            spec = gen.DATASET_FAMILIES[family]
            assert (spec["grid_shape"]) == (grid)
            for split in ("int", "ext"):
                with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
                    io.StringIO()
                ):
                    path = gen.generate_dataset(
                        family, split, size=4, output_dir=tmp, timing_samples=0
                    )
                    assert (path.name) == (f"{prefix}_{split}_1_4_{grid[0]}_{grid[1]}")
                    meta = read_dataset_metadata(path)
                    assert meta["all_pde_converged"]
                    assert (meta["interval_sample_counts"]) == (
                        [2, 2] if split == "int" else [4]
                    )
                    numeric = np.load(path / "dataset.npy", allow_pickle=True)
                    geometric = np.load(
                        path / "boundary_geometry.npy", allow_pickle=True
                    )
                    for n, g in zip(numeric, geometric):
                        assert (n["sample_id"]) == (g["sample_id"])
                        assert (n["dataset_id"]) == (g["dataset_id"])
                        value = g["parameters"][spec["parameter"]]
                        boundary, _ = create_geometry(
                            2,
                            {
                                "boundary_type": spec["function"],
                                "parameter": spec["parameter"],
                                "fixed_parameters": spec["fixed_parameters"],
                            },
                            value,
                        )
                        expected = sample_boundary(boundary, grid)
                        np.testing.assert_allclose(
                            n["boundary_points"], expected, atol=1e-7
                        )
                        np.testing.assert_allclose(
                            n["mesh_points"][boundary_indices(grid)],
                            expected,
                            atol=1e-7,
                        )
                    for need in (True, False):
                        dataset = ParametricDataset2D(path, load_boundary=need)
                        assert (len(dataset)) == (4)

    def test_evaluation_cases_use_reference_values_and_canonical_names(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load(
            (root / "configs/2D/evaluate.yaml").read_text(encoding="utf-8")
        )
        expected = {
            "air_t_ext_1_500_21_21": [0.62, 0.65],
            "air_t_ext_1_500_41_41": [0.62, 0.65],
            "esa_ext_1_500_41_41": [0.72, 0.75],
            "fca_a_ext_1_500_41_41": [125.0, 130.0],
            "gsp_a_ext_1_500_41_41": [0.19, 0.20],
            "rse_ext_1_500_41_41": [0.42, 0.46, 0.50, 0.55, 0.60],
            "run_ext_1_500_41_41": [1.52, 1.55],
            "scc_ext_1_500_41_41": [0.42, 0.45, 0.47],
            "tri_p_ext_1_500_41_41": [0.42, 0.48],
            "vsc_ext_1_500_41_41": [0.85, 0.90, 0.95],
        }
        assert set(config["evaluation"]["default_cases"]) | {"air_t_ext_1_500_21_21"} == set(expected)
        for name, values in expected.items():
            case = config["cases"][name]
            assert (case["values"]) == (values)
            for value in values:
                boundary, parameters = create_geometry(2, case, value)
                assert (parameters[case["parameter"]]) == (value)
                assert np.isfinite(sample_boundary(boundary, case["train_grid"])).all()

    def test_apex_and_semicircle_geometry(self):
        tri = gen.DATASET_GENERATORS["symmetric_convex_tri"](protrusion_distance=0.3)
        np.testing.assert_allclose(tri.bottom(0.5), [0.5, -0.3])
        np.testing.assert_allclose(tri.top(0.5), [0.5, 1.3])
        esa = gen.DATASET_GENERATORS["eccentric_semiannulus"](inner_center_x=0.7)
        np.testing.assert_allclose(esa.bottom(0.5), [0.7, 0.1])
        np.testing.assert_allclose(esa.top(0.5), [0.5, 0.5])
        rse = gen.DATASET_GENERATORS["rect_top_semiellipse"](semi_minor_axis=0.0)
        np.testing.assert_allclose(rse.top.sample(20)[:, 1], 1.0)


FAMILIES = ["smooth_constricted_channel", "variable_width_s_channel", "rounded_u_notch_compact"]


class TestStressDataset:
    def test_evaluation_configuration(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load(
            (root / "configs/2D/evaluate.yaml").read_text(encoding="utf-8")
        )
        case_names = ["air_t_ext_1_500_21_21", *config["evaluation"]["default_cases"]]
        cases = {name: config["cases"][name] for name in case_names}
        assert set(cases) == {
            "air_t_ext_1_500_21_21",
            "air_t_ext_1_500_41_41",
            "esa_ext_1_500_41_41",
            "fca_a_ext_1_500_41_41",
            "gsp_a_ext_1_500_41_41",
            "rse_ext_1_500_41_41",
            "run_ext_1_500_41_41",
            "scc_ext_1_500_41_41",
            "tri_p_ext_1_500_41_41",
            "vsc_ext_1_500_41_41",
        }
        for case in cases.values():
            boundary_type = case["boundary_type"]
            family = (
                "rounded_u_notch_compact"
                if boundary_type == "rounded_u_notch"
                else boundary_type
            )
            specification = gen.DATASET_FAMILIES[family]
            assert case["parameter"] == specification["parameter"]
            for value in case["values"]:
                boundary, _ = create_geometry(2, case, value)
                boundary.validate()

    def test_parallel_identity_and_numerics(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ):
            paths = []
            for workers in [1, 2]:
                paths.append(
                    gen.generate_dataset(
                        FAMILIES[0],
                        "int",
                        size=4,
                        nx=9,
                        ny=9,
                        workers=workers,
                        timing_samples=0,
                        output_dir=Path(tmp) / str(workers),
                    )
                )
            data = [np.load(p / "dataset.npy", allow_pickle=True) for p in paths]
            for i in range(4):
                np.testing.assert_allclose(
                    data[0][i]["mesh_points"], data[1][i]["mesh_points"]
                )
            for path in paths:
                geom = np.load(path / "boundary_geometry.npy", allow_pickle=True)
                for i, row in enumerate(geom):
                    assert (row["sample_id"]) == (i)
                    assert (row["dataset_id"]) == (
                        data[paths.index(path)][i]["dataset_id"]
                    )
                assert (read_dataset_metadata(path)["size"]) == (4)
                assert (len(ParametricDataset2D(path, load_boundary=True))) == (4)
                assert (len(ParametricDataset2D(path, load_boundary=False))) == (4)
