"""Regression tests for evaluation quality selection."""

import pytest
import json
import numpy as np
from src.utils.quality_selection import (
    HEX_METRICS,
    QUAD_METRICS,
    quality_settings,
    selected_quality_plot_metrics,
    selected_quality_metrics,
)
from pathlib import Path
from unittest.mock import patch
from tests import test_evaluation_pipeline as pipeline
from src.data.mesh.sampling import logical_grid
from src.evaluation.configuration import build_parser, evaluation_options, DEFAULTS
from src.evaluation.inference import summarize_inference_samples
from src.evaluation.quality_output import quad_quality_fields
from src.evaluation.quality_3d import surface_quad_quality_fields
from src.evaluation.zoom_3d import generate_zoom
from src.utils.metrics import evaluate_hexahedral_grid_quality, QuadMeshQualityEvaluator
from tests.test_evaluation_pipeline import TestEvaluationPipeline as Pipeline


def _options(**overrides):
    return {
        "compute_grid_quality": True,
        "quality_metrics": "both",
        "quality_switches": {},
        "quality_plot_metrics": [],
        **overrides,
    }


def test_quality_plots_are_disabled_by_default_without_disabling_summaries():
    settings = quality_settings(_options(), 2)
    assert settings["metrics"]
    assert settings["plot_metrics"] == []


def test_quality_plot_selection_is_limited_to_explicit_metrics():
    options = _options(quality_plot_metrics=["scaled_jacobian", "max_angle"])
    assert selected_quality_plot_metrics(options, 2) == (
        "max_angle",
        "scaled_jacobian",
    )


def test_quality_plot_all_expands_to_current_numeric_selection():
    options = _options(quality_plot_metrics=["all"])
    assert selected_quality_plot_metrics(options, 2) == tuple(
        metric for metric in QUAD_METRICS if metric != "cell_area"
    )


def test_quality_plot_metric_must_be_known():
    with pytest.raises(ValueError, match="Unknown quality plot metrics"):
        selected_quality_plot_metrics(_options(quality_plot_metrics=["wrong"]), 2)


def test_3d_quality_plots_route_shared_and_dimension_specific_metrics():
    """A 3-D request may target volumes, slices, or both without an error."""
    options = _options(
        quality_plot_metrics=[
            "minimum_scaled_jacobian",  # volume only
            "scaled_jacobian",  # section only
            "max_angle",  # both
        ]
    )
    assert selected_quality_plot_metrics(options, 3) == (
        "minimum_scaled_jacobian",
        "max_angle",
    )
    assert selected_quality_plot_metrics(options, 3, surface=True) == (
        "max_angle",
        "scaled_jacobian",
    )


def test_3d_quality_plot_all_expands_independently_for_volume_and_slices():
    options = _options(quality_plot_metrics=["all"])
    assert selected_quality_plot_metrics(options, 3) == tuple(
        metric for metric in HEX_METRICS if metric != "cell_area"
    )
    assert selected_quality_plot_metrics(options, 3, surface=True) == tuple(
        metric for metric in QUAD_METRICS if metric != "cell_area"
    )


class TestQualitySelection:
    setup_method = pipeline.TestEvaluationPipeline.setup_method
    teardown_method = pipeline.TestEvaluationPipeline.teardown_method
    configuration = pipeline.TestEvaluationPipeline.configuration
    run_evaluation = pipeline.TestEvaluationPipeline.run_evaluation
    checkpoint = pipeline.TestEvaluationPipeline.checkpoint

    def test_defaults_cli_case_switches_and_validation(self):
        for dimension in (2, 3):
            parser = build_parser(dimension)
            defaults = evaluation_options({}, {}, parser.parse_args([]))
            assert (defaults["inference_warmup_runs"]) == (3)
            assert (defaults["inference_timing_repeats"]) == (10)
            names = QUAD_METRICS if dimension == 2 else HEX_METRICS
            names = tuple(name for name in names if name != "cell_area")
            assert (selected_quality_metrics(defaults, dimension)) == (names)
            config = {"evaluation": {"quality_switches": {"min_angle": False}}}
            args = parser.parse_args(
                [
                    "--quality-metrics",
                    "min_angle,skewness",
                    "--quality-min-angle",
                    "--no-quality-skewness",
                    "--inference-warmup-runs",
                    "2",
                    "--inference-timing-repeats",
                    "7",
                ]
            )
            options = evaluation_options(config, {}, args)
            assert (selected_quality_metrics(options, dimension)) == ("min_angle",)
            assert (options["inference_timing_repeats"]) == (7)
            assert (options["inference_warmup_runs"]) == (2)
            disabled = evaluation_options(
                {}, {}, parser.parse_args(["--no-compute-grid-quality"])
            )
            assert not selected_quality_metrics(disabled, dimension)
            for bad in ("typo", "both,min_angle"):
                with pytest.raises(ValueError):
                    evaluation_options(
                        {}, {}, parser.parse_args(["--quality-metrics", bad])
                    )
            with pytest.raises(ValueError):
                selected_quality_metrics(
                    {"quality_switches": {"min_angle": "false"}}, dimension
                )

    def test_cli_quality_plots_reach_evaluation_options(self):
        parser = build_parser(3)
        defaults = evaluation_options({}, {}, parser.parse_args([]))
        assert defaults["quality_plot_metrics"] == []
        options = evaluation_options(
            {},
            {},
            parser.parse_args(
                ["--quality-plots", "minimum_scaled_jacobian", "scaled_jacobian"]
            ),
        )
        assert options["quality_plot_metrics"] == [
            "minimum_scaled_jacobian",
            "scaled_jacobian",
        ]
        assert selected_quality_plot_metrics(options, 3) == (
            "minimum_scaled_jacobian",
        )
        assert selected_quality_plot_metrics(options, 3, surface=True) == (
            "scaled_jacobian",
        )

    def test_timing_trim_exactly_two_and_short_repeat_fallback(self):
        # Ties at the extremes must not discard every repeated extreme value.
        values = [1, 1, 2, 3, 4, 5, 6, 7, 100, 100]
        mean, info = summarize_inference_samples(values)
        assert (mean) == (16.0)
        assert (info["inference_used_samples"]) == (8)
        assert (info["inference_discarded_samples"]) == (2)
        for values in ([2], [2, 6]):
            mean, info = summarize_inference_samples(values)
            assert (mean) == (np.mean(values))
            assert (info["inference_timing_statistic"]) == ("mean")
        for invalid in ([], [np.nan], [np.inf]):
            with pytest.raises(ValueError):
                summarize_inference_samples(invalid)

    def test_each_metric_matches_full_calculation_on_deformed_grid(self):
        rng = np.random.default_rng(59)
        grid = logical_grid((5, 4, 3)).reshape(3, 4, 5, 3)
        grid += rng.normal(0, 0.22, grid.shape)
        surface = grid[1]
        quad = surface[..., :2].reshape(-1, 2)
        calculators = (
            lambda names: quad_quality_fields(quad, 5, 4, metrics=names)[0],
            lambda names: surface_quad_quality_fields(surface, metrics=names),
            lambda names: evaluate_hexahedral_grid_quality(grid, metrics=names),
        )
        for calculate in calculators:
            full = calculate(None)
            for name, expected in full.items():
                single = calculate([name])
                assert (list(single)) == ([name])
                np.testing.assert_array_equal(single[name], expected)
            assert (calculate([])) == ({})

    def test_disabled_expensive_operations_are_not_called(self):
        grid = logical_grid((3, 3, 3)).reshape(3, 3, 3, 3)
        with patch.object(
            QuadMeshQualityEvaluator, "IntersectingCells", side_effect=AssertionError
        ), patch.object(
            QuadMeshQualityEvaluator,
            "SelfIntersectingCells",
            side_effect=AssertionError,
        ), patch.object(
            QuadMeshQualityEvaluator, "Angle", side_effect=AssertionError
        ):
            fields, _ = quad_quality_fields(
                grid[0, ..., :2].reshape(-1, 2), 3, 3, metrics=["cell_area"]
            )
            np.testing.assert_allclose(fields["cell_area"], 0.25)
        with patch(
            "src.evaluation.quality_3d._segments_intersect_2d",
            side_effect=AssertionError,
        ), patch("numpy.arccos", side_effect=AssertionError):
            fields = surface_quad_quality_fields(grid[0], metrics=["cell_area"])
            np.testing.assert_allclose(fields["cell_area"], 0.25)
        with patch("numpy.linalg.cond", side_effect=AssertionError), patch(
            "numpy.arccos", side_effect=AssertionError
        ):
            fields = evaluate_hexahedral_grid_quality(grid, metrics=["cell_volume"])
            np.testing.assert_allclose(fields["cell_volume"], 0.125)

    def test_quality_off_keeps_mesh_and_slice_images_without_calling_evaluators(self):
        for dim in (2, 3):
            config = self.configuration(dim, ["tfi"], save_plots=True, middle_sections="all")
            with patch(
                "src.evaluation.analysis.compute_quad_quality",
                side_effect=AssertionError,
            ), patch(
                "src.evaluation.analysis.evaluate_hexahedral_grid_quality",
                side_effect=AssertionError,
            ), patch(
                "src.evaluation.analysis.surface_quad_quality_fields",
                side_effect=AssertionError,
            ):
                result = self.run_evaluation(dim, config, "--no-compute-grid-quality")[
                    0
                ]
                group = Path(result["comparison_directory"])
                root = group.parents[1]
                assert (result["metrics"]) == ({"TFI": {}})
                figure = (
                    "mesh_comparison_overview.png"
                    if dim == 2
                    else "volume_mesh_comparison.png"
                )
                assert (group / figure).is_file()
                assert (root / "TFI/mesh_overview.png").is_file()
                assert not list(root.rglob("quality_*.png"))
                assert not list(root.rglob("quality_data.npz"))
                if dim == 3:
                    for section in ("x_mid", "y_mid", "z_mid"):
                        assert (
                        group
                        / "boundary_faces"
                        / section
                        / "middle_section_mesh_overview.png"
                        ).is_file()
                        assert (
                            root
                            / "TFI/boundary_faces"
                            / section
                            / "middle_section_mesh_overview.png"
                        ).is_file()
                again = self.run_evaluation(
                    dim, config, "--no-compute-grid-quality", "--analysis-only"
                )[0]
                assert again["timings"]["TFI"]["cache_hit"]

    def test_selection_changes_reuse_mesh_remove_stale_metrics_and_keep_only_requested(
        self,
    ):
        for dim in (2, 3):
            config = self.configuration(dim, ["pde", "tfi"], middle_sections="all")
            first = self.run_evaluation(dim, config)[0]
            group = Path(first["comparison_directory"])
            with patch(
                "src.evaluation.generation.solve_pde", side_effect=AssertionError
            ):
                selected = self.run_evaluation(
                    dim, config, "--quality-metrics", "min_angle", "--analysis-only"
                )[0]
                assert selected["timings"]["PDE_Winslow"]["cache_hit"]
                with np.load(
                    group / "grid_quality/comparison_quality_data.npz"
                ) as data:
                    assert (set(data.files)) == (
                        {"TFI__min_angle", "PDE_Winslow__min_angle"}
                    )
                if dim == 3:
                    for section in ("x_mid", "y_mid", "z_mid"):
                        with np.load(
                            group
                            / "boundary_faces"
                            / section
                            / "comparison_quality_data.npz"
                        ) as data:
                            assert (set(data.files)) == (
                                {"TFI__min_angle", "PDE_Winslow__min_angle"}
                            )
                    assert not (group / "self_intersection_table.csv").exists()
                self.run_evaluation(
                    dim, config, "--quality-metrics", "none", "--analysis-only"
                )
                assert not (group / "grid_quality/comparison_quality_data.npz").exists()
                assert not list((group.parents[1] / "TFI").rglob("quality_data.npz"))
                self.run_evaluation(
                    dim, config, "--quality-metrics", "both", "--analysis-only"
                )

    def test_3d_volume_only_and_surface_only_selection(self):
        config = self.configuration(3, ["tfi"])
        for metric, volume in (("cell_volume", True), ("aspect_ratio", False)):
            result = self.run_evaluation(3, config, "--quality-metrics", metric)[0]
            group = Path(result["comparison_directory"])
            assert ((group / "grid_quality/comparison_quality_data.npz").is_file()) == (
                volume
            )
            assert (
                (group / "boundary_faces/z_mid/comparison_quality_data.npz").is_file()
            ) == (not volume)

    def test_cell_area_is_globally_suppressed(self):
        for dimension in (2, 3):
            options = {"compute_grid_quality": True, "quality_metrics": "cell_area"}
            assert ("cell_area") not in (
                selected_quality_metrics(options, dimension, surface=dimension == 3)
            )

    def test_configured_zooms_follow_switches_and_prune_disabled_quality(self):
        for dim in (2, 3):
            config = self.configuration(
                dim,
                ["tfi"],
                quality_metrics=["scaled_jacobian"],
                zoom_views=[
                    dict(metric="scaled_jacobian", xlim=[0.2, 0.8], ylim=[0.2, 0.8])
                ],
            )
            first = self.run_evaluation(dim, config)[0]
            group = Path(first["comparison_directory"])
            assert list((group / "zoom_views").rglob("*zoom_metadata.json"))
            with patch(
                "src.evaluation.zoom_3d.surface_quad_quality_fields",
                side_effect=AssertionError,
            ), patch(
                "src.evaluation.zoom_3d.evaluate_hexahedral_grid_quality",
                side_effect=AssertionError,
            ):
                self.run_evaluation(dim, config, "--no-compute-grid-quality")
            for marker in (group / "zoom_views").rglob("*zoom_metadata.json"):
                record = json.loads(marker.read_text(encoding="utf-8"))
                assert (record.get("options", record)["plot"]) == ("mesh")
            assert not list((group / "zoom_views").rglob("local_quality*"))
            # A disabled worst search cannot silently run quality computations.
            self.run_evaluation(
                dim, config, "--no-compute-grid-quality", "--center-on", "worst"
            )

    def test_3d_zooms_only_evaluate_requested_metric_and_mesh_zoom_skips_quality(self):
        config = self.configuration(3, ["tfi"])
        result = self.run_evaluation(3, config, "--no-compute-grid-quality")[0]
        group = Path(result["comparison_directory"])
        for mode in ("slice", "volume"):
            with patch(
                "src.evaluation.zoom_3d.surface_quad_quality_fields",
                side_effect=AssertionError,
            ), patch(
                "src.evaluation.zoom_3d.evaluate_hexahedral_grid_quality",
                side_effect=AssertionError,
            ):
                generate_zoom(group, dict(mode=mode, plot="mesh", save_plots=False))
            metric = "cell_area" if mode == "slice" else "cell_volume"
            with patch(
                "src.evaluation.quality_3d._segments_intersect_2d",
                side_effect=AssertionError,
            ), patch("numpy.linalg.cond", side_effect=AssertionError):
                output = generate_zoom(
                    group,
                    dict(mode=mode, metric=metric, center_on="worst", save_plots=False),
                )
                summary = json.loads(
                    (output / "local_quality_summary.json").read_text()
                )
                assert (set(summary["TFI"])) == ({metric})

    def test_network_raw_and_processed_mesh_only_and_recorded_trimmed_timing(self):
        for dim in (2, 3):
            checkpoint = self.checkpoint(dim, "hmonet")
            config = self.configuration(
                dim,
                ["hmonet"],
                hmonet_checkpoint=str(checkpoint),
                inference_warmup_runs=3,
                inference_timing_repeats=10,
                query_batch_size=50000,
                compute_grid_quality=False,
            )
            result = self.run_evaluation(dim, config)[0]
            timing = result["timings"]["HMONet"]
            assert (timing["inference_warmup_runs"]) == (3)
            assert (timing["inference_used_samples"]) == (8)
            expected = np.mean(np.sort(timing["inference_samples_seconds"])[1:-1])
            assert (timing["network_inference_seconds"]) == pytest.approx(
                expected, abs=10**-12
            )
            group = Path(result["comparison_directory"])
            root = group.parents[3]
            for stage in ("raw",):
                folder = root / "HMONet/RAP" / stage
                assert (folder / "mesh.npy").is_file()
                assert (folder / "boundary_error_summary.json").is_file()
                assert not (folder / "grid_quality/quality_data.npz").exists()


def test_default_scope_and_cli():
    parser = build_parser(3)
    options = evaluation_options({}, {}, parser.parse_args([]))
    assert options["middle_sections"] == ["z_mid"]
    assert quality_settings(options, 3)["volume_evaluation"] is True
    args = parser.parse_args(["--no-volume-evaluation", "--middle-sections", "x_mid", "z_mid"])
    settings = quality_settings(evaluation_options({}, {}, args), 3)
    assert settings["metrics"] == []
    assert settings["surface_metrics"]
    assert settings["middle_sections"] == ["x_mid", "z_mid"]


def test_formal_preflight_rejects_volume_flag_in_2d():
    from scripts.train.train_evaluate import validate_formal_evaluation_request
    with pytest.raises(ValueError, match="only available for 3-D"):
        validate_formal_evaluation_request(2, ["--no-volume-evaluation"], {}, [])


class TestVolumeScope:
    setup_method = Pipeline.setup_method
    teardown_method = Pipeline.teardown_method
    configuration = Pipeline.configuration
    run_evaluation = Pipeline.run_evaluation

    @pytest.mark.parametrize("sections", [("z_mid",), ("x_mid", "y_mid"), ("none",)])
    def test_no_volume_skips_expensive_evaluator_and_volume_figures(self, sections):
        config = self.configuration(3, ["tfi"], save_plots=True)
        with patch("src.evaluation.analysis.evaluate_hexahedral_grid_quality", side_effect=AssertionError("volume must not run")), patch("src.evaluation.analysis.plot_volumes", side_effect=AssertionError("volume must not plot")):
            result = self.run_evaluation(3, config, "--no-volume-evaluation", "--middle-sections", *sections)[0]
        group = Path(result["comparison_directory"])
        assert not (group / "volume_mesh_comparison.png").exists()
        assert result["metrics"] == {"TFI": {}}
        for section in ("x_mid", "y_mid", "z_mid"):
            assert (group / "boundary_faces" / section / "comparison_quality_data.npz").exists() == (section in sections)
