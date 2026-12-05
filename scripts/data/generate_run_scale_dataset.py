"""Build the 200-sample rounded U-notch scale dataset used in ex10."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.generation.make_dataset_parametric_2d import (
    _generate_pde_dataset,
    DEFAULT_OUTPUT_ROOT,
)
from src.data.geometry.boundary_generator_2d import scaled_rounded_u_notch_boundary


DATASET = "run_scale_ext_1_200_41_41"
TRAIN_SCALES = (0.5, 1.0, 2.0)
DEPTH_RANGE = (0.55, 1.50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    parameters = [
        {"depth": float(depth), "scale": scale}
        for depth in np.linspace(*DEPTH_RANGE, 66)
        for scale in TRAIN_SCALES
    ]
    # Keep 66 matched triplets and add two central-depth samples to reach 200.
    midpoint = sum(DEPTH_RANGE) / 2.0
    parameters.extend({"depth": midpoint, "scale": scale} for scale in (0.5, 2.0))
    parameters.sort(key=lambda row: (row["depth"], row["scale"]))
    _generate_pde_dataset(
        DATASET,
        parameters,
        scaled_rounded_u_notch_boundary,
        41,
        41,
        output_root=DEFAULT_OUTPUT_ROOT,
        metadata={
            "family": "scaled_rounded_u_notch",
            "boundary_type": "scaled_rounded_u_notch",
            "function": "scaled_rounded_u_notch",
            "split": "extrapolation",
            "version": 1,
            "parameter": "depth",
            "parameter_ranges": {"depth": [list(DEPTH_RANGE)], "scale": list(TRAIN_SCALES)},
            "parameter_sampling": "paired_depths_at_discrete_scales",
            "fixed_parameters": {"width": 3.0, "height": 2.0, "notch_width": 0.9, "radius": 0.25},
        },
        pde_max_iter=3000,
        pde_tolerance=1e-6,
        timing_samples=3,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
