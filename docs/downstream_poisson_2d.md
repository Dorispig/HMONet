# Two-dimensional manufactured Poisson benchmark

This benchmark consumes meshes already produced by the formal evaluator. It
does not train a network and does not duplicate model inference. Every input
archive must have the standard location

```text
outputs/results/2D/<dataset>/<nx>x<ny>/<parameter>/generated_meshes.npz
```

## Governing equation

The implementation solves the scalar steady diffusion problem

```text
-div(k grad(u)) = q  in Omega,
u = g                 on the selected logical edges.
```

It uses bilinear Q1 quadrilateral finite elements and a 2x2 Gauss rule in the
physical mesh. A non-positive element-map determinant at any Gauss point is a
solve failure; the raw protocol never silently repairs an invalid cell.

The default benchmark uses two manufactured physical-space solutions:

```text
u_exact(x,y) = sin(pi*x) sin(pi*y),
q(x,y)       = 2*k*pi^2*u_exact(x,y),
g            = u_exact on the complete physical boundary.
```

and the directional high-gradient field

```text
u_exact(x,y) = exp(x/2)*sin(2*pi*y),
q(x,y)       = k*(4*pi^2 - 1/4)*u_exact(x,y),
g            = u_exact on the complete physical boundary.
```

Consequently, every mesh is compared directly with the same analytical field;
no numerically generated reference solution is required.

## Protocols

- `raw`: use every generated mesh exactly as evaluated.
- `exact_boundary_control`: replace only the learned model's boundary nodes by
  exact parameter-curve samples. Interior nodes are unchanged. This control
  separates boundary-geometry error from interior-grid error.

The code reports nodal mean/maximum absolute error, relative physical-domain
`L2` and `H1`-seminorm errors, solve success, and observed grid-refinement
orders. The integral errors are evaluated at physical Gauss points against the
manufactured value and gradient, so they do not depend on logical interpolation
from a second mesh.

## Run the manuscript benchmark

The default config runs all six manuscript families with TFI, PDE-Winslow,
MeshONet, PI-MeshONet, HMONet, and ResMetaMesh. It inherits the listed values
and grids from the formal evaluation config. All cases use 101×101, 201×201,
and 401×401 nodes, both manufactured fields, and both boundary protocols.

| Dataset | Formal evaluation values |
|---|---|
| air_t_ext_1_500_41_41 | 0.62, 0.65 |
| esa_ext_1_500_41_41 | 0.72, 0.75 |
| rse_ext_1_500_41_41 | 0.42, 0.46, 0.50, 0.55, 0.60 |
| run_ext_1_500_41_41 | 1.52, 1.55 |
| vsc_ext_1_500_41_41 | 0.85, 0.90, 0.95 |
| tri_p_ext_1_500_41_41 | 0.42, 0.48 |

Run all six from the project root (1,152 solve attempts):

```bash
python scripts/downstream/run_poisson_2d.py --config configs/downstream/poisson_2d.yaml
```

Run only the remaining four when the airfoil and U-notch are already
available in the same output root (864 attempts):

~~~bash
python scripts/downstream/run_poisson_2d.py --dataset esa_ext_1_500_41_41 --dataset rse_ext_1_500_41_41 --dataset vsc_ext_1_500_41_41 --dataset tri_p_ext_1_500_41_41
~~~

All six datasets are stored side by side under outputs/downstream/poisson_2d.
After a partial run, aggregate/ is rebuilt from all saved case summaries
under that root. Only the requested cases are solved again.

Generate the six-family manuscript figures and tables without solving again:

~~~bash
python scripts/paper/summarize_downstream_poisson.py --source outputs/downstream/poisson_2d --output outputs/reports/2D/downstream_poisson_six
~~~

Convergence figures show the lowest and highest evaluated parameter in each
family. The CSV files retain all parameters.

For a focused one-case run, supply the dataset and optional --values,
--grids, --methods, --solutions, or --protocols. An explicit --output-root
can be used for exploratory results that should be kept separate.

Both protocols start from the standard evaluator's six-method Raw archive.
If an archive is missing a method, generate or restore it from the corresponding
formal evaluation before running this benchmark.

## Retained results

Each case/protocol stores `metrics.csv`, `summary.json`, compressed nodal fields,
and optional comparison figures. `aggregate/` contains detailed results,
method-level mean/standard-deviation tables, solve success rates, and a run
manifest. Checkpoints and duplicate mesh archives are not copied.

## Include ResMetaMesh

Use `--methods pde meshonet pimeshonet hmonet ResMetaMesh` when the saved
`generated_meshes.npz` includes the `ResMetaMesh` array. Use the exact archive
key `ResMetaMesh`. The downstream solve reads the adapted mesh as stored. It
does not perform latent or LoRA adaptation and does not include adaptation in
its assembly or solve timing.
