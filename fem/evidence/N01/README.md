# N01: Thick plate under pressure

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![Computed stress in the plate, with point D](picture.jpg)

*Illustration rendered from a simulation of this case. The model is one quarter of the plate; the picture shows it mirrored to the full plate.*

## The problem

A thick elliptic plate with an elliptic hole carries a uniform pressure of 1 MPa on its top face. The half axes of the hole are 2 m and 1 m, those of the outer edge 3.25 m and 2.75 m, and the plate is 0.6 m thick. Symmetry allows a model of one quarter. The outer edge cannot move in the plane, and its middle line cannot move vertically. The material is linear elastic with a Young's modulus of 210 GPa and a Poisson's ratio of 0.3. The judged value is the stress in the y direction at point D = (2, 0, 0.6) m, at the edge of the hole on the loaded face.

The case is known as LE10 in the benchmark collection of NAFEMS, an association that publishes reference problems for simulation codes. It tests bending, curved edges and the recovery of stress at a surface.

Four element types are run: HEX8 and HEX20 (bricks with 8 and 20 nodes) and Tet4 and Tet10 (tetrahedra with 4 and 10 nodes). Level 1 is the coarsest mesh. The element size halves whenever the level doubles.

## The reference

The target is -5.38 MPa; the minus sign means compression. **The value was taken from copies published by software vendors, not from the NAFEMS report itself**: the [Abaqus benchmark manual](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-le10.htm) for the value, and the [ESRD benchmark guide](https://www.esrd.com/wp-content/uploads/dlm_uploads/Benchmarks-Guide-Standard-NAFEMS-Benchmarks-Linear-Elastic-Tests.pdf#page=30) for the sign and the dimensions. It will be checked against the report when that is in hand.

## Results

| Element | Level | Stress at D, MPa | Error, % (limit 5) | Change between the two finest levels, % (limit 2) |
| --- | --- | --- | --- | --- |
| HEX8 | 1 | -5.132 | 4.60 |  |
| HEX8 | 2 | -5.645 | 4.93 |  |
| HEX8 | 4 | -5.674 | 5.46 (outside) |  |
| HEX8 | 8 | -5.572 | 3.56 |  |
| HEX8 | 16 | -5.481 | 1.87 | 1.7 |
| HEX20 | 1 | -5.303 | 1.43 |  |
| HEX20 | 2 | -5.338 | 0.782 |  |
| HEX20 | 4 | -5.346 | 0.623 |  |
| HEX20 | 8 | -5.352 | 0.530 | 0.094 |
| Tet4 | 1 | -2.666 | 50.5 (outside) |  |
| Tet4 | 2 | -3.937 | 26.8 (outside) |  |
| Tet4 | 4 | -4.668 | 13.2 (outside) |  |
| Tet4 | 8 | -5.006 | 6.94 (outside) |  |
| Tet4 | 16 | -5.179 | 3.73 |  |
| Tet4 | 32 | -5.270 | 2.04 | 1.7 |
| Tet10 | 1 | -5.132 | 4.61 |  |
| Tet10 | 2 | -5.201 | 3.33 |  |
| Tet10 | 4 | -5.295 | 1.58 |  |
| Tet10 | 8 | -5.345 | 0.657 | 0.93 |

![Error of the stress at D and the stress itself over the refinement level](figure.png)

Outside the limit: HEX8 at level 4 (5.46 %), Tet4 at level 1 (50.5 %), Tet4 at level 2 (26.8 %), Tet4 at level 4 (13.2 %), Tet4 at level 8 (6.94 %). These runs are not part of the signed claim. For HEX8 and Tet4 the signature covers only the finer levels, from which on every result is inside the limit. The error of HEX8 grows from level 1 to level 4 before it falls.

The stress at D is found by extending the stress from the integration points (the points inside an element where the solver computes stress) to the element corners, and averaging over the elements that meet at D. `results.csv` also holds the raw value at the integration point nearest to D (`solver_nearest_gp`). That point lies inside the element, below the surface, and its stress differs from the target by 0.118 to 38.1 % over the 19 runs. It is recorded for information and is not the stress at D.

## What is not covered

* HEX8 and Tet4 on coarser meshes than those signed.
* The Tet4 run at level 32 uses an option of the solver that is marked experimental (`element_tangent: quadrature`).
* The comparison with the NAFEMS report itself.
* Quantities of the case that the evaluation could not compute:
  * `sigma_yy` (spr): SPR recovery not implemented.
  * `force_balance`: support reactions are not in the solver output; |applied + reaction| / |applied| needs them.
  * `moment_resultant`: support reactions are not in the solver output; the moment of applied loads and reactions needs them.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only n01_hex8_L1 n01_hex8_L2 n01_hex8_L4 n01_hex8_L8 \
    n01_hex20_L1 n01_hex20_L2 n01_hex20_L4 n01_hex20_L8 n01_tet4_L1 n01_tet4_L2 n01_tet4_L4 \
    n01_tet4_L8 n01_tet10_L1 n01_tet10_L2 n01_tet10_L4 n01_tet10_L8 n01_hex8_L16 n01_tet4_L16 \
    n01_tet4_L32
```

The first command installs the solver, the second makes all 19 runs and evaluates each. The solver took 19 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case N01`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`. 5 long files are packed as `resolved.yaml.xz` (unpack with `xz -d`).
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
