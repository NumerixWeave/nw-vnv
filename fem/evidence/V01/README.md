# V01: Thick cylinder under inner pressure

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![Hoop stress in the cylinder](picture.jpg)

*Illustration rendered from a simulation of this case. The model is one quarter of the ring; the picture shows three quarters.*

## The problem

A thick cylinder with an inner radius of 10 mm and an outer radius of 20 mm carries a pressure of 1 MPa on its inner face, the bore. It cannot move along its axis. The material is linear elastic with a Young's modulus of 210 GPa and a Poisson's ratio of 0.3. Symmetry allows a model of one quarter.

Two things are judged. The first is the hoop stress at the bore, the stress around the circumference. The second is the order of convergence: how fast the error falls when the element size is halved. An order of 2 means that the error falls to one quarter. The order is measured for the displacement (L2 norm, an average over the volume) and for the energy norm, which measures the error of the strains. It is a strict test, because a small mistake in a solver usually spoils the order.

Four element types are run: HEX8 and HEX20 (bricks with 8 and 20 nodes) and Tet4 and Tet10 (tetrahedra with 4 and 10 nodes). Level 1 is the coarsest mesh. The element size halves whenever the level doubles.

## The reference

The exact solution of Lamé for a thick cylinder. The hoop stress at the bore is 1.667 MPa. The formulas are in `tools/reference.py`.

## Results

An order needs two runs. It stands in the row of the finer one.

| Element | Level | Hoop stress error at the bore, % (limit 3) | Displacement order | Energy order |
| --- | --- | --- | --- | --- |
| HEX8 | 1 | 8.97 (outside) |  |  |
| HEX8 | 2 | 5.84 (outside) | 1.96 | 0.982 |
| HEX8 | 4 | 3.31 (outside) | 1.99 | 0.995 |
| HEX8 | 8 | 1.76 | 2.00 | 0.999 |
| HEX20 | 1 | 1.67 |  |  |
| HEX20 | 2 | 0.497 | 2.96 | 1.96 |
| HEX20 | 4 | 0.136 | 2.99 | 1.99 |
| HEX20 | 8 | 0.0357 | 3.00 | 2.00 |
| Tet4 | 1 | 7.05 (outside) |  |  |
| Tet4 | 2 | 3.69 (outside) | 1.88 | 0.932 |
| Tet4 | 4 | 1.94 | 1.96 | 0.976 |
| Tet4 | 8 | 1.00 | 1.99 | 0.992 |
| Tet10 | 1 | 0.799 |  |  |
| Tet10 | 2 | 0.219 | 3.02 | 1.88 |
| Tet10 | 4 | 0.0574 | 3.02 | 1.95 |
| Tet10 | 8 | 0.0147 | 3.01 | 1.97 |

The orders must reach these limits, called gates:

| Elements | Displacement order, at least | Energy order, at least |
| --- | --- | --- |
| HEX8 and Tet4 (linear) | 1.8 | 0.9 |
| HEX20 and Tet10 (quadratic) | 2.7 | 1.8 |

![Hoop stress error and the errors in the displacement and energy norms over the refinement level](figure.png)

![Observed orders between the levels, with the gates](figure_orders.png)

Hoop stress outside the limit: HEX8 at level 1 (8.97 %), HEX8 at level 2 (5.84 %), HEX8 at level 4 (3.31 %), Tet4 at level 1 (7.05 %), Tet4 at level 2 (3.69 %). These runs are not part of the signed claim for the stress. Their errors do enter the orders, and the orders meet their gates between all levels. The surface stress of Tet4 and HEX8 is less accurate because it is built from values inside the elements.

## What is not covered

* Hoop stress of HEX8 and Tet4 on coarser meshes than those signed.
* A stress recovery known as SPR (superconvergent patch recovery).
* Nearly incompressible material.
* The split of a brick into tetrahedra is not mirror-symmetric, so results of Tet4 and Tet10 are not exactly symmetric either.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only v01_hex8_L1 v01_hex8_L2 v01_hex8_L4 v01_hex8_L8 \
    v01_hex20_L1 v01_hex20_L2 v01_hex20_L4 v01_hex20_L8 v01_tet4_L1 v01_tet4_L2 v01_tet4_L4 \
    v01_tet4_L8 v01_tet10_L1 v01_tet10_L2 v01_tet10_L4 v01_tet10_L8
```

The first command installs the solver, the second makes all 16 runs and evaluates each. The solver took 13 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

The convergence orders come from a comparison of the runs of one element type:

```bash
python tools/orders_v01.py out/v01_hex8_L*/runs/V01/*
```

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case V01`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
