# V06a: Peeling of two bonded beams

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

## The problem

Two thin beams of 2 mm thickness, 20 mm width and 120 mm length are bonded over their length, except for a starting crack of 40 mm at one end. At that end the beams are pulled apart to an opening of 3 mm. The force rises, the crack starts to grow, and the force falls. The test is known as the double cantilever beam (DCB).

The bond is a cohesive interface: a layer of zero thickness that carries stress up to 30 MPa and then softens until it has used up the fracture energy of 280 J/m². The zone in which the bond is softening is called the process zone. The mesh must resolve it, so at least 5 elements are asked for. The beams are linear elastic with a Young's modulus of 200 GPa.

The reference settings are an element size of 0.5 mm, 400 load steps and an interface stiffness of 1e14 Pa/m. The other runs change one setting at a time.

## The reference

* Compliance (opening divided by force) before the crack grows: beam theory for two slender beams.
* Energy: the energy used by the fully separated part of the bond must equal the fracture energy times the separated area.
* Peak force: no exact value. The peak force must stay nearly the same when the mesh, the load steps or the interface stiffness change.

Beam theory leaves out the deformation at the root of the crack. A known correction for it is drawn in the figure for comparison and is not used for judging.

## Results

| Run | Compliance error, % (limit 5) | Energy error, % (limit 2) | Process zone at the peak, elements (at least 5) | Process zone during growth, elements (same limit) | Peak force, N |
| --- | --- | --- | --- | --- | --- |
| reference settings | 2.36 | 0.948 | 5 | 6 | 94.21 |
| interface stiffness 1e13 Pa/m | 4.10 | 0.795 | 3 (outside) | 4 (outside) | 93.95 |
| interface stiffness 1e15 Pa/m | 4.70 | 1.13 | 5 | 6 | 94.12 |
| 800 load steps | 2.36 | 0.928 | 5 | 6 | 94.22 |
| element size 0.25 mm | 0.513 | 0.889 | 11 | 12 | 93.35 |
| element size 0.125 mm | 0.0223 | 0.885 | 21 | 22 | 93.19 |
| reference settings, direct solver | 2.36 | 0.948 | 5 | 6 | 94.21 |
| element size 0.125 mm, direct solver | 0.0221 | 0.885 | 21 | 22 | 93.19 |

| Change of | Change of the peak force, % (limit 3) |
| --- | --- |
| element size 0.5 to 0.25 mm | 0.923 |
| element size 0.25 to 0.125 mm | 0.171 |
| load steps 400 to 800 | 0.00748 |
| interface stiffness 1e13 to 1e14 Pa/m | 0.269 |
| interface stiffness 1e14 to 1e15 Pa/m | 0.0894 |
| reference settings: direct solver to iterative solver | 3.7e-5 |
| element size 0.125 mm: direct solver to iterative solver | 2.6e-5 |

![Force against opening with beam theory, and the change of the peak force against its limit](figure.png)

Beam theory gives a peak force of 96.61 N, and 93.51 N with the correction. The peak force itself has no limit.

Outside the limit: interface stiffness 1e13 Pa/m. There the process zone has too few elements. The run is used only to show how the peak force depends on the interface stiffness. With the reference settings the process zone at the peak has exactly the smallest number of elements allowed.

## What is not covered

* The softening of the bond is slightly delayed by a small artificial viscosity. Without it the run stops when the crack starts to grow. The option is marked experimental in the solver.
* The other two bond tests of the plan, in shear (V06b) and in mixed opening and shear (V06c). They were run and are not signed.
* Quantities of the case that the evaluation could not compute:
  * `dissipated_energy` (global_equivalent_area): damage and max_delta do not follow the linear-softening relation (largest difference 0.0194); the equivalent area is not defined.

No picture is shown: the available one also contains the two tests that are not signed.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only v06a_deck v06a_K1e13 v06a_K1e15 v06a_n800 \
    v06a_dx2.5e-4 v06a_dx1.25e-4 v06a_deck_direct v06a_dx1.25e-4_direct
```

The first command installs the solver, the second makes all 8 runs and evaluates each. The solver took 128 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

The peak forces of two runs are compared with

```bash
python tools/compare_v06a.py out/v06a_deck/runs/V06a/* out/v06a_dx2.5e-4/runs/V06a/*
```

The runs with the direct solver need the cuDSS library of NVIDIA. The environment variable `TI_CUDSS_LIBRARY` names it.

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case V06a`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
