# N04 pilot: Plastic loading and reversal of one element

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![One element under reversed loading and its stress path](picture.jpg)

*Illustration rendered from a simulation of this case. The deformation is enlarged.*

## The problem

One cube-shaped element is stretched to 0.3 % strain, brought back to its first length, and compressed by the same amount. Its sides are free to move. The material yields at 250 MPa and then hardens slowly (Young's modulus 210 GPa, hardening modulus 1 GPa). Stress and plastic strain are judged at the three points where the loading turns or ends. The slope at the start of unloading is judged as well.

This is a test of the material model known as J2 plasticity, in which yielding depends on the shear part of the stress only.

## The reference

For one direction of loading the exact stress and plastic strain follow from a short formula, evaluated by `tools/reference.py`. No published benchmark is used. The path was chosen by this project.

## Results

| Point | Axial strain | Stress, MPa | Stress error, % of the peak stress (limit 0.5) | Plastic strain | Plastic strain error (limit 1e-05) |
| --- | --- | --- | --- | --- | --- |
| turning point 1 | 0.003 | 251.8 | 1.8e-11 | 0.001801 | 8.6e-17 |
| turning point 2 | 0 | -252.4 | 1.2e-9 | 0.002400 | 6.0e-15 |
| turning point 3 | -0.003 | -255.4 | 3.5e-14 | 0.005386 | 1.8e-16 |

The slope at the start of unloading is 210.0 GPa, equal to Young's modulus with an error of 8.6e-11 % (limit 0.5).

![Stress against strain with the exact path, and the errors divided by their limits](figure.png)

The left panel shows the exact path as a line and the solver at the three judged points. The errors are at the level of rounding and of the solver tolerance. That is expected, because the formula in the solver is exact for this loading.

## What is not covered

* This is a pilot for case N04 and does not carry that name. N04 itself needs the loading paths and tables of a NAFEMS report (P06), which are not in hand.
* Loading in several directions at once.
* More than one element.
* Quantities of the case that the evaluation could not compute:
  * `plastic_work_nonnegative`: not computed by this extractor.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only n04_pilot_hex8_L1
```

The first command installs the solver, the second makes the run and evaluates it. The solver took 0.88 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case N04_pilot`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
