# V03: Elastic pulse in a bar

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![Velocity in the bar and at its free end](picture.jpg)

*Illustration rendered from a simulation of this case, on a coarse mesh.*

## The problem

One end of a bar of 1 m length is pushed with a short, smooth velocity pulse and is then held. The sides cannot move, so the pulse travels along the bar as a plane wave with a speed of 6020 m/s. At the free end the wave is reflected and the velocity doubles. The reflected pulse is also recorded in the middle of the bar. The run ends after 350 µs.

The material is linear elastic (Young's modulus 210 GPa, Poisson's ratio 0.3, density 7800 kg/m³). The bar is meshed with HEX8 elements (bricks with 8 nodes), and time is advanced in small explicit steps (central differences). The element size and the time step are both halved from one level to the next.

## The reference

The exact solution of the one-dimensional wave equation, in `tools/reference.py`. The velocity of the free end has its first peak of 2 m/s at 186.11 µs. After the drive has stopped, the total energy must stay constant.

## Results

| Level | Elements along the bar | Peak time, % (limit 0.5) | Peak velocity, % (limit 2) | Reflected pulse, % (limit 2) | Energy drift, lumped mass, % (limit 0.5) | Energy drift, consistent mass, % (limit 0.5) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 100 | 0.107 | 0.250 | 0.701 | 0.00629 | 0.192 |
| 2 | 200 | 0.0753 | 0.136 | 0.101 | 0.00160 | 0.0486 |
| 4 | 400 | 0.0213 | 0.0101 | 0.00436 | 4.01e-4 | 0.0122 |
| 8 | 800 | 0.00764 | 0.0259 | 0.0229 | 1.00e-4 | 0.00305 |

The reflected pulse has the right sign at every level.

![Velocity of the free end with the exact solution, and the errors as a share of their limits](figure.png)

The energy drift is the largest change of the total energy after the drive. It is given for two ways to compute the kinetic energy. The lumped mass places the mass at the nodes and is what the time stepping uses. The consistent mass spreads it over the element. Both are judged against the same limit.

## What is not covered

* The errors of the element size and of the time step are not separated, because both change together.
* Implicit time stepping, and the reflection at a fixed end, which the case file also names.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only v03_hex8_L1 v03_hex8_L2 v03_hex8_L4 v03_hex8_L8
```

The first command installs the solver, the second makes all 4 runs and evaluates each. The solver took 10 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case V03`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
