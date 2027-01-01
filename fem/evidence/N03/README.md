# N03: Transient heat conduction

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![Temperature in the bar and its history at the target point](picture.jpg)

*Illustration rendered from a simulation of this case.*

## The problem

A bar of 100 mm length starts at 0 °C. One end stays at 0 °C. The temperature of the other end follows 100 sin(πt/40) °C, with the time t in seconds. No heat passes through the sides, so heat flows along the bar only. The judged value is the temperature 80 mm from the cold end after 32 s.

The conductivity is 35 W/(m K), the specific heat 440.5 J/(kg K) and the density 7200 kg/m³. The bar is meshed with HEX8 elements (bricks with 8 nodes) and solved with implicit time steps. The element size and the time step are both halved from one level to the next, so the error at a level contains both.

## The reference

The problem is T3 in the benchmark collection of NAFEMS, an association that publishes reference problems for simulation codes. Its published target is 36.6 °C. **This value was taken from a copy published by a software vendor** (the [Abaqus benchmark manual](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm)), not from the NAFEMS report itself.

The errors below are taken against the exact series solution of the same problem, 36.6031 °C, computed by `tools/reference.py`. It agrees with the published target to the digits given there.

## Results

| Level | Elements along the bar | Time step, s | Temperature, °C | Error, K (limit 0.5) | Change between the two finest levels, K (limit 0.15) |
| --- | --- | --- | --- | --- | --- |
| 1 | 5 | 0.25 | 34.79 | 1.82 (outside) |  |
| 2 | 10 | 0.125 | 35.83 | 0.770 (outside) |  |
| 4 | 20 | 0.0625 | 36.30 | 0.303 |  |
| 8 | 40 | 0.03125 | 36.43 | 0.170 | 0.133 |

![Temperature history at the target point, and the error over the refinement level](figure.png)

Outside the limit: level 1 and level 2. The limit is met from level 4 on, and the signature covers levels 4 and finer.

## What is not covered

* The errors of the element size and of the time step are not separated, because both change together.
* The comparison with the NAFEMS report itself.
* Quantities of the case that the evaluation could not compute:
  * `heat_balance`: boundary heat flows are not in the solver output; stored heat minus the heat through the cold and hot faces needs them.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only n03_hex8_L1 n03_hex8_L2 n03_hex8_L4 n03_hex8_L8
```

The first command installs the solver, the second makes all 4 runs and evaluates each. The solver took 4.1 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case N03`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
