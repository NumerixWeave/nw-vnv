# V07: Plate impact with spall

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![Flyer, target and the damaged layer, with the velocity of the free face](picture.jpg)

*Illustration rendered from a simulation of this case. The model is a thin column through both plates; the picture does not show its true width. The velocity curve in the picture has fewer points than the record used below.*

## The problem

A copper plate of 0.42 mm thickness, the flyer, hits a copper target of 0.82 mm thickness at 246 m/s. Shock waves run through both plates, are reflected at the free faces and meet inside the target. There they pull the material apart. This is called spall. The model describes the failure by a damage variable that grows from 0 (intact) to 1 (broken).

A narrow column through both plates is meshed with HEX8 elements (bricks with 8 nodes) of three sizes. Its sides cannot move, so the waves are plane. The velocity of the free face of the target is recorded. The step factor is the time step divided by the largest stable one.

## The reference

One-dimensional estimates from the input data of the material, not measurements:

* The shock reaches the free face after 0.2002 µs (thickness divided by shock speed).
* The free face then moves at the impact speed, 246 m/s. This is the plateau.
* The spall plane lies 0.4 mm from the impact face, the target thickness minus the flyer thickness.
* Damage never decreases.

## Results

| Element size, µm | Step factor | Shock arrival error, % (limit 5) | Plateau velocity error, % (limit 3) | Spall plane, mm | Spall plane error, element sizes (limit 3) | Pullback velocity, m/s (no limit) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 0.6 | 2.49 | 0.857 | 0.4000 | 2.7e-13 | 70.2 |
| 4 | 0.3 | 2.49 | 0.853 | 0.4000 | 2.7e-13 | 70.4 |
| 2 | 0.6 | 2.32 | 0.827 | 0.4000 | 6.0e-12 | 68.2 |
| 1 | 0.6 | 2.21 | 0.808 | 0.4000 | 3.4e-11 | 64.9 |

![Velocity of the free face for three element sizes, and the errors against their limits](figure.png)

The largest decrease of damage in any run is 0 (limit 1e-08). Halving the step factor changes the arrival time by 0.005 %.

The arrival is taken at half the height of the rise. The estimate describes one sharp shock, while the computed front is preceded by a small elastic wave.

## What is not covered

* **No comparison with a measurement.** The case is meant as a validation (a comparison with an experiment). That needs a measured velocity record of an identified shot, which is not in hand. Only the verification part is signed.
* The pullback velocity, the drop after the plateau, which is used to measure spall strength. It has no limit here. It moves away from the simple estimate of 74.5 m/s when the elements get smaller, and the cause is not known.
* Two settings in the input (`eta_d` and `integrator.type`) are accepted by the solver but have no effect.
* Quantities of the case that the evaluation could not compute:
  * `pullback_velocity` (measured): no measured trace (case measured_trace is null); validation is outside the verification part.
  * `energy_balance`: the solver holds no strain, EOS compression or fracture energy; kinetic energy and the EOS internal energy are recorded in series_probe.csv.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only v07_h4 v07_h4c3 v07_h2 v07_h1
```

The first command installs the solver, the second makes all 4 runs and evaluates each. The solver took 23 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case V07`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
