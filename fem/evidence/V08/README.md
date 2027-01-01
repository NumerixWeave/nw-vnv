# V08: Expanding ring with damage, with and without subcycling

This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their limits. The limits were proposed by this project. The runs were made on 2026-12-30 with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0, each on one NVIDIA A100-SXM4-40GB, in double precision.

![Broken ring at the end of the run](picture.jpg)

*Illustration rendered from a simulation of this case, seen at an angle. The model is one quarter of the ring; the picture shows it mirrored to the full ring. The picture does not record the mesh or the seed it was made with.*

## The problem

A steel ring with an inner radius of 1.75 mm and an outer radius of 2.5 mm is loaded from inside by a pressure of 5 GPa for a short time and then of 1.3 GPa. It expands and breaks. The model has two damage variables, one for tearing (spall) and one for shear bands. It is a slice of one element thickness that cannot move along the axis, with elements of 10 µm.

Damage needs much smaller time steps than the motion. With subcycling the solver takes one long step for the motion and several short ones for the damage. That saves time, but it must not change the result. This is what the case tests.

The yield strength varies at random over the ring. A seed (a start number for the random generator) fixes this variation. The case runs 5 seeds, each once with and once without subcycling. In the runs with subcycling the damage takes only one short step per long step during the first 0.5 µs.

## The reference

The run without subcycling, on the same mesh and with the same seed. This is a comparison of the code with itself: it shows that subcycling changes little. It does not show that either run is right.

## Results

| Seed | Velocity, % (limit 5) | Onset time, spall, % (limit 5) | Onset time, shear, % (limit 5) | Energy, spall, % (limit 7) | Energy, shear, % (limit 7) | Steps, % of the reference run | Damage sweeps, % of the reference run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20230105 | 0.78 | 1.2e-12 | 0.0059 | 0.26 | 1.3 | 9.2 | 94.5 |
| 20230106 | 0.54 | 1.5e-12 | 0.084 | 0.081 | 0.88 | 18 | 109 |
| 20230107 | 0.77 | 5.8e-13 | 0.0072 | 0.52 | 0.56 | 14 | 105 |
| 20230108 | 0.43 | 1.7e-13 | 0.0030 | 0.18 | 0.85 | 21 | 113 |
| 20230109 | 0.91 | 6.2e-14 | 0.068 | 1.0 | 0.53 | 12 | 105 |

![Radial velocity at one point for one pair, and the differences of all pairs against their limits](figure.png)

"Velocity" is the root mean square difference of the radial velocity at five points of the outer face, divided by the largest velocity; the largest of the five is given. "Onset time" is when damage first reaches 0.5. "Energy" is the energy of the cracks at the end. The mean change of the energy, with its sign, is -0.13 % for spall and +0.82 % for shear.

A damage sweep is one update of the damage in the whole model. Both kinds of run need about the same number of sweeps, so the saving comes from the steps of the motion.

The largest decrease of damage in any run is 0 (limit 1e-08). No judged row is outside its limit.

## What is not covered

* **The accuracy of the result.** The mesh changes the velocities more than subcycling does. CLAIMS.md gives figures from other runs.
* Three-dimensional runs, the removal of broken elements, and the number and size of the fragments.
* Subcycling from the very start of the run. With the settings of the input file it misses the energy limit on this mesh.
* Quantities of the case that the evaluation could not compute:
  * `eroded_elements`: erosion not enabled in the deck.
  * `eroded_mass`: erosion not enabled in the deck.
  * `eroded_internal_energy`: erosion not enabled in the deck.
  * `eroded_kinetic_energy`: erosion not enabled in the deck.
  * `erosion_ledger_balance`: erosion not enabled in the deck.

## How to repeat

From the folder `fem/` of this repository, with Python 3.12:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only v08_h10_s20230105 v08_h10_s20230105_sub \
    v08_h10_s20230106 v08_h10_s20230106_sub v08_h10_s20230107 v08_h10_s20230107_sub \
    v08_h10_s20230108 v08_h10_s20230108_sub v08_h10_s20230109 v08_h10_s20230109_sub
```

The first command installs the solver, the second makes all 10 runs and evaluates each. The solver took 182 minutes in total on the GPU named above. The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.

Each pair is then compared with `tools/compare_v08.py`, the run with subcycling first:

```bash
python tools/compare_v08.py out/v08_h10_s20230105_sub/runs/V08/* out/v08_h10_s20230105/runs/V08/*
```

This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case V08`.

## Files

* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.
* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.
* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.
* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.
* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the folder of the run, `out/<run>/`.
* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. The hash of `resolved.yaml` here is therefore a different one.
