# NumerixWeave verification, validation and benchmarks

[NumerixWeave](https://github.com/NumerixWeave/NumerixWeave) is a set of solvers for computational mechanics that run on GPUs.

This repository tests those solvers. It holds the test cases, the tools that run and evaluate them, and the results. Each result is compared with a reference and a limit, and results outside a limit are shown as well.

| Section | Solver | State |
|---|---|---|
| [`fem/`](fem/README.md) | TiFEM, the finite element solver | 8 cases signed, 10 more run but not signed |
| `fft/` | TiFFT | No content yet |
| `pf/` | TiPF | No content yet |

## Signed cases

A case is signed when a named person has accepted its figures against the limits. The exact statements, with the signer and the date, are in [`fem/CLAIMS.md`](fem/CLAIMS.md). Each folder below shows what was tested, against what, what came out, what is not covered and how to repeat it.

The last column gives the judged figure that uses most of its limit, among the runs the signature covers. For an order of convergence (how fast the error falls with smaller elements) the figure must be at least the limit.

| Case | Problem | What it tests | Reference | Worst judged figure and its limit |
| --- | --- | --- | --- | --- |
| [N01](fem/evidence/N01/README.md) | Thick plate under pressure | Bending and surface stress in solid elements | NAFEMS target, from a vendor copy | stress error 4.61 % (limit 5 %) |
| [N03](fem/evidence/N03/README.md) | Transient heat conduction | Time integration of heat conduction | Exact series solution of a NAFEMS problem | change between the two finest levels 0.133 K (limit 0.15 K) |
| [N04_pilot](fem/evidence/N04_pilot/README.md) | Plastic loading and reversal of one element | Plasticity with hardening, unloading and reversal | Exact solution | stress error 1.20e-9 % (limit 0.5 %) |
| [V01](fem/evidence/V01/README.md) | Thick cylinder under inner pressure | Order of convergence in displacement and energy | Exact solution (Lamé) | order in the energy norm 0.932 (at least 0.9) |
| [V03](fem/evidence/V03/README.md) | Elastic pulse in a bar | Explicit time stepping of a wave and its reflection | Exact solution | energy drift 0.192 % (limit 0.5 %) |
| [V06a](fem/evidence/V06a/README.md) | Peeling of two bonded beams | Cohesive crack growth in opening | Beam theory and energy balance | energy error 0.948 % (limit 2 %); process zone 5 elements (at least 5) |
| [V07](fem/evidence/V07/README.md) | Plate impact with spall | Shock arrival, plateau and place of the spall plane | One-dimensional shock estimates | shock arrival error 2.49 % (limit 5 %) |
| [V08](fem/evidence/V08/README.md) | Expanding ring with damage, with and without subcycling | Damage subcycling gives the result of the plain run | Same run without subcycling | change of the damage energy 1.28 % (limit 7 %) |

NAFEMS is an association that publishes reference problems for simulation codes.

## Cases run but not signed

These ran with the same release as the signed cases. Their results are not shown here.

| Case | Problem | Why it is not signed |
|---|---|---|
| N02 | Thermal stress in a tapered solid | The target and the geometry come from vendor copies; the NAFEMS report is needed |
| N05 | Laminated strip in bending | The NAFEMS report is needed; some dimensions are assumed |
| N06 | Wrapped cylinder under pressure and heat | The NAFEMS report is needed; some material values are assumed |
| N08 | Rigid punch with plastic flow | The NAFEMS data are needed; geometry and material are placeholders |
| N10 | Curved cantilever with large rotation | The reference is a result of another code; two coarse meshes do not converge |
| V02 | Finite torsion of a cylinder | No signature yet; the plastic part has no reference with a limit |
| V04 | Notched round bar with void growth | No signature yet; one of the two element types misses a check of the pressure |
| V05 | Impact of a copper cylinder on a wall | The measured shape is needed |
| V06b | Bonded beams, crack growth in shear | No signature yet |
| V06c | Bonded beams, crack growth in mixed opening and shear | No signature yet |

## Cases not run yet

| Case | Problem | Reason |
|---|---|---|
| N04 | Plastic loading paths | The tables of the NAFEMS report are needed; a pilot with an exact solution is signed (N04_pilot) |
| N07 | Heat conduction with convection at the surface | The boundary condition must first be added or verified |
| N09 | Vibration modes of a plate | An eigenvalue solver and the original drawing are needed |
| N11, N12 | Contact with friction: rounded punch, pin in a bore | The contact method and the case data are needed |
| P01, P02, P03 | Speed measurements | They come after the accuracy checks they build on |

## What these results do and do not show

* This is **verification**: a check that the equations are solved correctly. It does not show that the equations describe a real material or structure.
* **No signed case compares with a measurement.** Such a comparison is called validation. It is planned for V05 and V07 and waits for measured data.
* There is **one signer and no independent second reviewer** yet.
* The limits were proposed by this project. No outside body has set or certified them.
* NAFEMS values were taken from copies published by software vendors. They will be checked against the original reports when those are in hand.
* A signature covers only the figures it lists, for the package versions in [`fem/BASELINE.md`](fem/BASELINE.md).

## How to repeat

The results were made with Python 3.12 on Linux with an NVIDIA A100 GPU. From the folder `fem/`:

```bash
pip install numerixweave-engine==0.2.0 nw-engine==0.2.0 nw-tifem==0.9.0 scipy pyyaml
python tools/campaign.py run --out out --only n03_hex8_L4
```

This runs and evaluates one signed run. The page of each case gives the commands for all of its runs. `python tools/campaign.py list` shows every run.

## Licence

LGPL-3.0-only, the licence of NumerixWeave. The text is in [`LICENSE`](LICENSE). NAFEMS publications, vendor meshes and measured data are not included.
