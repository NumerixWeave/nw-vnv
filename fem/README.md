# Verification of TiFEM, the finite element solver of NumerixWeave

This folder holds test cases for TiFEM, the tools that run and evaluate them, and the results of the signed cases. The plan behind it has the number NW-FEM-VV-001, revision 0.1.

* **Signed: N01, N03, N04_pilot, V01, V03, V06a, V07 and V08.** Signed means that a named person has accepted the judged figures against the limits. `CLAIMS.md` holds the exact statements. [`evidence/`](evidence/) holds one folder per signed case with its page, tables, figures and the small result files of every run: [N01](evidence/N01/README.md), [N03](evidence/N03/README.md), [N04_pilot](evidence/N04_pilot/README.md), [V01](evidence/V01/README.md), [V03](evidence/V03/README.md), [V06a](evidence/V06a/README.md), [V07](evidence/V07/README.md), [V08](evidence/V08/README.md).
* **Run but not signed:** N02, N05, N06, N08, N10, V02, V04, V05, V06b and V06c.
* **Not run yet:** N04 itself, N07, N09, N11, N12, P01, P02 and P03.

No signed case compares with a measurement. The limits were proposed by this project. The [front page](../README.md) lists what the results do and do not show.

All results belong to the package versions in `BASELINE.md`: the public release of NumerixWeave with `nw-tifem` 0.9.0 and `nw-engine` 0.2.0. `DEVIATIONS.md` records every change against the plan; the numbers DEV-001 and so on point to it. The plan itself is not part of this repository. The limits it sets for a case are in the case file under `cases/`.

## What is in the folder

* `cases/` contains 25 standalone specifications. Each defines the problem, numerical study, reference, proposed limits, dependencies and links to any native inputs. They are planning records, not a TiFEM API. Their status stays NOT_RUN; the decisions are in `CLAIMS.md`. The performance studies reuse their parent inputs. The numeric limits are proposed project criteria.
* `inputs/` contains 21 proposed solver decks (input files) for ConfigLoader, the input reader of TiFEM. Five pilot decks (N01, N03, N04_pilot, V01, V03) have their meshes in `meshes/`. The meshes of V04 come from `tools/mesh_v04.py`. For the other cases the driver `tools/run_<case>.py` writes the mesh for each run. All paths are relative to the bundle root. All pilot meshes use metres. Check every other scale factor before supplying an external mesh.
* `evidence/` contains the results of the signed cases. `tools/build_evidence.py` writes it from the output of a campaign.
* `catalog.json` indexes cases and references. `analytical_targets.json` contains independent calculations, not FE output. The review records in `templates/` are empty examples.
* `tools/` contains offline checks, analytical references, mesh generation, the drivers of the cases, the evaluation and the campaign tool. Python 3.11+, NumPy and PyYAML suffice for the offline checks. A project environment with TiFEM and NW_Engine is needed to load with the installed package and to run.

## Which input belongs to which case?

| Case | Input file under inputs/ | Mesh or preparation |
|---|---|---|
| N01 | N01.yaml | Signed. Included. Inspect the 65 nodal forces and support resultants. |
| N02 | N02.yaml | Not signed; run on the baseline (DEV-112). Geometry, point A and the temperature formula from vendor transcriptions (ESRD 2018 p. 32 figure, Abaqus LE11 page); the axial stress at A is judged against -105 MPa as a provisional pilot judgement, awaiting the original P18 edition to confirm them (DEV-031). Generated per run by `tools/run_n02.py` (variants le11, free_uniform, free_linear, clamped). The driver writes the prescribed nodal temperature into the solver (DEV-030); run without it the body stays at the stress-free temperature. HEX8 and HEX20 only (DEV-032). |
| N03 | N03.yaml | Signed. Included. First suggested pilot. Only the implicit deck is supplied. |
| N04 | N04_pilot.yaml | The pilot is signed as N04_pilot; N04 itself has not been run. Included. Synthetic verification path, independent of P06. |
| N06 | N06.yaml | Not signed; run on the baseline (DEV-112). Rerun on 31 Dec 2026 with a corrected solver tolerance (DEV-113). Awaiting the original R0031 table. Generated per run by `tools/run_n06.py` (quarter cylinder, `tools/mesh_n06.py`): the driver fills the per-point stiffness with the wrap rotated to the hoop direction, applies the pressure and, with `--heated`, the thermal strain as nodal forces, and solves two steps for the zero-axial-force restraint (DEV-040 to DEV-043). Material data are vendor transcriptions; nu23, G12 and G23 are assumed. Run without the driver the deck has no load and the liner stiffness everywhere. |
| N05 | N05.yaml | Not signed; run on the baseline (DEV-112). Awaiting the original R0031. Generated per run by `tools/run_n05.py` (quarter strip, every ply meshed on its own, `tools/mesh_n05.py`): the driver fills the per-point stiffness with each ply rotated to the mesh axes and applies the line load at C as consistent nodal forces; `--direct` solves the same discrete problem with SciPy as a reference (DEV-090 to DEV-094). Span, ply order and thicknesses and the ply constants are vendor transcriptions; nu13, E3, width, overhang and the position of D are assumed. Run without the driver the deck has no load and the 0 degree ply everywhere. |
| N08 | N08.yaml | Not signed; run on the baseline (DEV-112). Awaiting R0026 data. Half-model punch block generated per run by `tools/run_n08.py` (`tools/mesh_n08.py`); geometry, material and loading are placeholders to be confirmed against R0026 NL5A (DEV-070 to DEV-075). `tools/evaluate.py N08 RUN --reference-curve FILE` compares with the authority curve once supplied. |
| N10 | N10.yaml | Not signed; run on the baseline (DEV-112). Two 20-node meshes with one element across the section do not converge. Curved cantilever (NAFEMS 3DNLG-5) as a solid, in mm. Generated per run by `tools/run_n10.py` (`tools/mesh_n10.py`); the driver writes the consistent tip-face loads and ramps them at every step. The reference is the Abaqus B32 beam result at Pz = 3000, a vendor transcription and a code-to-code target (DEV-080 to DEV-087). |
| V01 | V01.yaml | Signed. Included. Lamé problem, small strain. |
| V02 | V02.yaml, V02_plastic.yaml | Part 1 (V02.yaml, neo-Hookean branch, 20-node bricks at level 2): not signed, run on the baseline (DEV-112). Part 2 (V02_plastic.yaml, `--branch plastic`, Demo 10 power-law plasticity with reversal, DEV-050 to DEV-057): not signed, run on the baseline (DEV-112). Meshes generated per run by `tools/run_v02.py` (solid cylinder, `tools/mesh_v02.py`). The driver writes the end rotation at every step; run without it the end is held at zero rotation. |
| V03 | V03.yaml | Signed. Included. Central difference, constrained lateral motion. |
| V04 | V04.yaml | Verification part not signed; run on the baseline (DEV-112), GTN implicit (Aravas) update only (DEV-020). HEX8 misses the pressure screen on every mesh, HEX20 meets it. Corrected quarter-bar meshes are generated per run by `tools/mesh_v04.py`; the HEX20 runs carry the mesh and local-field figures. |
| V05 | V05.yaml | Not signed; run on the baseline (DEV-112). Numerical pilot: `tools/run_v05.py` writes the Cu-1 quarter cylinder in mm per run (`tools/mesh_v05.py`, `impact_face` at z = 0) and records the initial Gauss-point temperature, the wall work in the ramp and the stable step; `tools/evaluate.py V05` extracts length, largest diameter and profile. The comparison with the measured contour is a hook that stays blocked until a contour file is given (data hold); `tools/compare_v05.py` gives the ramp sensitivity (DEV-100 to DEV-107). The deck stays plain (fully integrated HEX8, as the case pilot); `tools/run_v05.py --volumetric fbar` runs an F-bar variant on the same mesh and ramp, and `tools/compare_v05.py` labels and compares plain against F-bar without a limit (DEV-108, decision 25 Dec 2026). |
| V06a | V06a.yaml | Signed. The double cantilever beam is generated per run by `tools/run_v06a.py` (`tools/mesh_v06a.py`), with a split interface, cohesive connectivity and line sets. The deck uses a cohesive viscosity, an experimental option (DEV-016). |
| V06b | V06b.yaml | Not signed; run on the baseline (DEV-112). The mesh is generated per run by `tools/run_v06b.py` (`tools/mesh_v06b.py`): split interface, notch faces pre-cracked so that they cannot interpenetrate (DEV-021). Compliance and energy release rate are judged against the independent linear solve of `tools/vvlib/flexure.py`, which needs scipy (DEV-023). |
| V06c | V06c.yaml | Not signed; run on the baseline (DEV-112). The mixed-mode bending lever is part of the mesh (`tools/mesh_v06c.py`); `tools/run_v06c.py --mode-fraction` sets its arm for the requested mode fraction (DEV-022). The pure-mode endpoints are V06a and V06b; mode fraction 1 also runs on the lever. The dissipated energy is judged against the cohesive law integrated along the opening paths of the run (DEV-028). |
| V07 | V07.yaml | Verification part signed. The Demo 25 column is generated per run by `tools/run_v07.py` (`tools/mesh_v07.py`), which also records the velocity of the free face. The comparison with a measurement waits for data. |
| V08 | V08_quick.yaml, V08_3d.yaml, V08_subcycled.yaml | Damage subcycling signed for the 2-D slice at 10 micrometre (`CLAIMS.md`, DEV-111); mesh accuracy, the 3-D runs and fragments are open. Quarter-ring meshes are generated per run by `tools/mesh_v08.py` (the Demo 26 generator; the two 3D inputs share one mesh). `tools/run_v08.py` records the five outer radial velocities (and their values before each erosion pass), the damage maxima and decrease, the erosion ledger, the eroded mass and the cost split into steps and wall per step; `tools/evaluate.py V08` extracts one run and `tools/compare_v08.py` judges matched pairs (DEV-060 to DEV-066). |

## Offline checks

Run from the extracted directory. Keep assertions enabled.

```bash
python tools/check.py
python tools/reference.py
python tools/build_starters.py 2 --out work/L2
```

The third command writes a new set of five decks and matching meshes. Repeat with 1, 4, 8 or 16 in separate directories; `--case` builds one case only. The generator overwrites its own filenames inside the named destination. Pilot V03 scales its time step with mesh spacing. For a split error study hold one parameter fixed as specified in the case. T3 keeps time fixed when the mesh changes.

## Installed-environment checks

In the NumerixWeave Python environment, from this directory, run the following before using any deck.

```bash
python tools/check.py --native
python tools/pilot.py N03 --backend cpu
```

The second command is an optional starter for a single pilot in a new run directory. Inspect the mesh and region mapping and the initial state first. The pilot runner never declares a pass. Use separate runs for repeat measurements. `python tools/evaluate.py N03 RUN_FOLDER` then compares a run with its reference.

## Campaign on a cluster

`tools/campaign.py` runs the study runs of all cases on one installed build, for example as a SLURM job array with one GPU per job. The list of runs, their groups and their estimated times (measured on a GB10) are in the file.

```bash
python tools/campaign.py list --group v06a
python tools/campaign.py run --out out --group v06b --group v06c --task 1/8 --time-limit 42900 --expect nw-tifem=0.9.0 --expect nw-engine=0.2.0
python tools/campaign.py status --out out
```

* Each run has its own folder `out/<name>/` with the solver's run folder, `run.log`, `evaluation.txt` and `result.json` (exit codes, times, host, GPU, package versions, engine commit). `result.json` is written last.
* `--task K/N` gives job K its share of the runs. Submit the same command again to continue: finished runs are skipped, a run that was cut off starts again in a new folder and its old folder is kept under another name. Do not let two jobs work on the same run at the same time. `--retry-failed` repeats failed runs.
* `--time-limit S` starts a run only when its estimate, times `--scale`, fits in the time that is left. Set `--scale` from the first results on another GPU.
* `--expect PACKAGE=VERSION` refuses to start on another build, or when the solver packages come from a source tree.
* The `v04` runs need the round-bar meshes in `--mesh-dir` (`round_bar_c32.inp`, `round_bar_c32_hex20.inp` and so on, see `tools/mesh_v04.py`). The runs with `--linear-solver direct` need the cuDSS library on CUDA.

A finished run is not a passed case. The evaluation compares with the references and leaves the status at NOT_RUN; a reviewer decides.

## Evidence folders

```bash
python tools/build_evidence.py --from out
python tools/build_evidence.py --check
```

The first command writes `evidence/` from a campaign output folder. It removes paths and host names and changes no number. It needs matplotlib. The second compares the judged figures with those stated in `CLAIMS.md` and lists every difference.

## Provenance and limitations

The geometry check of `tools/check.py` covers HEX8 determinants and named sets on the five generated pilots only.

The solver parameters in inputs/ were adapted on 2026-12-13 from the public NumerixWeave examples 00, 01, 04b, 05, 10, 24, 25 and 26. Adaptations include names, output paths, explicit geometric-stiffness flags, pilot cases, designated constitutive choices and the subcycling comparison. NumerixWeave and this repository are under the same licence, [LGPL-3.0](../LICENSE). No NAFEMS publications, vendor meshes or experimental traces are redistributed. The URLs in catalog.json identify public transcriptions or catalogue entries. Confirm the authoritative edition for formal reproduction.
