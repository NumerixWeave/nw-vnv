# Baseline

The revisions every run of this section is tied to. A result obtained on
another revision is not comparable until it is rerun or the baseline is moved
here with a dated entry.

## Current baseline (2026-12-31)

| Item | Value |
|---|---|
| NumerixWeave | public release `public-beta-2026.12.2`, commit `1aefc873c4ed861f25b638480fca21978288be14` |
| Packages from PyPI | `nw-tifem` 0.9.0, `nw-ticonstit` 0.20.0, `nw-tisolvers` 0.5.0, `nw-tiprpo` 0.7.0, `nw-tidist` 0.2.0, `nw-capabilities` 0.3.0 |
| NW Engine | `nw-engine` 0.2.0 from PyPI, commit `c56ab4f88aba8173103f861ed7795a9ef5f0b5bb`, capabilities 86 |
| Engine wheel, Linux x86-64 | `nw_engine-0.2.0-cp312-cp312-manylinux_2_27_x86_64.whl`, sha256 `6addeb9b13f6cbca900296bbeb6f83924dc94ac1f6c6b6edac25451423fba49e` |
| Direct solver (experimental option) | cuDSS 1.0.0.35 for CUDA 13 |
| Python | CPython 3.12 |
| Precision | FP64 (`optimization.ti_type: f64`) |
| Backend | CUDA on one NVIDIA A100-SXM4-40GB |

A run installs the packages from PyPI and uses no source tree.
`tools/campaign.py --expect` refuses to start with another version or with
solver packages from outside site-packages, and records the versions, the
engine commit and the GPU in `result.json`.

The plan was written against public release `ad783d398abe`; the moves since then are
recorded in `DEVIATIONS.md` (this one: DEV-112). When the baseline moves again
the signed cases are rerun.

## Earlier baselines

| Dates | NumerixWeave | NW Engine | Note |
|---|---|---|---|
| 2026-12-18 to 2026-12-31 | `69799b6ef15a` | `4bf420b3e995` | Provisional: a development head and an engine build that was not a release (wheel for aarch64, sha256 `15a6e1074b439f1554e94f0f09ea04aa42cd640cff7691c4e1148952eebdc7c2`), run on the GB10 of a DGX Spark. Replaced by the public release (DEV-112). |
| 2026-12-15 to 2026-12-18 | `600398ac524a` | `4bf420b3e995` | Replaced by the development head that applies the cohesive viscosity (`a7c50b1c0`, issue 1422) and the multigrid fixes (DEV-017). |
| 2026-12-14 to 2026-12-15 | `54d91cb39971` | `4bf420b3e995` | Replaced when the fixes of NumerixWeave issues 1416 and 1418 reached the development head (DEV-015). |
