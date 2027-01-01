"""Compare the final shapes of two V05 runs of tools/run_v05.py: final length, largest diameter and
the radial profile on z/L_f. No decision is made here.

The difference of a quantity is 100 |Q_a - Q_b| / Q_b, run b being the reference (the finer mesh
or the shorter ramp). When the two runs differ only in the wall ramp, the larger of the length
and diameter differences is the ramp sensitivity of the case (proposed limit
ramp_sensitivity_pct_max); otherwise it is reported as a mesh or other difference without a
limit. The profile difference is the L2 measure of tools/vvlib/v05.py with run b's profile in
place of the measured contour.

Plain against F-bar: each run is labelled 'plain' (fully integrated HEX8, the case pilot) or
'fbar-<jbar>', and the in-element pressure oscillation p95 (locking indicator) of both is listed.
When the two runs differ only in the volumetric treatment (same mesh, ramp, end time and step
factor), the volumetric_* rows give the length, diameter and profile differences taken against
the F-bar run, whichever order the runs are given in (against run b when both or neither use
F-bar), and volumetric_effect_pct is the larger of the length and diameter differences. The case
sets no limit on it (DEV-108). builds_differ names the solver or engine commits that differ
between the two runs; a like-for-like comparison has none.

Example: python tools/compare_v05.py runs/V05/cuda-A runs/V05/cuda-B --out runs/V05/ramp_A_vs_B.json
         python tools/compare_v05.py runs/V05/cuda-PLAIN runs/V05/cuda-FBAR-fbar --out runs/V05/plain_vs_fbar.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from vvlib import v05
from vvlib.common import case_path, load_case

VARIANT_KEYS = ('radial_elements', 'ramp_s', 'total_s', 'cfl_factor', 'model', 'volumetric', 'fbar_jbar', 'backend')
VOLUMETRIC_KEYS = ('volumetric', 'fbar_jbar')
# Solver builds; a difference is listed in builds_differ, it does not change differs_in.
BUILD_KEYS = ('numerixweave_commit', 'engine_commit')
PRINTED = ('differs_in', 'builds_differ', 'label_a', 'label_b', 'length_a_m', 'length_b_m', 'length_difference_pct',
           'max_diameter_a_m', 'max_diameter_b_m', 'diameter_difference_pct', 'profile_difference_pct',
           'pressure_oscillation_p95_a', 'pressure_oscillation_p95_b', 'ramp_sensitivity_pct',
           'ramp_sensitivity_limit_pct', 'within_limit', 'volumetric_reference',
           'volumetric_length_difference_pct', 'volumetric_diameter_difference_pct',
           'volumetric_profile_difference_pct', 'volumetric_effect_pct')


def variant(run_dir, out):
    """Variant keys of a run: probe.json, with the volumetric treatment taken from the extraction
    of the run's resolved.yaml (runs recorded before the option existed are plain)."""
    info = json.loads((Path(run_dir) / v05.PROBE_INFO).read_text())
    v = {k: info.get(k) for k in VARIANT_KEYS}
    v.update(volumetric=out['volumetric']['mode'], fbar_jbar=out['volumetric']['fbar_jbar'])
    return v


def differences(sa, sb, radius):
    """Length, diameter and profile differences in percent of shape b (shapes of v05.extract)."""
    d_len = 100 * abs(sa['length'] - sb['length']) / sb['length']
    d_dia = 100 * abs(sa['max_diameter'] - sb['max_diameter']) / sb['max_diameter']
    contour = dict(z_m=np.array([p['z_m'] for p in sb['profile']]), r_m=np.array([p['r_m'] for p in sb['profile']]),
                   final_length_m=sb['length'], max_diameter_m=sb['max_diameter'])
    d_prof, _ = v05.profile_error_pct(sa['profile'], contour, radius)
    return d_len, d_dia, d_prof


def compare(run_a, run_b, case_spec=None):
    """Dict with both variants and labels, the final shapes' length and diameter, their percent
    differences, the profile difference, both locking indicators and, for runs differing only in
    the ramp, the ramp sensitivity row, or, for runs differing only in the volumetric treatment,
    the volumetric rows."""
    spec = load_case(case_spec or case_path('V05'))
    out_a, out_b = v05.extract(run_a, spec), v05.extract(run_b, spec)
    sa, sb = out_a['shape'], out_b['shape']
    va, vb = variant(run_a, out_a), variant(run_b, out_b)
    differs = sorted(k for k in VARIANT_KEYS if k != 'backend' and va[k] != vb[k])
    radius = float(spec['parameters']['diameter_m']) / 2
    d_len, d_dia, d_prof = differences(sa, sb, radius)
    p95 = [(o['pressure_oscillation'] or {}).get('p95') for o in (out_a, out_b)]
    ia, ib = (json.loads((Path(r) / v05.PROBE_INFO).read_text()) for r in (run_a, run_b))
    builds = sorted(k for k in BUILD_KEYS if ia.get(k) != ib.get(k))
    res = dict(run_a=str(run_a), run_b=str(run_b), variant_a=va, variant_b=vb, differs_in=differs, builds_differ=builds,
               label_a=out_a['volumetric']['label'], label_b=out_b['volumetric']['label'],
               length_a_m=sa['length'], length_b_m=sb['length'], max_diameter_a_m=sa['max_diameter'],
               max_diameter_b_m=sb['max_diameter'], length_difference_pct=d_len, diameter_difference_pct=d_dia,
               profile_difference_pct=d_prof, pressure_oscillation_p95_a=p95[0], pressure_oscillation_p95_b=p95[1],
               status='NOT_RUN')
    if differs == ['ramp_s']:
        lim = spec['proposed_acceptance']['ramp_sensitivity_pct_max']
        res.update(ramp_sensitivity_pct=max(d_len, d_dia), ramp_sensitivity_limit_pct=lim,
                   within_limit=bool(max(d_len, d_dia) <= lim))
    elif differs and set(differs) <= set(VOLUMETRIC_KEYS):
        ref_a = va['volumetric'] == 'fbar' and vb['volumetric'] != 'fbar'
        dl, dd, dp = differences(sb, sa, radius) if ref_a else (d_len, d_dia, d_prof)
        res.update(volumetric_reference='a' if ref_a else 'b', volumetric_length_difference_pct=dl,
                   volumetric_diameter_difference_pct=dd, volumetric_profile_difference_pct=dp,
                   volumetric_effect_pct=max(dl, dd),
                   volumetric_note='same mesh and ramp, different HEX8 volumetric treatment; no limit in the case')
    return res


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('run_a', type=Path)
    P.add_argument('run_b', type=Path, help='reference run (finer mesh or shorter ramp)')
    P.add_argument('--out', type=Path, default=None, help='write the comparison as JSON')
    a = P.parse_args(argv)
    res = compare(a.run_a, a.run_b)
    for k in PRINTED:
        if k in res:
            print(f'{k}: {res[k]}')
    if a.out is not None:
        a.out.write_text(json.dumps(res, indent=2) + '\n')
        print('written', a.out)
    print('status NOT_RUN')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
