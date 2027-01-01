"""Run V06c, the mixed-mode bending specimen with a cohesive interface, for one study variant.

The specimen and interface are those of V06b; tools/mesh_v06c.py adds the loading lever (hinge
at the end of the upper arm, saddle at midspan, load at L + c). The variant is the mode fraction
m = G_II / (G_I + G_II) the lever is set for, the element size dx, the number of load increments
and the interface penalty stiffness K. The run folder is runs/V06c/<backend>-<utc stamp>/ with
the records of tools/run_v06b.py (see its docstring); the specimen columns of probes.csv are:
  lever_disp_m                 minus the mean u_z on lever_load (the driven lever end), downward
  P_N                          minus the z internal force summed over lever_load (the lever load)
  F_saddle_N                   downward force of the saddle faces on the upper arm
  F_hinge_N                    upward hinge force on the upper arm, F_saddle - P (lever balance)
  u_hinge_m                    mean u_z on hinge_upper
  opening_end_m                u_hinge minus the mean u_z on hinge_lower (opening at x = 0)
  w_saddle_m                   minus the mean u_z on saddle_center (midspan, upper face)
  w_lever_rigid_m              load-point deflection of a rigid lever on the measured hinge and
                               saddle motion, w_saddle + c / L (w_saddle + u_hinge)
  R_left_N, R_right_N          z internal force summed over hinge_lower, support_right
  saddle_gap_min_m             smallest normal opening of the saddle faces (negative in contact)
The specimen-side quantities (forces at the hinge and saddle, w_lever_rigid_m) do not depend on
the lever's own elasticity; lever_disp_m does.

Lever arm c: 'calibrated' (default) takes the c at which the independent linear elastic
reference of vvlib/flexure.py gives the requested mode fraction at the initial crack by the
virtual crack closure technique, on the run's own arm mesh; 'beam' takes the beam-theory value
(mesh_v06c.lever_c_beam); --lever-c gives c directly. The run records c, the target and the
reference mode fraction in run_info.json.

Final lever-end deflection (the deck value is replaced): --end; else --end-factor times the
beam-theory load-point deflection at the toughness-limited lever load at a0; else (default) the
beam-theory deflection on the toughness-limited branch at the crack length
a0 + --end-crack (L - a0), the fraction 0.7 by default. Below the saddle (a < L) the beam lever
load falls as 1 / a, so the run ends at about a0 / a_end of the peak load, 0.74 at 0.7, for every
mode fraction. Past the saddle G / P^2 falls with a and the load rises again; a run that goes
there can end at its largest load (a ramp of 2.5 times the peak deflection takes the beam crack
past L at 0.5 to 0.66 of the load time for the three mode fractions). --load-path refined puts
the steps where the crack grows (see tools/run_v06b.py).

Examples (cheapest first):
  python tools/run_v06c.py --mode-fraction 0.5 --dx 5e-4 --n-steps 400 --stop-after 3
  python tools/run_v06c.py --mode-fraction 0.5 --dx 5e-4 --n-steps 400
  python tools/run_v06c.py --mode-fraction 0.75 --dx 5e-4 --n-steps 400 --load-path refined
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_v06b  # noqa: E402
import mesh_v06c  # noqa: E402
import run_v06b  # noqa: E402
from vvlib import flexure  # noqa: E402

CASE = 'V06c'
END_CRACK = 0.7  # default end: beam crack at a0 + END_CRACK (L - a0)
MMB_COLUMNS = ('lever_disp_m', 'P_N', 'F_saddle_N', 'F_hinge_N', 'u_hinge_m', 'opening_end_m', 'w_saddle_m',
               'w_lever_rigid_m', 'R_left_N', 'R_right_N', 'saddle_gap_min_m')
COLUMNS = ('step', 'time_s') + MMB_COLUMNS + run_v06b.SHARED


def mmb_channels(U, f, fc, F_elem, nsets, probe):
    """Specimen columns of V06c (see the module docstring)."""
    nf, first = probe.nf, probe.n_int + probe.n_crack
    c, L = float(probe.info['c_m']), float(probe.info['L_m'])
    P = -float(f[nsets['lever_load'], 2].sum())
    F_s = float(F_elem[first:, :nf, 2].sum())
    u_h = float(U[nsets['hinge_upper'], 2].mean())
    w_s = -float(U[nsets['saddle_center'], 2].mean())
    gap = (probe.sep[first:] * probe.nrm[first:]).sum(-1) if probe.nodal_rule else np.array([np.nan])
    return dict(lever_disp_m=-float(U[nsets['lever_load'], 2].mean()), P_N=P, F_saddle_N=F_s, F_hinge_N=F_s - P,
                u_hinge_m=u_h, opening_end_m=u_h - float(U[nsets['hinge_lower'], 2].mean()), w_saddle_m=w_s,
                w_lever_rigid_m=w_s + c / L * (w_s + u_h), R_left_N=float(f[nsets['hinge_lower'], 2].sum()),
                R_right_N=float(f[nsets['support_right'], 2].sum()), saddle_gap_min_m=float(gap.min()))


def reference_model(m, E, nu):
    """Independent linear model of the arms of mesh `m` (mesh_v06c.build output)."""
    arms = m['region'] == 0
    faces = [np.stack([b.ravel(), t.ravel()], axis=1) for b, t in ((m['coh_bottom'], m['coh_top']),
                                                                    (m['pre_bottom'], m['pre_top']))]
    pairs = np.unique(np.concatenate(faces), axis=0)
    pairs = pairs[np.abs(m['coords'][pairs[:, 0], 2]) < flexure.INTERFACE_Z_TOL]
    return flexure.Model(m['coords'], m['hex8'][arms], E, nu, pairs, m['nsets'], m['dx'])


def lever_arm(how, m_target, dx, nz, ny, dims, E, nu, given=None):
    """(c, reference mode fraction at a0 or None, c of beam theory) for the requested lever setting."""
    S, h, b, a0 = dims['span_or_length'], dims['arm_thickness'], dims['width'], dims['initial_crack']
    L = S / 2
    c_beam = mesh_v06c.lever_c_beam(m_target, L)
    if given is not None:
        return float(given), None, c_beam
    if how == 'beam' or m_target >= 1.0:
        return c_beam, None, c_beam
    m = mesh_v06c.build(dx, c_beam, nz, ny, S=S, h=h, b=b, a0=a0)
    c, mix = flexure.calibrate_lever(reference_model(m, E, nu), a0, L, m_target)
    return c, mix, c_beam


def end_deflection(c, a0, L, E, b, h, law, end=None, end_factor=None, end_crack=END_CRACK):
    """(final lever-end deflection in m, positive; record for run_info.json) by the rule of the
    module docstring. `law` = (G_Ic, G_IIc, bk_eta); beam theory for the full width b."""
    pk = flexure.mmb_lefm(a0, c, L, E, b, h, *law)
    rec = dict(mode_fraction_beam=pk['mix'], lever_load_critical_beam_N=pk['P'])
    if end is not None:
        value, rule = abs(float(end)), 'given'
    elif end_factor is not None:
        value, rule = float(end_factor) * pk['deflection'], 'end_factor'
        rec.update(end_factor=float(end_factor))
    else:
        if not 0 < end_crack < 1:
            raise ValueError('--end-crack must lie between 0 and 1')
        a_end = a0 + end_crack * (L - a0)
        tip = flexure.mmb_lefm(a_end, c, L, E, b, h, *law)
        value, rule = tip['deflection'], 'end_crack'
        rec.update(end_crack_fraction=float(end_crack), a_end_beam_m=a_end, lever_load_end_beam_N=tip['P'])
    rec.update(end_rule=rule, end_lever_deflection_m=value)
    return value, rec


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_v06b.add_solver_options(P)
    P.add_argument('--mode-fraction', type=float, default=0.5, help='target G_II / (G_I + G_II), in (0, 1]')
    P.add_argument('--lever', choices=['calibrated', 'beam'], default='calibrated', help='how c is chosen')
    P.add_argument('--lever-c', type=float, default=None, help='lever arm beyond the saddle in m (overrides --lever)')
    P.add_argument('--end', type=float, default=None, help='final lever-end deflection in m')
    P.add_argument('--end-factor', type=float, default=None,
                   help='final lever-end deflection over the beam-theory deflection at the critical load at a0')
    P.add_argument('--end-crack', type=float, default=END_CRACK,
                   help='final deflection where the beam-theory crack reaches a0 + END_CRACK (L - a0)')
    a = P.parse_args(argv)
    run_v06b.check_options(P, a)
    if not 0 < a.mode_fraction <= 1:
        P.error('--mode-fraction must lie in (0, 1]')
    if a.end_factor is not None and not a.end_factor > 0:
        P.error('--end-factor must be positive')
    import yaml
    root = a.root.resolve()
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    par = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())['parameters']
    dims = par['proposed_dimensions_m']
    S, h, b, a0 = dims['span_or_length'], dims['arm_thickness'], dims['width'], dims['initial_crack']
    L, E, nu = S / 2, float(par['E_Pa']), float(par['nu'])
    c, mix_ref, c_beam = lever_arm(a.lever, a.mode_fraction, a.dx, a.nz, a.ny, dims, E, nu, a.lever_c)
    mesh = mesh_v06c.build(a.dx, c, a.nz, a.ny, S=S, h=h, b=b, a0=a0)
    card = next(m['Cohesive'] for m in d['materials'] if m.get('Cohesive'))
    law = (float(card['G_Ic']), float(card['G_IIc']), float(card['bk_eta']))
    run_v06b.set_eta_visc(d, a.eta_visc)
    try:
        end, rule = end_deflection(c, a0, L, E, b, h, law, a.end, a.end_factor, a.end_crack)
        peak = flexure.mmb_lefm(a0, c, L, E, b, h, *law)['deflection']
        path = run_v06b.apply_load_path(d, 'lever_load', -end, a, peak)
    except ValueError as e:
        P.error(str(e))
    sizes = mesh_v06c.sizes(a.dx, c, a.nz, a.ny, S=S, h=h, b=b, a0=a0)
    extra = dict(specimen='MMB', mode_fraction_target=a.mode_fraction, lever=('given' if a.lever_c is not None
                                                                              else a.lever),
                 c_m=c, c_beam_m=c_beam, mode_fraction_reference_a0=mix_ref, x_load_m=mesh['x_load'],
                 lever_gap_m=mesh['lever_gap'], lever_height_m=mesh['lever_height'],
                 lever_E_Pa=float(next(m for m in d['materials'] if mesh_v06c.LEVER_REGION in m.get('regions', []))
                                  ['Elastic']['E']), **rule, **path)
    print(f'lever arm c = {c:.6g} m ({extra["lever"]}; beam theory {c_beam:.6g} m), target mode fraction '
          f'{a.mode_fraction}, reference {mix_ref}, final lever deflection {end:.6g} m ({rule["end_rule"]}, '
          f'{path["end_over_peak_deflection"]:.3g} times the beam peak deflection), load path {a.load_path}',
          flush=True)
    tag = f'm{a.mode_fraction:g}_dx{a.dx:g}_nz{a.nz}_ny{a.ny}'
    return run_v06b.drive(CASE, a, d, mesh, f'{CASE}_{tag}.inp',
                          lambda p, m: mesh_v06b.write_inp(p, m, title='V06c mixed-mode bending, half width, arms, '
                                                                       'interface, notch faces and lever'),
                          sizes, extra, COLUMNS, mmb_channels)


if __name__ == '__main__':
    sys.exit(main())
