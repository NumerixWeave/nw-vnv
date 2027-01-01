"""V03: longitudinal pulse in a laterally restrained bar: free-face and midspan velocity, the pulse
reflected from the free face, and the energy after the drive.

Velocity times: the written velocity of a step applies at the metadata time plus
velocity_time_shift_dt times dt (conventions.py). Every quantity compared at a time uses that
velocity time, including the peak fits and the time windows. While the shift is not settled
(None), the free-face peak time, the velocity histories and the energy drift are blocked; peak
amplitudes are then fitted at metadata times and reported; the drive residual is reported for both
candidate shifts.

A run whose output does not reach the deck's total time solver.time.total is refused (ValueError)."""
import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, final_step, largest, load_case, load_run,
                     metric, reference, result, scalar_pct, table_value)
from .conventions import resolve

SRC = 'tools/reference.py v03_velocity'
SHIFTS = (None, 0.0, -0.5)


def parabolic_peak(t, v):
    """(time in s, value, sample index) of the maximum of samples v(t) by a parabola through the
    largest sample and its two neighbours. Returns None when the maximum is at either end."""
    i = int(np.argmax(v))
    if i == 0 or i == len(v) - 1:
        return None
    tt = np.asarray(t[i - 1:i + 2]) - t[i]
    scale = max(abs(tt[0]), abs(tt[2]))
    a, b, c = np.polyfit(tt / scale, v[i - 1:i + 2], 2)
    if a >= 0:
        return None
    x = -b / (2 * a)
    return t[i] + x * scale, c - b * b / (4 * a), i


def resolved_peak(t, v, max_span):
    """parabolic_peak of v(t), or (None, reason) when it is missing or the two samples around the
    maximum span more than max_span (s)."""
    pk = parabolic_peak(t, v) if len(t) >= 3 else None
    if pk is None:
        return None, f'output sampling does not resolve the peak ({len(t)} samples in the window)'
    span = t[pk[2] + 1] - t[pk[2] - 1]
    if span > max_span:
        return None, f'samples around the maximum span {span:.3g} s, more than {max_span:.3g} s'
    return pk, None


def energies(mesh, rho, E, nu, u, v):
    """Strain energy, kinetic energy with consistent mass and with row-sum lumped mass, in J."""
    se = fem.strain_energy(mesh.coords, mesh.conn, u, E, nu)
    ke_c = fem.kinetic_energy_consistent(mesh.coords, mesh.conn, rho, v)
    ke_l = 0.5 * float(np.sum(fem.lumped_mass(mesh.coords, mesh.conn, rho) * np.sum(v * v, axis=1)))
    return se, ke_c, ke_l


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    shift = conv['velocity_time_shift_dt']
    if shift not in SHIFTS:
        raise ValueError('velocity_time_shift_dt must be None, 0.0 or -0.5')
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'velocity'], mesh_file)
    final_step(res, deck)
    ref = reference()
    E, nu, rho, L = par['E_Pa'], par['nu'], par['rho_kg_m3'], par['length_m']
    T = ref.V03_PULSE_S
    c = ref.v03_wave_speed(E, nu, rho)
    if abs(c - par['c_m_s']) > 1e-9 * c:
        warnings.append(f'case c_m_s {par["c_m_s"]} differs from the computed {c}')
    mat = deck['materials'][0]['Elastic']
    check_deck_values({'E': (mat.get('E'), E), 'nu': (mat.get('nu'), nu), 'rho': (mat.get('rho'), rho)})
    free, gauge, drive = mesh.nsets['free'], mesh.nsets['gauge'], mesh.nsets['drive']
    z_gauge = float(mesh.coords[gauge, 2].mean())
    drive_bc = next(b['value'] for b in deck['boundary_conditions']['dirichlet']
                    if b['field'] == 'velocity' and b['region'] == 'drive')
    unsettled = 'velocity time convention not settled: velocity_time_shift_dt'

    t = res.times()
    dt = np.array([s.dt for s in res.steps])
    if shift is None:
        tv = None
    elif shift == 0.0:
        tv = t.copy()
    else:
        if not np.all(np.isfinite(dt) & (dt > 0)):
            raise ValueError('dt missing in the step metadata; velocity times cannot be shifted')
        tv = t + shift * dt
    # Time axis of the peak fits and windows: velocity times, or metadata times while unsettled.
    ta = t if tv is None else tv
    axis = 'metadata times' if tv is None else 'velocity times'
    vff = np.array([s.fields['velocity'][free, 2].mean() for s in res.steps])
    vg = np.array([s.fields['velocity'][gauge, 2].mean() for s in res.steps])
    rff = rg = None
    if tv is not None:
        rff = np.array([ref.v03_velocity(x, L, L, c, T) for x in tv])
        rg = np.array([ref.v03_velocity(x, z_gauge, L, c, T) for x in tv])
    series = [dict(step=s.step, time_s=s.time, velocity_time_s=None if tv is None else float(tv[k]),
                   free_face_vz_m_s=float(vff[k]), free_face_reference_m_s=None if rff is None else float(rff[k]),
                   gauge_vz_m_s=float(vg[k]), gauge_reference_m_s=None if rg is None else float(rg[k]))
              for k, s in enumerate(res.steps)]
    rows = []
    lim_t, lim_a = acc['peak_time_error_pct_max'], acc['amplitude_error_pct_max']

    # First arrival at the free face: L/c + T/2 with twice the drive amplitude (case peak_m_s = 2).
    t_peak_ref, v_peak_ref = L / c + T / 2, float(par['peak_m_s'])
    window = ta < 3 * L / c
    pk, why = resolved_peak(ta[window], vff[window], T / 4)
    if pk is None:
        rows.append(blocked('free_face_first_peak_time', 's', t_peak_ref, 'scalar_pct', lim_t, why, 'free face',
                            source=SRC))
        rows.append(blocked('free_face_first_peak_velocity', 'm/s', v_peak_ref, 'scalar_pct', lim_a, why,
                            'free face', source='cases/V03.yaml peak_m_s'))
    else:
        vp = pk[1]
        if tv is None:
            rows.append(blocked('free_face_first_peak_time', 's', t_peak_ref, 'scalar_pct', lim_t, unsettled,
                                'free face, mean v_z', source=SRC))
            tp = None
        else:
            tp = pk[0]
            rows.append(metric('free_face_first_peak_time', 's', tp, t_peak_ref, 'scalar_pct',
                               scalar_pct(tp, t_peak_ref), lim_t, 'free face, mean v_z',
                               note=f'parabolic interpolation at velocity times (shift {shift} dt)', source=SRC))
        rows.append(metric('free_face_first_peak_velocity', 'm/s', vp, v_peak_ref, 'scalar_pct',
                           scalar_pct(vp, v_peak_ref), lim_a, 'free face, mean v_z', tp,
                           note=f'parabolic interpolation at {axis}', source='cases/V03.yaml peak_m_s'))

    # Pulse reflected from the free face, passing the midspan gauge during [t0, t0 + T].
    t0 = (2 * L - z_gauge) / c
    v_refl = ref.v03_velocity(t0 + T / 2, z_gauge, L, c, T)
    pos_g = f'gauge z={z_gauge:.6g} m, mean v_z'
    win = (ta >= t0) & (ta <= t0 + T)
    sign = 0.0
    if win.any():
        j = int(np.argmax(np.abs(vg[win])))
        sign = float(np.sign(vg[win][j]))
    pk, why = resolved_peak(ta[win], sign * vg[win], T / 4) if sign != 0 else (None, 'no nonzero velocity in the window')
    if pk is None:
        why = f'window {t0:.6g} s to {t0 + T:.6g} s: {why}'
        rows.append(blocked('gauge_reflected_peak_velocity', 'm/s', v_refl, 'scalar_pct', lim_a, why, pos_g,
                            source=SRC))
        rows.append(blocked('gauge_reflected_sign', '1', float(np.sign(v_refl)), 'sign_mismatch', 0.0, why, pos_g,
                            source=SRC))
    else:
        peak = sign * pk[1]
        note = (f'largest |v_z| between {t0:.6g} s and {t0 + T:.6g} s at {axis}, parabolic interpolation; '
                f'the pulse reflected from the free face')
        rows.append(metric('gauge_reflected_peak_velocity', 'm/s', peak, v_refl, 'scalar_pct',
                           scalar_pct(peak, v_refl), lim_a, pos_g, note=note, source=SRC))
        mismatch = 0.0 if np.sign(peak) == np.sign(v_refl) else 1.0
        rows.append(metric('gauge_reflected_sign', '1', float(np.sign(peak)), float(np.sign(v_refl)),
                           'sign_mismatch', mismatch, 0.0, pos_g, note='sign of the reflected pulse', source=SRC))

    for name, v, r, pos in (('free_face_velocity_history', vff, rff, 'free face, mean v_z'),
                            ('gauge_velocity_history', vg, rg, pos_g)):
        if r is None:
            rows.append(blocked(name, '1', 0.0, 'rms_over_peak', None, unsettled, pos, source=SRC))
        else:
            rms = float(np.sqrt(np.mean((v - r) ** 2)) / v_peak_ref)
            rows.append(metric(name, '1', rms, 0.0, 'rms_over_peak', rms, position=pos, source=SRC,
                               note=f'RMS difference at velocity times divided by {v_peak_ref} m/s; no limit '
                                    f'in the case; trace in series_velocity.csv'))

    def drive_residual(s_shift):
        # A zero shift needs no dt, so a step without dt still has a velocity time.
        return largest(np.abs(s.fields['velocity'][drive, 2]
                              - table_value(drive_bc, s.time if s_shift == 0.0 else s.time + s_shift * s.dt)).max()
                       for s in res.steps)

    if shift is None:
        for variant, s_shift in (('shift_0', 0.0), ('shift_-0.5', -0.5)):
            r = drive_residual(s_shift)
            rows.append(metric('drive_velocity_residual', 'm/s', r, 0.0, 'abs', r, position='drive', variant=variant,
                               note=f'table at metadata time {s_shift:+} dt; the velocity time convention is not '
                                    f'settled, both candidates shown', source='resolved.yaml dirichlet'))
    else:
        r = drive_residual(shift)
        rows.append(metric('drive_velocity_residual', 'm/s', r, 0.0, 'abs', r, position='drive',
                           note=f'table at the velocity time (shift {shift} dt)', source='resolved.yaml dirichlet'))
    rollers = largest(dirichlet_residual(deck, mesh, 'displacement', s.fields['displacement'], s.time)
                      for s in res.steps)
    rows.append(metric('dirichlet_residual_displacement', 'm', rollers, 0.0, 'abs', rollers,
                       position='rollers', note='largest |u_x|, |u_y| on the roller set',
                       source='resolved.yaml dirichlet'))

    lim_e = acc['post_drive_energy_drift_pct_max']
    variants = ((1, 'consistent_mass'), (2, 'lumped_mass'))
    if tv is None:
        for _, v in variants:
            rows.append(blocked('post_drive_energy_drift', '%', 0.0, 'drift_pct', lim_e, unsettled, variant=v))
        return result('V03', 'pilot', rows, warnings, series={'velocity': series})
    pairs = []
    for k, s in enumerate(res.steps):
        # The step must start after the drive; with a zero shift the step time itself is used.
        start = s.time if shift == 0.0 else s.time - s.dt
        if not start >= T:
            continue
        if shift == -0.5:
            if k == 0 or res.steps[k - 1].step != s.step - 1:
                continue
            u = 0.5 * (s.fields['displacement'] + res.steps[k - 1].fields['displacement'])
        else:
            u = s.fields['displacement']
        pairs.append((float(tv[k]), energies(mesh, rho, E, nu, u, s.fields['velocity'])))
    if len(pairs) < 2:
        for _, v in variants:
            rows.append(blocked('post_drive_energy_drift', '%', 0.0, 'drift_pct', lim_e,
                                'fewer than two written steps after the drive', variant=v))
    else:
        for j, v in variants:
            tot = np.array([e[0] + e[j] for _, e in pairs])
            drift = float(100 * np.abs(tot - tot[0]).max() / tot[0])
            note = (f'max |E(t) - E(t0)| / E(t0) over {len(tot)} steps from t0 = {pairs[0][0]:.6g} s; '
                    f'E(t0) = {tot[0]:.6g} J; strain energy from displacement at the velocity time')
            rows.append(metric('post_drive_energy_drift', '%', drift, 0.0, 'drift_pct', drift, lim_e, variant=v,
                               note=note))
    return result('V03', 'pilot', rows, warnings, series={'velocity': series})
