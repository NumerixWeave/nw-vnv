"""V06c: mixed-mode bending with a cohesive interface, verification part.

Reads a run folder written by tools/run_v06c.py. The extraction is the one of vvlib/v06b.py with
the lever quantities: compliance from the rigid-lever load-point deflection, the measured energy
mix of the fully separated points against the run's target mode fraction, the dissipation over
those points against the cohesive law integrated along their opening paths (case limit) and
against the Benzeggagh-Kenane toughness G_c = G_Ic + (G_IIc - G_Ic) m^eta at each point's own mix
(no limit), and the lever force ratio. The pure-mode endpoints are V06a (mode I) and V06b
(mode II); a V06c run at mode fraction 1 puts the mode II endpoint on the lever fixture.
"""
from . import v06b


def extract(run_dir, case_spec, conventions=None, mesh_file=None, allow_partial=False, model=None):
    return v06b.extract(run_dir, case_spec, conventions, mesh_file, allow_partial, case_id='V06c', model=model)


def compare_peaks(run_a, run_b, case_spec, allow_partial=False):
    return v06b.compare_peaks(run_a, run_b, case_spec, case_id='V06c', allow_partial=allow_partial)


def compare_viscosity(run_a, run_b, case_spec, allow_partial=False):
    return v06b.compare_viscosity(run_a, run_b, case_spec, case_id='V06c', allow_partial=allow_partial)
