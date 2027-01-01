"""Independent analytical checks, SI except explicit output units. Python standard library only.

Importing this module has no side effects. Running it prints the pilot targets as JSON.
"""
import json,math
from math import pi,sin,cos,exp,sqrt

def t3(n=20000,t=32.,x=.08):
    """NAFEMS T3 continuum series: temperature rise in K (equal to deg C above 0 deg C) at
    position x (m, from the cold end) and time t (s) in a 0.1 m bar held at 273.15 K at x=0
    with 100 sin(pi t/40) K added at x=0.1 m. n is the number of series terms."""
    # Subtract the time-dependent linear lift; solve homogeneous Dirichlet modes.
    w=pi/40;r=x/.1;alpha=35/(7200*440.5)
    def term(j):
        a=alpha*(j*pi/.1)**2
        return 2*(-1)**j/(j*pi)*sin(r*pi*j)*w*(a*cos(w*t)+w*sin(w*t)-a*exp(-a*t))/(a*a+w*w)
    return 100*(r*sin(w*t)+math.fsum(term(j) for j in range(1,n+1)))

def j2(strains=(0,.003,0,-.003),E=210e9,H=1e9,Y=250e6):
    """Uniaxial-stress J2 return map with linear isotropic hardening (yield stress Y+H*peeq, Pa).
    Yields axial stress (Pa) and accumulated plastic strain after each total axial strain in turn.
    Exact for any increment size in one dimension."""
    ep=p=0.
    for strain in strains:
        trial=E*(strain-ep)
        dp=max(0.,abs(trial)-Y-H*p)/(E+H)
        ep+=math.copysign(dp,trial);p+=dp
        yield dict(strain=strain,sigma_Pa=E*(strain-ep),peeq=p)

def lame_constants(p=1e6,a=.01,b=.02):
    """Lame constants A (Pa) and B (Pa m^2) for bore pressure p (Pa), bore radius a and outer
    radius b (m), zero outer pressure."""
    A=p*a*a/(b*b-a*a)
    return A,A*b*b

def lame_stress(r,p=1e6,a=.01,b=.02,nu=.3):
    """Plane-strain Lame stresses at radius r (m): (radial, hoop, axial) in Pa, tension positive.
    r may be a float or a NumPy array."""
    A,B=lame_constants(p,a,b)
    return A-B/r**2,A+B/r**2,2*nu*A

def lame_displacement(r,p=1e6,a=.01,b=.02,E=210e9,nu=.3):
    """Plane-strain Lame radial displacement (m) at radius r (m)."""
    A,B=lame_constants(p,a,b)
    return (1+nu)*((1-2*nu)*A*r+B/r)/E

def lame_strain(r,p=1e6,a=.01,b=.02,E=210e9,nu=.3):
    """Plane-strain Lame strains at radius r (m): (radial du/dr, hoop u/r), dimensionless."""
    A,B=lame_constants(p,a,b)
    return (1+nu)*((1-2*nu)*A-B/r**2)/E,(1+nu)*((1-2*nu)*A+B/r**2)/E

V03_PULSE_S=4e-5

def v03_wave_speed(E=210e9,nu=.3,rho=7800.):
    """Constrained-strain (laterally restrained) longitudinal wave speed in m/s."""
    return sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))

def v03_drive_velocity(t,T=V03_PULSE_S,v0=1.):
    """Prescribed drive-end axial velocity (m/s) at time t (s): v0 sin^2(pi t/T) for 0<=t<=T, else 0."""
    return v0*sin(pi*t/T)**2 if 0<=t<=T else 0.

def v03_free_face_velocity(t,L=1.,c=None,T=V03_PULSE_S,v0=1.):
    """Free-face axial velocity (m/s) at time t (s) of a one-dimensional bar of length L (m) and
    wave speed c (m/s) driven at z=0 by v03_drive_velocity and held at zero velocity afterwards.
    Arrival k (k=0,1,...) reaches the free face at (2k+1)L/c with twice the incident velocity and
    sign (-1)**k, the sign change coming from reflection at the held end. Requires 2L/c >= T so
    that no reflection returns to the drive end while it is still driven."""
    c=v03_wave_speed() if c is None else c
    if 2*L/c<T:raise ValueError('pulse longer than the round trip; closed form does not apply')
    v=0.;k=0
    while (2*k+1)*L/c<=t:
        v+=2*(-1)**k*v03_drive_velocity(t-(2*k+1)*L/c,T,v0);k+=1
    return v

def v03_velocity(t,z,L=1.,c=None,T=V03_PULSE_S,v0=1.):
    """Axial velocity (m/s) at time t (s) and position z (m, 0 at the driven end, L at the free
    end) in the bar of v03_free_face_velocity. Pass k (k=0,1,...) travels towards z=L, reaching z
    at (2kL+z)/c, and returns after reflection at the free face with the same velocity sign,
    reaching z at (2(k+1)L-z)/c; both carry sign (-1)**k from the reflections at the held end.
    At z=L this equals v03_free_face_velocity, at z=0 the drive velocity. Requires 2L/c >= T."""
    c=v03_wave_speed() if c is None else c
    if 2*L/c<T:raise ValueError('pulse longer than the round trip; closed form does not apply')
    v=0.;k=0
    while (2*k*L+z)/c<=t:
        v+=(-1)**k*(v03_drive_velocity(t-(2*k*L+z)/c,T,v0)+v03_drive_velocity(t-(2*(k+1)*L-z)/c,T,v0));k+=1
    return v

if __name__=="__main__":
    c=sqrt(210e9*.7/(7800*1.3*.4))
    a=.01;b=.02;A=1e6*a*a/(b*b-a*a);B=A*b*b
    assert abs(t3(10000)-t3(20000))<1e-8
    assert round(t3(10000),2)==36.60
    print(json.dumps(dict(N03_temperature_C=t3(20000),N04_independent_pilot=list(j2()),
        V01_bore_hoop_Pa=A+B/a**2,V01_bore_u_m=1.3*(.4*A*a+B/a)/210e9,
        V03_c_m_s=c,V03_first_free_peak_s=1/c+2e-5,V03_peak_m_s=2.,
        V07_estimated_arrival_s=.00082/(3910+1.51*123)),indent=2))
