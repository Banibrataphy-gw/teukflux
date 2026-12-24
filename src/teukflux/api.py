"""User-facing interface: single-mode and summed gravitational-wave fluxes for a point
particle on a circular equatorial orbit in Kerr.

Units: G = c = M = 1, fluxes per (mu/M)^2 where mu is the particle mass.
Spin convention: a in (-1, 1); a > 0 is a prograde orbit, a < 0 a retrograde orbit.
"""
import math
import warnings

import mpmath as mp

from .source import run

__all__ = ['FluxMode', 'total_flux', 'kerr_isco', 'circular_orbit_frequency']


def _mpf(x):
    """Convert to mpf; floats go through their shortest repr so that 0.9 means 0.9 exactly.
    NumPy scalars (float32, int64, ...) are treated the same way."""
    if isinstance(x, float):              # includes np.float64, whose own repr is 'np.float64(0.9)'
        return mp.mpf(repr(float(x)))
    if hasattr(x, 'dtype'):               # other NumPy scalars; str() gives the shortest decimal
        return mp.mpf(str(x))
    return mp.mpf(x)


def kerr_isco(a):
    """Boyer-Lindquist radius of the innermost stable circular equatorial orbit (M = 1).
    a > 0 prograde, a < 0 retrograde."""
    a = float(a)
    z1 = 1 + (1 - a*a)**(1/3)*((1 + a)**(1/3) + (1 - a)**(1/3))
    z2 = math.sqrt(3*a*a + z1*z1)
    return 3 + z2 - math.copysign(1.0, a)*math.sqrt((3 - z1)*(3 + z1 + 2*z2))


def _light_ring(a):
    a = float(a)
    return 2*(1 + math.cos(2/3*math.acos(-a)))


def circular_orbit_frequency(a, r0):
    """Orbital angular frequency Omega = 1/(r0^(3/2) + a) (M = 1)."""
    return float(1/(_mpf(r0)**mp.mpf(1.5) + _mpf(a)))


class FluxMode:
    """Teukolsky solution for one (l, m) mode of a circular equatorial orbit.

    Parameters
    ----------
    a : float or str
        Black-hole spin a/M in (-1, 1); negative values give retrograde orbits.
        Strings (e.g. '0.9') are taken as exact decimals.
    r0 : float or str
        Boyer-Lindquist orbital radius r0/M.
    l, m : int
        Spheroidal mode numbers, l >= 2, 1 <= |m| <= l.
    dps : int
        mpmath working precision in decimal digits (default 30). The fluxes lose some digits
        to cancellation, typically about 10, so ask for more digits than you need.

    Attributes (Python floats / complex)
    ------------------------------------
    omega, Omega, eigenvalue, Z_inf, Z_H,
    Edot_inf, Edot_H, Ldot_inf, Ldot_H, Edot, Ldot.
    ``wronskian_error`` checks the radial solution only, not the spheroidal harmonic.
    The full-precision mpmath values are in ``self.mp`` and the raw solver output in ``self.raw``.
    """

    def __init__(self, a, r0, l, m, dps=30):
        l, m = int(l), int(m)
        if l < 2 or abs(m) > l:
            raise ValueError(f'need l >= 2 and |m| <= l, got l={l}, m={m}')
        if m == 0:
            raise ValueError('m = 0 modes have omega = 0 and carry no flux for circular orbits')
        if not -1 < float(a) < 1:
            raise ValueError(f'need |a| < 1, got a={a}')
        if float(r0) <= _light_ring(a):
            raise ValueError(f'r0={r0} is inside the light ring r={_light_ring(a):.6g}: no circular orbit')
        if float(r0) < kerr_isco(a):
            warnings.warn(f'r0={r0} is inside the ISCO r={kerr_isco(a):.6g}: the orbit is unstable', stacklevel=2)
        self.a, self.r0, self.l, self.m, self.dps = a, r0, l, m, dps

        with mp.workdps(dps):
            o = run(_mpf(a), _mpf(r0), l, m, dps=dps)
            sol = o['sol']
            w = sol['w']
            self.mp = dict(omega=w, Omega=sol['Om'], eigenvalue=sol['lam'], spheroidal_A=sol['ang'].A,
                           Z_inf=o['Zinf'], Z_H=o['ZH'],
                           Edot_inf=o['Einf'], Edot_H=o['EH'],
                           Ldot_inf=m*o['Einf']/w, Ldot_H=m*o['EH']/w,
                           Binc=sol['Binc'], Btrans=sol['Btrans'],
                           wronskian_error=abs(sol['W']/sol['Wpred'] - 1))
            self.raw = o

        self.omega = float(self.mp['omega'])
        self.Omega = float(self.mp['Omega'])
        self.eigenvalue = float(mp.re(self.mp['eigenvalue']))
        self.Z_inf = complex(self.mp['Z_inf'])
        self.Z_H = complex(self.mp['Z_H'])
        self.Edot_inf = float(self.mp['Edot_inf'])
        self.Edot_H = float(self.mp['Edot_H'])
        self.Ldot_inf = float(self.mp['Ldot_inf'])
        self.Ldot_H = float(self.mp['Ldot_H'])
        self.wronskian_error = float(self.mp['wronskian_error'])

    @property
    def waveform_amplitude(self):
        """2 Z_inf / omega^2: h_+ - i h_x = (1/r) sum_lm [2 Z/w^2] S_lm(theta) e^{i m phi - i w (t - r*)}."""
        return 2*self.Z_inf/self.omega**2

    def spheroidal(self, theta):
        """Spin-weight -2 spheroidal harmonic S_lm(theta), normalised 2 pi int S^2 sin(theta) dtheta = 1."""
        with mp.workdps(self.dps):
            return float(self.raw['sol']['ang'](_mpf(theta)))

    @property
    def Edot(self):
        """Total energy flux (infinity + horizon) of this mode."""
        return self.Edot_inf + self.Edot_H

    @property
    def Ldot(self):
        """Total angular-momentum flux (infinity + horizon) of this mode."""
        return self.Ldot_inf + self.Ldot_H

    def __repr__(self):
        return (f'FluxMode(a={self.a}, r0={self.r0}, l={self.l}, m={self.m}: '
                f'Edot_inf={self.Edot_inf:.10e}, Edot_H={self.Edot_H:.10e})')


def total_flux(a, r0, lmax=10, dps=30, verbose=False):
    """Sum the fluxes over 2 <= l <= lmax, 1 <= |m| <= l.

    Uses the symmetry of circular equatorial orbits: the (l, -m) mode carries the same flux
    as (l, m), so only m > 0 is computed and doubled.

    Returns a dict with Edot_inf, Edot_H, Ldot_inf, Ldot_H, Edot, Ldot and
    ``modes``, a dict {(l, m): FluxMode} of the computed m > 0 modes.
    """
    modes = {}
    tot = dict(Edot_inf=0.0, Edot_H=0.0, Ldot_inf=0.0, Ldot_H=0.0)
    for l in range(2, lmax + 1):
        for m in range(1, l + 1):
            fm = FluxMode(a, r0, l, m, dps=dps)
            modes[(l, m)] = fm
            for k in tot:
                tot[k] += 2*getattr(fm, k)
            if verbose:
                print(f'l={l} m={m}  Edot_inf={2*fm.Edot_inf:.6e}  Edot_H={2*fm.Edot_H:.6e}')
    tot['Edot'] = tot['Edot_inf'] + tot['Edot_H']
    tot['Ldot'] = tot['Ldot_inf'] + tot['Ldot_H']
    tot['modes'] = modes
    return tot
