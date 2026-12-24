"""teukflux: frequency-domain Teukolsky solver for gravitational-wave fluxes from a point
particle on a circular equatorial orbit around a Kerr black hole.

Quick start
-----------
>>> import teukflux
>>> mode = teukflux.FluxMode(a=0.9, r0=6.0, l=2, m=2)
>>> mode.Edot_inf, mode.Edot_H

Lower-level pieces (spheroidal harmonics, radial solver, source terms) are in
``teukflux.teukolsky`` and ``teukflux.source``.
"""
from .api import FluxMode, total_flux, kerr_isco, circular_orbit_frequency

__version__ = '0.1.0'
__all__ = ['FluxMode', 'total_flux', 'kerr_isco', 'circular_orbit_frequency', '__version__']
