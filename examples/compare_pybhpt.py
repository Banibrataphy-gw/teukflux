"""Compare teukflux with pybhpt (pip install pybhpt) for a few modes."""
from pybhpt.geo import KerrGeodesic
from pybhpt.teuk import TeukolskyMode
from pybhpt.flux import FluxMode as BFluxMode

import teukflux

for a, r0 in [(0.0, 6.0), (0.9, 6.0), (0.99, 3.0)]:
    geo = KerrGeodesic(a, r0, 0.0, 1.0, nsamples=2**6)
    for l, m in [(2, 2), (3, 3), (4, 2)]:
        t = TeukolskyMode(-2, l, m, 0, 0, geo)
        t.solve(geo)
        ref = BFluxMode(geo, t)
        ours = teukflux.FluxMode(a, r0, l, m)
        print(f'a={a} r0={r0} ({l},{m}):  '
              f'|dEinf/Einf| = {abs(ours.Edot_inf/ref.infinityfluxes[0] - 1):.1e}  '
              f'|dEH/EH| = {abs(ours.Edot_H/ref.horizonfluxes[0] - 1):.1e}')
