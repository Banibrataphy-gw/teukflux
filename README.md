# teukflux

A frequency-domain Teukolsky solver for gravitational-wave energy and angular-momentum fluxes
from a point particle on a **circular equatorial orbit** around a Kerr black hole, in
arbitrary-precision arithmetic (`mpmath`).

- Spin-weight s = −2 radial Teukolsky equation. The solution is built from a Frobenius series
  at the horizon, high-order Taylor stepping in between, and an optimally truncated asymptotic
  series at large r.
- Spin-weighted spheroidal harmonics come from a spectral expansion in spin-weighted spherical
  harmonics.
- Fluxes are computed both at infinity and through the horizon, with the Teukolsky–Starobinsky
  constant used for the horizon flux.
- Precision is adjustable (`dps`, the working precision, default 30 digits). Cancellation costs
  the fluxes some of these digits, typically about 10, so set `dps` higher than the accuracy
  you need.
- Each mode carries a Wronskian check of the radial solution (`mode.wronskian_error`). It does
  not test the spheroidal harmonic.

The method and conventions are derived step by step in the accompanying note,
*Gravitational waves from the Teukolsky equation in Kerr* (link: TODO).

## Installation

```bash
pip install git+https://github.com/Banibrataphy-gw/teukflux.git
```

or, for development:

```bash
git clone https://github.com/Banibrataphy-gw/teukflux.git
cd teukflux
pip install -e ".[test]"
pytest
```

Dependencies: `mpmath`, `sympy` (Python ≥ 3.9).

## Usage

```python
import teukflux

# a single (l, m) mode
mode = teukflux.FluxMode(a=0.9, r0=6.0, l=2, m=2)
print(mode.Edot_inf, mode.Edot_H)      # 2.3091956461e-04, -1.9910334776e-06
print(mode.Ldot_inf, mode.Ldot_H)
print(mode.Z_inf, mode.Z_H)            # Teukolsky amplitudes
print(mode.omega, mode.eigenvalue)     # mode frequency and spheroidal eigenvalue lambda

# high-precision values (about 40 correct digits at dps=50)
mode = teukflux.FluxMode('0.9', '6', 2, 2, dps=50)
print(mode.mp['Edot_inf'])

# sum over 2 <= l <= lmax, 1 <= |m| <= l
tot = teukflux.total_flux(a=0.9, r0=6.0, lmax=10)
print(tot['Edot_inf'], tot['Edot_H'], tot['Edot'])
```

`FluxMode` attributes are Python `float`/`complex`. The full-precision `mpmath` values are in
`mode.mp`, and the raw solver output (radial solutions, B_inc, B_trans, source-term pieces)
is in `mode.raw`. The building blocks can be used directly: `teukflux.teukolsky.Spheroidal`,
`teukflux.teukolsky.Radial`, `teukflux.teukolsky.solve_mode` and `teukflux.source.run`.

## Conventions

| quantity | convention |
| --- | --- |
| units | G = c = M = 1; fluxes are per (μ/M)², μ the particle mass |
| spin | −1 < a < 1; **a > 0 prograde, a < 0 retrograde** |
| orbit | Boyer–Lindquist radius r0, Ω = 1/(r0^{3/2} + a), ω = mΩ |
| eigenvalue | λ = A + a²ω² − 2amω (same as `pybhpt`'s `eigenvalue`) |
| amplitudes | Ψ₄ → (1/r) Σ Z_lm S_lm(θ) e^{imφ − iω(t − r*)} at infinity, R_in, R_up normalised by B_trans = C_trans = 1 (`Z_inf` = `pybhpt` `amplitudes['Up']`, `Z_H` = `amplitudes['In']`) |
| waveform | h₊ − i h× = (1/r) Σ (2 Z_lm/ω²) S_lm(θ) e^{imφ − iω(t − r*)}, with Ψ₄ = −½(ḧ₊ − i ḧ×); `mode.waveform_amplitude` = 2 Z_lm/ω² |
| harmonics | 2π ∫ S_lm² sin θ dθ = 1; `mode.spheroidal(theta)` evaluates S_lm |
| angular momentum | Ldot is along the orbital angular momentum |

For retrograde orbits `pybhpt` uses a > 0, x = −1 and measures angular momentum along the
black-hole spin. Its `Ldot` therefore has the opposite sign to teukflux's (a < 0). Energy
fluxes are identical in both codes.

Validity: r0 must lie outside the light ring (`ValueError` otherwise). Radii inside the ISCO
are allowed, since the circular orbits there still exist, but they emit a warning.
`teukflux.kerr_isco(a)` returns the ISCO radius.

## Validation

The test suite (`pytest`) checks:

- 13 modes against the independent C++ code [`pybhpt`](https://github.com/znasipak/pybhpt),
  covering a = 0, 0.9, 0.99 and retrograde −0.5, and l up to 5. Fluxes and eigenvalues agree to
  ~1e-14, which is `pybhpt`'s double-precision limit.
- the 40-digit worked example of the note (a = 0.9, r0 = 6, mode (2,2));
- the (l, −m) ↔ (l, m) symmetry, Z_{l,−m} = conj(Z_{lm});
- the post-Newtonian limit of the (2,2) flux at r0 = 1000;
- the identity Ldot = Edot/Ω of the summed fluxes;
- that the accuracy of the fluxes improves with `dps`.

Runtime: about 3 s per mode at 30 digits on a laptop, a little less with `gmpy2` installed.
`total_flux(0.9, 6, lmax=10)` computes 54 modes, so expect a few minutes.

## Limitations

Circular equatorial orbits only; no eccentric or inclined orbits, and no waveforms beyond the
mode amplitudes Z.

## Citing

If you use this code, please cite the accompanying note (TODO: arXiv/DOI) and this repository
(see `CITATION.cff`).

## License

MIT (see `LICENSE`).
