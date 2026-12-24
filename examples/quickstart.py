"""Fluxes for a prograde circular orbit at r0 = 6M around an a = 0.9 Kerr black hole."""
import teukflux

mode = teukflux.FluxMode(a=0.9, r0=6.0, l=2, m=2)
print(mode)
print('omega        =', mode.omega)
print('eigenvalue   =', mode.eigenvalue)
print('Z_inf, Z_H   =', mode.Z_inf, mode.Z_H)
print('Edot inf/H   =', mode.Edot_inf, mode.Edot_H)
print('Ldot inf/H   =', mode.Ldot_inf, mode.Ldot_H)
print('h amplitude  =', mode.waveform_amplitude, ' S_22(pi/2) =', mode.spheroidal(3.141592653589793/2))

print('\nsumming modes up to l = 6 ...')
tot = teukflux.total_flux(a=0.9, r0=6.0, lmax=6, verbose=True)
x = teukflux.circular_orbit_frequency(0.9, 6.0)**(2/3)
print('Edot_inf =', tot['Edot_inf'], ' Edot_H =', tot['Edot_H'])
print('Edot / Edot_Newtonian =', tot['Edot']/(32/5*x**5))
