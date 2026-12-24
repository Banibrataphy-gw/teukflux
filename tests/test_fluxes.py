
import mpmath as mp
import pytest

import teukflux
from teukflux import FluxMode, total_flux
from teukflux.teukolsky import Spheroidal

# Independent reference values from pybhpt (Nasipak's BHPT code, double precision).
# pybhpt describes a retrograde orbit as a > 0 with x = -1; here it is a < 0. pybhpt's
# z-axis is the black-hole spin, teukflux's is the orbital angular momentum, so the
# retrograde Ldot values below carry pybhpt's sign and are flipped in the test.
PYBHPT = [  # (a, r0, l, m, Edot_inf, Edot_H, Ldot_inf, Ldot_H, eigenvalue)
    (0.0, 6.0, 2, 2, 0.00036737819440343423, 1.308127753241699e-06, 0.0053993347134804965, 1.9225473082893267e-05, 4.0),
    (0.9, 6.0, 2, 2, 0.00023091956460734328, -1.991033477630042e-06, 0.003601638237628476, -3.105402661582327e-05, 3.23405196716),
    (0.9, 6.0, 2, 1, 3.347371793314094e-07, -3.552668201424775e-08, 5.220875185201029e-06, -5.541074729469395e-07, 3.8090548350682054),
    (0.9, 6.0, 3, 3, 4.017150468659238e-05, -5.850791704963728e-08, 0.0006265524863097793, -9.125443814528464e-07, 8.629834239545042),
    (0.9, 6.0, 3, 1, 2.1505373325235277e-09, -7.086590715014447e-11, 3.3541798424203224e-08, -1.105291192498953e-09, 9.848283979111311),
    (0.9, 6.0, 4, 4, 8.64689263227853e-06, -2.130435133778184e-09, 0.00013486505222733277, -3.322826566752776e-08, 15.817923860685337),
    (0.9, 6.0, 5, 2, 1.9787787906006125e-12, -4.4517606122272654e-15, 3.086289101641915e-11, -6.943383629286559e-14, 27.485164812458287),
    (0.0, 10.0, 2, 2, 2.6843977395510508e-05, 5.654138734536933e-09, 0.0008488811002788782, 1.7879956607718852e-07, 4.0),
    (0.0, 10.0, 3, 2, 2.3979582307951146e-08, 2.881217418936004e-12, 7.58300974326028e-07, 9.111209477989322e-11, 10.0),
    (-0.5, 10.0, 2, 2, 3.0445032814267546e-05, 7.561745599465593e-08, -0.0009475339549093809, -2.3534251901093307e-06, 4.214480467512566),
    (-0.5, 10.0, 3, 3, 3.790525262531853e-06, 8.806292385630848e-10, -0.00011797167094881765, -2.7407627060709786e-08, 10.38673672862684),
    (0.99, 3.0, 2, 2, 0.0037022132078882715, -0.00017557218894471762, 0.02290245520535451, -0.0010861163220002709, 1.8914146394344864),
    (0.99, 3.0, 4, 3, 1.6631202891332076e-06, -5.769743495051775e-08, 1.0288315605873941e-05, -3.569251270031035e-07, 14.691242195199294),
]


@pytest.mark.parametrize('a, r0, l, m, Einf, EH, Linf, LH, lam', PYBHPT)
def test_against_pybhpt(a, r0, l, m, Einf, EH, Linf, LH, lam):
    f = FluxMode(a, r0, l, m)
    sgn = -1 if a < 0 else 1
    assert f.Edot_inf == pytest.approx(Einf, rel=1e-12)
    assert f.Edot_H == pytest.approx(EH, rel=1e-12)
    assert f.Ldot_inf == pytest.approx(sgn*Linf, rel=1e-12)
    assert f.Ldot_H == pytest.approx(sgn*LH, rel=1e-12)
    assert f.eigenvalue == pytest.approx(lam, rel=1e-10)
    assert f.wronskian_error < 1e-20


def test_worked_example_high_precision():
    """Numbers of Section 10 of the note (a = 0.9, r0 = 6, mode (2,2), 40 digits)."""
    f = FluxMode('0.9', '6', 2, 2, dps=40)
    assert mp.nstr(f.mp['Edot_inf'], 9) == '0.000230919565'
    assert mp.nstr(f.mp['Edot_H'], 9) == '-1.99103348e-6'
    assert mp.nstr(f.mp['Ldot_inf'], 9) == '0.00360163824'
    assert mp.nstr(abs(f.mp['Z_inf']), 9) == '0.00690758017'
    assert mp.nstr(f.mp['eigenvalue'].real, 12) == '3.23405196716'
    assert f.wronskian_error < 1e-30


def test_negative_m_symmetry():
    p, n = FluxMode('0.9', '6', 2, 2), FluxMode('0.9', '6', 2, -2)
    assert n.Edot_inf == pytest.approx(p.Edot_inf, rel=1e-20)
    assert n.Edot_H == pytest.approx(p.Edot_H, rel=1e-20)
    assert n.Z_inf == pytest.approx(p.Z_inf.conjugate(), rel=1e-20)


@pytest.mark.parametrize('a', ['0', '0.9'])
def test_post_newtonian_limit(a):
    """(2,2) flux at r0 = 1000 approaches the 1.5PN formula; residual is O(v^4)."""
    f = FluxMode(a, '1000', 2, 2, dps=40)
    x = f.mp['Omega']**(mp.mpf(2)/3)
    eta = 2*f.mp['Edot_inf']/(mp.mpf(32)/5*x**5)
    eta15 = 1 - mp.mpf(107)/21*x + (4*mp.pi - mp.mpf(8)/3*mp.mpf(a))*x**mp.mpf(1.5)
    assert abs((eta - eta15)/x**2) < 5


def test_precision_restored():
    before = mp.mp.dps
    FluxMode(0.9, 6, 2, 2, dps=35)
    assert mp.mp.dps == before


def test_total_flux_is_sum_of_modes():
    tot = total_flux(0.9, 6.0, lmax=3)
    assert set(tot['modes']) == {(2, 1), (2, 2), (3, 1), (3, 2), (3, 3)}
    assert tot['Edot_inf'] == pytest.approx(2*sum(f.Edot_inf for f in tot['modes'].values()))
    assert tot['Edot'] == pytest.approx(tot['Edot_inf'] + tot['Edot_H'])
    # circular orbits: Ldot = Edot / Omega
    assert tot['Ldot'] == pytest.approx(tot['Edot']/teukflux.circular_orbit_frequency(0.9, 6.0), rel=1e-12)


def test_isco():
    assert teukflux.kerr_isco(0) == pytest.approx(6.0)
    assert teukflux.kerr_isco(0.9) == pytest.approx(2.32088304176)
    assert teukflux.kerr_isco(-0.9) == pytest.approx(8.71735227961)


def test_input_validation():
    with pytest.raises(ValueError):
        FluxMode(0.9, 6, 2, 0)
    with pytest.raises(ValueError):
        FluxMode(0.9, 6, 2, 3)
    with pytest.raises(ValueError):
        FluxMode(1.0, 6, 2, 2)
    with pytest.raises(ValueError):
        FluxMode(0.0, 2.9, 2, 2)          # inside the light ring r = 3
    with pytest.warns(UserWarning, match='ISCO'):
        FluxMode(0.0, 5.0, 2, 2)


def test_waveform_and_harmonic():
    f = FluxMode('0.9', '6', 2, 2, dps=40)
    assert abs(f.waveform_amplitude) == pytest.approx(0.840184481, rel=1e-8)   # note, Step 9
    assert f.spheroidal(mp.pi/2) == pytest.approx(0.149629335, rel=1e-8)       # note, Step 3
    norm = 2*mp.pi*mp.quad(lambda th: f.spheroidal(th)**2*mp.sin(th), [0, mp.pi])
    assert float(norm) == pytest.approx(1.0, rel=1e-12)


def test_numpy_scalar_inputs():
    np = pytest.importorskip('numpy')
    ref = FluxMode(0.9, 6.0, 2, 2)
    for a, r0 in [(np.float64(0.9), np.float64(6)), (np.float32(0.9), np.int64(6))]:
        f = FluxMode(a, r0, np.int64(2), np.int64(2))
        assert f.mp['Edot_inf'] == ref.mp['Edot_inf']
    assert teukflux.circular_orbit_frequency(np.float64(0.9), 6.0) == ref.Omega


def test_accuracy_follows_dps():
    """Raising dps must raise the accuracy of the fluxes, not only of the Wronskian."""
    lo, hi = FluxMode('0.9', '6', 2, 2, dps=50), FluxMode('0.9', '6', 2, 2, dps=70)
    with mp.workdps(70):
        for key in ('Edot_inf', 'Edot_H'):
            assert abs(lo.mp[key]/hi.mp[key] - 1) < mp.mpf(10)**-38


@pytest.mark.parametrize('l, m', [(2, 2), (3, -1), (4, 3)])
def test_cosine_matrix_elements(l, m):
    """Closed-form <l1|cos^k|l2> against direct quadrature."""
    with mp.workdps(20):
        ang = Spheroidal(-2, l, m, 0.1)
        for l2 in (l, l + 1, l + 2):
            for k in (1, 2):
                assert abs(ang.melem(l, l2, k) - ang.melem_quad(l, l2, k)) < 1e-15
