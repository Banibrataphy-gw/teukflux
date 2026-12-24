"""Point-particle source, amplitudes and fluxes for a circular equatorial orbit (M = mu = 1)."""
import mpmath as mp
from .teukolsky import I, solve_mode

def orbit(a, r):
    v = 1/mp.sqrt(r); q = a; den = mp.sqrt(1 - 3*v**2 + 2*q*v**3)
    E = (1 - 2*v**2 + q*v**3)/den
    L = mp.sqrt(r)*(1 - 2*q*v**3 + q**2*v**4)/den
    tdot = (1 + q*v**3)/den
    Om = 1/(r**mp.mpf(1.5) + a)
    # consistency checks with the metric at theta = pi/2 (signature +---)
    Sg = r**2; D = r**2 - 2*r + a**2
    gtt = 1 - 2/r; gtp = 2*a/r; gpp = -((r**2 + a**2)**2 - a**2*D)/Sg
    chk = dict(norm=gtt*tdot**2 + 2*gtp*tdot**2*Om + gpp*(tdot*Om)**2 - 1,
               E=gtt*tdot + gtp*tdot*Om - E, L=-(gtp*tdot + gpp*tdot*Om) - L)
    return dict(v=v, E=E, L=L, tdot=tdot, Om=Om, chk=chk)

def bracket(sol, R, dR, orb):
    """I[R] for the equatorial circular orbit (simplified form, see note Sec. 10)."""
    a, r, w, m = sol['a'], sol['r0'], sol['w'], sol['m']; rad = sol['rad']
    S, S1, S2 = sol['S']
    D = rad.Delta(r); K = rad.K(r); KD = K/D; KDp = (2*r*w*D - K*2*(r - 1))/D**2
    d2R = rad.d2(r, R, dR)
    D0 = dR - I*KD*R
    D00 = d2R - 2*I*KD*dR - (I*KDp + KD**2)*R
    E, L, tdot = orb['E'], orb['L'], orb['tdot']
    un = (E*(r**2 + a**2) - a*L)/(2*r**2); umb = I*(L - a*E)/(mp.sqrt(2)*r)
    Cnn, Cnm, Cmm = un**2/(r**2*tdot), un*umb/(r**2*tdot), umb**2/(r**2*tdot)
    Q = m - a*w
    Inn = Cnn*r**3/D**2*(r*(S2 - 2*Q*S1 + (Q**2 - 2)*S) - 2*I*a*(S1 - Q*S))*R
    Inm = mp.sqrt(2)*r**2/D*Cnm*(S1 - Q*S)*(r*D0 - 2*R)
    Imm = r/2*Cmm*S*(r*D00 - 2*D0)
    return Inn + Inm + Imm, dict(Inn=Inn, Inm=Inm, Imm=Imm, Cnn=Cnn, Cnm=Cnm, Cmm=Cmm, un=un, umb=umb)

def bracket_general(sol, R0, dR0, orb):
    """Same quantity from the unsimplified operator form (numerical derivatives) -- a check."""
    a, r0, w, m = sol['a'], sol['r0'], sol['w'], sol['m']; rad = sol['rad']; ang = sol['ang']
    eps = mp.mpf(10)**(-mp.mp.dps + 5)
    Rf = lambda rr: rad.step(r0, R0, dR0, rr - r0, eps)[0] if rr != r0 else R0
    K = lambda rr: rad.K(rr); Dl = lambda rr: rad.Delta(rr)
    vr = lambda rr, th: rr - I*a*mp.cos(th); vrb = lambda rr, th: rr + I*a*mp.cos(th)
    Qf = lambda th: m/mp.sin(th) - a*w*mp.sin(th)
    Ld = lambda sw, F, rr, th: mp.diff(lambda t: F(rr, t), th) - Qf(th)*F(rr, th) + sw*mp.cot(th)*F(rr, th)
    D0 = lambda F, rr, th: mp.diff(lambda x: F(x, th), rr) - I*K(rr)/Dl(rr)*F(rr, th)
    S = lambda th: ang(th)
    _, d = bracket(sol, R0, dR0, orb)
    th0 = mp.pi/2; r_ = r0
    # nn
    f1 = lambda rr, th: vr(rr, th)**-3*S(th)
    f2 = lambda rr, th: vr(rr, th)**4*Ld(2, f1, rr, th)
    nn = Dl(r_)**-2*vr(r_, th0)**2*vrb(r_, th0)*d['Cnn']*R0*Ld(1, f2, r_, th0)
    # n mbar, first term
    g1 = lambda rr, th: vr(rr, th)**-3*Rf(rr)
    g2 = lambda rr, th: vr(rr, th)**4*vrb(rr, th)**-2/Dl(rr)*S(th)*D0(g1, rr, th)
    nm1 = Ld(2, g2, r_, th0)
    # n mbar, second term
    h2 = lambda rr, th: vr(rr, th)**4*vrb(rr, th)**-2*Rf(rr)*Ld(2, f1, rr, th)
    nm2 = D0(h2, r_, th0)/Dl(r_)
    Sig = r_**2
    nm = Sig**2*d['Cnm']*(nm1 + nm2)/mp.sqrt(2)
    # mbar mbar
    k1 = lambda rr, th: vr(rr, th)**-3*Rf(rr)*S(th)
    k2 = lambda rr, th: vr(rr, th)**4*D0(k1, rr, th)
    mm = vr(r_, th0)**2/vrb(r_, th0)*d['Cmm']*D0(k2, r_, th0)/2
    return nn + nm + mm, dict(Inn=nn, Inm=nm, Imm=mm)

def TS_C2(lam, a, w, m, M=1):
    return (((lam + 2)**2 + 4*a*w*m - 4*a**2*w**2)*(lam**2 + 36*a*w*m - 36*a**2*w**2)
            + (2*lam + 3)*(96*a**2*w**2 - 48*a*w*m) + 144*w**2*(M**2 - a**2))

def run(a, r0, l, m, dps=40, rfar=None, general_check=False):
    sol = solve_mode(a, r0, l, m, dps=dps, rfar=rfar)
    sol['S'] = sol['ang'].derivs(mp.pi/2)
    orb = orbit(sol['a'], sol['r0'])
    Iin, parts = bracket(sol, *sol['Rin'], orb)
    Iup, _ = bracket(sol, *sol['Rup'], orb)
    w = sol['w']; rad = sol['rad']
    Zinf = 2*mp.pi*Iin/(I*w*sol['Binc'])
    ZH = 2*mp.pi*sol['Btrans']*Iup/(I*w*sol['Binc'])          # C_trans = 1
    k = rad.k; rp = rad.rp; epsH = mp.sqrt(1 - sol['a']**2)/(4*rp)
    alpha = 256*(2*rp)**5*k*(k**2 + 4*epsH**2)*(k**2 + 16*epsH**2)*w**3/TS_C2(sol['lam'], sol['a'], w, m)
    out = dict(sol=sol, orb=orb, Iin=Iin, Iup=Iup, parts=parts, Zinf=Zinf, ZH=ZH,
               Einf=abs(Zinf)**2/(4*mp.pi*w**2), EH=alpha*abs(ZH)**2/(4*mp.pi*w**2), alphaH=alpha)
    if general_check:
        out['Igen'], out['parts_gen'] = bracket_general(sol, *sol['Rin'], orb)
    return out
