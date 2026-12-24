"""Frequency-domain s=-2 Teukolsky solver for circular equatorial orbits in Kerr (M=1).
Radial functions: Frobenius series at r+, high-order Taylor stepping (polynomial ODE),
asymptotic series at large r. Angular: spectral expansion in spin-weighted spherical harmonics."""
import mpmath as mp
import sympy as sp
from ._asym_coeffs import COEFFS as _ASYM_COEFFS
I = mp.mpc(0, 1)

# ---------------- polynomial helpers (coefficient lists, low order first) ----------------
def padd(*ps):
    n = max(len(p) for p in ps); out = [mp.mpc(0)]*n
    for p in ps:
        for k, c in enumerate(p): out[k] += c
    return out
def pmul(p, q):
    out = [mp.mpc(0)]*(len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q): out[i + j] += x*y
    return out
def pscale(p, s): return [s*c for c in p]
def pshift(p, c):
    """coefficients of p(c + x) in powers of x"""
    out = [p[-1]]
    for coef in reversed(p[:-1]):
        new = [mp.mpc(0)]*(len(out) + 1)
        for k, v in enumerate(out):
            new[k + 1] += v; new[k] += c*v
        new[0] += coef; out = new
    return out
def peval(p, x):
    s = mp.mpc(0)
    for c in reversed(p): s = s*x + c
    return s

# ---------------- spin-weighted spherical / spheroidal harmonics ----------------
def sYlm(s, l, m, th):
    if l < abs(s) or l < abs(m): return mp.mpf(0)
    pref = (-1)**m*mp.sqrt(mp.factorial(l + m)*mp.factorial(l - m)*(2*l + 1)
                           /(4*mp.pi*mp.factorial(l + s)*mp.factorial(l - s)))
    tot = mp.mpf(0)
    for rr in range(0, l - s + 1):
        k2 = rr + s - m
        if k2 < 0 or k2 > l + s: continue
        tot += mp.binomial(l - s, rr)*mp.binomial(l + s, k2)*(-1)**(l - rr - s)*mp.cot(th/2)**(2*rr + s - m)
    return pref*mp.sin(th/2)**(2*l)*tot

class Spheroidal:
    """S(theta) for spin s, mode (l,m), c = a*omega; normalised 2*pi*int S^2 sin = 1, A = Teukolsky's A.
    The basis runs up to l + nextra; nextra is increased until the last expansion coefficients
    are negligible at the working precision."""
    def __init__(self, s, l, m, c, nextra=14):
        self.s, self.l, self.m, self.c = s, l, m, mp.mpf(c)
        lmin = max(abs(s), abs(m))
        def cos1(l1, l2):       # <s l1 m| cos |s l2 m>, closed form
            if l1 == l2: return -mp.mpf(m*s)/(l1*(l1 + 1)) if m*s else mp.mpf(0)
            if abs(l1 - l2) != 1: return mp.mpf(0)
            L = max(l1, l2)
            return mp.sqrt(mp.mpf((L*L - m*m)*(L*L - s*s))/(4*L*L - 1))/L
        def melem(l1, l2, k):   # <s l1 m| cos^k |s l2 m>, k = 1, 2
            if k == 1: return cos1(l1, l2)
            return mp.fsum(cos1(l1, j)*cos1(j, l2) for j in range(max(lmin, l1 - 1), l1 + 2))
        def melem_quad(l1, l2, k):
            f = lambda th: sYlm(s, l1, m, th)*sYlm(s, l2, m, th)*mp.cos(th)**k*mp.sin(th)
            return 2*mp.pi*mp.quad(f, [0, mp.pi/2, mp.pi])
        self.melem, self.melem_quad = melem, melem_quad
        cache = {}
        def element(l1, l2):
            if (l1, l2) not in cache:
                val = -self.c**2*melem(l1, l2, 2) + 2*self.c*s*melem(l1, l2, 1)
                if l1 == l2: val += (l1 - s)*(l1 + s + 1)
                cache[l1, l2] = val
            return cache[l1, l2]
        tol = mp.mpf(10)**(-mp.mp.dps + 2)
        while True:
            self.ls = list(range(lmin, l + nextra + 1))
            self._diagonalise(element, l - lmin)
            if max(abs(x) for x in self.b[-2:]) < tol: break
            nextra += 8
            if nextra > 14 + 4*mp.mp.dps + 4*abs(self.c):
                raise RuntimeError('spheroidal expansion did not converge')
    def _diagonalise(self, element, k):
        """Solve the truncated eigenproblem on self.ls; sets A and b. k = index of l in self.ls."""
        n = len(self.ls)
        H = mp.matrix(n, n)
        for i, l1 in enumerate(self.ls):
            for j, l2 in enumerate(self.ls):
                if j < i: H[i, j] = H[j, i]; continue
                if abs(l1 - l2) > 2: continue
                H[i, j] = element(l1, l2)
        E, Q = mp.eigsy(H)
        idx = max(range(n), key=lambda q: abs(Q[k, q]))
        self.A = E[idx]
        b = [Q[i, idx] for i in range(n)]
        if b[k] < 0: b = [-x for x in b]
        self.b = b
    def __call__(self, th):
        return sum(bi*sYlm(self.s, li, self.m, th) for bi, li in zip(self.b, self.ls))
    def derivs(self, th):
        return [mp.diff(self, th, k) for k in range(3)]

# ---------------- radial Teukolsky, s = -2 ----------------
_sa, _sM, _sw, _sl, _sm = sp.symbols('a M omega lam m')
_loc = dict(a=_sa, M=_sM, omega=_sw, lam=_sl, m=_sm, I=sp.I)
_asym_f = {e: [[sp.lambdify((_sa, _sM, _sw, _sl, _sm), sp.sympify(c, locals=_loc), 'mpmath') for c in Q]
                for Q in _ASYM_COEFFS[e]] for e in _ASYM_COEFFS}

class Radial:
    def __init__(self, a, omega, m, lam, M=1):
        self.a, self.w, self.m, self.lam, self.M = mp.mpf(a), mp.mpf(omega), m, mp.mpc(lam), mp.mpf(M)
        a, w, M = self.a, self.w, self.M
        self.rp = M + mp.sqrt(M**2 - a**2); self.rm = M - mp.sqrt(M**2 - a**2)
        self.OmH = a/(2*M*self.rp); self.k = w - m*self.OmH
        Del = [a**2, -2*M, mp.mpf(1)]; K = [w*a**2 - a*m, 0, w]; rM = [-M, mp.mpf(1)]
        self.P2 = pmul(Del, Del)
        self.P1 = pscale(pmul(rM, Del), -2)
        self.P0 = padd(pmul(K, K), pscale(pmul(rM, K), 4*I), pscale(pmul([self.lam, 8*I*w], Del), -1))
    def Delta(self, r): return r**2 - 2*self.M*r + self.a**2
    def K(self, r): return (r**2 + self.a**2)*self.w - self.a*self.m
    def rstar(self, r):
        M, rp, rm = self.M, self.rp, self.rm
        return r + 2*M*rp/(rp - rm)*mp.log((r - rp)/(2*M)) - 2*M*rm/(rp - rm)*mp.log((r - rm)/(2*M))
    def d2(self, r, R, dR):
        """R'' from the ODE"""
        D = self.Delta(r); K = self.K(r)
        V = (K**2 + 4*I*(r - self.M)*K)/D - 8*I*self.w*r - self.lam
        return (2*(r - self.M)*dR - V*R)/D
    def step(self, rc, y0, y1, h, eps):
        p2, p1, p0 = (pshift(P, rc) for P in (self.P2, self.P1, self.P0))
        c = [y0, y1]; S0 = y0 + y1*h; S1 = y1; small = 0; n = 0; hp = h  # hp = h^(n+1)
        while True:
            acc = mp.mpc(0)
            for j in range(1, len(p2)):
                idx = n - j + 2
                if idx >= 2: acc += p2[j]*idx*(idx - 1)*c[idx]
            for j in range(len(p1)):
                idx = n - j + 1
                if idx >= 1: acc += p1[j]*idx*c[idx]
            for j in range(len(p0)):
                idx = n - j
                if idx >= 0: acc += p0[j]*c[idx]
            cn = -acc/(p2[0]*(n + 2)*(n + 1)); c.append(cn)
            t1 = (n + 2)*cn*hp; hp *= h; t0 = cn*hp
            S0 += t0; S1 += t1
            small = small + 1 if (abs(t0) <= eps*abs(S0) and abs(t1) <= eps*abs(S1)) else 0
            if small >= 6: return S0, S1
            n += 1
            if n > 20000: raise RuntimeError('Taylor series did not converge')
    def integrate(self, r0, y0, y1, r1, frac=mp.mpf('0.45')):
        eps = mp.mpf(10)**(-mp.mp.dps + 5); r = mp.mpf(r0); sgn = 1 if r1 > r0 else -1
        hmax = max(mp.mpf(1), 3/abs(self.w))
        while abs(r1 - r) > 0:
            h = min(frac*(r - self.rp), hmax, abs(r1 - r))*sgn
            y0, y1 = self.step(r, y0, y1, h, eps); r = r + h
            if abs(r1 - r) < mp.mpf(10)**(-mp.mp.dps + 10): r = mp.mpf(r1)
        return y0, y1
    def horizon_series(self, x0):
        """R_in = x^nu sum d_n x^n, x = r - r+, nu = 2 - i sigma; d_0 = 1."""
        rp, rm, M = self.rp, self.rm, self.M
        q2 = [(rp - rm)**2, 2*(rp - rm), mp.mpf(1)]
        q1 = pscale(pmul([rp - M, 1], [rp - rm, 1]), -2)
        p0 = pshift(self.P0, rp)
        sigma = self.K(rp)/(rp - rm); nu = 2 - I*sigma
        F = lambda N: q2[0]*(N + nu)*(N + nu - 1) + q1[0]*(N + nu) + p0[0]
        self.indicial_residual = abs(F(0))
        d = [mp.mpc(1)]; S0 = x0**nu; S1 = nu*x0**(nu - 1); eps = mp.mpf(10)**(-mp.mp.dps + 5); small = 0; N = 1
        while True:
            acc = mp.mpc(0)
            for j in range(1, max(len(q2), len(q1), len(p0))):
                if N - j < 0: break
                e = N - j + nu
                coef = (q2[j] if j < len(q2) else 0)*e*(e - 1) + (q1[j] if j < len(q1) else 0)*e + (p0[j] if j < len(p0) else 0)
                acc += d[N - j]*coef
            dN = -acc/F(N); d.append(dN)
            t0 = dN*x0**(N + nu); t1 = (N + nu)*dN*x0**(N + nu - 1)
            S0 += t0; S1 += t1
            small = small + 1 if (abs(t0) <= eps*abs(S0) and abs(t1) <= eps*abs(S1)) else 0
            if small >= 6: break
            N += 1
        # B_trans: R_in -> B_trans Delta^2 exp(-i k r*) at the horizon
        k, rp, rm = self.k, self.rp, self.rm
        self.Btrans = 1/((rp - rm)**2*(2*M)**(I*sigma)*mp.exp(-I*k*rp)*((rp - rm)/(2*M))**(I*k*2*M*rm/(rp - rm)))
        return S0, S1
    def asym(self, e, r, nmax=4000):
        """g(u) and g'(u) for R = exp(i e w r*) r^p g(1/r), optimally truncated."""
        Qf = _asym_f[e]; args = (self.a, self.M, self.w, self.lam, self.m)
        Q0, Q1, Q2 = ([f(*args) for f in Qk] for Qk in Qf)
        c = [mp.mpc(1)]; u = 1/r
        eps = mp.mpf(10)**(-mp.mp.dps - 5)
        Nmax = int(3*abs(self.w)*r) + 40
        terms = [mp.mpc(1)]; dterms = [mp.mpc(0)]
        for N in range(1, min(nmax, Nmax)):
            k = N + 1   # equation at u^k fixes c_N through Q1[2]*N*c_N
            acc = mp.mpc(0)
            for j in range(3, len(Q1)):
                n = k - j + 1
                if 0 <= n < N: acc += Q1[j]*n*c[n]
            for j in range(4, len(Q2)):
                n = k - j + 2
                if 0 <= n < N: acc += Q2[j]*n*(n - 1)*c[n]
            for j in range(2, len(Q0)):
                n = k - j
                if 0 <= n < N: acc += Q0[j]*c[n]
            cN = -acc/(Q1[2]*N); c.append(cN)
            terms.append(cN*u**N); dterms.append(N*cN*u**(N - 1))
            if abs(terms[-1]) < eps and N > 8: break
        mag = [abs(t) for t in terms] + [mp.inf]
        smooth = lambda q: max(mag[q - 1], mag[q], mag[q + 1]) if 3 < q < len(terms) else mp.inf
        nbest = min(range(len(terms)), key=smooth)
        g = sum(terms[:nbest + 1]); gu = sum(dterms[:nbest + 1]); last = abs(terms[nbest])
        self.asym_lastterm = last
        return g, gu
    def basis_inf(self, e, r):
        p = 3 if e == 1 else -1
        g, gu = self.asym(e, r)
        ph = mp.exp(I*e*self.w*self.rstar(r)); dps_ = (r**2 + self.a**2)/self.Delta(r)
        R = ph*r**p*g
        dR = ph*(I*e*self.w*dps_*r**p*g + p*r**(p - 1)*g - r**(p - 2)*gu)
        return R, dR

def solve_mode(a, r0, l, m, rfar=None, dps=40, verbose=True):
    mp.mp.dps = dps
    a, r0 = mp.mpf(a), mp.mpf(r0)
    Om = 1/(r0**mp.mpf(1.5) + a); w = m*Om
    ang = Spheroidal(-2, l, m, a*w)
    lam = ang.A + a**2*w**2 - 2*a*m*w
    rad = Radial(a, w, m, lam)
    if rfar is None:
        # The optimally truncated asymptotic series is good to ~exp(-2 w r), and extracting Binc
        # (R ~ r^-1) next to Bref (R ~ r^3) amplifies that error by ~r^4.
        rfar = max(60/abs(w), 50*r0)
        rfar = max(rfar, (dps*mp.log(10) + 4*mp.log(rfar))/(2*abs(w)))
    x0 = (rad.rp - rad.rm)/4 if a != 0 else mp.mpf('0.5')
    y0, y1 = rad.horizon_series(x0)
    Rin0, dRin0 = rad.integrate(rad.rp + x0, y0, y1, r0)
    Rinf, dRinf = rad.integrate(r0, Rin0, dRin0, rfar)
    Ro, dRo = rad.basis_inf(1, rfar); Ri, dRi = rad.basis_inf(-1, rfar)
    det = Ro*dRi - Ri*dRo
    Bref = (Rinf*dRi - Ri*dRinf)/det; Binc = (Ro*dRinf - Rinf*dRo)/det
    Rup0, dRup0 = rad.integrate(rfar, Ro, dRo, r0)          # C_trans = 1
    W0 = (Rin0*dRup0 - Rup0*dRin0)/rad.Delta(r0)
    return dict(a=a, r0=r0, l=l, m=m, Om=Om, w=w, ang=ang, lam=lam, rad=rad, rfar=rfar,
                Rin=(Rin0, dRin0), Rup=(Rup0, dRup0), Binc=Binc, Bref=Bref, Btrans=rad.Btrans,
                W=W0, Wpred=2*I*w*Binc)
