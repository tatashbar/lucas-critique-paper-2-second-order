# Numerical check of the error bounds (floating point, random instances with certified constants).
#
# Private-sector map:  g(z) = c + W2 tanh(W1 z + b).  Global derivative bounds (operator norms):
#   |Dg| <= G1 = |W2| |W1|,   |D^2 g| <= G2 = c2 |W2| |W1|^2,   |D^3 g| <= G3 = c3 |W2| |W1|^3,
#   c2 = max |tanh''| = 4 / (3 sqrt 3),  c3 = max |tanh'''| = 2.
# Reform:  K(lam) = K0 + lam K1 + lam^2 K2 / 2,  d(lam) = d0 + lam d1 + lam^2 d2 / 2 + lam^3 d3 / 6,  |lam| <= L0.
# Inverse bound mu (Assumption U: |(I - K(lam) G)^{-1}| <= mu for every G in the convex hull of the Jacobians
# on the ball), certified in two ways:
#   case 'contraction':  kappa0 G1 < 1,  mu = 1 / (1 - kappa0 G1),  ball = whole space;
#   case 'local':        eta = |M0^{-1}| (kappa0 G2 R + sup|K(lam) - K0| |Dg(z0)|) < 1,  mu = |M0^{-1}| / (1 - eta),
#                        ball of radius R around z0.
# Bounds checked:
#   (a) a priori:      |y(lam) - y0 - lam y'(0) - lam^2 y''(0)/2| <= C3 |lam|^3 / 6   for |lam| < lambar,
#   (b) a posteriori:  |y(lam) - Y(v)| <= G1 mu |Z(v) - K(lam) Y(v) - d(lam)|          (Z(v) in the ball),
#   (c) path length:   |z(lam) - z0| <= s1 |lam|.
#   (d) first order:   |y(lam) - y0 - lam y'(0)| <= t2 lam^2 / 2.
# with  Ybar = sup |g| on the ball,  s1 = mu (kappa1 Ybar + delta1),
#       s2 = mu (kappa2 Ybar + 2 kappa1 G1 s1 + kappa0 G2 s1^2 + delta2),  t2 = G2 s1^2 + G1 s2,
#       s3 = mu (kappa3 Ybar + 3 kappa2 G1 s1 + 3 kappa1 t2 + kappa0 (G3 s1^3 + 3 G2 s1 s2) + delta3),
#       C3 = G3 s1^3 + 3 G2 s1 s2 + G1 s3,   lambar = min(L0, R / s1).
# Run:  python -X utf8 check_bounds.py        Expected last line:  ALL OK (contraction: 30, local: 30)
import numpy as np

SEED = 20261202
C2 = 4.0 / (3.0 * np.sqrt(3.0))
C3c = 2.0
nrm = lambda M: np.linalg.norm(M, 2)


def make_g(rng, H, q, m, scale):
    W1 = rng.normal(size=(m, H)) * scale
    W2 = rng.normal(size=(q, m)) * scale
    b = rng.normal(size=m) * 0.5
    c = rng.normal(size=q)

    def g(z):
        return c + W2 @ np.tanh(W1 @ z + b)

    def Dg(z):
        s = 1.0 / np.cosh(W1 @ z + b) ** 2
        return W2 @ (s[:, None] * W1)

    def D2g(z, a1, a2):
        x = W1 @ z + b
        th = np.tanh(x)
        s = 1.0 / np.cosh(x) ** 2
        return W2 @ (-2.0 * th * s * (W1 @ a1) * (W1 @ a2))
    G1 = nrm(W2) * nrm(W1)
    G2 = C2 * nrm(W2) * nrm(W1) ** 2
    G3 = C3c * nrm(W2) * nrm(W1) ** 3
    gsup = np.linalg.norm(c) + nrm(W2) * np.sqrt(m)       # global bound on |g|
    return g, Dg, D2g, G1, G2, G3, gsup


def solve(g, Dg, K, d, zstart):
    z = zstart.copy()
    for _ in range(200):
        F = z - K @ g(z) - d
        if np.linalg.norm(F) < 1e-13:
            return z
        z = z - np.linalg.solve(np.eye(len(z)) - K @ Dg(z), F)
    raise RuntimeError('no convergence')


def instance(rng, case):
    H, q, m, k = 4, 3, 6, 2
    L0 = 1.0
    if case == 'contraction':
        g, Dg, D2g, G1, G2, G3, gsup = make_g(rng, H, q, m, 0.45)
    else:
        g, Dg, D2g, G1, G2, G3, gsup = make_g(rng, H, q, m, 0.8)
    z0 = rng.normal(size=H)
    y0 = g(z0)
    K0 = rng.normal(size=(H, q)); K1 = rng.normal(size=(H, q)); K2 = rng.normal(size=(H, q))
    d1 = rng.normal(size=H); d2 = rng.normal(size=H); d3 = rng.normal(size=H)
    if case == 'contraction':
        K0 *= 0.5 / (nrm(K0) * G1); K1 *= 0.15 / (nrm(K1) * G1); K2 *= 0.15 / (nrm(K2) * G1)
    else:
        K0 *= 1.6 / (nrm(K0) * G1); K1 *= 0.05 / nrm(K1); K2 *= 0.05 / nrm(K2)
        d1 *= 0.3; d2 *= 0.3; d3 *= 0.3
    d0 = z0 - K0 @ y0
    Kf = lambda l: K0 + l * K1 + l * l * K2 / 2
    df = lambda l: d0 + l * d1 + l * l * d2 / 2 + l ** 3 * d3 / 6
    kap0 = nrm(K0) + L0 * nrm(K1) + L0 ** 2 * nrm(K2) / 2
    kap1 = nrm(K1) + L0 * nrm(K2)
    kap2 = nrm(K2)
    kap3 = 0.0
    del1 = np.linalg.norm(d1) + L0 * np.linalg.norm(d2) + L0 ** 2 * np.linalg.norm(d3) / 2
    del2 = np.linalg.norm(d2) + L0 * np.linalg.norm(d3)
    del3 = np.linalg.norm(d3)
    G0 = Dg(z0)
    M0inv = np.linalg.inv(np.eye(H) - K0 @ G0)
    if case == 'contraction':
        if kap0 * G1 >= 0.95:
            return None
        mu = 1.0 / (1.0 - kap0 * G1)
        R = np.inf
        Ybar = gsup
    else:
        R = 0.25
        supdK = L0 * nrm(K1) + L0 ** 2 * nrm(K2) / 2
        eta = nrm(M0inv) * (kap0 * G2 * R + supdK * nrm(G0))
        if eta >= 0.9 or kap0 * G1 < 1.0:      # keep only genuinely non-contractive, certified instances
            return None
        mu = nrm(M0inv) / (1.0 - eta)
        Ybar = min(gsup, np.linalg.norm(y0) + G1 * R)
    s1 = mu * (kap1 * Ybar + del1)
    s2 = mu * (kap2 * Ybar + 2 * kap1 * G1 * s1 + kap0 * G2 * s1 ** 2 + del2)
    t2 = G2 * s1 ** 2 + G1 * s2
    s3 = mu * (kap3 * Ybar + 3 * kap2 * G1 * s1 + 3 * kap1 * t2 + kap0 * (G3 * s1 ** 3 + 3 * G2 * s1 * s2) + del3)
    Cthree = G3 * s1 ** 3 + 3 * G2 * s1 * s2 + G1 * s3
    lambar = min(L0, R / s1)
    # derivatives at 0 from the benchmark formulas
    J = np.eye(q) - G0 @ K0
    yp = np.linalg.solve(J, G0 @ (K1 @ y0 + d1))
    zp = K1 @ y0 + K0 @ yp + d1
    ypp = np.linalg.solve(J, D2g(z0, zp, zp) + G0 @ (2 * K1 @ yp + K2 @ y0 + d2))
    assert np.linalg.norm(zp) <= s1 * (1 + 1e-12)
    worst_a = worst_b = worst_c = 0.0
    B = rng.normal(size=(H, k))
    for sign in (1.0, -1.0):
        z = z0.copy()
        for l in np.linspace(0.0, 0.999 * lambar, 41)[1:]:
            lam_ = sign * l
            z = solve(g, Dg, Kf(lam_), df(lam_), z)          # continuation along the branch
            y = g(z)
            assert np.linalg.norm(z - z0) <= s1 * l * (1 + 1e-9) + 1e-12            # (c)
            worst_c = max(worst_c, np.linalg.norm(z - z0) / (s1 * l))
            lhs = np.linalg.norm(y - y0 - lam_ * yp - lam_ ** 2 * ypp / 2)
            rhs = Cthree * l ** 3 / 6
            assert lhs <= rhs * (1 + 1e-9) + 1e-12, (case, lam_, lhs, rhs)          # (a)
            lhs1 = np.linalg.norm(y - y0 - lam_ * yp)                                # first-order error
            assert lhs1 <= t2 * l ** 2 / 2 * (1 + 1e-9) + 1e-12, (case, lam_, lhs1)   # (d)
            if l > 0.05 * lambar:
                worst_a = max(worst_a, lhs / rhs)
            for _ in range(5):                                                      # (b)
                rad = (1.0 if not np.isfinite(R) else R) * rng.uniform(0.05, 0.99)
                v = rng.normal(size=k)
                v *= rad / np.linalg.norm(B @ v)                                    # Z(v) inside the ball
                Zv = z0 + B @ v
                Yv = g(Zv)
                delta = Zv - Kf(lam_) @ Yv - df(lam_)
                lhs_b = np.linalg.norm(y - Yv)
                rhs_b = G1 * mu * np.linalg.norm(delta)
                assert lhs_b <= rhs_b * (1 + 1e-9) + 1e-12, (case, lhs_b, rhs_b)
                assert np.linalg.norm(z - Zv) <= mu * np.linalg.norm(delta) * (1 + 1e-9) + 1e-12
                worst_b = max(worst_b, lhs_b / rhs_b)
    return worst_a, worst_b, worst_c, lambar


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    for case in ('contraction', 'local'):
        got = []
        tries = 0
        while len(got) < 30:
            tries += 1
            r = instance(rng, case)
            if r is not None:
                got.append(r)
        a = np.array(got)
        res[case] = len(got)
        print('%-11s: %d instances (%d draws). Largest ratio actual / bound:  a priori cubic %.2e,  a posteriori %.3f,  path length %.3f;  lambar from %.3f to %.3f'
              % (case, len(got), tries, a[:, 0].max(), a[:, 1].max(), a[:, 2].max(), a[:, 3].min(), a[:, 3].max()))
    print('seed', SEED)
    print('ALL OK (contraction: %d, local: %d)' % (res['contraction'], res['local']))


if __name__ == '__main__':
    main()
