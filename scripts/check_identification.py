# Checks of the identification statements (exact rational arithmetic, random polynomial instances).
#
# Setting.  y = g(z).  Experiment v in R^k gives the observed pair (Z(v), Y(v)) with Y = g(Z(v)), Z(0) = z0.
#   A = DY(0), B = DZ(0), rho(v) = Z(v) - K(0) Y(v) - d(0), N = D rho(0) = B - K(0) A,
#   Q_Y(w) = D^2 Y(0)[w, w],  Q_rho(w) = D^2 rho(0)[w, w],  Theta = Dg (I - K(0) Dg)^{-1} = J^{-1} Dg.
# Reform  z = K(lam) y + d(lam),  r1 = K'(0) y0 + d'(0).
#
# Claims checked on every instance:
#  (C1) Theta N = A.
#  (C2) if r1 = N w then  y'(0) = A w,  z'(0) = B w.
#  (C3) for every w2:  y''(0) = Q_Y(w) + A w2 + Theta e2,
#         e2 = 2 K' A w + K'' y0 + d'' - Q_rho(w) - N w2.
#  (C4) defect lemma: along v(lam) = lam w + lam^2 w2 / 2 the observable rule residual
#         delta(lam) = Z(v) - K(lam) Y(v) - d(lam) equals -(lam^2/2) e2 + O(lam^3), and
#         y(lam) - Y(v(lam)) = (lam^2/2) Theta e2 + O(lam^3).
#  (C5) non-identification through Theta: a second map g~ with g~(Z(v)) = g(Z(v)) for ALL v (checked as a
#         polynomial identity) has Theta~ N = A, the same y'(0), and y~''(0) = Q_Y(w) + A w2 + Theta~ e2;
#         y~''(0) differs from y''(0) when e2 is not in range(N) and is equal when it is.
#  (C6) the admissible Theta~ are exactly the matrices with Theta~ N = A and I + K(0) Theta~ invertible:
#         for a random such Theta~, the matrix G~ = Theta~ (I + K(0) Theta~)^{-1} satisfies G~ B = A and is the
#         derivative at z0 of a map g~ that agrees with g on all experiments.
#  (C7) missing cross terms: for a design (set of experiment directions) and a symmetric matrix C with
#         v'Cv = 0 on the design, the map g~ = g + u psi_C agrees with g on every design line (identity in t),
#         has the same derivative at z0, and y~''(0) - y''(0) = 2 (w'Cw) J^{-1} u.
# Experiments are generated in two ways:
#   mode 'path' : Z(v) = z0 + B v + Cc q(v)  is a known polynomial map (q quadratic), Cc spans a complement of range(B);
#   mode 'rule' : Z(v) is the equilibrium under a prevailing rule z = Kb y + db + B0 v (linear shock map);
#                 in this mode K(0) = Kb, so rho(v) = B0 v and Q_rho = 0 (checked), and (C5)-(C7) are skipped
#                 because the straightening map is not polynomial there.
# Run:  python -X utf8 check_identification.py       Expected last line:  ALL OK (path: 10, rule: 6)
import random
import sympy as sp
from lib import lam, t, rnd, rmat, random_poly_map, ev, jac, d2, branch_series, deriv, tmat, coeff

SEED = 20261201


def quad_form_vec(rng, k, m):
    """A random vector-valued quadratic form q: Q^k -> Q^m, returned as a function of a sympy column."""
    mats = [rmat(rng, k, k) for _ in range(m)]
    mats = [(M + M.T) / 2 for M in mats]
    return lambda v: sp.Matrix([(v.T * M * v)[0, 0] for M in mats])


def branch(g, zs, K, d, z0):
    zser, yser = branch_series(g, zs, K, d, z0, lam, 2)
    return yser, zser


def instance(rng, mode, spanned):
    H, q, k = 3, 2, 2
    g, zs = random_poly_map(rng, H, q)
    z0 = rmat(rng, H, 1)
    y0 = ev(g, zs, z0)
    G = jac(g, zs, z0)
    K0 = rmat(rng, H, q, den=(2, 3, 4, 5)) / 2
    K1 = rmat(rng, H, q) / 2
    K2 = rmat(rng, H, q) / 2
    d0 = z0 - K0 * y0
    J = sp.eye(q) - G * K0
    M0 = sp.eye(H) - K0 * G
    if J.det() == 0:
        return False
    Theta = J.inv() * G
    assert Theta == G * M0.inv()

    vs = sp.symbols('v1:%d' % (k + 1))
    vcol = sp.Matrix(vs)
    if mode == 'path':
        B = rmat(rng, H, k)
        Cc = rmat(rng, H, H - k)
        T = B.row_join(Cc)
        if T.det() == 0:
            return False
        qf = quad_form_vec(rng, k, H - k)
        Zfun = lambda v: z0 + B * v + Cc * qf(v)
        Yfun = lambda v, order=None: ev(g, zs, Zfun(v))

        def jets_along(w):
            """(Y(t w), Z(t w)) as polynomials in t, truncated at order 2."""
            Zt = Zfun(w * t)
            return tmat(ev(g, zs, Zt), t, 2), tmat(Zt, t, 2)

        def along_curve(vlam):
            Zl = tmat(Zfun(vlam), lam, 3)
            return tmat(ev(g, zs, Zl), lam, 2), tmat(Zl, lam, 2)
    else:
        Kb, db = K0, d0
        B0 = rmat(rng, H, k)
        if B0.rank() < k:
            return False

        def jets_along(w):
            zser, yser = branch_series(g, zs, Kb + sp.zeros(H, q), db + B0 * w * t, z0, t, 2)
            return yser, zser

        def along_curve(vlam):
            zser, yser = branch_series(g, zs, Kb + sp.zeros(H, q), db + B0 * vlam, z0, lam, 2)
            return yser, zser
        B = None

    # first-order responses A, B from single-direction experiments
    cols_A, cols_B = [], []
    for i in range(k):
        e = sp.zeros(k, 1); e[i] = 1
        Yt, Zt = jets_along(e)
        cols_A.append(deriv(Yt, t, 1)); cols_B.append(deriv(Zt, t, 1))
    A = sp.Matrix.hstack(*cols_A)
    Bm = sp.Matrix.hstack(*cols_B)
    if mode == 'path':
        assert Bm == B
    B = Bm
    if B.rank() < k:
        return False
    N = B - K0 * A
    assert A == G * B
    assert Theta * N == A                                              # (C1)
    if mode == 'rule':
        assert N == B0

    def Q(w):
        Yt, Zt = jets_along(w)
        QY, QZ = deriv(Yt, t, 2), deriv(Zt, t, 2)
        return QY, QZ - K0 * QY                                        # Q_Y(w), Q_rho(w)

    w = rmat(rng, k, 1)
    if w == sp.zeros(k, 1):
        return False
    QY, Qrho = Q(w)
    if mode == 'rule':
        assert Qrho == sp.zeros(H, 1)
    d1 = N * w - K1 * y0                                               # makes r1 = N w
    w2star = rmat(rng, k, 1)
    if spanned:
        dd2 = N * w2star + Qrho - 2 * K1 * A * w - K2 * y0             # makes e2 = 0 at w2 = w2star
    else:
        dd2 = rmat(rng, H, 1)
    K = K0 + K1 * lam + K2 * lam ** 2 / 2
    d = d0 + d1 * lam + dd2 * lam ** 2 / 2
    yser, zser = branch(g, zs, K, d, z0)
    y1, y2, z1 = deriv(yser, lam, 1), deriv(yser, lam, 2), deriv(zser, lam, 1)
    assert y1 == A * w and z1 == B * w                                 # (C2)

    def e2_of(w2):
        return 2 * K1 * A * w + K2 * y0 + dd2 - Qrho - N * w2

    for w2 in (sp.zeros(k, 1), w2star, rmat(rng, k, 1)):
        assert y2 == QY + A * w2 + Theta * e2_of(w2)                   # (C3)
    e2 = e2_of(w2star)
    in_range = N.row_join(e2).rank() == N.rank()
    assert in_range == spanned or (not spanned and in_range)          # a random d'' may be spanned by accident
    if spanned:
        assert e2 == sp.zeros(H, 1) and y2 == QY + A * w2star

    # (C4) defect lemma
    vlam = w * lam + w2star * lam ** 2 / 2
    Yc, Zc = along_curve(vlam)
    delta = tmat(Zc - K * Yc - d, lam, 2)
    assert coeff(delta, lam, 0) == sp.zeros(H, 1) and coeff(delta, lam, 1) == sp.zeros(H, 1)
    assert deriv(delta, lam, 2) == -e2
    diff = tmat(yser - Yc, lam, 2)
    assert coeff(diff, lam, 0) == sp.zeros(q, 1) and coeff(diff, lam, 1) == sp.zeros(q, 1)
    assert deriv(diff, lam, 2) == Theta * e2

    if mode == 'rule':
        return True

    # straightening coordinates for mode 'path':  z = z0 + B s + Cc tau,  tau' = tau - q(s)
    zcol = sp.Matrix(zs)
    st = T.inv() * (zcol - z0)
    s_of_z = st[:k, :]
    taup_of_z = (st[k:, :] - qf(s_of_z)).applyfunc(sp.expand)
    assert ev(taup_of_z, zs, Zfun(vcol)).applyfunc(sp.expand) == sp.zeros(H - k, 1)
    assert ev(s_of_z, zs, Zfun(vcol)).applyfunc(sp.expand) == vcol

    # (C6) and (C5): a random admissible Theta~
    ell = rmat(rng, H, 1)
    ell = ell - N * (N.T * N).inv() * N.T * ell                        # ell orthogonal to range(N)
    if ell == sp.zeros(H, 1):
        return False
    Delta = rmat(rng, q, 1) * ell.T
    Th2 = Theta + Delta
    assert Th2 * N == A
    if (sp.eye(H) + K0 * Th2).det() == 0:
        return False
    G2 = Th2 * (sp.eye(H) + K0 * Th2).inv()
    assert G2 * B == A
    g2 = (g + (G2 - G) * Cc * taup_of_z).applyfunc(sp.expand)
    assert (ev(g2, zs, Zfun(vcol)) - ev(g, zs, Zfun(vcol))).applyfunc(sp.expand) == sp.zeros(q, 1)   # same data, all v
    assert jac(g2, zs, z0) == G2
    y2ser, z2ser = branch(g2, zs, K, d, z0)
    assert deriv(y2ser, lam, 1) == y1                                  # y'(0) is identified
    yy2 = deriv(y2ser, lam, 2)
    assert yy2 == QY + A * w2star + Th2 * e2                           # (C5)
    if in_range:
        assert yy2 == y2
    else:
        # for this particular Delta the change is Delta e2 = (random vector) * (ell . e2); ell . e2 != 0 here
        assert (ell.T * e2)[0, 0] != 0 and yy2 != y2

    # (C7) missing cross terms: design = coordinate axes, C = offdiagonal
    Cm = sp.Matrix([[0, 1], [1, 0]])
    u = rmat(rng, q, 1)
    psi = sp.expand((s_of_z.T * Cm * s_of_z)[0, 0])
    g3 = (g + u * psi).applyfunc(sp.expand)
    for i in range(k):
        e = sp.zeros(k, 1); e[i] = 1
        assert (ev(g3, zs, Zfun(e * t)) - ev(g, zs, Zfun(e * t))).applyfunc(sp.expand) == sp.zeros(q, 1)
    assert jac(g3, zs, z0) == G
    y3ser, _ = branch(g3, zs, K, d, z0)
    assert deriv(y3ser, lam, 1) == y1
    assert deriv(y3ser, lam, 2) - y2 == 2 * (w.T * Cm * w)[0, 0] * J.inv() * u
    return True


def main():
    rng = random.Random(SEED)
    counts = {'path': 0, 'rule': 0}
    want = {'path': 10, 'rule': 6}
    for mode in ('path', 'rule'):
        i = 0
        while counts[mode] < want[mode]:
            spanned = (i % 2 == 0)
            i += 1
            if instance(rng, mode, spanned):
                counts[mode] += 1
                print(mode, 'instance', counts[mode], 'spanned' if spanned else 'unspanned', 'ok', flush=True)
    print('seed', SEED)
    print('ALL OK (path: %d, rule: %d)' % (counts['path'], counts['rule']))


if __name__ == '__main__':
    main()
