# Experimental designs and worked examples (exact rational arithmetic).
#
# Part 1 (design criterion).  Experiments are run only along the lines {t v : v in D}.  For a symmetric
#   bilinear map Q, the values Q(v, v), v in D, determine Q(w, w) exactly when  w w'  lies in
#   span{v v' : v in D}  (trace inner product on symmetric matrices).  Checked on random designs:
#   - if w w' is in the span, the coefficients c_i with w w' = sum c_i v_i v_i' reproduce Q_Y(w) = sum c_i Q_Y(v_i)
#     for a random polynomial model;
#   - if not, a symmetric C with v'Cv = 0 on D and w'Cw = 1/2 exists, and the map g~ = g + u (s'Cs)
#     (s = shock coordinates) has the same responses on every design line, the same derivative at the
#     baseline, and second-order counterfactual shifted by exactly J^{-1} u  (u arbitrary).
# Part 2 (two-shock counterexample of the text).  g_c(z) = z1 - z2 + z1^2 + z2^2 + c z1 z2, baseline 0,
#   prevailing rule z = shocks (K = 0), reform z = lam (1, 1).  Single-shock responses do not depend on c;
#   the counterfactual is (2 + c) lam^2: first-order prediction 0, sign undetermined.
# Part 3 (first order identified, second order not).  One contemporaneous shock, reform with feedback at
#   the second date: y''(0) = Q_Y(1) + 2 A * (dg/dz2), and dg/dz2 is not identified.
# Part 4 (direct expansion).  For a target rule z = K* y + d*, along z = K* y + d* + (1 - s) b0 the first-order
#   term at s = 1 is the McKay-Wolf counterfactual y0 + A w, (B - K* A) w = -b0; it is exact for affine g,
#   and for polynomial g the second-order term is Q_Y(w) + A w2 with (B - K* A) w2 = -(Q_Z(w) - K* Q_Y(w)).
# Run:  python -X utf8 check_design.py       Expected last line:  ALL OK
import random
import sympy as sp
from lib import lam, t, rnd, rmat, random_poly_map, ev, jac, d2, branch_series, deriv, tmat

SEED = 20261203


def sym_basis(k):
    out = []
    for i in range(k):
        for j in range(i, k):
            E = sp.zeros(k, k); E[i, j] = 1; E[j, i] = 1
            out.append(E)
    return out


def vech(M, k):
    """Coordinates of a symmetric matrix in the trace inner product: <C, M> = sum_ij C_ij M_ij."""
    return sp.Matrix([M[i, j] * (1 if i == j else 2) for i in range(k) for j in range(i, k)])


def part1(rng, n_inst=8):
    done = {'in': 0, 'out': 0}
    while min(done.values()) < n_inst // 2:
        H, q, k = 3, 2, 3 if rng.random() < 0.5 else 2
        H = max(H, k)
        g, zs = random_poly_map(rng, H, q)
        z0 = rmat(rng, H, 1)
        B = rmat(rng, H, k)
        if B.rank() < k:
            continue
        K0 = rmat(rng, H, q) / 3
        y0 = ev(g, zs, z0)
        G = jac(g, zs, z0)
        J = sp.eye(q) - G * K0
        if J.det() == 0:
            continue
        Zfun = lambda v: z0 + B * v                      # linear experiment paths
        A = G * B
        N = B - K0 * A
        nD = rng.randint(k, k * (k + 1) // 2)
        D = [rmat(rng, k, 1, lo=-2, hi=2, den=(1,)) for _ in range(nD)]
        if any(v == sp.zeros(k, 1) for v in D) or sp.Matrix.hstack(*D).rank() < k:
            continue
        S = sp.Matrix.hstack(*[sp.Matrix([(v * v.T)[i, j] for i in range(k) for j in range(i, k)]) for v in D])
        w = rmat(rng, k, 1, lo=-2, hi=2, den=(1,))
        if w == sp.zeros(k, 1):
            continue
        target = sp.Matrix([(w * w.T)[i, j] for i in range(k) for j in range(i, k)])
        inside = S.row_join(target).rank() == S.rank()

        def QY(vv):
            return d2(g, zs, z0, B * vv, B * vv)         # D^2 Y(0)[v, v] for linear Z
        # reform with r1 = N w and a random second-order part
        K1 = rmat(rng, H, q) / 2
        d1 = N * w - K1 * y0
        dd2 = rmat(rng, H, 1)
        K = K0 + K1 * lam
        d = (z0 - K0 * y0) + d1 * lam + dd2 * lam ** 2 / 2
        zser, yser = branch_series(g, zs, K, d, z0, lam, 2)
        y2 = deriv(yser, lam, 2)
        assert deriv(yser, lam, 1) == A * w
        if inside:
            if done['in'] >= n_inst // 2:
                continue
            cs = sp.symbols('c1:%d' % (nD + 1))
            sol = sp.solve(list(S * sp.Matrix(cs) - target), list(cs), dict=True)
            assert sol
            zero = {c: 0 for c in cs}                    # free parameters set to 0
            cvals = [sp.sympify(sol[0].get(c, 0)).subs(zero) for c in cs]
            assert S * sp.Matrix(cvals) == target
            rec = sum((cvals[i] * QY(D[i]) for i in range(nD)), sp.zeros(q, 1))
            assert rec == QY(w)
            done['in'] += 1
        else:
            if done['out'] >= n_inst // 2:
                continue
            # C orthogonal (trace inner product) to all v v', with w'Cw = 1/2
            basis = sym_basis(k)
            xs = sp.symbols('x1:%d' % (len(basis) + 1))
            C = sum((x * E for x, E in zip(xs, basis)), sp.zeros(k, k))
            eqs = [(v.T * C * v)[0, 0] for v in D] + [(w.T * C * w)[0, 0] - sp.Rational(1, 2)]
            sol = sp.solve(eqs, list(xs), dict=True)
            assert sol
            C = C.subs(sol[0]).subs({x: 0 for x in xs})
            assert all((v.T * C * v)[0, 0] == 0 for v in D) and (w.T * C * w)[0, 0] == sp.Rational(1, 2)
            # shock coordinates s(z): any left inverse of B composed with (z - z0); complete B to a basis
            Cc = rmat(rng, H, H - k) if H > k else sp.zeros(H, 0)
            Tm = B.row_join(Cc) if H > k else B
            if Tm.det() == 0:
                continue
            s_of_z = (Tm.inv() * (sp.Matrix(zs) - z0))[:k, :]
            u = rmat(rng, q, 1)
            g3 = (g + u * sp.expand((s_of_z.T * C * s_of_z)[0, 0])).applyfunc(sp.expand)
            for v in D:
                assert (ev(g3, zs, Zfun(v * t)) - ev(g, zs, Zfun(v * t))).applyfunc(sp.expand) == sp.zeros(q, 1)
            assert jac(g3, zs, z0) == G
            _, y3ser = branch_series(g3, zs, K, d, z0, lam, 2)
            assert deriv(y3ser, lam, 1) == A * w
            assert deriv(y3ser, lam, 2) - y2 == J.inv() * u
            done['out'] += 1
    print('part 1: design criterion, %d designs with w w\' in the span, %d outside: ok' % (done['in'], done['out']))


def part2():
    c = sp.Symbol('c')
    z1, z2 = sp.symbols('z1 z2')
    g = sp.Matrix([z1 - z2 + z1 ** 2 + z2 ** 2 + c * z1 * z2])
    zs = (z1, z2)
    z0 = sp.zeros(2, 1)
    # single-shock experiments (prevailing rule z = shock): responses do not involve c
    for e in (sp.Matrix([1, 0]), sp.Matrix([0, 1])):
        resp = sp.expand(ev(g, zs, e * t)[0])
        assert c not in resp.free_symbols
    # reform z = lam (1, 1): exact counterfactual
    y = sp.expand(ev(g, zs, sp.Matrix([lam, lam]))[0])
    assert sp.expand(y - (2 + c) * lam ** 2) == 0
    A = jac(g, zs, z0)                                     # first-order responses (1, -1)
    assert A == sp.Matrix([[1, -1]]) and (A * sp.Matrix([1, 1]))[0] == 0
    # composite experiment identifies it; own second-order terms alone give 2 lam^2 whatever c is
    QYw = sp.diff(ev(g, zs, sp.Matrix([t, t]))[0], t, 2)
    own = sum(sp.diff(ev(g, zs, e * t)[0], t, 2) for e in (sp.Matrix([1, 0]), sp.Matrix([0, 1])))
    assert sp.expand(QYw - 2 * (2 + c)) == 0 and own == 4
    print('part 2: two-shock counterexample: single-shock responses free of c; counterfactual (2 + c) lam^2; first-order prediction 0: ok')


def part3(rng):
    for _ in range(4):
        H, q = 2, 1
        g, zs = random_poly_map(rng, H, q)
        g = (g - ev(g, zs, sp.zeros(2, 1))).applyfunc(sp.expand)          # normalise g(0) = 0
        z0 = sp.zeros(2, 1)
        G = jac(g, zs, z0)
        kap = rnd(rng, 1, 3)
        K = sp.Matrix([[0], [kap]]) * lam                                 # z2 = lam * kap * y
        d = sp.Matrix([lam, 0])                                           # z1 = lam
        zser, yser = branch_series(g, zs, K, d, z0, lam, 2)
        A = G[0, 0]                                                        # response to the one available shock
        QY = sp.diff(ev(g, zs, sp.Matrix([t, 0]))[0], t, 2).subs(t, 0)
        assert deriv(yser, lam, 1)[0] == A
        assert deriv(yser, lam, 2)[0] == QY + 2 * kap * A * G[0, 1]
    print('part 3: first order identified, second order = Q_Y + 2 kappa A dg/dz2 (not identified with one shock): ok')


def part4(rng):
    s = sp.Symbol('s')
    for affine in (True, False, False):
        H, q = 3, 2
        g, zs = random_poly_map(rng, H, q)
        z0 = rmat(rng, H, 1)
        if affine:
            g = (ev(g, zs, z0) + jac(g, zs, z0) * (sp.Matrix(zs) - z0)).applyfunc(sp.expand)
        y0 = ev(g, zs, z0)
        G = jac(g, zs, z0)
        Kb = rmat(rng, H, q) / 3                                          # prevailing rule
        db = z0 - Kb * y0
        Ks = rmat(rng, H, q) / 3                                          # target rule
        ds = rmat(rng, H, 1)
        if (sp.eye(H) - Kb * G).det() == 0 or (sp.eye(H) - Ks * G).det() == 0:
            continue
        Bfull = (sp.eye(H) - Kb * G).inv()                                # responses of z to the H shocks to the prevailing rule
        A = G * Bfull
        Nst = Bfull - Ks * A
        b0 = z0 - Ks * y0 - ds
        w = Nst.solve(-b0)
        # homotopy z = Ks y + ds + (1 - s) b0
        zser, yser = branch_series(g, zs, Ks + sp.zeros(H, q), ds + (1 - s) * b0, z0, s, 2)
        assert deriv(yser, s, 1) == A * w
        # second-order responses to the composite shock w under the prevailing rule
        zt, yt = branch_series(g, zs, Kb + sp.zeros(H, q), db + w * t, z0, t, 2)
        QY, QZ = deriv(yt, t, 2), deriv(zt, t, 2)
        w2 = Nst.solve(-(QZ - Ks * QY))
        assert deriv(yser, s, 2) == QY + A * w2
        if affine:
            # exact counterfactual equals the McKay-Wolf formula
            zstar = (sp.eye(H) - Ks * G).solve(Ks * (y0 - G * z0) + ds)
            assert ev(g, zs, zstar) == y0 + A * w and QY == sp.zeros(q, 1)
    print('part 4: direct expansion: first-order term = McKay-Wolf counterfactual (exact for affine g); second-order term as stated: ok')


def main():
    rng = random.Random(SEED)
    part1(rng)
    part2()
    part3(rng)
    part4(rng)
    print('seed', SEED)
    print('ALL OK')


if __name__ == '__main__':
    main()
