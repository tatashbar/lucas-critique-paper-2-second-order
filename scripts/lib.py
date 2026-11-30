# Common tools for the checks of the paper (second-order policy-rule counterfactuals).
# Exact rational arithmetic with sympy.  Run every script with:  python -X utf8 <script>.py
import random
import sympy as sp

lam = sp.Symbol('lam')
t = sp.Symbol('t')


def rnd(rng, lo=-3, hi=3, den=(1, 2, 3, 4)):
    """A random rational number with small numerator and denominator."""
    return sp.Rational(rng.randint(lo, hi), rng.choice(den))


def rmat(rng, m, n, **kw):
    return sp.Matrix(m, n, lambda i, j: rnd(rng, **kw))


def zsyms(H):
    return sp.symbols('z1:%d' % (H + 1))


def random_poly_map(rng, H, q, scale=sp.Rational(1, 4)):
    """A random polynomial map g: Q^H -> Q^q of degree 3 (list of sympy expressions in z1..zH)."""
    zs = zsyms(H)
    monos = [sp.Integer(1)] + list(zs)
    monos += [zs[i] * zs[j] for i in range(H) for j in range(i, H)]
    monos += [zs[i] * zs[j] * zs[l] for i in range(H) for j in range(i, H) for l in range(j, H)]
    g = []
    for _ in range(q):
        e = 0
        for m in monos:
            c = rnd(rng)
            deg = sp.Poly(m, *zs).total_degree() if m != 1 else 0
            e += c * (scale ** max(deg - 1, 0)) * m
        g.append(sp.expand(e))
    return sp.Matrix(g), zs


def ev(g, zs, point):
    """Evaluate the vector of expressions g at the point (a sympy column, entries may be polynomials)."""
    return g.subs(dict(zip(zs, list(point))), simultaneous=True)


def jac(g, zs, z0):
    return ev(g.jacobian(zs), zs, z0)


def d2(g, zs, z0, a, b):
    """Second derivative D^2 g(z0)[a, b] as a column vector."""
    out = []
    for gi in g:
        Hs = ev(sp.hessian(gi, zs), zs, z0)
        out.append((a.T * Hs * b)[0, 0])
    return sp.Matrix(out)


def d3(g, zs, z0, a, b, c):
    """Third derivative D^3 g(z0)[a, b, c] as a column vector."""
    H = len(zs)
    out = []
    for gi in g:
        s = 0
        for i in range(H):
            for j in range(H):
                for l in range(H):
                    s += sp.diff(gi, zs[i], zs[j], zs[l]).subs(dict(zip(zs, list(z0)))) * a[i] * b[j] * c[l]
        out.append(s)
    return sp.Matrix(out)


def trunc(expr, var, order):
    """Truncate a polynomial expression in var at the given order (keep degrees 0..order)."""
    p = sp.Poly(sp.expand(expr), var)
    return sum(c * var ** m[0] for m, c in p.terms() if m[0] <= order)


def tmat(M, var, order):
    return M.applyfunc(lambda e: trunc(e, var, order))


def coeff(M, var, n):
    return M.applyfunc(lambda e: sp.Poly(sp.expand(e), var).coeff_monomial(var ** n))


def branch_series(g, zs, Kfun, dfun, z0, var, order):
    """Power series (in var, up to the given order) of the solution branch of
           z = K(var) g(z) + d(var)      through z0 at var = 0.
    Kfun, dfun: sympy matrices whose entries are polynomials in var.
    Returns (zser, yser) as sympy columns of polynomials in var.  Exact."""
    H = len(zs)
    y0 = ev(g, zs, z0)
    assert sp.simplify(z0 - Kfun.subs(var, 0) * y0 - dfun.subs(var, 0)) == sp.zeros(H, 1), 'baseline does not satisfy the rule'
    zser = sp.Matrix(z0)
    for n in range(1, order + 1):
        un = sp.symbols('u1:%d' % (H + 1))
        trial = zser + sp.Matrix(un) * var ** n
        F = trial - Kfun * ev(g, zs, trial) - dfun
        Fn = coeff(F, var, n)
        sol = sp.solve(list(Fn), list(un), dict=True)
        assert len(sol) == 1, 'singular linear system: I - K Dg is not invertible'
        zser = zser + sp.Matrix([sol[0][u] for u in un]) * var ** n
    yser = tmat(ev(g, zs, zser), var, order)
    # independent check: both equations hold identically up to the order
    res1 = tmat(zser - Kfun * ev(g, zs, zser) - dfun, var, order)
    assert res1 == sp.zeros(H, 1), 'series does not solve the rule equation'
    return zser, yser


def deriv(ser, var, n):
    """n-th derivative at 0 of a column of polynomials in var."""
    return coeff(ser, var, n) * sp.factorial(n)
