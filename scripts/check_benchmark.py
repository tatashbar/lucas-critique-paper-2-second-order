# Lemma 1 of the paper (derivatives of the equilibrium branch): for  y = g(z),  z = K(lam) y + d(lam),  J = I - Dg(z) K,
#     J y'   = Dg (K' y + d')
#     J y''  = D^2 g[z', z'] + Dg (2 K' y' + K'' y + d'')
#     J y''' = D^3 g[z', z', z'] + 3 D^2 g[z', z''] + Dg (K''' y + 3 K'' y' + 3 K' y'' + d''')
# with z' = K' y + K y' + d',  z'' = K'' y + 2 K' y' + K y'' + d''.
# Check: exact rational arithmetic on random polynomial instances.  The solution branch is computed as a
# power series by an independent route (order-by-order solution of the rule equation, then substitution),
# and its derivatives at lam = 0 are compared with the formulas.
# Run:  python -X utf8 check_benchmark.py        Expected last line:  ALL OK (40 instances)
import random
import sympy as sp
from lib import lam, rnd, rmat, random_poly_map, ev, jac, d2, d3, branch_series, deriv

SEED = 20261130
N = 40


def one(rng, H, q):
    g, zs = random_poly_map(rng, H, q)
    z0 = rmat(rng, H, 1)
    y0 = ev(g, zs, z0)
    # K(lam), d(lam): cubic polynomials in lam with random rational coefficients; d(0) fixed by the baseline
    Ks = [rmat(rng, H, q, den=(2, 3, 4, 5)) / 2 for _ in range(4)]
    ds = [None] + [rmat(rng, H, 1) for _ in range(3)]
    ds[0] = z0 - Ks[0] * y0
    K = sum((Ks[j] * lam ** j for j in range(4)), sp.zeros(H, q))
    d = sum((ds[j] * lam ** j for j in range(4)), sp.zeros(H, 1))
    G = jac(g, zs, z0)
    J = sp.eye(q) - G * Ks[0]
    if J.det() == 0:
        return None
    zser, yser = branch_series(g, zs, K, d, z0, lam, 3)
    y1, y2, y3 = (deriv(yser, lam, n) for n in (1, 2, 3))
    z1, z2 = deriv(zser, lam, 1), deriv(zser, lam, 2)
    K1, K2, K3 = Ks[1], 2 * Ks[2], 6 * Ks[3]
    d1, dd2, dd3 = ds[1], 2 * ds[2], 6 * ds[3]
    assert z1 == K1 * y0 + Ks[0] * y1 + d1
    assert z2 == K2 * y0 + 2 * K1 * y1 + Ks[0] * y2 + dd2
    assert J * y1 == G * (K1 * y0 + d1)
    assert J * y2 == d2(g, zs, z0, z1, z1) + G * (2 * K1 * y1 + K2 * y0 + dd2)
    assert J * y3 == d3(g, zs, z0, z1, z1, z1) + 3 * d2(g, zs, z0, z1, z2) + G * (K3 * y0 + 3 * K2 * y1 + 3 * K1 * y2 + dd3)
    return True


def main():
    rng = random.Random(SEED)
    done = 0
    while done < N:
        H = rng.choice([1, 2, 3])
        q = rng.choice([1, 2, 3])
        if one(rng, H, q):
            done += 1
    print('seed', SEED, '| first, second and third derivative formulas hold exactly')
    print('ALL OK (%d instances)' % done)


if __name__ == '__main__':
    main()
