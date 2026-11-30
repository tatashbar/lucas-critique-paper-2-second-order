# Lemma 4 of the paper: interval for one missing direction (used after Theorem 2).
# Rows theta with theta N = a and |theta - theta_ref| <= rho; d0 = (a - theta_ref N) N^+, theta0 = theta_ref + d0,
# P = I - N N^+.  Claim: the set is nonempty iff |d0| <= rho; the values theta e fill the interval
# theta0 e +- sqrt(rho^2 - |d0|^2) |P e|, with end points attained at theta0 +- sqrt(rho^2 - |d0|^2) (P e)'/|P e|.
# Also: every row theta with theta N = l'A equals l'T for a matrix T with T N = A.
# Also the example after the lemma: the invertibility condition can remove an interior value.
# Floating point, random instances.
# Run:  python -X utf8 check_interval.py        Expected last line:  ALL OK (300 instances)
import numpy as np

SEED = 20261209


def main():
    g = np.random.default_rng(SEED)
    done = 0
    while done < 300:
        H = int(g.integers(2, 8)); k = int(g.integers(1, H)); q = int(g.integers(1, 4))
        N = g.normal(size=(H, k))
        Theta = g.normal(size=(q, H))                      # a true response; A = Theta N
        A = Theta @ N
        l = g.normal(size=q)
        a = l @ A
        theta_ref = l @ Theta + 0.5 * g.normal(size=H)
        Np = np.linalg.pinv(N)
        d0 = (a - theta_ref @ N) @ Np
        P = np.eye(H) - N @ Np
        e = g.normal(size=H)
        rho = np.linalg.norm(d0) * g.uniform(1.05, 3.0)
        theta0 = theta_ref + d0
        r = np.sqrt(rho ** 2 - d0 @ d0)
        half = r * np.linalg.norm(P @ e)
        for sgn in (1.0, -1.0):
            th = theta0 + sgn * r * (P @ e) / np.linalg.norm(P @ e)
            assert np.allclose(th @ N, a) and abs(np.linalg.norm(th - theta_ref) - rho) < 1e-9
            assert abs(th @ e - (theta0 @ e + sgn * half)) < 1e-9
        for _ in range(50):                                # random admissible rows stay inside
            psi = P @ g.normal(size=H)
            psi *= r * g.uniform(0, 1) / np.linalg.norm(psi)
            th = theta0 + psi
            assert np.allclose(th @ N, a) and np.linalg.norm(th - theta_ref) <= rho + 1e-9
            assert theta0 @ e - half - 1e-9 <= th @ e <= theta0 @ e + half + 1e-9
            T = Theta + np.outer(l, th - l @ Theta) / (l @ l)
            assert np.allclose(T @ N, A) and np.allclose(l @ T, th)
        # nonemptiness: any admissible row is at distance at least |d0| from the reference
        th = theta0 + P @ g.normal(size=H)
        assert np.linalg.norm(th - theta_ref) >= np.linalg.norm(d0) - 1e-9
        done += 1
    # the example of the paper: an interior value of the interval is lost to the invertibility condition
    N = np.array([[1.0], [0.0]]); K0 = np.array([[0.0], [-2.0]]); a_, rho, e = 0.5, 1.0, np.array([0.3, 1.0])
    theta0 = np.array([a_, 0.0]); r = np.sqrt(rho ** 2 - a_ ** 2)
    assert abs(theta0 @ e - 0.15) < 1e-12 and abs(r - np.sqrt(0.75)) < 1e-12
    for sv in np.linspace(-r, r, 101):                 # all admissible rows are (0.5, s), |s| <= r
        th = np.array([a_, sv])
        assert abs(np.linalg.det(np.eye(2) + K0 @ th[None, :]) - (1 - 2 * sv)) < 1e-12
    th = np.array([a_, 0.5])                           # the only row with value 0.65
    assert abs(th @ e - 0.65) < 1e-12 and abs(np.linalg.det(np.eye(2) + K0 @ th[None, :])) < 1e-12
    print('example: interval 0.15 +- %.3f; the value 0.65 is attained only by a singular response' % r)
    print('seed', SEED)
    print('ALL OK (%d instances)' % done)


if __name__ == '__main__':
    main()
