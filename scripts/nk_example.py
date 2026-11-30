# Illustration in a nonlinear New Keynesian economy (nk_model.py): rule counterfactuals from policy-shock
# experiments, at first order (McKay-Wolf), at second order (this paper), and exactly.
# Everything the "researcher" uses comes from experiments: responses (Z(v), Y(v)) to vectors v of
# contemporaneous and anticipated shocks to the prevailing rule, in the presence of the same cost-push shock.
# Derivatives of the experiment map are taken by central differences with one Richardson step; the step is
# halved once to report the numerical accuracy of the derivative.  Floating point (numpy), not exact.
# Run:  python -X utf8 nk_example.py      (about two minutes).  Output: tables on screen and nk_example_output.txt
import numpy as np
from nk_model import NK, solve_rule

T = 12
PHI0 = 1.5
u = np.array([0.10 * 0.6 ** t for t in range(T)])          # cost-push shock, 10 percent on impact
model = NK(T=T, u=u)
SEL = np.hstack([np.eye(T), np.zeros((T, T))])             # selects inflation from y = (pi, x)
K0 = PHI0 * SEL
d0 = np.full(T, model.istar)
z0 = solve_rule(model, K0, d0, np.full(T, model.istar))
y0 = model.g(z0)
AMP = 1e-3                                                 # largest step of a difference quotient (rate units)

out = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


def experiment(v, Nmat=None):
    """Equilibrium under the prevailing rule with policy shocks N v added to it."""
    shock = v if Nmat is None else Nmat @ v
    z = solve_rule(model, K0, d0 + shock, z0)
    return z, model.g(z)


def jets(w, a=AMP, Nmat=None):
    """First and second directional derivatives of (Z, Y) at 0 in direction w: (DZ w, DY w, Q_Z(w), Q_Y(w))."""
    s = a / np.max(np.abs(w))

    def diffs(h):
        zp, yp = experiment(h * w, Nmat)
        zm, ym = experiment(-h * w, Nmat)
        return (zp - zm) / (2 * h), (yp - ym) / (2 * h), (zp + zm - 2 * z0) / h ** 2, (yp + ym - 2 * y0) / h ** 2
    a1 = diffs(s)
    a2 = diffs(2 * s)
    return tuple((4 * p - q) / 3 for p, q in zip(a1, a2))


def exact(K, d):
    z = solve_rule(model, K, d, z0)
    return z, model.g(z)


def fmt(x):
    return '%.3e' % x


def mx(a, b):
    return np.max(np.abs(a - b))


np.set_printoptions(precision=3, suppress=True, linewidth=170)
P('Baseline: cost-push shock 10 percent (decay 0.6), rule i = i* + 1.5 pi, horizon T = 12 quarters')
P('  inflation, annualised percent :', np.round(400 * y0[:T], 2))
P('  output gap, percent           :', np.round(100 * y0[T:], 2))
P('  policy rate, annualised pct   :', np.round(400 * z0, 2))

# ---------------------------------------------------------------- responses to the T single shocks
A = np.empty((2 * T, T)); B = np.empty((T, T))
QYe = np.empty((2 * T, T)); QZe = np.empty((T, T))         # single-shock second-order responses
for j in range(T):
    e = np.zeros(T); e[j] = 1.0
    dz, dy, qz, qy = jets(e)
    A[:, j] = dy; B[:, j] = dz; QYe[:, j] = qy; QZe[:, j] = qz
Nmat = B - K0 @ A
P('\nCheck N = B - K0 A = identity (shocks enter the rule one for one): max deviation', fmt(mx(Nmat, np.eye(T))))

# ================================================================= Reform A: phi_pi = 1.5 + lam
P('\n=== Reform A: the inflation coefficient becomes 1.5 + lam (all dates) ===')
K1 = SEL
r1 = K1 @ y0                                    # = baseline inflation path
w = np.linalg.solve(Nmat, r1)
_, _, QZ, QY = jets(w)
_, _, QZh, QYh = jets(w, AMP / 2)
P('accuracy of the second-order composite response Q_Y(w): relative change when the step is halved',
  fmt(mx(QY, QYh) / np.max(np.abs(QY))))
Qrho = QZ - K0 @ QY
P('second derivative of the rule residual, Q_rho(w) (should be 0 up to rounding):', fmt(np.max(np.abs(Qrho))))
r2 = 2 * K1 @ (A @ w)
w2 = np.linalg.solve(Nmat, r2 - Qrho)
yp1 = A @ w                                     # y'(0)
yp2 = QY + A @ w2                               # y''(0)
Theta = A @ np.linalg.inv(Nmat)
rho = np.max(np.abs(np.linalg.eigvals(K1 @ Theta)))
P('radius of convergence of the expansion in lam for the LINEARISED economy, 1 / rho(K1 Theta): %.3f' % (1.0 / rho))
P('  (for affine g the counterfactual is a rational function of lam; its Taylor series in lam diverges beyond this radius)')
P('  spectral norm |K1 Theta| = %.3f: the n-th Taylor term is bounded by (lam |K1 Theta|)^n, which decays only for lam below %.3f' % (np.linalg.norm(K1 @ Theta, 2), 1.0 / np.linalg.norm(K1 @ Theta, 2)))


def direct(Kstar, dstar):
    """Approximations for a target rule z = Kstar y + dstar along the path z = Kstar y + dstar + (1-s) b0,
    b0 = rule violation of the baseline outcome.  First order at s = 1 is the McKay-Wolf counterfactual;
    second order adds the composite second-order response; 'own' drops the cross terms between shocks."""
    Nst = B - Kstar @ A
    b0 = z0 - Kstar @ y0 - dstar
    ww = np.linalg.solve(Nst, -b0)
    _, _, qz, qy = jets(ww)
    ww2 = np.linalg.solve(Nst, -(qz - Kstar @ qy))
    first = y0 + A @ ww
    second = y0 + A @ (ww + 0.5 * ww2) + 0.5 * qy
    qy_o = QYe @ ww ** 2
    qz_o = QZe @ ww ** 2
    ww2o = np.linalg.solve(Nst, -(qz_o - Kstar @ qy_o))
    second_own = y0 + A @ (ww + 0.5 * ww2o) + 0.5 * qy_o
    return first, second, second_own, 0.5 * np.max(np.abs(qy + A @ ww2))


def reformA(lam_):
    _, ye = exact(K0 + lam_ * K1, d0)
    f, s2, s2o, pred = direct(K0 + lam_ * K1, d0)
    t1 = y0 + lam_ * yp1
    t2 = t1 + 0.5 * lam_ ** 2 * yp2
    return dict(ye=ye, f=f, s2=s2, s2o=s2o, t1=t1, t2=t2, pred=pred)


P('\n Max error of the inflation and output paths (decimal units) against the exact counterfactual.')
P(' "Taylor" = expansion in the size lam of the coefficient change; "direct" = expansion along the path that')
P(' removes the rule violation of the baseline outcome (its first-order term is the McKay-Wolf counterfactual).')
P(' "predicted" = half the size of the identified second-order term: the data-based estimate of the error of direct 1st.')
P('  lam  phi_pi | Taylor 1st   Taylor 2nd  | direct 1st (MW)  predicted   direct 2nd   direct 2nd, no cross terms | exact change')
for lam_ in (-0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0):
    r = reformA(lam_)
    ye = r['ye']
    P(' %5.2f  %5.2f | %s    %s   | %s        %s   %s    %s                 | %s' % (
        lam_, PHI0 + lam_, fmt(mx(ye, r['t1'])), fmt(mx(ye, r['t2'])), fmt(mx(ye, r['f'])), fmt(r['pred']), fmt(mx(ye, r['s2'])),
        fmt(mx(ye, r['s2o'])), fmt(mx(ye, y0))))
P('\n convergence orders (error ratio when lam is halved; 4 = second-order error, 8 = third-order error):')
prev = None
for lam_ in (0.8, 0.4, 0.2, 0.1):
    r = reformA(lam_)
    ye = r['ye']
    e = [mx(ye, r[kk]) for kk in ('t1', 't2', 'f', 's2', 's2o')]
    if prev:
        P('  lam %.2f: Taylor 1st %.2f, Taylor 2nd %.2f, direct 1st %.2f, direct 2nd %.2f, direct 2nd without cross terms %.2f' % (
            lam_, prev[0] / e[0], prev[1] / e[1], prev[2] / e[2], prev[3] / e[3], prev[4] / e[4]))
    prev = e
for lam_ in (2.0, 4.0):
    r = reformA(lam_)
    for name, fn in (('impact inflation, annualised pct', lambda y: 400 * y[0]),
                     ('cumulative output gap, pct-quarters', lambda y: 100 * np.sum(y[T:]))):
        P('  %s at phi_pi = %.1f: baseline %.3f, exact %.3f, direct 1st (MW) %.3f, direct 2nd %.3f, no cross terms %.3f, Taylor 1st %.3f, Taylor 2nd %.3f' % (
            name, PHI0 + lam_, fn(y0), fn(r['ye']), fn(r['f']), fn(r['s2']), fn(r['s2o']), fn(r['t1']), fn(r['t2'])))

# ================================================================= Reform B: lower-for-longer
P('\n=== Reform B: the rule intercept is lowered by lam at all 12 dates (a credible low-rate promise) ===')
P(' (the feedback coefficient does not change, so "Taylor" and "direct" coincide)')
one = np.ones(T)
wB = np.linalg.solve(Nmat, -one)                # r1 = d' = -1 at all dates
_, ypB1, _, QYB = jets(wB)
QYB_own = QYe @ wB ** 2
P(' cut (annualised pct) | max error: first order (MW)   second order   second order, no cross terms | exact change (max)')
for cut in (0.5, 1.0, 2.0, 3.0):
    lam_ = cut / 400.0
    _, ye = exact(K0, d0 - lam_ * one)
    _, yc = experiment(lam_ * wB)               # the composite experiment itself (exact by counterfactual equivalence)
    P('   %4.1f               |            %s           %s      %s                   | %s   (composite experiment: %s)' % (
        cut, fmt(mx(ye, y0 + lam_ * ypB1)), fmt(mx(ye, y0 + lam_ * ypB1 + 0.5 * lam_ ** 2 * QYB)),
        fmt(mx(ye, y0 + lam_ * ypB1 + 0.5 * lam_ ** 2 * QYB_own)), fmt(mx(ye, y0)), fmt(mx(ye, yc))))
for cut in (2.0, 3.0):
    lam_ = cut / 400.0
    _, ye = exact(K0, d0 - lam_ * one)
    cum = lambda y: 100 * np.sum(y[T:])
    P('  cumulative output gap (pct-quarters), %.0f-point cut: baseline %.3f, exact %.3f, first order %.3f, second order %.3f, no cross terms %.3f' % (
        cut, cum(y0), cum(ye), cum(y0 + lam_ * ypB1), cum(y0 + lam_ * ypB1 + 0.5 * lam_ ** 2 * QYB),
        cum(y0 + lam_ * ypB1 + 0.5 * lam_ ** 2 * QYB_own)))
    P('  impact inflation (annualised pct), %.0f-point cut: baseline %.3f, exact %.3f, first order %.3f, second order %.3f, no cross terms %.3f' % (
        cut, 400 * y0[0], 400 * ye[0], 400 * (y0 + lam_ * ypB1)[0], 400 * (y0 + lam_ * ypB1 + 0.5 * lam_ ** 2 * QYB)[0],
        400 * (y0 + lam_ * ypB1 + 0.5 * lam_ ** 2 * QYB_own)[0]))

# ================================================================= Limited shocks: 3 shocks, horizons 0, 1, 2
P('\n=== Three shocks only (horizons 0, 1, 2).  Reform A with lam = 1 ===')
k = 3
N3 = np.zeros((T, k)); N3[0, 0] = N3[1, 1] = N3[2, 2] = 1.0
lam_ = 1.0
Kl = K0 + lam_ * K1
ze, ye = exact(Kl, d0)


def resid(v):
    z, y = experiment(v, N3)
    return z - Kl @ y - d0, y


v = np.zeros(k)
for _ in range(30):                              # Gauss-Newton on the rule violation (best approximation)
    r, _ = resid(v)
    Jv = np.empty((T, k))
    for j in range(k):
        e = np.zeros(k); e[j] = 1e-6
        Jv[:, j] = (resid(v + e)[0] - resid(v - e)[0]) / 2e-6
    step = np.linalg.lstsq(Jv, -r, rcond=None)[0]
    v = v + step
    if np.max(np.abs(step)) < 1e-12:
        break
r, yv = resid(v)
P(' best shock combination v =', v, ' rule violation |delta| =', fmt(np.linalg.norm(r)))
P(' actual error |y(lam) - Y(v)| =', fmt(np.linalg.norm(ye - yv)), '  ratio error / violation =', '%.3f' % (np.linalg.norm(ye - yv) / np.linalg.norm(r)))
G = np.empty((2 * T, T))
for j in range(T):
    e = np.zeros(T); e[j] = 1e-6
    G[:, j] = (model.g(ze + e) - model.g(ze - e)) / 2e-6
Th = G @ np.linalg.inv(np.eye(T) - Kl @ G)
P(' norm of Theta under the new rule at the counterfactual point (first-order size of error / violation): %.3f' % np.linalg.norm(Th, 2))
P(' identity check, error + Theta delta (should be second-order small):', fmt(np.linalg.norm((ye - yv) + Th @ r)))
proj = N3 @ np.linalg.lstsq(N3, r1, rcond=None)[0]
P(' share of the first-order wedge K\'y0 outside the span of the three shocks: %.3f' % (np.linalg.norm(r1 - proj) / np.linalg.norm(r1)))

with open('nk_example_output.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out) + '\n')
