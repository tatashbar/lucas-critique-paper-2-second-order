# A finite-horizon, perfect-foresight, nonlinear New Keynesian economy (Rotemberg price adjustment costs).
# It supplies the private-sector map  y = g(z):  nominal-rate path z = (i_0, ..., i_{T-1})  ->  outcomes
# y = (pi_0, ..., pi_{T-1}, x_0, ..., x_{T-1}),  pi_t = Pi_t - 1 (net inflation),  x_t = log(Y_t / Y*).
# From date T on the economy is in the zero-inflation steady state (terminal condition), so g is a function:
# given the rate path, outcomes follow by backward recursion.
#
# Equations for t = 0, ..., T-1 (log utility, linear technology, labour disutility N^(1+phi)/(1+phi)):
#   Euler:      1/C_t = beta * xi_t * (1 + i_t) / Pi_{t+1} * 1/C_{t+1}
#   Phillips:   (Pi_t - 1) Pi_t = beta (C_t/C_{t+1}) (Y_{t+1}/Y_t) (Pi_{t+1} - 1) Pi_{t+1}
#                                 + (eps/theta) (exp(u_t) C_t Y_t^phi - (eps - 1)/eps)
#   Resources:  C_t = Y_t (1 - (theta/2) (Pi_t - 1)^2)
# xi_t is a demand (discount-factor) shock and u_t a cost-push shock; both are fixed exogenous paths.
import numpy as np


class NK:
    def __init__(self, T=12, beta=0.99, eps=6.0, theta=60.0, phi=1.0, xi=None, u=None):
        self.T, self.beta, self.eps, self.theta, self.phi = T, beta, eps, theta, phi
        self.xi = np.ones(T) if xi is None else np.asarray(xi, float)
        self.u = np.zeros(T) if u is None else np.asarray(u, float)
        self.Ystar = ((eps - 1.0) / eps) ** (1.0 / (1.0 + phi))
        self.istar = 1.0 / beta - 1.0

    def g(self, z):
        T, beta, eps, theta, phi = self.T, self.beta, self.eps, self.theta, self.phi
        Cn, Pn, Yn = self.Ystar, 1.0, self.Ystar          # values at t+1, starting from the terminal steady state
        pi = np.empty(T)
        x = np.empty(T)
        for t in range(T - 1, -1, -1):
            C = Cn * Pn / (beta * self.xi[t] * (1.0 + z[t]))
            a = beta * (C / Cn) * Yn * (Pn - 1.0) * Pn
            mcbar = (eps - 1.0) / eps
            P = Pn if abs(Pn - 1.0) < 0.2 else 1.0
            for _ in range(100):
                den = 1.0 - 0.5 * theta * (P - 1.0) ** 2
                Y = C / den
                dY = C * theta * (P - 1.0) / den ** 2
                h = (P - 1.0) * P - a / Y - (eps / theta) * (np.exp(self.u[t]) * C * Y ** phi - mcbar)
                dh = 2.0 * P - 1.0 + a * dY / Y ** 2 - (eps / theta) * np.exp(self.u[t]) * C * phi * Y ** (phi - 1.0) * dY
                step = h / dh
                P -= step
                if abs(step) < 1e-15:
                    break
            den = 1.0 - 0.5 * theta * (P - 1.0) ** 2
            Y = C / den
            pi[t] = P - 1.0
            x[t] = np.log(Y / self.Ystar)
            Cn, Pn, Yn = C, P, Y
        return np.concatenate([pi, x])


def solve_rule(model, K, d, z_init, tol=1e-13, maxit=60):
    """Equilibrium under the rule z = K y + d: Newton on F(z) = z - K g(z) - d with a difference Jacobian."""
    z = np.array(z_init, float)
    H = len(z)
    for _ in range(maxit):
        F = z - K @ model.g(z) - d
        if np.max(np.abs(F)) < tol:
            return z
        Jm = np.empty((H, H))
        h = 1e-6
        for j in range(H):
            e = np.zeros(H); e[j] = h
            Jm[:, j] = ((z + e) - K @ model.g(z + e) - (z - e) + K @ model.g(z - e)) / (2 * h)
        z = z - np.linalg.solve(Jm, F)
    F = z - K @ model.g(z) - d
    if np.max(np.abs(F)) > 1e-10:
        raise RuntimeError('no convergence, residual %.2e' % np.max(np.abs(F)))
    return z
