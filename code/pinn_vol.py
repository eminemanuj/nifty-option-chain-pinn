"""One neural network that prices Nifty-style European calls for any strike, expiry, volatility and skew.

Model:   dS = r S dt + sigma_K (S/K)^(beta-1) S dW      (beta = 1: Black-Scholes, beta < 1: skew)
Scaled:  x = ln(S/K), tau = time to expiry in years, u = C/K, and
         u_tau = 0.5 v(x)^2 (u_xx - u_x) + r u_x - r u,   v(x) = sigma_K exp((beta-1) x),  u(x,0) = max(e^x-1,0).

KINDS   'plain'   u = N                       payoff and boundaries by penalties
        'lift'    u = g + (tau/T) N           g = normal-model (Bachelier) price
        'scaled'  u = g + s^2 exp(-z^2/4) N   proposed: the network works in the option's own scale
with s = sigma_K sqrt(tau), z = (e^x - e^(-r tau))/s.  No market prices are used in training.
"""
import math, time
import numpy as np
import torch
from scipy.linalg import solve_banded
from scipy.stats import norm, ncx2

R, T, TMIN = 0.06, 90 / 365, 1 / 24 / 365            # interest rate; expiries from 1 hour to 90 days
SMIN, SMAX, BMIN, BMAX, XMAX = 0.08, 0.35, -2.0, 1.0, 0.5
SQ2PI = math.sqrt(2 * math.pi)
KINDS = ["plain", "lift", "scaled"]


# ---------------------------------------------------------------- answers to check against
def bs(S, tau, sig, K=1.0, r=R):
    """Black-Scholes call: price, delta, gamma, vega."""
    s = sig * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * tau) / s
    return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d1 - s), norm.cdf(d1), norm.pdf(d1) / (S * s), S * norm.pdf(d1) * np.sqrt(tau)


def cev(S, tau, sig, beta, r=R):
    """Exact CEV call price for K = 1, beta < 1 (non-central chi-square formula, Schroder 1989)."""
    c1 = 1 - beta
    v = sig**2 / (2 * r * (beta - 1)) * (np.exp(2 * r * (beta - 1) * tau) - 1)
    a = np.exp(-r * tau * 2 * c1) / (c1**2 * v)
    c = S ** (2 * c1) / (c1**2 * v)
    return S * ncx2.sf(a, 1 / c1 + 2, c) - np.exp(-r * tau) * ncx2.cdf(c, 1 / c1, a)


def fd(tau, sig, beta, nx=2000, nt=300, wide=9.0):
    """Crank-Nicolson with four implicit half steps on a grid fitted to the expiry. Returns S, price, delta, gamma."""
    L = min(max(wide * sig * math.sqrt(tau), 0.01), 2.5)
    h = 2 * L / nx; low = 0                                   # with a skew, low index levels are very volatile: go further down
    if beta < 1 and wide * sig * math.sqrt(tau) > 0.5:
        low = int(max(4.5 - L, 0) / h)
    nx += low; x = -L - low * h + h * np.arange(nx + 1)
    u = np.maximum(np.exp(x) - 1, 0)
    s2 = (sig * np.exp((beta - 1) * x)) ** 2
    lo = 0.5 * s2 / h**2 - (R - 0.5 * s2) / (2 * h); up = 0.5 * s2 / h**2 + (R - 0.5 * s2) / (2 * h); di = -s2 / h**2 - R
    dt, t = tau / nt, 0.0
    for k, th in [(dt / 2, 1.0)] * 4 + [(dt, 0.5)] * (nt - 2):
        t += k
        b = u.copy()
        b[1:-1] += (1 - th) * k * (lo[1:-1] * u[:-2] + di[1:-1] * u[1:-1] + up[1:-1] * u[2:])
        b[0], b[-1] = 0.0, math.exp(L) - math.exp(-R * t)
        ab = np.zeros((3, nx + 1)); ab[1] = 1
        ab[1, 1:-1] = 1 - th * k * di[1:-1]; ab[0, 2:] = -th * k * up[1:-1]; ab[2, :-2] = -th * k * lo[1:-1]
        u = solve_banded((1, 1), ab, b)
    ux = np.gradient(u, h); uxx = np.zeros_like(u); uxx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2
    S = np.exp(x)
    return S, u, ux / S, (uxx - ux) / S**2


def iv(price, S, tau, K=1.0, r=R):
    """Black-Scholes implied volatility by bisection (arrays)."""
    lo, hi = np.full(np.shape(price), 1e-4), np.full(np.shape(price), 3.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi); up = bs(S, tau, mid, K, r)[0] < price
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- the network
class Net(torch.nn.Module):
    """Tanh network that carries value, d/dx, d2/dx2 and d/dtau forward together."""

    def __init__(self, width=50, depth=4):
        super().__init__()
        d = [4] + [width] * depth + [1]
        self.W, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        for i, o in zip(d[:-1], d[1:]):
            w = torch.empty(o, i); torch.nn.init.xavier_normal_(w)
            self.W.append(torch.nn.Parameter(w)); self.b.append(torch.nn.Parameter(torch.zeros(o)))

    def forward(self, a, ax, axx, at):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a, ax, axx, at = a @ W.T + b, ax @ W.T, axx @ W.T, at @ W.T
            if i < len(self.W) - 1:
                f = torch.tanh(a); f1 = 1 - f * f
                a, axx, ax, at = f, f1 * axx - 2 * f * f1 * ax * ax, f1 * ax, f1 * at
        return a[:, 0], ax[:, 0], axx[:, 0], at[:, 0]


def price(net, kind, x, tau, sig, beta):
    """u, u_x, u_xx, u_tau.  net=None gives the built-in function g alone."""
    O, I = torch.zeros_like(x), torch.ones_like(x)
    q = torch.sqrt(tau); s = sig * q; ex = torch.exp(x); D = torch.exp(-R * tau)
    m = ex - D; z = m / s
    zx = ex / s; zt = R * D / s - z / (2 * tau)
    qn, qs = math.sqrt(T), SMAX * math.sqrt(T)
    b_in = 2 * (beta - BMIN) / (BMAX - BMIN) - 1
    if kind == "scaled":
        a = torch.stack([z / 2, 2 * s / qs - 1, 2 * q / qn - 1, b_in], 1)
        ax = torch.stack([zx / 2, O, O, O], 1); axx = ax
        at = torch.stack([zt / 2, s / tau / qs, 1 / (q * qn), O], 1)
    else:
        a = torch.stack([x / 0.25, 2 * q / qn - 1, 2 * (sig - SMIN) / (SMAX - SMIN) - 1, b_in], 1)
        ax = torch.stack([I / 0.25, O, O, O], 1); axx = torch.zeros_like(a)
        at = torch.stack([O, 1 / (q * qn), O, O], 1)
    if net is not None:
        n, nx, nxx, nt = net(a, ax, axx, at)
        if kind == "plain":
            return n, nx, nxx, nt
    pdf, cdf = torch.exp(-0.5 * z * z) / SQ2PI, 0.5 * torch.erfc(-z / math.sqrt(2))
    g = m * cdf + s * pdf, cdf * ex, pdf / s * ex * ex + cdf * ex, cdf * R * D + pdf * sig / (2 * q)
    if net is None:
        return g
    if kind == "lift":
        w = tau / T
        return g[0] + w * n, g[1] + w * nx, g[2] + w * nxx, g[3] + w * nt + n / T
    P = s * s * torch.exp(-z * z / 4)
    Px = -P * z * zx / 2; Pxx = P * ((z * zx / 2) ** 2 - (zx * zx + z * zx) / 2); Pt = P / tau - P * z * zt / 2
    return g[0] + P * n, g[1] + P * nx + Px * n, g[2] + P * nxx + 2 * Px * nx + Pxx * n, g[3] + P * nt + Pt * n


def points(n):
    """Random contracts: half follow the option's own scale around the strike, half are spread evenly."""
    q = math.sqrt(TMIN) + (math.sqrt(T) - math.sqrt(TMIN)) * torch.rand(n)
    tau = q * q
    sig = SMIN + (SMAX - SMIN) * torch.rand(n); beta = BMIN + (BMAX - BMIN) * torch.rand(n)
    z = 12 * torch.rand(n) - 6
    z[: n // 2] = 1.7 * torch.randn(n // 2)
    y = (z * sig * q + torch.exp(-R * tau)).clamp(math.exp(-XMAX), math.exp(XMAX))
    return torch.log(y), tau, sig, beta


def residual(net, kind, p):
    x, tau, sig, beta = p
    u, ux, uxx, ut = price(net, kind, x, tau, sig, beta)
    v2 = (sig * torch.exp((beta - 1) * x)) ** 2
    return ut - 0.5 * v2 * (uxx - ux) - R * ux + R * u


def loss(net, kind, p, pb):
    r = residual(net, kind, p)
    if kind == "scaled":
        return ((r / p[2] ** 2) ** 2).mean()          # every expiry and volatility counts equally
    L = (r**2).mean()
    tau, sig, beta, x0 = pb
    xb = torch.full_like(tau, XMAX)
    L = L + 100 * ((price(net, kind, xb, tau, sig, beta)[0] - (math.exp(XMAX) - torch.exp(-R * tau))) ** 2).mean() + 100 * (price(net, kind, -xb, tau, sig, beta)[0] ** 2).mean()
    if kind == "plain":
        L = L + 100 * ((price(net, kind, x0, torch.full_like(tau, 1e-6), sig, beta)[0] - torch.relu(torch.exp(x0) - 1)) ** 2).mean()
    return L


def train(kind, seed=0, adam=10000, lbfgs=1500, n=2048, nb=256, log=False):
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    net = Net(); t0 = time.time()

    def draw():
        p = points(n); b = points(nb)
        return p, (b[1], b[2], b[3], XMAX * (2 * torch.rand(nb) - 1) * torch.rand(nb))

    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, 0.01 ** (1 / max(adam, 1)))
    for i in range(adam):
        opt.zero_grad(); L = loss(net, kind, *draw()); L.backward(); opt.step(); sch.step()
        if log and i % 1000 == 0:
            print(i, float(L), round(time.time() - t0, 1), flush=True)
    if lbfgs:
        ps = [points(2 * n), draw()[1]]
        o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, history_size=50, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            o2.zero_grad(); L = loss(net, kind, *ps); L.backward(); return L
        o2.step(closure)
    with torch.no_grad():
        final = float(loss(net, kind, *draw()))
    return net, final, time.time() - t0


# ---------------------------------------------------------------- using a trained network
def quote(net, S, tau, sig, beta, kind="scaled", K=1.0, put=False):
    """Price, delta, gamma, vega (per unit of volatility) for arrays of contracts.
    Puts come from put-call parity: put = call - S + K exp(-r tau). Gamma and vega are the same for both."""
    S, tau, sig, beta, K = np.broadcast_arrays(*[np.asarray(a, float) for a in (S, tau, sig, beta, K)])
    f = lambda a: torch.as_tensor(np.array(a).ravel(), dtype=torch.float64)
    x, t, v, b = f(np.log(S / K)), f(tau), f(sig).requires_grad_(True), f(beta)
    u, ux, uxx, _ = price(net, kind, x, t, v, b)
    vega = torch.autograd.grad(u.sum(), v)[0]
    M = np.exp(x.numpy()); sh = S.shape
    u, ux, uxx = (a.detach().numpy().copy() for a in (u, ux, uxx))
    pt = np.broadcast_to(put, sh).ravel(); u -= pt * (M - np.exp(-R * tau.ravel())); ux -= pt * M
    return (u * K.ravel()).reshape(sh), (ux / M).reshape(sh), ((uxx - ux) / M**2 / K.ravel()).reshape(sh), (vega.numpy() * K.ravel()).reshape(sh)
