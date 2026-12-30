"""What a trader can do with the trained network, tested on simulated markets whose true answer is known.
python trading_tests.py NETFILE OUTFILE       (no real market prices are used anywhere)"""
import os, pickle, sys, time
from multiprocessing import get_context
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from scipy.optimize import least_squares
import pinn_vol as p

torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
S0, STEP, TICK, LOT = 25400.0, 50.0, 0.05, 65


def true_call(K, tau, sig0, beta, S=S0, nx=3000, nt=300):
    """Exact-model call prices (points) for a list of strikes. Each strike has its own scaled volatility."""
    vK = sig0 * (np.asarray(K) / S0) ** (beta - 1)
    if beta == 1:
        return p.bs(S, tau, sig0, K)[0]
    # one solve in units of S0: strikes become shifts, so solve per strike on a coarse set and interpolate the volatility
    ks = np.linspace(min(K), max(K), 13); v = []
    for k in ks:
        G, u, *_ = p.fd(tau, sig0 * (k / S0) ** (beta - 1), beta, nx=nx, nt=nt)
        v.append(p.iv(np.interp(np.log(S / k), np.log(G), u), S / k, tau))
    return p.bs(S, tau, np.polyval(np.polyfit(ks / S0 - 1, v, 6), np.asarray(K) / S0 - 1), K)[0]


def to_quote(c, K, tau):
    """Out-of-the-money side of the chain: the put for strikes below the index, the call above."""
    return np.where(K < S0, c - S0 + K * np.exp(-p.R * tau), c)


def chain(tau, sig0):
    w = min(2 * sig0 * tau**0.5, 0.12)
    return np.arange(np.ceil(S0 * (1 - w) / STEP), np.floor(S0 * (1 + w) / STEP) + 1) * STEP


def sigK(K, sig0, beta):
    return sig0 * (K / S0) ** (beta - 1)


def implied_vol_test(net, rng, n=400):
    """Black-Scholes volatility from one quote rounded to the 0.05 tick: Newton steps with the network's own price and vega."""
    rows = []
    for d in (1, 7, 30, 90):
        s = rng.uniform(0.10, 0.30, n); tau = d / 365; K = S0 * np.exp(rng.uniform(-1, 1, n) * s * tau**0.5)
        put = K < S0; D = S0 - K * np.exp(-p.R * tau)                    # put = call - D
        c = np.round((p.bs(S0, tau, s, K)[0] - put * D) / TICK) * TICK
        v = np.full(n, 0.18); t0 = time.perf_counter()
        for _ in range(12):
            q = p.quote(net, S0, tau, v, 1.0, K=K, put=put); v = np.clip(v - (q[0] - c) / np.maximum(q[3], 1e-9), p.SMIN, p.SMAX)
        t = time.perf_counter() - t0
        ex = p.iv((c + put * D) / K, S0 / K, tau)
        rows.append((d, 100 * np.median(abs(v - s)), 100 * np.max(abs(v - s)), 100 * np.median(abs(ex - s)), 100 * np.max(abs(ex - s)), 1e3 * t))
    return rows


def fit(net, K, tau, c, w):
    """Volatility at the money and skew from a whole option chain. w = quote noise used as weight."""
    def f(a):
        return (p.quote(net, S0, tau, sigK(K, a[0], a[1]), a[1], K=K, put=K < S0)[0] - c) / w
    return least_squares(f, [0.18, 0.0], bounds=([0.09, p.BMIN], [0.32, p.BMAX]), x_scale=[0.05, 1.0]).x


def smile_test(net, rng, n=60, noise=0.01):
    """Simulated chains: quotes carry a random error of 1% of price plus tick rounding."""
    out = []
    for i in range(n):
        d = (7, 30, 90)[i % 3]; tau = d / 365; s, b = rng.uniform(0.11, 0.25), rng.uniform(-1.5, 0.8)
        K = chain(tau, s); true = to_quote(true_call(K, tau, s, b), K, tau); w = noise * true + TICK
        c = np.round((true * (1 + noise * rng.standard_normal(len(K)))) / TICK) * TICK
        t0 = time.perf_counter(); a = fit(net, K, tau, c, w); t = time.perf_counter() - t0
        a0 = fit(net, K, tau, true, w)
        m = p.quote(net, S0, tau, sigK(K, *a), a[1], K=K, put=K < S0)[0]; flat = least_squares(lambda q: (to_quote(p.bs(S0, tau, q[0], K)[0], K, tau) - c) / w, [0.18]).x[0]
        out.append((d, len(K), s, b, a[0], a[1], a0[0], a0[1], t, np.abs(m - true).max(), np.abs(to_quote(p.bs(S0, tau, flat, K)[0], K, tau) - true).max()))
    return np.array(out)


def odd_quote_test(net, rng, n=200, noise=0.01, shifts=(0.25, 0.5, 1.0, 2.0)):
    """Shift one quote of a 30-day chain by some volatility points. Is it the largest gap from the fitted model?"""
    tau = 30 / 365; s, b = 0.13, -1.0; K = chain(tau, s); call = true_call(K, tau, s, b); v0 = p.iv(call / K, S0 / K, tau); true = to_quote(call, K, tau); w = noise * true + TICK
    res = {}
    for sh in shifts:
        hit = 0
        for _ in range(n):
            c = true * (1 + noise * rng.standard_normal(len(K))); j = rng.integers(len(K)); c[j] += p.bs(S0, tau, v0[j] + sh / 100, K[j])[0] - call[j]
            c = np.round(c / TICK) * TICK
            f = lambda a: (p.quote(net, S0, tau, sigK(K, a[0], a[1]), a[1], K=K, put=K < S0)[0] - c) / w
            a = least_squares(f, [0.15, 0.0], bounds=([0.09, p.BMIN], [0.32, p.BMAX]), x_scale=[0.05, 1.0], loss="soft_l1", ftol=1e-6).x
            hit += np.argmax(abs(f(a))) == j
        res[sh] = hit / n
    return len(K), res


def hedge_test(net, rng, days=7, per_day=4, sig0=0.13, beta=-1.0, paths=4000, sub=20, mu=0.10):
    """Sell an at-the-money straddle (one call lot and one put lot), hedge with the index four times a day until expiry. Rupees."""
    N = days * per_day; tau0 = days / 365; dt = tau0 / N; h = dt / sub
    S = np.ones(paths); K = 1.0
    G, u, *_ = p.fd(tau0, sig0, beta); call = np.interp(0, np.log(G), u); flat = p.iv(np.array([call]), 1.0, tau0)[0]; prem = 2 * call - 1 + np.exp(-p.R * tau0)
    names = ["none", "bs", "net", "exact"]; cash = {k: np.full(paths, prem) for k in names}; pos = {k: np.zeros(paths) for k in names}
    gap = 0.0
    for i in range(N):
        tau = tau0 - i * dt
        G, _, D, _ = p.fd(tau, sig0, beta, nx=1500, nt=150)
        x = np.clip(np.log(S), -0.45, 0.45)
        de = dict(none=0 * S, bs=2 * p.bs(S, tau, flat)[1] - 1, net=sum(p.quote(net, S, tau, sig0, beta, put=q)[1] for q in (False, True)), exact=2 * np.interp(x, np.log(G), D) - 1)
        near = np.abs(x) < 3 * sig0 * tau**0.5; gap = max(gap, np.abs(de["net"] - de["exact"])[near].max())
        for k in names:
            cash[k] = (cash[k] - (de[k] - pos[k]) * S) * np.exp(p.R * dt); pos[k] = de[k]
        for _ in range(sub):
            S = S * np.exp((mu - 0.5 * (sig0 * S ** (beta - 1)) ** 2) * h + sig0 * S ** (beta - 1) * np.sqrt(h) * rng.standard_normal(paths))
    pnl = {k: (cash[k] + pos[k] * S - np.abs(S - K)) * S0 * LOT for k in names}
    return dict(prem=prem * S0, flat=flat, gap=gap, stats={k: (v.mean(), v.std(), np.percentile(v, 5)) for k, v in pnl.items()}, pnl=pnl)


def speed_test(net, rng, n=10000):
    a = rng.uniform(0.9, 1.1, n), rng.uniform(1, 90, n) / 365, rng.uniform(0.1, 0.3, n), rng.uniform(-2, 0.9, n)
    f = lambda g: min((lambda t0: (g(), time.perf_counter() - t0)[1])(time.perf_counter()) for _ in range(5))
    torch.set_num_threads(1)
    return dict(net=f(lambda: p.quote(net, *a)), formula=f(lambda: p.cev(*a)), black_scholes=f(lambda: p.bs(*a[:3])), fd_one=f(lambda: p.fd(30 / 365, 0.13, -1.0)))


def job(k):
    """One test in its own process, each with its own random numbers."""
    torch.set_num_threads(1); net = p.Net(); net.load_state_dict(torch.load(sys.argv[1])["net"]); rng = np.random.default_rng([2027, k])
    return [implied_vol_test, smile_test, odd_quote_test, lambda n, r: hedge_test(n, r, days=7, beta=-1.0), lambda n, r: hedge_test(n, r, days=30, beta=-2.0)][k](net, rng)


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as pool:
        a = pool.map(job, range(5), chunksize=1)
    R = dict(iv=a[0], smile=a[1], odd=a[2], hedge=a[3:])
    print("implied vol: days, median/max error (vol points) network, exact inversion, ms"); print(np.round(R["iv"], 4)); q = R["smile"]
    for d in (7, 30, 90):
        k = q[:, 0] == d; print("smile", d, "strikes", q[k, 1].min(), q[k, 1].max(), "vol err med/max", np.median(100 * abs(q[k, 4] - q[k, 2])), (100 * abs(q[k, 4] - q[k, 2])).max(), "beta err med/max", np.median(abs(q[k, 5] - q[k, 3])), abs(q[k, 5] - q[k, 3]).max(),
                                "| no noise", (100 * abs(q[k, 6] - q[k, 2])).max(), abs(q[k, 7] - q[k, 3]).max(), "| sec", np.median(q[k, 8]), "| price gap from truth, network fit median/max, flat median", np.median(q[k, 9]), q[k, 9].max(), np.median(q[k, 10]))
    print("smile all: vol err med/max", np.median(100 * abs(q[:, 4] - q[:, 2])), 100 * abs(q[:, 4] - q[:, 2]).max(), "beta", np.median(abs(q[:, 5] - q[:, 3])), abs(q[:, 5] - q[:, 3]).max())
    print("odd quote found", R["odd"])
    for h in R["hedge"]:
        print("hedge premium", h["prem"], "flat vol", h["flat"], "largest delta gap", h["gap"], {k: np.round(v).tolist() for k, v in h["stats"].items()})
    net = p.Net(); net.load_state_dict(torch.load(sys.argv[1])["net"])
    R["speed"] = speed_test(net, np.random.default_rng(2027)); print("seconds for 10,000 contracts", R["speed"])
    pickle.dump(R, open(sys.argv[2], "wb"))
