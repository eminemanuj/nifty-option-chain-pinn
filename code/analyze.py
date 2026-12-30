"""Errors of every trained network against the exact answer.  python analyze.py NETDIR OUTFILE"""
import glob, os, pickle, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import pinn_vol as p

torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
DAYS = [0.25, 1, 7, 30, 90]
SIGS = [0.10, 0.13, 0.20, 0.30]
BETAS = [1.0, 0.0, -1.0, -2.0]


def load(f):
    d = torch.load(f); n = p.Net(); n.load_state_dict(d["net"]); return d["kind"], d["seed"], n, d["loss"], d["secs"]


def approx(x, tau, sig, beta):
    """Hagan-Woodward (1999) approximation: a Black-Scholes volatility for the skewed model."""
    F = np.exp(x + p.R * tau); f = 0.5 * (F + 1); c = 1 - beta
    a = sig * np.sqrt((np.exp(2 * p.R * (beta - 1) * tau) - 1) / (2 * p.R * (beta - 1) * tau)) if beta != 1 else sig      # drift removed (time change)
    a = a * np.exp(-p.R * tau * (beta - 1)) if beta != 1 else a
    v = a * f ** (-c) * (1 + c * (2 + beta) / 24 * ((F - 1) / f) ** 2 + c * c / 24 * a * a * tau * f ** (-2 * c))
    return p.bs(np.exp(x), tau, v)[0]


def exact(x, tau, sig, beta):
    S = np.exp(x); return p.bs(S, tau, sig)[0] if beta == 1 else np.asarray(p.cev(S, tau, sig, beta))


def reference():
    """81 index levels within 3 standard deviations. Price and vega from the exact formulas, delta and gamma from fine finite differences."""
    out = {}
    for d in DAYS:
        for sg in SIGS:
            for be in BETAS:
                tau = d / 365; w = min(3 * sg * tau**0.5, 0.4); x = np.linspace(-w, w, 81); h = 1e-3 * sg
                S, _, *F = p.fd(tau, sg, be, nx=3000, nt=400); de, ga = [np.interp(x, np.log(S), q) for q in F]
                out[d, sg, be] = x, exact(x, tau, sg, be), de, ga, (exact(x, tau, sg + h, be) - exact(x, tau, sg - h, be)) / (2 * h)
    return out


def errors(ref, f):
    """price error (points, strike 25,400), delta, gamma (% of peak), vega (% of peak) for every test case"""
    E = []
    for (d, sg, be), (x, *r) in ref.items():
        q = f(x, d / 365, sg, be)
        E.append([25400 * np.abs(q[0] - r[0]).max(), np.abs(q[1] - r[1]).max(), 100 * np.abs(q[2] - r[2]).max() / r[2].max(), 100 * np.abs(q[3] - r[3]).max() / r[3].max()])
    return np.array(E).reshape(len(DAYS), len(SIGS), len(BETAS), 4)


if __name__ == "__main__":
    ref = reference(); res = {}
    res["g", 0] = dict(err=errors(ref, lambda x, t, s, b: p.quote(None, np.exp(x), t, s, b)))
    A = np.array([25400 * np.abs(approx(x, d / 365, sg, be) - r[0]).max() for (d, sg, be), (x, *r) in ref.items()]).reshape(len(DAYS), len(SIGS), len(BETAS))
    for f in sorted(glob.glob(sys.argv[1] + "/*.pt")):
        k, s, n, L, sec = load(f)
        res[k, s] = dict(err=errors(ref, lambda x, t, v, b: p.quote(n, np.exp(x), t, v, b, k)), loss=L, secs=sec)
    pickle.dump(dict(res=res, approx=A), open(sys.argv[2], "wb"))
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print("largest price error over all vols and skews, by expiry", DAYS); print("approx", A.max((1, 2)))
    for k in res:
        e = res[k]["err"]; print(k, res[k].get("loss"), res[k].get("secs"))
        print("  worst\n" + str(e.max((1, 2)).T)); print("  median\n" + str(np.median(e, (1, 2)).T))
