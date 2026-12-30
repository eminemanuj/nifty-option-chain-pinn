"""Tables and figures of the paper.  python make_outputs.py ERRORFILE TRADINGFILE NETDIR OUTDIR"""
import os, pickle, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze as A, pinn_vol as p, trading_tests as Q

try:                                   # Claude Science's layout checks; the figure is the same without them
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    check_figure = lambda *a, **k: None
errf, trf, nets, out = sys.argv[1:5]
E = pickle.load(open(errf, "rb")); res, approx = E["res"], E["approx"]
R = pickle.load(open(trf, "rb"))
NAME = {"plain": "Standard PINN", "lift": "Built-in function, unscaled", "scaled": "Proposed", "g": r"$g$ alone, no network"}
COL = {"plain": "#0072B2", "lift": "#CC79A7", "scaled": "#D55E00", "g": "#6B6B6B"}
MK = {"plain": ("s", "--"), "lift": ("^", "-."), "scaled": ("o", "-"), "g": ("x", ":")}
W = {k: np.array([v["err"].max((1, 2)) for (q, s), v in res.items() if q == k]) for k in NAME}       # worst over 16 vol-skew cases: seed x expiry x quantity
HEAD = ["6 hours", "1 day", "7 days", "30 days", "90 days"]


def fmt(v, n):
    return f"$<${10.0**-n:.{n}f}" if v < 0.5 * 10.0**-n else f"{v:.{n}f}"


L = [r"\begin{tabular}{lrrrrr}", r"\toprule", " & ".join(["Time to expiry"] + HEAD) + r" \\"]
for m, ti in enumerate(["price error (index points)", "delta error", r"gamma error (\% of peak)", r"vega error (\% of peak)"]):
    L += [r"\midrule", r"\multicolumn{6}{l}{\emph{Largest " + ti + r"}} \\"]
    for k in ("plain", "lift", "g", "scaled"):
        v = np.median(W[k][:, :, m], 0)
        L.append(NAME[k] + " & " + " & ".join(fmt(q, 4 if m == 1 else (3 if q < 0.1 else 2 if q < 10 else 1)) for q in v) + r" \\")
    if m == 0:
        L.append("Hagan--Woodward formula & " + " & ".join(fmt(q, 3 if q < 0.1 else 2) for q in approx.max((1, 2))) + r" \\")
open(f"{out}/tab_errors.tex", "w").write("\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n")

L = [r"\begin{tabular}{lrrrr}", r"\toprule", r" & \multicolumn{2}{c}{7 days, $\beta=-1$} & \multicolumn{2}{c}{30 days, $\beta=-2$} \\", r"Hedge & Std.\ dev. & 5th pct. & Std.\ dev. & 5th pct. \\", r"\midrule"]
for k, nm in (("none", "No hedge"), ("bs", "Black--Scholes delta, flat volatility"), ("net", "Network delta"), ("exact", "Exact delta")):
    L.append(nm + " & " + " & ".join(f"{h['stats'][k][j]:,.0f}".replace("-", "$-$").replace(",", "{,}") for h in R["hedge"] for j in (1, 2)) + r" \\")
open(f"{out}/tab_hedge.tex", "w").write("\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n")

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif", "mathtext.fontset": "cm", "legend.frameon": False})


def net(k, s=0):
    return A.load(f"{nets}/{k}_{s}.pt")[2]


def save(fig, name):
    fig.savefig(f"{out}/{name}.png", dpi=300); fig.savefig(f"{out}/{name}.pdf"); check_figure(fig, f"{out}/{name}.png", final_width_in=6.3, min_pt=6.5, pictures=False); plt.close(fig)


# ---- figure 1: one day before expiry, India VIX volatility, skew beta = -1
tau, sg, be = 1 / 365, 0.13, -1.0
x = np.linspace(-3, 3, 161) * sg * tau**0.5; S = np.exp(x)
G, *F = p.fd(tau, sg, be, nx=3000, nt=400)
ex = [np.interp(x, np.log(G), f) for f in F]
sc = [25400, 1, 1 / 25400]
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.6))
for m, ti in enumerate(["Price (index points)", "Delta", "Gamma (per point)"]):
    ax[m].plot(25400 * S, sc[m] * ex[m], color="0.7", lw=4, label="Exact")
    for k in ("plain", "scaled"):
        ax[m].plot(25400 * S, sc[m] * p.quote(net(k), S, tau, sg, be, k)[m], color=COL[k], ls=MK[k][1], lw=1.3, label=NAME[k])
    ax[m].set_title(ti, loc="left"); ax[m].set_xlabel("Nifty level"); ax[m].xaxis.set_major_locator(plt.MaxNLocator(3)); ax[m].margins(0.04)
fig.legend(*ax[0].get_legend_handles_labels(), ncol=3, loc="lower center"); fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, "fig_profiles")

# ---- figure 2: errors against expiry
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9)); X = np.array(A.DAYS)
for a, m, ti in ((ax[0], 0, "Largest price error (index points)"), (ax[1], 2, "Largest gamma error (% of peak)")):
    for k in NAME:
        a.fill_between(X, W[k][:, :, m].min(0), W[k][:, :, m].max(0), color=COL[k], alpha=0.18, lw=0)
        a.plot(X, np.median(W[k][:, :, m], 0), color=COL[k], marker=MK[k][0], ls=MK[k][1], ms=4, lw=1.3, label=NAME[k])
    if m == 0:
        a.axhline(Q.TICK, color="0.3", lw=0.7, zorder=0); a.text(X[-1], Q.TICK * 0.85, "one tick, 0.05", ha="right", va="top", fontsize=7.5)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(X, ["6 h", "1 d", "7 d", "30 d", "90 d"]); a.minorticks_off(); a.set_xlabel("Time to expiry"); a.set_title(ti, loc="left"); a.margins(0.05)
fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, loc="lower center", columnspacing=1.2, handlelength=2.6); fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "fig_errors")

# ---- figure 3: trading uses
rng = np.random.default_rng(7); n = net("scaled"); tau = 30 / 365; s, b = 0.13, -1.0
K = Q.chain(tau, s)[::3]; call = Q.true_call(K, tau, s, b); true = Q.to_quote(call, K, tau); w = 0.01 * true + Q.TICK
c = np.round(true * (1 + 0.01 * rng.standard_normal(len(K))) / Q.TICK) * Q.TICK; a = Q.fit(n, K, tau, c, w)
fig, ax = plt.subplots(1, 3, figsize=(6.3, 3.1))
iv = lambda q: 100 * p.iv((q + (K < Q.S0) * (Q.S0 - K * np.exp(-p.R * tau))) / K, Q.S0 / K, tau)
ax[0].plot(K, iv(true), color="0.7", lw=4, label="True"); ax[0].plot(K[K < Q.S0], iv(c)[K < Q.S0], "kv", ms=3, mfc="none", label="Put quotes"); ax[0].plot(K[K >= Q.S0], iv(c)[K >= Q.S0], "k^", ms=3, label="Call quotes")
ax[0].plot(K, iv(p.quote(n, Q.S0, tau, Q.sigK(K, *a), a[1], K=K, put=K < Q.S0)[0]), color=COL["scaled"], lw=1.3, label="Network fit")
ax[0].set_title("Implied volatility (%)", loc="left"); ax[0].set_xlabel("Strike"); ax[0].legend(handlelength=1.3, loc="upper center", ncol=2, columnspacing=0.8, bbox_to_anchor=(0.5, -0.27)); ax[0].xaxis.set_major_locator(plt.MaxNLocator(3)); ax[0].margins(0.04)
q = R["smile"]
for d, mk, cc in ((7, "o", "#56B4E9"), (30, "s", "#009E73"), (90, "^", "#D55E00")):
    k = q[:, 0] == d; ax[1].plot(q[k, 3], q[k, 5], mk, ms=3.5, color=cc, label=f"{d} days")
ax[1].plot([-2, 1], [-2, 1], color="0.5", lw=0.7, zorder=0); ax[1].set_title(r"Skew $\beta$ read from a chain", loc="left"); ax[1].set_xlabel(r"True $\beta$"); ax[1].legend(handlelength=1, loc="upper center", ncol=2, columnspacing=0.8, bbox_to_anchor=(0.5, -0.27))
ax[1].set_ylabel(r"Fitted $\beta$")
H = R["hedge"][0]["pnl"]; B = np.linspace(-60, 40, 51)
for k, cc, ls, nm in (("none", "#6B6B6B", ":", "No hedge"), ("net", COL["scaled"], "-", "Network delta")):
    ax[2].hist(np.clip(H[k] / 1000, -60, 40), B, histtype="step", color=cc, ls=ls, lw=1.4, density=True, label=nm)
ax[2].set_title("Straddle result", loc="left"); ax[2].set_xlabel("Rs. thousand"); ax[2].set_yticks([]); ax[2].set_ylabel("Share of paths"); ax[2].legend(handlelength=1.5, loc="upper center", bbox_to_anchor=(0.5, -0.27))
fig.tight_layout(); save(fig, "fig_trading")
print("median over seeds of the worst error, by expiry:"); np.set_printoptions(precision=4, suppress=True, linewidth=150)
for k in NAME:
    print(k, len(W[k]), "\n", np.median(W[k], 0).T, "\n max over seeds\n", W[k].max(0).T, "\n loss", ["%.1e" % v["loss"] for (q, s), v in res.items() if q == k and "loss" in v], "min", [round(v["secs"] / 60, 1) for (q, s), v in res.items() if q == k and "secs" in v])
