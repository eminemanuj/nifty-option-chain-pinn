"""Price a Nifty option with the trained network, or find its implied volatility from a market price.
python price_option.py --index 25400 --strike 25500 --days 3 --vol 13 --skew -1 --type call
python price_option.py --index 25400 --strike 25300 --days 3 --market-price 60 --type put"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from scipy.optimize import brentq
import pinn_vol as p

a = argparse.ArgumentParser()
a.add_argument("--index", type=float, required=True); a.add_argument("--strike", type=float, required=True); a.add_argument("--days", type=float, required=True)
a.add_argument("--vol", type=float, help="volatility in percent when the index is at the strike"); a.add_argument("--market-price", type=float)
a.add_argument("--skew", type=float, default=1.0, help="beta: 1 = none, -2 = strong"); a.add_argument("--type", choices=["call", "put"], default="call")
a.add_argument("--net", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "nets", "scaled_0.pt"))
a = a.parse_args()
if (a.vol is None) == (a.market_price is None):
    sys.exit("Give either --vol or --market-price.")
torch.set_default_dtype(torch.float64); net = p.Net(); net.load_state_dict(torch.load(a.net)["net"]); tau = a.days / 365
if not (p.TMIN <= tau <= p.T * 1.0001 and p.BMIN <= a.skew <= p.BMAX):
    sys.exit("Outside the trained range: 1 hour to 90 days, skew -2 to 1.")
if a.vol is not None and not p.SMIN <= a.vol / 100 <= p.SMAX:
    sys.exit("Outside the trained range: volatility 8 to 35 percent.")


def q(v):
    return [float(np.ravel(z)[0]) for z in p.quote(net, a.index, tau, v, a.skew, K=a.strike, put=a.type == "put")]


if a.vol is None:
    f = lambda v: q(v)[0] - a.market_price
    if f(p.SMIN) * f(p.SMAX) > 0:
        sys.exit("No volatility between 8 and 35 percent gives this price.")
    v = brentq(f, p.SMIN, p.SMAX); print(f"Implied volatility: {100 * v:.2f}%")
else:
    v = a.vol / 100
c, d, g, ve = q(v)
print(f"Price {c:.2f}   Delta {d:.4f}   Gamma {g:.6f}   Vega per volatility point {ve / 100:.2f}")
if a.skew == 1:
    b = p.bs(a.index, tau, v, a.strike)[0]; print(f"Black-Scholes formula: {b - (a.type == 'put') * (a.index - a.strike * np.exp(-p.R * tau)):.2f}")
