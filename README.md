# One Network for the Option Chain

Code and results for a paper on physics-informed neural networks (PINNs) for Nifty 50 index options, both calls and puts.

A PINN is a neural network trained to satisfy an equation instead of to fit data. Here the equation is the
option pricing equation (Black-Scholes, extended so that volatility can change with the index level).
**No market dataset is used.** Every result is checked against an exact answer or a simulated market.

One trained network gives price, delta, gamma and vega for any strike, expiries from one hour to 90 days,
volatility from 8% to 35%, and volatility skew `beta` from -2 (strong) to 1 (none, i.e. Black-Scholes).

## Price an option

```
pip install -r requirements.txt
python code/price_option.py --index 25400 --strike 25500 --days 3 --vol 13 --skew -1 --type call
python code/price_option.py --index 25400 --strike 25300 --days 3 --market-price 60 --type put
```

The second command finds the implied volatility from a market price. This is a research example, not trading advice.

## Files

| File | What it does |
|---|---|
| `code/pinn_vol.py` | The network, its training, exact formulas and a finite-difference solver |
| `code/price_option.py` | Prices one option, or finds its implied volatility |
| `code/run_training.py` | Trains the 11 networks of the paper (10 to 15 minutes each on one processor core) |
| `code/analyze.py` | Measures errors against the exact answers |
| `code/trading_tests.py` | Implied volatility, reading a chain, odd quotes, hedging a straddle, speed |
| `code/make_outputs.py` | Writes the tables and figures of the paper |
| `results/nets/` | The trained networks |
| `results/*.pkl` | Saved results of the two test scripts |
| `outputs/` | Tables and figures |

## Repeat the paper's results

```
python code/run_training.py 0 1 results/nets        # finished networks are skipped
python code/analyze.py results/nets results/errors.pkl
python code/trading_tests.py results/nets/scaled_0.pt results/trading.pkl
python code/make_outputs.py results/errors.pkl results/trading.pkl results/nets outputs
```

The trained networks are included, so the first line does nothing unless you give it an empty folder.
Times in the speed test depend on the computer.

## Settings

Index 25,400, interest 6%, lot 65, tick 0.05, no dividends or trading costs.
