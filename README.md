# Volatility Surface: SPX and NIFTY

> **Independent personal project.** Built on my own initiative as a student. It was not commissioned by, done for, affiliated with or endorsed by any company or organisation named here. Market data is from public sources.

**Status:** Stage 1 of 4 (data, cleaning, implied vols). Next: SVI fit and no-arbitrage checks, Heston calibration, hedging experiment.

![SPX smiles](figures/spx_smiles.png)

## Results (one snapshot)
| About 30 days to expiry | SPX (2026-12-24, before the US open) | NIFTY (2026-12-23, close) |
|---|---|---|
| Clean implied vols, all expiries | 9,868 from 20,515 rows | 582 from 1,828 rows |
| At-the-money vol | 12.0% | 12.3% |
| 25-delta skew (put vol minus call vol) | 4.2 points | 1.2 points |

- **Check:** the VIX rebuilt from this chain is 15.41; the published value about 15 minutes earlier was 15.46.
- SPX at-the-money vol rises from 6.9% at 4 days to 18.0% at 722 days.
- One day of data from different days and price types, so the SPX/NIFTY skew gap is not a general finding.

**[Study report (PDF)](report/Volatility_Surface_Report.pdf)**: how every step works, with a worked example.

![SPX surface](figures/spx_surface.png)

*Raw market quotes, unsmoothed. The small spikes are outlier quotes; the arbitrage-free fit is Stage 2.*

## Stage 1 method
1. **Data.** SPX bid/ask chain from Yahoo Finance; NIFTY closing prices from the NSE F&O archive.
2. **Filters.** Drop zero bids, crossed quotes, spreads over 50% of mid, options within 2 days of expiry, and (NIFTY) options with under 10 contracts traded. Every removed row is counted.
3. **Forward.** From put-call parity with a robust fit. The discount rate also comes from parity where spreads are tight enough to pin it down to 0.25%, otherwise from the 13-week T-bill.
4. **Implied vol.** Newton's method inside a bracket, on out-of-the-money options only. Tested against Jäckel's "Let's Be Rational".
5. **Independent check.** The VIX is rebuilt from the same chain and compared with the published value.

## Limits
- Yahoo gives only the current SPX chain, so history builds up one snapshot a day.
- NIFTY uses last-traded prices, which are not simultaneous, so its smile is noisier. Its discount rate is an assumed 5.5%.
- Time is measured in calendar days, so vols for expiries just after a holiday look low.

## Run
```
pip install -r requirements.txt
python run_snapshot.py
python run_stage1.py
python -m pytest -q
```
To reproduce the numbers above from the saved data:
```
python run_stage1.py --spx-day 2026-12-24 --nifty-day 2026-12-23
```
Without dates it uses the latest saved days. A scheduled job saves a new SPX snapshot on each US trading day. NSE refuses requests from GitHub servers, so NIFTY days are added by running `run_snapshot.py` locally (it fetches any missing recent days).

Educational research only, not investment advice. Market data belongs to its providers and is included only so the results can be reproduced.
