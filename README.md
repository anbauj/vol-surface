# Volatility Surface: SPX and NIFTY

> **Independent personal project.** Built on my own initiative as a student. It was not commissioned by, done for, affiliated with or endorsed by any company or organisation named here. Market data is from public sources.

**Status:** Stages 1 and 2 of 4 done (implied vols; arbitrage-free surface). Next: Heston calibration, hedging experiment.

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

*Raw market quotes, unsmoothed. The small spikes are outlier quotes, removed in Stage 2.*

## Stage 2: arbitrage-free surface
![SVI fits](figures/stage2_svi_fits.png)

SPX, 50 expiries, 9,643 quotes, same snapshot:

| Model | Median error (vol points) | 95% of errors within | Expiries with butterfly arbitrage | Expiries with calendar arbitrage |
|---|---|---|---|---|
| SVI, no conditions | 0.11 | 0.85 | 48 | 45 |
| **SVI, arbitrage-free** | **0.19** | **0.91** | **0** | **0** |
| SSVI (3 shape parameters for all expiries) | 0.45 | 6.67 | 0 | 0 |

- Arbitrage is checked from 8% to 350% of the forward. Without conditions, all 48 butterfly failures are beyond the quoted strikes, but in 32 expiries the calendar failures are at strikes quoted in both expiries (up to 2.4 vol points).
- For scale, the median half bid-ask spread is 0.06 vol points, so no model here fits inside the spread everywhere.
- NIFTY (7 expiries, 493 prices) is also arbitrage-free after fitting, with a median error of 0.28. Its shortest expiry fits worst.

![Density](figures/stage2_density.png)

| Risk-neutral chance of a fall of more than | SPX, 29 days | Lognormal, same ATM vol | NIFTY, 33 days | Lognormal, same ATM vol |
|---|---|---|---|---|
| 5% | 7.8% | 7.1% | 9.2% | 8.3% |
| 10% | 2.0% | 0.12% | 1.6% | 0.21% |
| 15% | 0.85% | 0.0001% | 0.26% | 0.0005% |

These are probabilities built into option prices. They include what people pay for protection, so they are not forecasts.

**Method**
1. **Screen.** Drop prices too small to carry information (SPX under 0.25, NIFTY under 1) and stale quotes: any bid above the ask of an option that must be worth more. This removes 225 of 9,868 SPX vols.
2. **SVI per expiry** (Gatheral), with a robust loss weighted by the bid-ask spread.
3. **No butterfly arbitrage:** the implied probability density must not be negative. **No calendar arbitrage:** total variance must not fall as expiry gets longer. Expiries are fitted long to short, each kept below the later ones.
4. **SSVI** (Gatheral-Jacquier) as a simpler benchmark for the whole surface.
5. **Density** by Breeden-Litzenberger. Tests confirm that it sums to 1, averages to the forward and reprices options.

Charts: [calendar check](figures/stage2_calendar.png), [butterfly check](figures/stage2_butterfly.png), [fitted surface](figures/stage2_surface.png). The PDF report covers Stage 1 only.

## Stage 1 method
1. **Data.** SPX bid/ask chain from Yahoo Finance; NIFTY closing prices from the NSE F&O archive.
2. **Filters.** Drop zero bids, crossed quotes, spreads over 50% of mid, options within 2 days of expiry, and (NIFTY) options with under 10 contracts traded. Every removed row is counted.
3. **Forward.** From put-call parity with a robust fit. The discount rate also comes from parity where spreads are tight enough to pin it down to 0.25%, otherwise from the 13-week T-bill.
4. **Implied vol.** Newton's method inside a bracket, on out-of-the-money options only. Tested against Jäckel's "Let's Be Rational".
5. **Independent check.** The VIX is rebuilt from the same chain and compared with the published value.

## Limits
- Yahoo gives only the current SPX chain, so history builds up one snapshot a day.
- NIFTY uses last-traded prices, which are not simultaneous, so its smile is noisier. Its discount rate is an assumed 5.5%.
- Calendar arbitrage is compared at equal strike-to-forward ratios, which is exact only if dividends are proportional to the price.
- Far beyond the quoted strikes the surface is extrapolation: free of arbitrage, but not market information.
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
python run_stage2.py --spx-day 2026-12-24 --nifty-day 2026-12-23
```
Without dates it uses the latest saved days. A scheduled job saves a new SPX snapshot on each US trading day. NSE refuses requests from GitHub servers, so NIFTY days are added by running `run_snapshot.py` locally (it fetches any missing recent days).

Educational research only, not investment advice. Market data belongs to its providers and is included only so the results can be reproduced.
