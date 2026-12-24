# Volatility Surface: SPX and NIFTY

> **Independent personal project.** Built on my own initiative as a student. It was not commissioned by, done for, affiliated with or endorsed by any company or organisation named here. Market data is from public sources.

**Status:** all 4 stages done: implied vols, arbitrage-free surface, Heston calibration, hedging experiment.

**[Open the interactive page](https://anbauj.github.io/vol-surface/)**: turn the surface, fit Heston by hand or automatically, and set the costs of selling volatility.

[![Interactive page](docs/preview.png)](https://anbauj.github.io/vol-surface/)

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

**Study reports (PDF), with worked examples:** [Stage 1](report/Volatility_Surface_Report.pdf) (data and implied vols), [Stages 2 and 3](report/Volatility_Surface_Stage2_3_Report.pdf) (arbitrage-free surface and Heston), [Stage 4](report/Volatility_Surface_Stage4_Report.pdf) (selling and hedging volatility).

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

Charts: [calendar check](figures/stage2_calendar.png), [butterfly check](figures/stage2_butterfly.png), [fitted surface](figures/stage2_surface.png).
## Stage 3: can one model explain the surface?
![Heston against SPX](figures/stage3_heston_smiles.png)

Heston (1993) has five parameters for all expiries; SVI has five for each. Root-mean-square errors in vol points, on the same 8,534 SPX quotes:

| Expiries | Heston | Arbitrage-free SVI |
|---|---|---|
| Up to 30 days | 1.38 | 0.15 |
| Over 30 days | 0.94 | 0.29 |
| All 50 | 1.09 | 0.25 |

**Where it fails**
- **Short expiries:** its at-the-money vol is 2.6 points too low on average up to 30 days.
- **Skew over time:** the market's at-the-money skew fades like T^-0.31. Heston's does not follow a power law, and at 7 days it is -3.25 against -1.05 in the market. It stays too steep whichever range of strikes is used for the fit.
- **No single speed:** mean reversion κ is 4.2 when fitted to expiries over 180 days, and hits the limit of 25 when fitted to those up to 30 days.

![Where Heston fails](figures/stage3_where_heston_fails.png)

**Which parameters can be trusted**
- κ and the vol-of-vol σ offset each other: any κ from 8 to 16 fits within 0.07 vol points of the best.
- Over 45 days of NIFTY, θ typically changes 6% a day but κ changes 42%. Keeping the four "constants" from the day before costs little (error 0.91 against 0.78); keeping them from the first day costs more (1.08).

![NIFTY stability](figures/stage3_nifty_stability.png)

**Checks:** two published benchmark prices, the Carr-Madan FFT, a 200,000-path simulation (all 12 options within 1.6 standard errors), and recovery of known parameters.

## Stage 4: does selling volatility pay?
![Running total](figures/stage4_running_total.png)

Sell a one-month at-the-money straddle, hedge its delta with futures at every close, hold to expiry. Profits in % of the index per trade:

| | S&P 500 | NIFTY |
|---|---|---|
| Trades | 7,617 overlapping, 1996 to 2026 | 224 monthly, 2008 to 2026 |
| Option prices | worked back from Cboe's PutWrite index | NSE closing prices |
| Average, hedged daily (t-statistic) | 0.28% (4.0) | 0.44% (4.9) |
| After assumed costs | 0.23% | 0.32% |
| Standard deviation, unhedged to hedged | 2.92% to 1.27% | 4.00% to 1.35% |
| Worst trade | -12.1% | -6.3% |
| Average since 2020 (t-statistic) | 0.05% (0.3) | 0.37% (3.5) |

**The VIX is not an at-the-money price.** It averages all strikes, including dear crash puts. Pricing the straddle at the VIX shows 0.88% a trade; real put prices show 0.28%.

![VIX against real prices](figures/stage4_vix_is_not_atm.png)

**What challenges the result**
- The worst S&P 500 month cost 27 average months of profit, and the average since 2020 cannot be told apart from zero.
- NIFTY's profit falls to 0.21% if the hedge is one day late (0.09% after costs).
- A hedge adjusted for the smile, learned only from past trades, cut S&P 500 risk by 13% but cut the average profit by more.

**Checks:** simulated markets with known answers (hedging error against the Derman-Kamal formula), a test that no hedge uses a later price, and recovery of a known price from a synthetic PutWrite index.

## Stage 1 method
1. **Data.** SPX bid/ask chain from Yahoo Finance; NIFTY closing prices from the NSE F&O archive.
2. **Filters.** Drop zero bids, crossed quotes, spreads over 50% of mid, options within 2 days of expiry, and (NIFTY) options with under 10 contracts traded. Every removed row is counted.
3. **Forward.** From put-call parity with a robust fit. The discount rate also comes from parity where spreads are tight enough to pin it down to 0.25%, otherwise from the 13-week T-bill.
4. **Implied vol.** Newton's method inside a bracket, on out-of-the-money options only. Tested against Jäckel's "Let's Be Rational".
5. **Independent check.** The VIX is rebuilt from the same chain and compared with the published value.

## Limits
- Yahoo gives only the current SPX chain, so history builds up one snapshot a day.
- NIFTY uses last-traded prices, which are not simultaneous, so its smile is noisier. Its discount rate is an assumed 5.5%.
- Stages 1 to 3: the SPX results describe one pre-open snapshot in a quiet holiday week, not markets in general.
- Calendar arbitrage is compared at equal strike-to-forward ratios, which is exact only if dividends are proportional to the price.
- Far beyond the quoted strikes the surface is extrapolation: free of arbitrage, but not market information.
- Time is measured in calendar days, so vols for expiries just after a holiday look low.
- Stage 4: S&P 500 option prices are inferred, one ratio to the VIX per five-year block; trading costs are assumptions; margin and funding are ignored, so profits are not returns on capital.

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
python fetch_nifty_history.py --end 2026-12-23 --days 45
python run_stage3.py --spx-day 2026-12-24
python fetch_history.py --end 2026-12-24
python run_stage4.py --end 2026-12-24
python export_site.py --spx-day 2026-12-24 --nifty-day 2026-12-23 --end 2026-12-24
```
The last command writes `docs/data.js` for the interactive page. The page prices Heston in the browser; `tests/test_site.py` checks that JavaScript against the Python code.

Without dates it uses the latest saved days. A scheduled job saves a new SPX snapshot on each US trading day. NSE refuses requests from GitHub servers, so NIFTY days are added by running `run_snapshot.py` locally (it fetches any missing recent days).

Educational research only, not investment advice. Market data belongs to its providers and is included only so the results can be reproduced.
