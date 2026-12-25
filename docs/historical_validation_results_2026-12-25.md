# Historical validation results, 25 December 2026

The day-hour probability integral transform (PIT) improved independent-period
dewpoint distributions in 15 of 17 paired cities. It also increased errors in
daily minima and short-lag temperature persistence. The default hourly
dewpoint correction improved mean relative humidity (RH) distribution scores,
but increased near-saturation and high-dewpoint errors. The results support
retaining separate distribution and extreme-event criteria.

This archived experiment used protocol v1. The [current protocol](historical_validation.md) uses arm B. All fits and
radiation calibration used 1991–2010. Results below use the full climate
projection unless marked stationary. Each city has equal weight after
aggregation over three paired seeds. All table entries are errors against
observations, with lower values preferred. W₁ denotes Wasserstein distance.
Temperatures are in °C and RH errors in percentage points (pp).

## Day-hour PIT and regime fallback

A uses the parent version at `208d1dc`. B uses the PIT from `cbe9466` with
dewpoint normalization disabled. E includes the default correction from
`e12d041` with the calibration and leap-day fixes in the archived experiment.
Niamey failed the original regime acceptance criteria. The fallback fitted
one regime there and the other 17 sites used three regimes. The comparison
below excludes Niamey from every arm.

| Window | Arm | Hourly T W₁ | Hourly Td W₁ | RH W₁ | Daily minimum T W₁ | 1 h T ACF error | Midnight jump P99 error |
|---|---|---:|---:|---:|---:|---:|---:|
| 2011–2020 | A | 0.521 | 0.734 | 2.308 | 0.583 | 0.0116 | 0.416 |
| | B | 0.508 | 0.720 | 2.234 | 0.624 | 0.0147 | 0.487 |
| | E | 0.508 | 0.669 | 2.109 | 0.624 | 0.0147 | 0.487 |
| 2021–2024 | A | 0.627 | 0.807 | 2.515 | 0.724 | 0.0122 | 0.500 |
| | B | 0.612 | 0.734 | 2.467 | 0.774 | 0.0150 | 0.519 |
| | E | 0.612 | 0.729 | 2.368 | 0.774 | 0.0150 | 0.519 |

In 2021–2024 the PIT increased daily minimum T errors in 13/17 cities
and one-hour autocorrelation errors in 15/17. The autocorrelation uses
month-hour anomalies. The midnight statistic uses absolute temperature
changes from 23 to 00 local time.

The PIT reduced excursions above the seasonal training maximum plus 2 °C.
For T the 17-city totals for A, B and observations were 100, 25 and 19 h
in development and 37, 2 and 18 h in independent validation. For Td the
corresponding counts were 36, 1 and 1 h, then 9, 1 and 0 h. Dry extremes
also contracted. During development, Td fell more than 5 °C below its
seasonal training minimum for 28 h in A, 3 h in B and 25 h in observations.
These diagnostics sum seed medians per city and season over complete
simulations and available observations. Record exceedances can be real.
Fewer excursions alone cannot establish better tail fidelity.

## Hourly dewpoint correction across all 18 sites

B has no correction, C subtracts the seasonal mean, D scales excess spread,
and E applies both. All four use the same day-hour PIT. Hot-hour Td W₁
uses each series' own hottest 5% of hours. Near saturation means T−Td
below 0.5 K. Hot-wet hours exceed both the training T P90 and Td P99.
The last three columns give absolute errors.

| Window | Arm | Td W₁ | RH W₁ | Month-hour RH RMSE | Hot-hour Td W₁ | Td P99.6 | Near saturation (pp) | Hot-wet (h/year) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2011–2020 | B | 0.846 | 2.403 | 3.955 | 1.529 | 0.607 | 1.482 | 33.77 |
| | C | 0.800 | 2.289 | 3.748 | 1.400 | 0.626 | 2.147 | 28.88 |
| | D | 0.840 | 2.389 | 3.937 | 1.530 | 0.608 | 1.443 | 33.97 |
| | E | 0.794 | 2.279 | 3.730 | 1.400 | 0.630 | 2.118 | 29.05 |
| 2021–2024 | B | 0.868 | 2.664 | 4.866 | 1.421 | 0.723 | 2.307 | 35.31 |
| | C | 0.865 | 2.570 | 4.756 | 1.362 | 0.785 | 2.922 | 38.82 |
| | D | 0.861 | 2.661 | 4.859 | 1.419 | 0.721 | 2.293 | 35.38 |
| | E | 0.859 | 2.563 | 4.749 | 1.361 | 0.790 | 2.906 | 38.75 |

- **Distribution gains vary by city.** In 2021–2024 E improved on B in
  10/18 cities for Td W₁, 11/18 for RH W₁ and 8/18 for hot-hour Td W₁.
  Phoenix contributed a 0.417 °C improvement in Td W₁. Excluding Phoenix
  as a sensitivity check changed the E minus B mean Td W₁ difference from
  −0.009 to +0.015 °C and hot-hour Td W₁ from −0.060 to +0.004 °C.
  RH W₁ still improved by 0.043 pp. The separate frozen hot-day mean Td
  error increased from 1.169 to 1.177 °C over all 18 sites.
- **Centering explains most of the change in RH and hot-hour Td.** C and E
  were close on both measures. The fitted scale stayed at its floor of one
  throughout Montreal, Toronto and Buenos Aires. D preserved near-saturation
  and Td P99.6 scores close to B. E increased these errors in 13 and 11
  cities respectively. Montreal's near-saturation share was 3.13% observed,
  4.46% in B and 9.21% in E. In Paris it was 5.34%, 7.77% and 11.94%.
- **The hot-wet result changed across periods.** In 2021–2024 the mean
  rate was 72.24 h/year observed, 75.28 in B and 59.92 in E. The table
  reports the mean of city errors, so opposite biases cannot cancel.
  Specific humidity P99.6 error rose from 0.850 to 0.885 g/kg. Limited
  pressure observations restrict its coverage at some sites.
- **The trade-off precedes projection.** On stationary paths in 2021–2024,
  B to E reduced RH W₁ from 2.712 to 2.540 pp and increased near-saturation
  error from 2.364 to 3.030 pp and Td P99.6 error from 0.840 to 0.961 °C.

## Frozen criteria and quality checks

The development Phase 2 score was 136/195 for B, 141/195 for C, 136/195
for D and 139/195 for E, compared with 96/195 for archived Legacy.
Three of 198 tests were inestimable. On 17 common cities A passed 127/184,
B 128/184 and E 131/184. For example, E passed only 6/17 diurnal range
variability tests and 8/18 radiation distribution tests across eligible sites.

The four-year independent window uses the seasonal criteria only. B and D
each had 319 passes, 348 failures and 53 unresolved cases. C and E each had
320 passes, 347 failures and 53 unresolved cases. The one additional pass
provides little evidence of a general improvement. The subsequent rollback removed the correction.

Across 1,068 new paths, including stationary and projected outputs, no
hour failed the physical checks. B–E agreed exactly in T, wind, pressure
and all three radiation fields. All 54 external Legacy paths retained their
original Phase 2 scores within 1e−10 after seed aggregation. Ahmedabad
accounted for all 131,790 flagged Legacy hours across three seeds. Its
archived radiation closes using whole-hour geometry, while the current
station timestamps are at half past the hour. The external archive was
left unchanged.

The local run directory is `tests/output/historical_v03_fold/`. See
`verified.json` and `fits.csv` for provenance, then each window's
`comparisons.csv`, `errors_by_city.csv`, `paired_medians.csv`,
`seasonal_exceedance.csv` and `coverage.csv` for the numerical evidence.
