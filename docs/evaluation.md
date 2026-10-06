# Evaluation

Three territories the demo never uses (seeds 21, 31, 41). Each is calibrated from its own sixty days of telemetry and
eight past events, then every decision is played through the simulated event day and scored against the simulation truth:
the load with no event, what the devices really did, the true weather. Reproduce with `python -m vp.evaluate`.

## Forecasting the evening peak

| Territory | Portfolio peak: model | 10-in-10 average | Truth | Model vs truth | 10-in-10 vs truth | Feeder error 17-20h, model | 10-in-10 |
|---|---|---|---|---|---|---|---|
| 21 | 31.3 MW | 23.9 MW | 31.1 MW | +1% | -23% | 0.29 MW | 3.13 MW |
| 31 | 31.2 MW | 23.0 MW | 29.5 MW | +6% | -22% | 0.28 MW | 2.47 MW |
| 41 | 32.0 MW | 22.2 MW | 29.4 MW | +9% | -24% | 0.68 MW | 2.61 MW |

## What was learned about the devices, against the truth

| Territory | AC draw at 18:00 on the event day: fitted / truth | without the rating cap | Battery capacity error: fitted / nameplate | Stale reserves found | Wrongly changed |
|---|---|---|---|---|---|
| 21 | 17.1 / 17.1 MW (+0%) | 21.3 MW (+25%) | 0.23 / 1.86 kWh | 97 of 98 | 7 of 1815 |
| 31 | 16.5 / 16.4 MW (+1%) | 19.1 MW (+16%) | 0.23 / 1.93 kWh | 81 of 83 | 8 of 1826 |
| 41 | 16.4 / 16.3 MW (+1%) | 18.6 MW (+14%) | 0.25 / 1.88 kWh | 75 of 79 | 2 of 1818 |

## How much to bid, and what each bid earned

Deliverable is the flat MW held 17:00-20:00. The model bids its 25th percentile (capacity price over penalty price). The
industry baselines bid nameplate, or nameplate times the performance factor measured in past events on the 10-in-10 baseline.
Every bid is dispatched by the same optimiser and played through the true day; 'market' settles on the 10-in-10 baseline with
the day-of adjustment capped at 20%, 'truth' on the real counterfactual.

| Territory | Model P10 / P50 / P90 | Truth: most it could hold | Bid | Delivered by hour | Market net | Truth net |
|---|---|---|---|---|---|---|
| 21 | 11.5 / 12.2 / 12.9 MW | 11.8 MW | | | | |
| | | model, P25 | 11.8 MW | 11.7 / 11.7 / 11.5 MW | $4,881 | $11,898 |
| | | performance factor | 7.3 MW | 7.2 / 6.9 / 6.9 MW | $-184 | $6,833 |
| | | nameplate | 42.5 MW | 9.7 / 12.1 / 14.1 MW | $-49,406 | $-42,389 |
| 31 | 11.3 / 12.0 / 12.7 MW | 10.8 MW | | | | |
| | | model, P25 | 11.5 MW | 11.3 / 11.0 / 10.7 MW | $3,936 | $10,693 |
| | | performance factor | 8.0 MW | 7.8 / 7.3 / 7.4 MW | $194 | $6,951 |
| | | nameplate | 42.5 MW | 11.0 / 12.0 / 11.4 MW | $-50,555 | $-43,798 |
| 41 | 13.0 / 13.7 / 14.4 MW | 12.8 MW | | | | |
| | | model, P25 | 13.3 MW | 13.5 / 13.3 / 12.7 MW | $5,824 | $13,410 |
| | | performance factor | 9.2 MW | 9.3 / 10.7 / 8.7 MW | $3,003 | $9,446 |
| | | nameplate | 42.3 MW | 13.1 / 13.7 / 12.6 MW | $-46,479 | $-38,759 |

## Settlement: how much reduction each baseline credits, against the true reduction (model bid)

| Territory | Truth | 10-in-10 with day-of adjustment (market) | 10-in-10 | Weather regression |
|---|---|---|---|---|
| 21 | 34.9 MWh | 27.5 (-21%) | 13.9 (-60%) | 36.3 (+4%) |
| 31 | 33.0 MWh | 25.9 (-22%) | 12.9 (-61%) | 36.9 (+12%) |
| 41 | 39.5 MWh | 31.3 (-21%) | 18.7 (-53%) | 42.4 (+7%) |

## The optimiser against calling everything, and a feeder going dark

Worst feeder loading against its limit, 17:00-23:00 (positive = over), and the reduction held by hour. 'Dark' loses the
cloud link to the feeder with the most devices at 18:15.

| Territory | Call everything, release together | Optimised plan | Dark, devices keep their schedule | Dark, devices revert |
|---|---|---|---|---|
| 21 (F4) | 17.3 / 11.7 / 8.3 MW, worst feeder -0.18 MW | 11.7 / 11.7 / 11.5 MW, worst feeder -0.18 MW | 11.7 / 11.8 / 11.7 MW, worst feeder -0.18 MW | 11.7 / 10.2 / 9.0 MW, worst feeder -0.18 MW |
| 31 (F7) | 16.3 / 10.2 / 8.1 MW, worst feeder +0.32 MW | 11.3 / 11.0 / 10.7 MW, worst feeder +0.14 MW | 11.3 / 11.1 / 10.7 MW, worst feeder +0.14 MW | 11.3 / 9.6 / 8.8 MW, worst feeder +1.08 MW |
| 41 (F1) | 18.5 / 14.8 / 8.7 MW, worst feeder +1.43 MW | 13.5 / 13.3 / 12.7 MW, worst feeder +0.13 MW | 13.5 / 13.3 / 12.8 MW, worst feeder +0.13 MW | 13.8 / 10.7 / 8.6 MW, worst feeder +2.01 MW |

Run time 11 s on one core.
