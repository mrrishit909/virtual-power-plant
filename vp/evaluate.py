"""Held-out evaluation: three territories the demo never uses (seeds 21, 31, 41). Each is calibrated from its own sixty days
of telemetry exactly as the demo is, then every decision is played through the simulated day and scored against the truth:
the counterfactual load with no event, the fleet's real behaviour, the true weather.

    python -m vp.evaluate > docs/evaluation.md
"""
import time

import numpy as np

from . import engine as E, world as W

SEEDS = (21, 31, 41)


def pct(a, b):
    return f"{100 * (a / b - 1):+.0f}%"


def true_max(seed, m, lo, hi):
    """The most the fleet really held flat through all three hours: plan for a ladder of bids, play each through the true day, keep
    the best level actually sustained."""
    cf = E.truth_counterfactual(seed)
    return max(min(b, min(E.hourly(E.delivered(seed, E.execute(seed, m, E.plan(seed, m, b)), cf)))) for b in np.linspace(lo, hi, 9))


def outcome(seed, m, bid, lost=None, mode="edge", control=None):
    p = E.plan(seed, m, bid)
    if control is not None:
        p = {**p, "control": control}
    o = E.execute(seed, m, p, lost, 25, mode)
    d = E.delivered(seed, o)
    lines, _ = E.settle(seed, m, bid, o["meter_mw"])
    over = float((o["feeder_mw"][:, E.HORIZON[0]:E.HORIZON[1]] - W.history(seed)["limit"][:, None]).max())
    net = {k: sum(x["net"] for x in lines if x["method"] == k) for k in ("ten_of_ten_adjusted", "truth")}
    credited = {k: sum(x["reduction_mwh"] for x in lines if x["method"] == k) for k in ("ten_of_ten_adjusted", "ten_of_ten", "regression", "truth")}
    return {"hours": E.hourly(d), "mwh": float(d[E.EV0:E.EV1].sum() * W.DT), "over": over, "net": net, "credited": credited}


def main():
    t0 = time.time()
    rows = []
    for seed in SEEDS:
        m = E.calibrate(seed)
        fc = E.forecast(seed, m)
        cf = E.truth_counterfactual(seed)
        F = len(W.FEEDERS)
        win = slice(E.EV0, E.EV1)
        dl = E.deliverable(seed, m)
        bid = dl["recommended_bid"]
        perf = round(m["perf_factor"] * m["nameplate_mw"], 1)
        fl = W.fleet(seed)
        biggest = int(np.argmax(np.bincount(fl["feeder"], minlength=F)))
        r = {"seed": seed, "m": m, "dl": dl, "bid": bid, "perf": perf,
             "peak": {"model": fc["p50"][F].max(), "ten": fc["ten_of_ten"][F].max(), "truth": cf["meter_mw"].max()},
             "feeder_mae": {"model": float(np.abs(fc["p50"][:F, win] - cf["feeder_mw"][:, win]).mean()), "ten": float(np.nanmean(np.abs(fc["ten_of_ten"][:F, win] - cf["feeder_mw"][:, win])))},
             "true_max": true_max(seed, m, dl["p10"] * .8, dl["p90"] * 1.2),
             "model_bid": outcome(seed, m, bid), "perf_bid": outcome(seed, m, perf), "plate_bid": outcome(seed, m, round(m["nameplate_mw"], 1)),
             "standard": outcome(seed, m, bid, control=W.standard_control(fl)),
             "edge": outcome(seed, m, bid, biggest, "edge"), "cloud": outcome(seed, m, bid, biggest, "cloud"), "biggest": W.FEEDERS[biggest]}
        rows.append(r)
    out = ["# Evaluation", "",
           f"Three territories the demo never uses (seeds {', '.join(map(str, SEEDS))}). Each is calibrated from its own sixty days of telemetry and",
           "eight past events, then every decision is played through the simulated event day and scored against the simulation truth:",
           "the load with no event, what the devices really did, the true weather. Reproduce with `python -m vp.evaluate`.", "",
           "## Forecasting the evening peak", "",
           "| Territory | Portfolio peak: model | 10-in-10 average | Truth | Model vs truth | 10-in-10 vs truth | Feeder error 17-20h, model | 10-in-10 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r["peak"]
        out.append(f"| {r['seed']} | {p['model']:.1f} MW | {p['ten']:.1f} MW | {p['truth']:.1f} MW | {pct(p['model'], p['truth'])} | {pct(p['ten'], p['truth'])} | {r['feeder_mae']['model']:.2f} MW | {r['feeder_mae']['ten']:.2f} MW |")
    out += ["", "## What was learned about the devices, against the truth", "",
            "| Territory | AC draw at 18:00 on the event day: fitted / truth | without the rating cap | Battery capacity error: fitted / nameplate | Stale reserves found | Wrongly changed |", "|---|---|---|---|---|---|"]
    for r in rows:
        d = r["m"]["diagnostics"]
        h = d["hvac_mw_at_18h_event_day"]
        out.append(f"| {r['seed']} | {h['fitted']:.1f} / {h['truth']:.1f} MW ({pct(h['fitted'], h['truth'])}) | {h['fitted_without_rating_cap']:.1f} MW ({pct(h['fitted_without_rating_cap'], h['truth'])}) | {d['battery_capacity_mae_kwh']['fitted']:.2f} / {d['battery_capacity_mae_kwh']['nameplate']:.2f} kWh | {d['stale_reserves']['found']} of {d['stale_reserves']['in_registry']} | {d['stale_reserves']['wrongly_changed']} of {d['stale_reserves']['batteries']} |")
    out += ["", "## How much to bid, and what each bid earned", "",
            "Deliverable is the flat MW held 17:00-20:00. The model bids its 25th percentile (capacity price over penalty price). The",
            "industry baselines bid nameplate, or nameplate times the performance factor measured in past events on the 10-in-10 baseline.",
            "Every bid is dispatched by the same optimiser and played through the true day; 'market' settles on the 10-in-10 baseline with",
            "the day-of adjustment capped at 20%, 'truth' on the real counterfactual.", "",
            "| Territory | Model P10 / P50 / P90 | Truth: most it could hold | Bid | Delivered by hour | Market net | Truth net |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        dl = r["dl"]
        out.append(f"| {r['seed']} | {dl['p10']:.1f} / {dl['p50']:.1f} / {dl['p90']:.1f} MW | {r['true_max']:.1f} MW | | | | |")
        for name, key, b in (("model, P25", "model_bid", r["bid"]), ("performance factor", "perf_bid", r["perf"]), ("nameplate", "plate_bid", round(r["m"]["nameplate_mw"], 1))):
            o = r[key]
            out.append(f"| | | {name} | {b:.1f} MW | {' / '.join(f'{x:.1f}' for x in o['hours'])} MW | ${o['net']['ten_of_ten_adjusted']:,.0f} | ${o['net']['truth']:,.0f} |")
    out += ["", "## Settlement: how much reduction each baseline credits, against the true reduction (model bid)", "",
            "| Territory | Truth | 10-in-10 with day-of adjustment (market) | 10-in-10 | Weather regression |", "|---|---|---|---|---|"]
    for r in rows:
        c = r["model_bid"]["credited"]
        out.append(f"| {r['seed']} | {c['truth']:.1f} MWh | {c['ten_of_ten_adjusted']:.1f} ({pct(c['ten_of_ten_adjusted'], c['truth'])}) | {c['ten_of_ten']:.1f} ({pct(c['ten_of_ten'], c['truth'])}) | {c['regression']:.1f} ({pct(c['regression'], c['truth'])}) |")
    out += ["", "## The optimiser against calling everything, and a feeder going dark", "",
            "Worst feeder loading against its limit, 17:00-23:00 (positive = over), and the reduction held by hour. 'Dark' loses the",
            "cloud link to the feeder with the most devices at 18:15.", "",
            "| Territory | Call everything, release together | Optimised plan | Dark, devices keep their schedule | Dark, devices revert |", "|---|---|---|---|---|"]
    for r in rows:
        cell = lambda o: f"{' / '.join(f'{x:.1f}' for x in o['hours'])} MW, worst feeder {o['over']:+.2f} MW"     # noqa: E731
        out.append(f"| {r['seed']} ({r['biggest']}) | {cell(r['standard'])} | {cell(r['model_bid'])} | {cell(r['edge'])} | {cell(r['cloud'])} |")
    out += ["", f"Run time {time.time() - t0:.0f} s on one core."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
