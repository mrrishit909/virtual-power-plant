"""What the platform learns from telemetry, and what it does with it: the load forecast, per-device availability, the
deliverable distribution and the bid, the dispatch linear programme, the re-plan when a feeder goes dark, and settlement
against four baselines. Nothing here reads the simulator's hidden truth except `truth_*` helpers used for scoring.
"""
import functools
import warnings

import numpy as np
from scipy.optimize import linprog, minimize

from . import world as W

VERSION = "vp-1.0"
EV0, EV1 = W.EVENT
WINDOWS = [(20, 24), (20, 28), (20, 32), (24, 28), (24, 32), (28, 32)]       # thermostat cohorts: 17-18, 17-19, 17-20, 18-19, 18-20, 19-20
HORIZON = (20, 44)                                                          # feeder limits are enforced 17:00-23:00, rebound included
STAGGER = 8                                                                 # planned releases spread over two hours
TIERS = [(.9, 1.01), (.8, .9), (0, .8)]                                      # battery state of health: healthy, middling, worn
COST = {"hvac": .05, "ev": .03, "short": 2.0, "over": 5.0}                    # $/kWh: comfort incentive, charging deferral, missing the bid, overloading a feeder
Q_BID = W.PRICES["capacity"] / W.PRICES["penalty"]                           # newsvendor: bid the quantile where a marginal MW's capacity payment equals its expected penalty


def lstsq_masked(X, y):
    ok = np.isfinite(y)
    return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0] if ok.sum() > X.shape[1] else np.full(X.shape[1], np.nan)


def feats(T, cloud):
    """(days, STEPS, 4) design: intercept, temperature, its square, cloud."""
    cloud = np.broadcast_to(np.atleast_1d(cloud)[:, None], T.shape)
    return np.stack([np.ones_like(T), T, T ** 2, cloud], -1)


def ols_rows(x, y):
    """Per-row simple regression y = a + b x with missing values; x (days,) shared, y (n, days). -> a, b, count."""
    m = np.isfinite(y)
    k = m.sum(1)
    X = np.where(m, x[None], 0)
    mx = X.sum(1) / np.maximum(k, 1)
    my = np.where(m, y, 0).sum(1) / np.maximum(k, 1)
    sxx = (np.where(m, (x[None] - mx[:, None]) ** 2, 0)).sum(1)
    sxy = (np.where(m, (x[None] - mx[:, None]) * (np.nan_to_num(y) - my[:, None]), 0)).sum(1)
    b = np.where(sxx > 1e-9, sxy / np.maximum(sxx, 1e-9), 0)
    return my - b * mx, b, k


@functools.lru_cache(maxsize=8)
def calibrate(seed=7):
    fl, h, wx = W.fleet(seed), W.history(seed), W.weather(seed)
    n, D = fl["n"], W.HIST_DAYS
    quiet = np.array([d not in h["events"] for d in range(D)])
    T, cloud = h["T"][:D], wx["cloud"][:D]
    # load forecaster: one regression per feeder (and the portfolio meter) per interval, on ordinary days only
    X = feats(T, cloud)
    series = np.concatenate([h["feeder"], h["meter"][:, None]], 1)              # (days, 9, STEPS)
    coef = np.zeros((series.shape[1], W.STEPS, 4))
    sd = np.zeros((series.shape[1], W.STEPS))
    for s in range(series.shape[1]):
        for t in range(W.STEPS):
            y = np.where(quiet, series[:, s, t], np.nan)
            coef[s, t] = lstsq_masked(X[:, t], y)
            sd[s, t] = np.nanstd(y - X[:, t] @ coef[s, t])
    # air conditioning: each unit's evening draw against the temperature, shrunk towards the fleet slope when data are few
    t17 = T[:, 22]
    a, b, k = ols_rows(t17, np.where(fl["hvac"][:, None], h["hvac_obs"], np.nan))
    hv = fl["hvac"] & (k >= 3)
    bbar = np.median(b[hv])
    b = np.where(fl["hvac"], (k * b + 10 * bbar) / (k + 10), 0)
    a = np.where(fl["hvac"], np.nanmean(h["hvac_obs"], 1) - b * np.nanmean(np.where(np.isfinite(h["hvac_obs"]), t17[None], np.nan), 1), 0)
    a = np.nan_to_num(a, nan=np.nanmedian(a[hv]))
    past = h["past"]
    seen_hv = [p["seen"] & p["called"] for p in past]
    survived = [s & (p["hvac_opt"] < 0) for s, p in zip(seen_hv, past)]
    cut = sum(p["deficit_obs"][s].sum() for s, p in zip(survived, past)) / sum(p["normal_obs"][s].sum() for s, p in zip(survived, past))
    rebound = sum(p["rebound_obs"][s].sum() for s, p in zip(seen_hv, past)) / sum(p["deficit_obs"][s].sum() for s, p in zip(seen_hv, past))
    # give-up hazard: discrete-time, log-linear in temperature, fitted to every seen thermostat-interval at risk
    at_risk, gave_up, temp = [], [], []
    for s, p in zip(seen_hv, past):
        opt = np.where(p["hvac_opt"] >= 0, p["hvac_opt"], EV1)
        for t in range(EV0, EV1):
            at_risk.append(int((s & (opt >= t)).sum()))
            gave_up.append(int((s & (opt == t)).sum()))
            temp.append(p["T"][t])
    at_risk, gave_up, temp = map(np.array, (at_risk, gave_up, temp))

    def nll(th):
        hz = np.clip(np.exp(th[0] + th[1] * (temp - 32)), 1e-9, 1 - 1e-9)
        return -(gave_up * np.log(hz) + (at_risk - gave_up) * np.log1p(-hz)).sum()
    th = minimize(nll, [np.log(.01), .05], method="Nelder-Mead").x
    h0, beta = float(np.exp(th[0])), float(th[1])
    # per-home frailty, gamma-Poisson: the homes that gave up before are likelier to again
    opts = sum(((p["hvac_opt"] >= 0) & s).astype(float) for s, p in zip(seen_hv, past))
    expo = sum(np.where(s, sum(h0 * np.exp(beta * (p["T"][t] - 32)) * (np.where(p["hvac_opt"] >= 0, p["hvac_opt"], EV1) >= t) for t in range(EV0, EV1)), 0) for s, p in zip(seen_hv, past))
    frail = (2 + opts) / (2 + expo)
    # EV chargers: expected charging power per interval from ordinary days, shrunk to the fleet profile
    evo = h["ev_obs"][:, quiet]
    cnt = np.isfinite(evo).sum(1)
    mu = np.nanmean(evo[fl["ev_charger"]], axis=(0, 1))
    ev_hat = np.where(fl["ev_charger"][:, None], (np.nansum(evo, 1) + 5 * mu[None]) / (cnt + 5), 0)
    act = sum((p["ev_active"] & p["seen"]).sum() for p in past)
    ev_override = sum((p["ev_override"] & p["seen"]).sum() for p in past) / max(act, 1)
    daily = np.nansum(evo[fl["ev_charger"]], axis=(0, 2)) / np.isfinite(evo[fl["ev_charger"]]).any(2).sum(0)
    ev_sd = float(np.std(np.log(daily / daily.mean())))
    # batteries: usable capacity from kWh delivered per point of charge; reserve from where the battery actually stopped
    dk = sum(np.where(p["seen"] & (p["soc_start"] - p["soc_end"] > .05), p["batt_kwh"], 0) for p in past)
    ds = sum(np.where(p["seen"] & (p["soc_start"] - p["soc_end"] > .05), p["soc_start"] - p["soc_end"], 0) for p in past)
    cap = np.where(fl["battery"] & (ds > .1), dk / np.maximum(ds, 1e-9), fl["batt_kwh"])
    stops = np.array([np.where(p["seen"] & p["stopped_early"], p["soc_end"], np.nan) for p in past])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stops, 0)
    reserve = np.where(fl["battery"], np.where(np.isfinite(med), np.clip(np.round(med * 20) / 20, .05, .95), fl["reg_reserve"]), 0)
    sa, sb, sk = ols_rows(cloud, np.where(fl["battery"][:, None], h["soc_obs"], np.nan))
    batt_optout = sum((p["batt_optout"] & p["seen"]).sum() for p in past) / max(sum((fl["battery"] & p["seen"]).sum() for p in past), 1)
    # back-test on the past events (the thermostat draw model never saw them): how far off the fleet-level predictions were
    bt = {"hvac": [], "battery": []}
    for p in past:
        sh = p["seen"] & p["called"]
        nhp = np.clip(a[:, None] + b[:, None] * p["T"][None], 0, fl["rated"][:, None])
        hzp = np.clip(frail[:, None] * h0 * np.exp(beta * (p["T"] - 32))[None], 0, 1)
        bt["hvac"].append(np.log(p["deficit_obs"][sh].sum() / ((cut * nhp * survival(hzp, EV0, EV1))[sh].sum() * W.DT)))
        sbt = p["seen"] & fl["battery"] & ~p["batt_optout"]
        socp = np.clip(sa + sb * cloud[p["day"]], reserve, 1)
        bt["battery"].append(np.log(p["batt_kwh"][sbt].sum() / np.minimum((socp - reserve) * cap, W.BATT_KW * 3)[sbt].sum()))
    # what an industry baseline would bid: nameplate times the performance seen in past events, measured on the 10-in-10 baseline
    perf = []
    for p in past:
        prior = [d for d in range(p["day"] - 1, -1, -1) if quiet[d]][:10]
        if prior:
            base = h["meter"][prior].mean(0)
            perf.append((base - h["meter"][p["day"]])[EV0:EV1].mean())
    plate = W.nameplate_kw(fl).sum() / 1000
    m = {"version": VERSION, "coef": coef, "sd": sd, "hv_a": a, "hv_b": b, "cut": float(cut), "rebound": float(rebound), "h0": h0, "beta": beta, "frail": frail,
         "ev_hat": ev_hat, "ev_override": float(ev_override), "ev_sd": ev_sd, "cap": cap, "reserve": reserve, "soc_a": sa, "soc_b": sb, "batt_optout": float(batt_optout),
         "temp_sd": float(np.std(wx["tmax_fc"][:D] - wx["tmax"][:D])), "cloud_sd": float(np.std(wx["cloud_fc"][:D] - cloud)),
         "perf_factor": float(np.mean(perf) / plate), "backtest": {k: [round(float(x), 4) for x in v] for k, v in bt.items()},
         "hvac_err_sd": float(np.std(bt["hvac"])), "hvac_scale": float(np.exp(np.mean(bt["hvac"]))), "batt_err_sd": float(np.std(bt["battery"])), "nameplate_mw": float(plate), "past_events": len(past), "quiet_days": int(quiet.sum())}
    m["diagnostics"] = diagnostics(seed, m)
    return m


def diagnostics(seed, m):
    """Each fitted piece against the simulation truth it never saw."""
    fl = W.fleet(seed)
    T, cloud, u = W.event_day(seed)
    hv, ba = fl["hvac"], fl["battery"]
    true_norm = W.hvac_normal(fl, T)[:, 24].sum() / 1000
    pred_norm = (np.clip(m["hv_a"] + m["hv_b"] * T[24], 0, fl["rated"]) * hv).sum() / 1000
    lin_norm = ((m["hv_a"] + m["hv_b"] * T[24]) * hv).sum() / 1000
    true_cap = fl["batt_kwh"] * fl["soh"]
    stale = ba & (fl["reg_reserve"] != fl["reserve"])
    changed = ba & (np.abs(m["reserve"] - fl["reg_reserve"]) > .01)
    right = ba & (np.abs(m["reserve"] - fl["reserve"]) < .026)
    return {"hvac_mw_at_18h_event_day": {"fitted": round(pred_norm, 2), "fitted_without_rating_cap": round(lin_norm, 2), "truth": round(true_norm, 2), "temperature_c": round(float(T[24]), 1)},
            "setpoint_cut": {"fitted": round(m["cut"], 3), "truth_mean": round(float(fl["cut"][hv].mean()), 3)},
            "give_up_per_15min_at_36c": {"fitted": round(m["h0"] * np.exp(m["beta"] * 4), 4), "truth_mean": round(float(fl["h0"][hv].mean() * np.exp(W.TRUE["optout_temp"] * 4)), 4)},
            "rebound_share": {"fitted": round(m["rebound"], 3), "truth_mean": round(float(fl["rebound"][hv].mean()), 3), "note": "measured rebound is what came back by midnight; units at their rating recover slowly"},
            "ev_override": {"fitted": round(m["ev_override"], 3), "truth": W.TRUE["ev_override"]},
            "battery_capacity_mae_kwh": {"fitted": round(float(np.abs(m["cap"] - true_cap)[ba].mean()), 2), "nameplate": round(float(np.abs(fl["batt_kwh"] - true_cap)[ba].mean()), 2)},
            "stale_reserves": {"in_registry": int(stale.sum()), "found": int((stale & changed & right).sum()), "wrongly_changed": int((~stale & changed).sum()), "batteries": int(ba.sum())}}


# ---------------------------------------------------------------- forecast

def forecast(seed, m, weather="forecast"):
    """Feeder and portfolio load 12:00-24:00 for the demo day from the forecast weather, with an 80% band; the 10-in-10 average."""
    wx, h = W.weather(seed), W.history(seed)
    key = "_fc" if weather == "forecast" else ""
    T = W.temps(wx["tmax" + key][W.HIST_DAYS])[0]
    X = feats(T[None], wx["cloud" + key][W.HIST_DAYS])[0]                     # (STEPS, 4)
    p50 = np.einsum("stk,tk->st", m["coef"], X)
    dT = np.einsum("stk,tk->st", m["coef"], np.stack([np.zeros_like(T), np.ones_like(T), 2 * T, np.zeros_like(T)], -1))
    band = 1.2816 * np.sqrt(m["sd"] ** 2 + (m["temp_sd"] * dT) ** 2)
    quiet = [d for d in range(W.HIST_DAYS - 1, -1, -1) if d not in h["events"]][:10]
    ten = np.nanmean(np.concatenate([h["feeder"], h["meter"][:, None]], 1)[quiet], 0)
    return {"T": T, "p50": p50, "p10": p50 - band, "p90": p50 + band, "ten_of_ten": ten}


def truth_counterfactual(seed):
    fl = W.fleet(seed)
    T, cloud, u = W.event_day(seed)
    return W.day(fl, T, cloud, u)


# ---------------------------------------------------------------- availability and the bid

def expect(seed, m, T, cloud):
    """Per-device expectations at a temperature path and cloud: AC draw, give-up hazard, EV charging, usable battery energy."""
    fl = W.fleet(seed)
    nh = np.clip(m["hv_a"][:, None] + m["hv_b"][:, None] * T[None], 0, fl["rated"][:, None]) * fl["hvac"][:, None] * m["hvac_scale"]   # back-tested bias
    hz = np.clip(m["frail"][:, None] * m["h0"] * np.exp(m["beta"] * (T - 32))[None], 0, 1) * fl["hvac"][:, None]
    ev = m["ev_hat"] * (1 - m["ev_override"])
    soc = np.clip(m["soc_a"] + m["soc_b"] * cloud, m["reserve"], 1)
    usable = np.where(fl["battery"], (soc - m["reserve"]) * m["cap"], 0) * (1 - m["batt_optout"])
    return nh, hz, ev, usable


def survival(hz, s, e):
    """(n, STEPS) probability a home called at s is still curtailed at each t < e."""
    out = np.zeros_like(hz)
    out[:, s:e] = np.cumprod(np.concatenate([np.ones((len(hz), 1)), 1 - hz[:, s:e - 1]], 1), 1)
    return out


def deliverable(seed, m, sims=300):
    """The flat MW the fleet can hold through 17:00-20:00: every thermostat called for the window, every charger throttled,
    batteries spread to fill the weakest intervals. Drawn over the weather forecast's error and the day-to-day swing in EV
    plug-ins; the many independent device outcomes average out, so the spread comes from what they share."""
    fl, wx = W.fleet(seed), W.weather(seed)
    Tfc = W.temps(wx["tmax_fc"][W.HIST_DAYS])[0]
    cfc = float(wx["cloud_fc"][W.HIST_DAYS])
    r = np.random.default_rng(seed + 404)
    hv = fl["hvac"]
    out = {"total": [], "hvac": [], "ev": [], "battery": []}
    for j in range(sims + 1):
        eT, ec, f = (0.0, 0.0, 1.0) if j == 0 else (r.normal(0, m["temp_sd"]), r.normal(0, m["cloud_sd"]), float(np.exp(r.normal(0, m["ev_sd"]))))
        nh, hz, ev, usable = expect(seed, m, Tfc + eT, np.clip(cfc + ec, 0, 1))
        gh, gb = (1.0, 1.0) if j == 0 else (float(np.exp(r.normal(0, m["hvac_err_sd"]))), float(np.exp(r.normal(0, m["batt_err_sd"]))))   # the models' own back-tested error
        hvac = gh * (m["cut"] * nh[hv] * survival(hz[hv], EV0, EV1))[:, EV0:EV1].sum(0) / 1000
        evt = f * ev[:, EV0:EV1].sum(0) / 1000
        E, P = gb * usable.sum() / 1000, W.BATT_KW * fl["battery"].sum() * (1 - m["batt_optout"]) / 1000
        lo, hi = 0.0, float((hvac + evt).max() + P)
        for _ in range(40):
            B = (lo + hi) / 2
            gap = np.maximum(0, B - hvac - evt)
            ok = gap.max() <= P and gap.sum() * W.DT <= E
            lo, hi = (B, hi) if ok else (lo, B)
        if j == 0:
            out["point"] = {"total": lo, "hvac": float(hvac.mean()), "ev": float(evt.mean()), "battery": float(min(P, E / 3))}
        else:
            out["total"].append(lo)
            out["hvac"].append(hvac.mean())
            out["ev"].append(evt.mean())
            out["battery"].append(min(P, E / 3))
    q = lambda v, p: float(np.quantile(v, p))     # noqa: E731
    return {"p10": q(out["total"], .1), "p25": q(out["total"], .25), "p50": q(out["total"], .5), "p90": q(out["total"], .9),
            "by_kind_p50": {k: q(out[k], .5) for k in ("hvac", "ev", "battery")}, "point": out["point"], "draws": out["total"],
            "bid_quantile": Q_BID, "recommended_bid": round(q(out["total"], Q_BID), 1)}


# ---------------------------------------------------------------- dispatch

def plan(seed, m, bid_mw, load_mw=None, limits=None, stagger=STAGGER):
    """A linear programme over device groups (per feeder: six thermostat cohorts, chargers, batteries by health) that holds the
    bid through the window at least cost and keeps every feeder under its limit through the rebound, then the per-device
    schedule it implies. Load and limits default to the P50 forecast and the feeders' thermal limits."""
    fl, wx, h = W.fleet(seed), W.weather(seed), W.history(seed)
    Tfc = W.temps(wx["tmax_fc"][W.HIST_DAYS])[0]
    nh, hz, ev, usable = expect(seed, m, Tfc, float(wx["cloud_fc"][W.HIST_DAYS]))
    F, ne = len(W.FEEDERS), EV1 - EV0
    H0, H1 = HORIZON
    nt = H1 - H0
    L = (forecast(seed, m)["p50"][:F] if load_mw is None else load_mw)[:, H0:H1] * 1000
    C = (h["limit"] if limits is None else limits) * 1000
    oh = fl["onehot"]
    # expected kW per cohort per feeder, and the rebound it brings: staggered release, then recovery spread over two hours
    ret = np.convolve(np.ones(stagger) / stagger, np.ones(8) / 8)                   # share of the owed energy returned per interval after the window
    R = np.zeros((F, len(WINDOWS), nt))
    RB = np.zeros((F, len(WINDOWS), nt))
    for k, (s, e) in enumerate(WINDOWS):
        S = survival(hz, s, e + stagger)
        tail = np.zeros(W.STEPS)
        tail[e:e + stagger] = 1 - (np.arange(stagger) + .5) / stagger                # still held while the staggered release works through
        red = m["cut"] * nh * np.where(np.arange(W.STEPS)[None] < e, S, S[:, [e - 1]] * tail[None])
        R[:, k] = (oh @ red)[:, H0:H1]
        owed = m["rebound"] * (oh @ red).sum(1) * W.DT
        prof = np.zeros(W.STEPS + len(ret))
        prof[e:e + len(ret)] = ret
        RB[:, k] = owed[:, None] * prof[None, H0:H1] / W.DT
    V = (oh @ ev)[:, EV0:EV1]
    evret = np.zeros(W.STEPS + 20)
    evret[EV1:EV1 + stagger + 4] = 1 / (stagger + 4)
    tiers = [fl["battery"] & (m["cap"] / fl["batt_kwh"] >= lo) & (m["cap"] / fl["batt_kwh"] < hi) for lo, hi in TIERS]
    E = np.array([[usable[g & (fl["feeder"] == f)].sum() for g in tiers] for f in range(F)])
    # a tier's power: every battery follows the tier's profile scaled to its own energy, so the tier can draw at most the rate
    # that keeps its 95th-percentile battery inside the 5 kW inverter limit
    q95 = np.array([[np.quantile(usable[g & (fl["feeder"] == f)], .95) if (g & (fl["feeder"] == f)).any() else 1 for g in tiers] for f in range(F)])
    P = np.minimum(W.BATT_KW * (1 - m["batt_optout"]) * np.array([[(g & (fl["feeder"] == f)).sum() for g in tiers] for f in range(F)]), E * W.BATT_KW / np.maximum(q95, 1e-9))
    cb = np.array([10500 / (3650 * max(float(np.mean(m["cap"][g])) if g.any() else 13.5, 1)) / max(float(np.mean(m["cap"][g] / fl["batt_kwh"][g])) if g.any() else 1, .5) for g in tiers])
    # variable layout
    iy = lambda f, k: f * len(WINDOWS) + k                                   # noqa: E731
    o_ev = F * len(WINDOWS)
    iev = lambda f, t: o_ev + f * ne + t                                     # noqa: E731
    o_b = o_ev + F * ne
    ib = lambda f, g, t: o_b + (f * 3 + g) * ne + t                          # noqa: E731
    o_s = o_b + F * 3 * ne
    o_o = o_s + ne
    io = lambda f, t: o_o + f * nt + t                                       # noqa: E731
    nv = o_o + F * nt
    cost, ub = np.zeros(nv), np.full(nv, np.inf)
    A, b = [], []
    for f in range(F):
        for k in range(len(WINDOWS)):
            cost[iy(f, k)] = COST["hvac"] * R[f, k].sum() * W.DT
            ub[iy(f, k)] = 1
        for t in range(ne):
            cost[iev(f, t)] = COST["ev"] * W.DT
            ub[iev(f, t)] = V[f, t]
            for g in range(3):
                cost[ib(f, g, t)] = cb[g] * W.DT
                ub[ib(f, g, t)] = P[f, g]
        for t in range(nt):
            cost[io(f, t)] = COST["over"] * W.DT
    cost[o_s:o_s + ne] = COST["short"] * W.DT
    # hold the bid in every event interval: reduction minus rebound plus shortfall >= bid
    for t in range(ne):
        row = np.zeros(nv)
        tt = EV0 - H0 + t
        for f in range(F):
            for k in range(len(WINDOWS)):
                row[iy(f, k)] = -(R[f, k, tt] - RB[f, k, tt])
            row[iev(f, t)] = -1
            for g in range(3):
                row[ib(f, g, t)] = -1
        row[o_s + t] = -1
        A.append(row)
        b.append(-bid_mw * 1000)
    # every feeder under its limit through the horizon
    frows = []
    for f in range(F):
        for t in range(nt):
            row = np.zeros(nv)
            for k in range(len(WINDOWS)):
                row[iy(f, k)] = -R[f, k, t] + RB[f, k, t]
            te = H0 + t - EV0
            if 0 <= te < ne:
                row[iev(f, te)] = -1
                for g in range(3):
                    row[ib(f, g, te)] = -1
            for t2 in range(ne):                                              # deferred charging comes back after the window
                row[iev(f, t2)] += evret[H0 + t]
            row[io(f, t)] = -1
            frows.append(len(A))
            A.append(row)
            b.append(C[f] - L[f, t])
        for g in range(3):
            row = np.zeros(nv)
            for t in range(ne):
                row[ib(f, g, t)] = W.DT
            A.append(row)
            b.append(E[f, g])
        row = np.zeros(nv)
        for k in range(len(WINDOWS)):
            row[iy(f, k)] = 1
        A.append(row)
        b.append(1)
    res = linprog(cost, A_ub=np.array(A), b_ub=np.array(b), bounds=list(zip(np.zeros(nv), ub)), method="highs")
    if res.status != 0:
        raise RuntimeError(f"dispatch LP failed: {res.message}")
    x = res.x
    y = np.array([[x[iy(f, k)] for k in range(len(WINDOWS))] for f in range(F)])
    xev = np.array([[x[iev(f, t)] for t in range(ne)] for f in range(F)])
    xb = np.array([[[x[ib(f, g, t)] for t in range(ne)] for g in range(3)] for f in range(F)])
    short = x[o_s:o_s + ne]
    over = np.array([[x[io(f, t)] for t in range(nt)] for f in range(F)])
    planned_load = (L + (np.array(A)[frows] @ x).reshape(F, nt) + over) / 1000      # the LP's own view of each feeder, rebound included
    expected_red = (np.einsum("fk,fkt->ft", y, R - RB)[:, EV0 - H0:EV1 - H0] + xev + xb.sum(1)).sum(0) / 1000
    # the per-device schedule
    n = fl["n"]
    order = np.random.default_rng(seed + 9).permutation(n)
    start, end = np.full(n, -1), np.full(n, -1)
    for f in range(F):
        ids = order[(fl["hvac"] & (fl["feeder"] == f))[order]]
        cuts = np.round(np.cumsum(y[f]) * len(ids)).astype(int)
        lo = 0
        for k, hi in enumerate(cuts):
            start[ids[lo:hi]], end[ids[lo:hi]] = WINDOWS[k]
            lo = hi
    thr = np.zeros((n, W.STEPS))
    bkw = np.zeros((n, W.STEPS))
    for f in range(F):
        on = fl["ev_charger"] & (fl["feeder"] == f)
        thr[on, EV0:EV1] = np.clip(xev[f] / np.maximum(V[f], 1e-9), 0, 1)[None]
        for g in range(3):
            on = tiers[g] & (fl["feeder"] == f)       # each battery follows the tier's profile scaled to its own usable energy, so none runs
            bkw[on, EV0:EV1] = np.minimum(W.BATT_KW, usable[on, None] / (1 - m["batt_optout"]) * xb[f, g][None] / max(E[f, g], 1e-9))   # dry early
    control = {"hvac_start": start, "hvac_end": end, "stagger": stagger, "ev_throttle": thr, "batt_kw": bkw}
    return {"bid_mw": bid_mw, "cost": float(res.fun - COST["short"] * W.DT * short.sum() - COST["over"] * W.DT * over.sum()), "objective": float(res.fun),
            "y": y, "ev_kw": xev, "batt_kw": xb, "shortfall_mw": short / 1000, "overload_mw": over / 1000, "planned_feeder_mw": planned_load, "expected_mw": expected_red,
            "control": control, "tiers_cost": cb, "battery_mwh_available": E.sum() / 1000, "battery_mwh_planned": xb.sum() * W.DT / 1000,
            "hvac_called": int((start >= 0).sum()), "nh": nh, "hz": hz, "ev_exp": ev}


# ---------------------------------------------------------------- execution on the simulated day

def planned_device_kw(seed, m, p):
    """(n, STEPS) the reduction the plan expects from each device, which the re-plan compares telemetry against."""
    fl = W.fleet(seed)
    c = p["control"]
    exp = np.zeros((fl["n"], W.STEPS))
    for s, e in WINDOWS:
        idx = (c["hvac_start"] == s) & (c["hvac_end"] == e)
        exp[idx] += (m["cut"] * p["nh"] * survival(p["hz"], s, e))[idx]
    return exp + c["ev_throttle"] * p["ev_exp"] + c["batt_kw"] * (1 - m["batt_optout"])


def execute(seed, m, p, lost_feeder=None, lost_at=25, mode="edge"):
    """Run the plan through the true day. If a feeder's gateway goes dark at `lost_at`, the cloud re-plans at that moment from
    what it can still see: what its connected devices have delivered so far against what the plan expected (the same
    shortfall assumed to continue), plus, when devices revert on losing the link (mode 'cloud'), everything the dark feeder
    was to deliver; batteries on connected feeders with energy left cover it."""
    fl = W.fleet(seed)
    T, cloud, u = W.event_day(seed)
    n = fl["n"]
    lost = np.full(n, W.STEPS)
    if lost_feeder is not None:
        lost[fl["feeder"] == lost_feeder] = lost_at
    ctl = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p["control"].items()}
    first = W.day(fl, T, cloud, u, ctl, lost, mode)
    topup = 0.0
    if lost_feeder is not None:
        conn = lost == W.STEPS
        exp = planned_device_kw(seed, m, p)
        nh = np.clip(m["hv_a"][:, None] + m["hv_b"][:, None] * T[None], 0, fl["rated"][:, None]) * fl["hvac"][:, None]
        seen = u["miss"][:, 2] >= np.minimum(.9, 3 * fl["q"])                      # devices whose telemetry is getting through
        hexp = np.where(fl["hvac"][:, None], exp, 0)
        bexp = np.where(fl["battery"][:, None], exp, 0)
        obs = np.where(hexp > 0, nh - first["hvac"], 0) + first["batt"]            # chargers report nothing useful here; thermostats and batteries do
        sel = conn & seen
        so_far = slice(EV0, lost_at)
        ratio = float(obs[sel, so_far].sum() / max((hexp + bexp)[sel, so_far].sum(), 1e-9))
        rest = slice(lost_at, EV1)
        gap = (1 - min(ratio, 1)) * (hexp + bexp)[conn, rest].sum(0)
        if mode == "cloud":                                                          # the dark feeder's devices have reverted: their share is gone and their rebound starts
            owed = m["rebound"] * hexp[~conn, EV0:lost_at].sum() * W.DT
            reb = np.zeros(EV1 - lost_at)
            reb[:8] = owed / (8 * W.DT)
            gap = gap + exp[~conn, rest].sum(0) + reb
        spare_e = np.where(conn & fl["battery"], np.maximum(0, (np.clip(m["soc_a"] + m["soc_b"] * cloud, m["reserve"], 1) - m["reserve"]) * m["cap"] - ctl["batt_kw"].sum(1) * W.DT), 0)
        head = np.where(conn & fl["battery"], W.BATT_KW - ctl["batt_kw"][:, rest].max(1), 0)
        need = gap / 1000                                                            # MW per remaining interval
        add_kw = np.minimum(head, spare_e / ((EV1 - lost_at) * W.DT))               # what each battery can add, flat to the end
        scale = min(1.0, float(gap.mean() / max(add_kw.sum(), 1e-9))) if gap.mean() > 0 else 0.0
        ctl["batt_kw"][:, rest] += (add_kw * scale)[:, None]
        topup = float(add_kw.sum() * scale / 1000)
        out = W.day(fl, T, cloud, u, ctl, lost, mode)
        out["replan"] = {"observed_vs_expected": round(ratio, 3), "assumed_gap_mw": round(float(need.mean()), 2), "battery_topup_mw": round(topup, 2)}
    else:
        out = first
        out["replan"] = None
    out["lost"] = lost
    out["control"] = ctl
    return out


def delivered(seed, o, cf=None):
    """True reduction (MW per interval) against the counterfactual day with no event."""
    cf = cf or truth_counterfactual(seed)
    return cf["meter_mw"] - o["meter_mw"]


def hourly(v, s=EV0, e=EV1):
    return [float(np.mean(v[t:t + 4])) for t in range(s, e, 4)]


# ---------------------------------------------------------------- settlement

def baselines(seed, m, actual_meter):
    """The portfolio meter's baseline for the event day four ways: 10-in-10, 10-in-10 with the day-of adjustment capped at
    +/-20% (the market's rule), a weather regression on ordinary days, and the simulation's counterfactual."""
    h, wx = W.history(seed), W.weather(seed)
    quiet = [d for d in range(W.HIST_DAYS - 1, -1, -1) if d not in h["events"]][:10]
    ten = h["meter"][quiet].mean(0)
    adj = slice(4, 16)                                                       # 13:00-16:00, the hours before the event
    ratio = float(np.clip(actual_meter[adj].sum() / ten[adj].sum(), .8, 1.2))
    T = W.temps(wx["tmax"][W.HIST_DAYS])[0]
    reg = np.einsum("tk,tk->t", m["coef"][-1], feats(T[None], wx["cloud"][W.HIST_DAYS])[0])
    return {"ten_of_ten": ten, "ten_of_ten_adjusted": ten * ratio, "regression": reg, "truth": truth_counterfactual(seed)["meter_mw"], "adjustment": ratio}


def settle(seed, m, bid_mw, actual_meter):
    bl = baselines(seed, m, actual_meter)
    lines = []
    for method in ("ten_of_ten_adjusted", "ten_of_ten", "regression", "truth"):
        red = bl[method] - actual_meter
        for hr, t in enumerate(range(EV0, EV1, 4)):
            mwh = float(red[t:t + 4].sum() * W.DT)
            pay = W.PRICES["capacity"] * bid_mw + W.PRICES["energy"] * max(0.0, mwh)
            pen = W.PRICES["penalty"] * max(0.0, bid_mw - mwh)
            lines.append({"method": method, "hour": 17 + hr, "bid_mw": bid_mw, "baseline_mwh": float(bl[method][t:t + 4].sum() * W.DT), "actual_mwh": float(actual_meter[t:t + 4].sum() * W.DT),
                          "reduction_mwh": mwh, "payment": pay, "penalty": pen, "net": pay - pen})
    return lines, bl["adjustment"]
