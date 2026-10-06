"""The simulated territory: eight feeders, 10,000 enrolled homes with a thermostat, an EV charger, a home battery or rooftop
solar, a summer of weather, sixty days of telemetry with its gaps, eight past demand-response events, and the hot day the
demo dispatches. Everything the platform learns comes out of `history`; the hidden per-asset truth (how hard each air
conditioner works, when owners give up, how worn each battery is, what reserve its owner really set) never leaves this module
except to score the models.

Time is 15-minute intervals from 12:00 to 24:00 (48 steps). Power in kW per asset, MW per feeder.
"""
import functools

import numpy as np

FEEDERS = [f"F{i + 1}" for i in range(8)]
KINDS = ["hvac", "ev_charger", "battery", "solar"]
STEPS = 48
HOUR = 12 + np.arange(STEPS) / 4
DT = 0.25
EVENT = (20, 32)                 # the demo event: 17:00-20:00
PUSH = 19                        # schedules are pushed to the devices at 16:45; a device offline then never gets one
HIST_DAYS = 60
BATT_KW = 5.0
TRUE = {"cut": .45, "rebound": .65, "optout_h0": .012, "optout_temp": .10, "precool_share": .30, "precool_boost": .35,
        "ev_override": .08, "batt_optout": .02, "temp_sd": 1.4, "cloud_sd": .15}
PRICES = {"capacity": 200.0, "energy": 150.0, "penalty": 800.0}    # $ per MW-hour bid, per MWh measured, per MWh short of the bid


def profile(h):
    return .75 + .25 * np.exp(-((h - 18.5) / 2.2) ** 2)


def clear_sky(h):
    return np.maximum(0, np.sin(np.pi * (h - 6) / 14))


def temps(tmax):
    """Hourly temperature from the day's high: peak at 16:00, ten degrees cooler by midnight-ish."""
    tmax = np.atleast_1d(tmax)
    return (tmax - 10)[:, None] + 10 * (.5 + .5 * np.cos(np.pi * (HOUR - 16) / 10))[None]


@functools.lru_cache(maxsize=8)
def fleet(seed=7, n=10000):
    r = np.random.default_rng(seed)
    kind = r.choice(4, n, p=[.46, .20, .18, .16])
    fl = {"n": n, "kind": kind, "feeder": r.choice(len(FEEDERS), n, p=r.dirichlet(np.full(len(FEEDERS), 5.0))),
          "base": r.lognormal(0, .35, n),
          # air conditioning: rated electrical kW, kW per degree above 22 C (so the average unit saturates near 36 C), the
          # share a setpoint raise cuts, per-interval give-up hazard, thermostats that pre-cool before an event, rebound
          "rated": r.choice([2.6, 3.5, 4.4, 5.3], n, p=[.25, .35, .25, .15])}
    fl["k"] = fl["rated"] / 14 * r.lognormal(0, .25, n)
    fl["cut"] = np.clip(r.normal(TRUE["cut"], .08, n), .2, .7)
    fl["h0"] = r.gamma(2, TRUE["optout_h0"] / 2, n)
    fl["precool"] = r.random(n) < TRUE["precool_share"]
    fl["rebound"] = np.clip(r.normal(TRUE["rebound"], .1, n), .3, 1)
    # EV chargers: power, how often the car is plugged in on an evening, energy wanted, usual arrival
    fl["ev_kw"] = np.where(r.random(n) < .8, 7.2, 11.5)
    fl["p_plug"] = r.beta(2, 2.5, n)
    fl["ev_kwh"] = r.lognormal(np.log(14), .4, n)
    fl["ev_arr"] = r.normal(17.6, .9, n)
    # batteries: nameplate kWh, true state of health, the reserve the owner really keeps and what the registry says
    fl["batt_kwh"] = np.where(r.random(n) < .75, 13.5, 10.0)
    fl["soh"] = r.uniform(.7, 1.0, n)
    fl["reserve"] = r.choice([.2, .4, .8], n, p=[.7, .2, .1])
    fl["reg_reserve"] = np.where(r.random(n) < .15, .2, fl["reserve"])        # 15% of registry entries are stale
    fl["pv_ratio"] = r.uniform(.3, .9, n)
    fl["kwp"] = r.uniform(4, 10, n)
    # communications: share of telemetry lost; 6% of gateways are bad
    fl["q"] = np.where(r.random(n) < .06, r.beta(3, 7, n), r.beta(1, 30, n))
    fl["ne_scale"] = r.uniform(5.5, 8.5, len(FEEDERS))                         # MW of load on each feeder from homes not enrolled
    for i, k in enumerate(KINDS):
        fl[k] = kind == i
    fl["onehot"] = (fl["feeder"][None] == np.arange(len(FEEDERS))[:, None]).astype(float)
    return fl


def nameplate_kw(fl):
    """The flexible kW the registry claims: rated AC, charger power, battery inverter; solar is not dispatchable."""
    return np.where(fl["hvac"], fl["rated"], 0) + np.where(fl["ev_charger"], fl["ev_kw"], 0) + np.where(fl["battery"], BATT_KW, 0)


@functools.lru_cache(maxsize=8)
def weather(seed=7):
    r = np.random.default_rng(seed + 1)
    days = HIST_DAYS + 1
    tmax, x = np.empty(days), 0.0
    for d in range(days):
        x = .7 * x + r.normal(0, 2.0)
        tmax[d] = 31.5 + x
    tmax[-1] = max(tmax[:-1].max() + 1.2, 37.5) + r.normal(0, .3)          # the demo day: a heat wave hotter than any of the sixty
    cloud = r.beta(1.2, 4, days)
    return {"tmax": tmax, "tmax_fc": tmax + r.normal(0, TRUE["temp_sd"], days), "cloud": cloud,
            "cloud_fc": np.clip(cloud + r.normal(0, TRUE["cloud_sd"], days), 0, 1)}


def draws(seed, d, n):
    """All of one day's randomness, drawn before any control is known, so a re-run with a different plan replays the same day."""
    r = np.random.default_rng([seed, d, 17])
    return {"eps": r.normal(0, .08, (n, STEPS)), "base": r.normal(0, .1, (n, STEPS)), "opt": r.random((n, STEPS)), "stag": r.random(n),
            "plug": r.random(n), "arr": r.normal(0, .6, n), "kwh": r.normal(0, 1, n), "override": r.random(n), "bopt": r.random(n),
            "soc": r.normal(0, 1, n), "pv": r.normal(0, .05, n), "ev_factor": float(np.exp(r.normal(0, .12))), "ne": r.normal(0, .01, (len(FEEDERS), STEPS)),
            "miss": r.random((n, 4)), "meter": r.normal(0, .003, STEPS), "fmeter": r.normal(0, .01, (len(FEEDERS), STEPS))}


def hvac_normal(fl, T, u=None):
    """(n, STEPS) kW each air conditioner would draw with no event."""
    out = np.minimum(fl["rated"][:, None], fl["k"][:, None] * np.maximum(0, T - 22)[None])
    if u is not None:
        out = out * (1 + u["eps"])
    return out * fl["hvac"][:, None]


def day(fl, T, cloud, u, control=None, lost_at=None, mode="edge"):
    """One afternoon and evening for every enrolled home.

    control: hvac_start / hvac_end (n,) interval indices (-1 = not called), stagger (intervals over which planned releases are
    spread), ev_throttle (n, STEPS) share of charging power withheld, batt_kw (n, STEPS) discharge command.
    lost_at: (n,) interval when the device loses its cloud link (STEPS = never). mode 'edge': a device that loses the link keeps
    running the schedule it was given; 'cloud': it reverts to normal operation at once.
    """
    n = fl["n"]
    lost_at = np.full(n, STEPS) if lost_at is None else lost_at
    got = lost_at >= PUSH
    hv, ev, ba, pvk = fl["hvac"], fl["ev_charger"], fl["battery"], fl["solar"]
    base = fl["base"][:, None] * profile(HOUR)[None] * (1 + .01 * (T - 28))[None] * (1 + u["base"])
    normal = hvac_normal(fl, T, u)
    hload = normal.copy()
    out = {"hvac_called": np.zeros(n, bool), "hvac_opt": np.full(n, -1), "deficit": np.zeros(n), "rebound_kwh": np.zeros(n), "release": np.full(n, -1)}
    c = control or {}
    tt = np.arange(STEPS)[None]
    if "hvac_start" in c:
        s, e = c["hvac_start"], c["hvac_end"]
        called = (s >= 0) & hv & got
        pre = called[:, None] & fl["precool"][:, None] & (tt >= s[:, None] - 8) & (tt < s[:, None])
        hload = np.where(pre, np.minimum(fl["rated"][:, None], normal * (1 + TRUE["precool_boost"])), hload)
        end = e + np.floor(u["stag"] * c.get("stagger", 1)).astype(int)     # a staggered restore keeps some homes curtailed a little longer
        inwin = called[:, None] & (tt >= s[:, None]) & (tt < end[:, None])
        hz = fl["h0"][:, None] * np.exp(TRUE["optout_temp"] * (T - 32))[None]
        flag = inwin & (u["opt"] < hz)
        opt = np.where(flag.any(1), flag.argmax(1), STEPS)
        release = np.minimum(end, opt)
        reverted = (mode == "cloud") & (lost_at < release) & called
        release = np.where(reverted, lost_at, release)
        active = inwin & (tt < release[:, None])
        deficit = (fl["cut"][:, None] * normal * active).sum(1) * DT
        hload = np.where(active, (1 - fl["cut"][:, None]) * normal, hload)
        # recovery: after release the unit runs harder, never above its rating, until it has made up `rebound` of the deficit
        owed = fl["rebound"] * deficit * called
        for t in range(int(release[called].min()) if called.any() else STEPS, STEPS):
            extra = np.where(t >= release, np.clip(fl["rated"] - hload[:, t], 0, owed / DT), 0)
            hload[:, t] += extra
            owed -= extra * DT
        out.update(hvac_called=called, hvac_opt=np.where(called & (opt < end), opt, -1), deficit=deficit * called, rebound_kwh=fl["rebound"] * deficit * called - owed,
                   release=np.where(called, release, -1), reverted=reverted)
    # EV charging, throttled while a command holds
    plugged = ev & (u["plug"] < fl["p_plug"] * u["ev_factor"])
    a = np.round((fl["ev_arr"] + u["arr"] - 12) * 4).astype(int)
    rem = np.where(plugged, fl["ev_kwh"] * np.exp(.25 * u["kwh"]), 0.0)
    thr = c.get("ev_throttle", np.zeros((n, STEPS))) * (got & (u["override"] >= TRUE["ev_override"]))[:, None]
    if mode == "cloud":
        thr = thr * (tt < lost_at[:, None])
    stag = np.floor(u["stag"] * c.get("stagger", 1)).astype(int)
    if "ev_throttle" in c:      # the release of a throttle is spread like the thermostats'
        held = thr > 0
        last = np.where(held.any(1), STEPS - 1 - held[:, ::-1].argmax(1), -1)
        thr = np.where((tt > last[:, None]) & (tt <= last[:, None] + stag[:, None]) & (last >= 0)[:, None], np.maximum(thr, 1.0) * ((mode != "cloud") | (tt < lost_at[:, None])), thr)
    evload = np.zeros((n, STEPS))
    need0 = rem.copy()
    for t in range(STEPS):
        p = np.where(plugged & (t >= a) & (rem > 0), fl["ev_kw"] * (1 - thr[:, t]), 0.0)
        p = np.minimum(p, rem / DT)
        evload[:, t] = p
        rem -= p * DT
    out.update(plugged=plugged, ev_unserved_kwh=rem, ev_need=need0, ev_override=u["override"] < TRUE["ev_override"])
    # batteries
    soc0 = np.clip(.98 - cloud * fl["pv_ratio"] * .9 + .03 * u["soc"], fl["reserve"], 1.0)
    cap = fl["batt_kwh"] * fl["soh"]
    left = np.where(ba, (soc0 - fl["reserve"]) * cap, 0.0)
    cmd = c.get("batt_kw", np.zeros((n, STEPS))) * (got & (u["bopt"] >= TRUE["batt_optout"]))[:, None]
    if mode == "cloud":
        cmd = cmd * (tt < lost_at[:, None])
    dis = np.zeros((n, STEPS))
    for t in np.nonzero(cmd.any(0))[0]:
        p = np.minimum(np.minimum(cmd[:, t], BATT_KW), left / DT)
        dis[:, t] = p
        left -= p * DT
    out.update(soc0=soc0, soc_end=np.where(ba, fl["reserve"] + left / np.maximum(cap, 1e-9), 0), batt_kwh=dis.sum(1) * DT)
    pv = np.where(pvk, fl["kwp"] * .8 * (1 - .75 * cloud) * (1 + u["pv"]), 0)[:, None] * clear_sky(HOUR)[None]
    load = base + hload + evload - dis - pv
    out.update(load=load, hvac=hload, hvac_normal=normal, ev=evload, batt=dis, pv=pv)
    ne = fl["ne_scale"][:, None] * profile(HOUR)[None] * (1 + .035 * np.maximum(0, T - 24))[None] * (1 + u["ne"])
    out["feeder_mw"] = ne + fl["onehot"] @ load / 1000
    out["meter_mw"] = load.sum(0) / 1000
    return out


def standard_control(fl, window=EVENT, stagger=1):
    """What a program without an optimiser does: every thermostat for the whole window, every charger fully throttled, every
    battery at full power, all released together."""
    n = fl["n"]
    s, e = window
    tt = np.arange(STEPS)[None]
    inw = ((tt >= s) & (tt < e)).astype(float)
    return {"hvac_start": np.where(fl["hvac"], s, -1), "hvac_end": np.where(fl["hvac"], e, -1), "stagger": stagger,
            "ev_throttle": np.repeat(inw, n, 0) * fl["ev_charger"][:, None], "batt_kw": np.repeat(inw, n, 0) * BATT_KW * fl["battery"][:, None]}


@functools.lru_cache(maxsize=8)
def history(seed=7):
    """Sixty days of what the platform can see, with eight past events on the hottest forecasts, and the truth behind it."""
    fl, wx = fleet(seed), weather(seed)
    n = fl["n"]
    r = np.random.default_rng(seed + 2)
    T = temps(wx["tmax"])
    events = sorted(np.argsort(wx["tmax_fc"][5:HIST_DAYS])[-8:] + 5)
    feeder = np.full((HIST_DAYS, len(FEEDERS), STEPS), np.nan)
    meter = np.zeros((HIST_DAYS, STEPS))
    hvac_obs = np.full((n, HIST_DAYS), np.nan)
    ev_obs = np.full((n, HIST_DAYS, STEPS), np.nan, dtype=np.float32)
    soc_obs = np.full((n, HIST_DAYS), np.nan)
    past = []
    std = standard_control(fl)
    for d in range(HIST_DAYS):
        u = draws(seed, d, n)
        ev_day = d in events
        o = day(fl, T[d], wx["cloud"][d], u, std if ev_day else None)
        f = o["feeder_mw"] * (1 + u["fmeter"])
        f[r.random(f.shape) < .02] = np.nan
        f[r.random(len(FEEDERS)) < 1 / 120] = np.nan                 # a feeder's SCADA down for the whole day
        feeder[d] = f
        meter[d] = o["meter_mw"] * (1 + u["meter"])
        seen = u["miss"][:, 0] >= np.minimum(.9, 3 * fl["q"])
        soc_obs[:, d] = np.where(fl["battery"] & seen, o["soc0"] + r.normal(0, .015, n), np.nan)
        if not ev_day:
            hvac_obs[:, d] = np.where(fl["hvac"] & seen, o["hvac_normal"][:, 20:24].mean(1) * (1 + r.normal(0, .05, n)), np.nan)
            ev_obs[:, d] = np.where((fl["ev_charger"] & seen)[:, None], o["ev"], np.nan)
        else:
            seen_e = u["miss"][:, 1] >= np.minimum(.9, 4 * fl["q"])
            stopped = fl["battery"] & (o["batt"][:, EVENT[0]:EVENT[1]] < BATT_KW - 1e-6).any(1) & (u["bopt"] >= TRUE["batt_optout"])
            past.append({"day": d, "T": T[d], "seen": seen_e, "hvac_opt": o["hvac_opt"], "called": o["hvac_called"],
                         "deficit_obs": o["deficit"] * (1 + r.normal(0, .08, n)), "rebound_obs": o["rebound_kwh"] * (1 + r.normal(0, .15, n)),
                         "normal_obs": o["hvac_normal"][:, EVENT[0]:EVENT[1]].sum(1) * DT * (1 + r.normal(0, .05, n)),
                         "ev_active": o["plugged"] & (np.round((fl["ev_arr"] + u["arr"] - 12) * 4) < EVENT[1]), "ev_override": o["plugged"] & o["ev_override"],
                         "batt_kwh": o["batt_kwh"] * (1 + r.normal(0, .01, n)), "soc_start": o["soc0"] + r.normal(0, .015, n), "soc_end": o["soc_end"] + r.normal(0, .015, n),
                         "stopped_early": stopped, "batt_optout": fl["battery"] & (u["bopt"] < TRUE["batt_optout"])})
    quiet = [d for d in range(HIST_DAYS) if d not in events]
    limit = np.round(np.nanmax(feeder[quiet], axis=(0, 2)) * r.uniform(.98, 1.08, len(FEEDERS)), 1)     # thermal limits sit just above ordinary peaks
    return {"T": T, "events": events, "feeder": feeder, "meter": meter, "hvac_obs": hvac_obs, "ev_obs": ev_obs, "soc_obs": soc_obs, "past": past, "limit": limit}


def event_day(seed=7):
    """The demo day as it really is: weather, randomness and the load with no event (the counterfactual)."""
    fl, wx = fleet(seed), weather(seed)
    T = temps(wx["tmax"][HIST_DAYS])[0]
    u = draws(seed, HIST_DAYS, fl["n"])
    return T, float(wx["cloud"][HIST_DAYS]), u
