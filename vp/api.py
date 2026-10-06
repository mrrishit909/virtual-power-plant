"""Public API (modular monolith). Blueprint services map to: asset gateway (registration with per-row checks), forecast
service (feeder and portfolio load from forecast weather), availability engine (what each device will really give, learned
from telemetry and past events), market bidder (the bid and its policy check), dispatch optimizer (the linear programme over
device groups), edge control (schedules pushed to devices, which keep running them if the cloud link drops), settlement
(four baselines, the market's rule pays) and grid event manager (the utility's call).

    uvicorn vp.api:app          python -m core.jobs vp.api      # the worker
"""
import datetime
import functools
import time
import uuid

import numpy as np
from fastapi import Depends, Header
from fastapi.encoders import jsonable_encoder
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from core import audit, db, jobs
from core.app import Ctx, Problem, create_app, run

from . import engine as E, world as W

READ = {"fleet:read", "jobs:read"}
OPS = READ | {"fleet:write", "models:calibrate", "forecast:run", "events:write", "dispatch:run", "audit:read"}
TRADE = READ | {"bids:submit", "settlements:write", "audit:read"}
PERMISSIONS = {"viewer": READ, "operator": OPS, "trader": TRADE}
app = create_app("virtual-power-plant", PERMISSIONS)
auth = app.state.auth
IdemKey = Header(None, alias="Idempotency-Key")
TZ = datetime.timezone(datetime.timedelta(hours=-5), "CDT")
DAY0 = datetime.date(2026, 6, 17)                    # the first of the sixty days of history; the event is the day after the last
EVENT_DATE = DAY0 + datetime.timedelta(days=W.HIST_DAYS)
PREFIX = {"hvac": "TH", "ev_charger": "EV", "battery": "BT", "solar": "PV"}
LIMITS = {"hvac": (1, 10), "ev_charger": (1.4, 19.2), "battery": (1, 15), "solar": (1, 20)}


def ts(day, t):
    return datetime.datetime.combine(DAY0 + datetime.timedelta(days=day), datetime.time(12), TZ) + datetime.timedelta(minutes=15 * int(t))


def hhmm(t):
    return f"{12 + t // 4:02d}:{15 * (t % 4):02d}"


def r2(v, d=2):
    return round(float(v), d)


def worker_ctx(job):
    return Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")


def fleet(c, fid=None):
    f = c.execute("SELECT * FROM fleet WHERE fleet_id = %s" if fid else "SELECT * FROM fleet ORDER BY created_at LIMIT 1", [fid] if fid else []).fetchone()
    if not f:
        raise Problem(404 if fid else 409, "fleet_not_found" if fid else "no_fleet", "" if fid else "register a fleet first: POST /v1/assets/register")
    return f


def models(c, fid):
    rows = {r["model_name"]: r for r in c.execute("SELECT DISTINCT ON (model_name) * FROM model_artifact WHERE fleet_id = %s ORDER BY model_name, created_at DESC", [fid])}
    if {"load_forecast", "device_availability"} - rows.keys():
        raise Problem(409, "no_models", "calibrate first: POST /v1/models/calibrate")
    return rows


def event(c, eid):
    e = c.execute("SELECT * FROM dr_event WHERE event_id = %s", [eid]).fetchone()
    if not e:
        raise Problem(404, "event_not_found")
    return e


@functools.lru_cache(maxsize=16)
def plan_for(seed, bid):
    return E.plan(seed, E.calibrate(seed), bid)


@functools.lru_cache(maxsize=8)
def ladder(seed):
    """Simulation truth: the most the fleet really held flat through the window, over a ladder of bids played through the true day."""
    m, dl = E.calibrate(seed), deliverable(seed)
    cf = E.truth_counterfactual(seed)
    return max(min(b, min(E.hourly(E.delivered(seed, E.execute(seed, m, plan_for(seed, round(float(b), 1))), cf)))) for b in np.linspace(dl["p10"] * .8, dl["p90"] * 1.2, 9))


@functools.lru_cache(maxsize=8)
def deliverable(seed):
    return E.deliverable(seed, E.calibrate(seed))


# ---------------------------------------------------------------- asset gateway

class Generate(BaseModel):
    seed: int = Field(7, ge=0, le=10 ** 6)


class Row(BaseModel):
    ref: str = Field(min_length=1, max_length=40)
    kind: str = Field(max_length=20)
    feeder: str = Field(max_length=10)
    nameplate_kw: float
    kwh: float | None = Field(None, description="batteries: usable energy on the nameplate")
    reserve: float | None = Field(None, description="batteries: the backup reserve the owner keeps, 0-1")


class RegisterIn(BaseModel):
    external_ref: str = Field(min_length=1, max_length=60)
    name: str = Field("Residential VPP program", max_length=120)
    generate: Generate | None = None
    rows: list[Row] | None = Field(None, max_length=2000)


@app.post("/v1/assets/register", status_code=202, tags=["assets"], summary="Register devices. `generate` enrols the synthetic 10,000-device fleet with sixty days of telemetry in a background job; `rows` adds devices to an existing fleet, each row checked on its own, as commissioning (not dispatched until they have telemetry)")
def register(body: RegisterIn, ctx: Ctx = Depends(auth("fleet:write")), idem: str | None = IdemKey):
    if (body.generate is None) == (body.rows is None):
        raise Problem(422, "generate_or_rows", "send exactly one of generate or rows")

    def work(c):
        f = c.execute("SELECT * FROM fleet WHERE external_ref = %s", [body.external_ref]).fetchone()
        if body.generate:
            if f:
                raise Problem(409, "fleet_exists")
            return 202, jobs.enqueue(c, ctx, "fleet.generate", body.model_dump(include={"external_ref", "name", "generate"}))
        if not f:
            raise Problem(404, "fleet_not_found", f"no fleet '{body.external_ref}'")
        existing = {r["external_ref"] for r in c.execute("SELECT external_ref FROM asset WHERE fleet_id = %s", [f["fleet_id"]])}
        accepted, rejected = [], []
        for r in body.rows:
            why = check_row(r, existing)
            if why:
                rejected.append({"ref": r.ref, "why": why})
                continue
            existing.add(r.ref)
            aid = uuid.uuid5(ctx.tenant_id, f"asset-{r.ref}")
            attrs = {"nameplate_kw": r.nameplate_kw, **({"kwh": r.kwh, "reserve": r.reserve if r.reserve is not None else .2} if r.kind == "battery" else {})}
            c.execute("INSERT INTO asset (asset_id, tenant_id, external_ref, name, fleet_id, kind, feeder) VALUES (%s,%s,%s,%s,%s,%s,%s)", [aid, ctx.tenant_id, r.ref, r.ref, f["fleet_id"], r.kind, r.feeder])
            c.execute("INSERT INTO asset_capability (asset_capability_id, tenant_id, asset_id, status, attributes) VALUES (%s,%s,%s,'commissioning',%s)", [uuid.uuid7(), ctx.tenant_id, aid, Jsonb(attrs)])
            accepted.append({"ref": r.ref, "kind": r.kind, "feeder": r.feeder, "status": "commissioning"})
        audit.record(c, ctx, "assets.registered", "fleet", f["fleet_id"], {"accepted": len(accepted), "rejected": len(rejected)})
        return 201, {"fleet_id": f["fleet_id"], "accepted": accepted, "rejected": rejected,
                     "note": "new devices are commissioning: they are not dispatched or bid until they have fourteen days of telemetry"}
    return run(ctx, idem, body, work)


def check_row(r, existing):
    if r.ref in existing:
        return "duplicate device reference"
    if r.kind not in W.KINDS:
        return f"unknown device kind '{r.kind}' (expected one of {', '.join(W.KINDS)})"
    if r.feeder not in W.FEEDERS:
        return f"feeder '{r.feeder}' is not in this territory"
    lo, hi = LIMITS[r.kind]
    if not lo <= r.nameplate_kw <= hi:
        return f"{r.nameplate_kw} kW is outside {lo}-{hi} kW for a residential {r.kind.replace('_', ' ')}"
    if r.kind == "battery":
        if not r.kwh or not 1 <= r.kwh <= 40:
            return "a battery needs its usable kWh (1-40)"
        if r.reserve is not None and not 0 <= r.reserve < 1:
            return "backup reserve must be between 0 and 1"
    return None


@jobs.handler("fleet.generate")
def generate_job(c, job):
    t, p = job["tenant_id"], job["payload"]
    seed = p["generate"]["seed"]
    fl, h = W.fleet(seed), W.history(seed)
    fid = uuid.uuid5(t, f"fleet-{p['external_ref']}")
    c.execute("INSERT INTO fleet (fleet_id, tenant_id, external_ref, name, seed) VALUES (%s,%s,%s,%s,%s)", [fid, t, p["external_ref"], p["name"], seed])
    db.load(c, "feeder_constraint", ["fleet_id", "feeder", "limit_mw", "tenant_id"], [(fid, f, float(h["limit"][i]), t) for i, f in enumerate(W.FEEDERS)])
    assets, caps = [], []
    for i in range(fl["n"]):
        kind = W.KINDS[fl["kind"][i]]
        ref = f"{PREFIX[kind]}-{i + 1:05d}"
        aid = uuid.uuid5(t, f"asset-{ref}")
        assets.append((aid, t, ref, ref, fid, kind, W.FEEDERS[fl["feeder"][i]]))
        attrs = {"hvac": {"nameplate_kw": float(fl["rated"][i])}, "ev_charger": {"nameplate_kw": float(fl["ev_kw"][i])},
                 "battery": {"nameplate_kw": W.BATT_KW, "kwh": float(fl["batt_kwh"][i]), "reserve": float(fl["reg_reserve"][i])}, "solar": {"kwp": round(float(fl["kwp"][i]), 2)}}[kind]
        caps.append((uuid.uuid5(t, f"cap-{ref}"), t, aid, "enrolled", Jsonb(attrs)))
    db.load(c, "asset", ["asset_id", "tenant_id", "external_ref", "name", "fleet_id", "kind", "feeder"], assets)
    db.load(c, "asset_capability", ["asset_capability_id", "tenant_id", "asset_id", "status", "attributes"], caps)
    rows = [(fid, s, ts(d, k), None if not np.isfinite(v) else float(v), t, "scada" if s != "portfolio_meter" else "ami")
            for d in range(W.HIST_DAYS) for s, series in [*zip(W.FEEDERS, h["feeder"][d]), ("portfolio_meter", h["meter"][d])] for k, v in enumerate(series)]
    db.load(c, "telemetry", ["fleet_id", "series", "ts", "mw", "tenant_id", "source"], rows)
    gaps = sum(1 for r in rows if r[3] is None)
    audit.record(c, worker_ctx(job), "fleet.generated", "fleet", fid, {"devices": fl["n"], "seed": seed, "telemetry_rows": len(rows), "gaps": gaps})
    return {"fleet_id": fid, "devices": fl["n"], "by_kind": {k: int(fl[k].sum()) for k in W.KINDS}, "nameplate_mw": r2(W.nameplate_kw(fl).sum() / 1000, 1),
            "telemetry_rows": len(rows), "telemetry_gaps": gaps, "past_events": len(h["events"]), "days": W.HIST_DAYS}


@app.get("/v1/fleet/availability", tags=["availability"], summary="The fleet by kind and feeder: nameplate as registered, what the availability models learned, and the latest event's deliverable")
def availability(fleet_id: uuid.UUID | None = None, ctx: Ctx = Depends(auth("fleet:read"))):
    with db.tx(ctx.tenant_id) as c:
        f = fleet(c, fleet_id)
        rows = c.execute("""SELECT a.kind, a.feeder, ac.status, count(*) AS n, sum(coalesce((ac.attributes->>'nameplate_kw')::float, 0)) AS kw,
                                   sum(coalesce((ac.attributes->>'kwh')::float, 0)) AS kwh
                              FROM asset a JOIN asset_capability ac USING (asset_id) WHERE a.fleet_id = %s GROUP BY 1, 2, 3""", [f["fleet_id"]]).fetchall()
        limits = {r["feeder"]: r["limit_mw"] for r in c.execute("SELECT feeder, limit_mw FROM feeder_constraint WHERE fleet_id = %s", [f["fleet_id"]])}
        m = c.execute("SELECT version, params, metrics FROM model_artifact WHERE fleet_id = %s AND model_name = 'device_availability' ORDER BY created_at DESC LIMIT 1", [f["fleet_id"]]).fetchone()
        ev = c.execute("SELECT event_id, external_ref, deliverable, status FROM dr_event WHERE fleet_id = %s ORDER BY created_at DESC LIMIT 1", [f["fleet_id"]]).fetchone()
    by_kind = {k: {"enrolled": 0, "commissioning": 0, "nameplate_mw": 0.0, "battery_mwh": 0.0} for k in W.KINDS}
    for r in rows:
        k = by_kind[r["kind"]]
        k[r["status"]] += r["n"]
        if r["status"] == "enrolled":
            k["nameplate_mw"] += r["kw"] / 1000
            k["battery_mwh"] += r["kwh"] / 1000
    feeders = [{"feeder": fd, "limit_mw": limits.get(fd), "devices": sum(r["n"] for r in rows if r["feeder"] == fd and r["status"] == "enrolled"),
                "flexible_nameplate_mw": r2(sum(r["kw"] for r in rows if r["feeder"] == fd and r["status"] == "enrolled" and r["kind"] != "solar") / 1000)} for fd in W.FEEDERS]
    flex = sum(v["nameplate_mw"] for k, v in by_kind.items() if k != "solar")
    out = {"fleet_id": f["fleet_id"], "name": f["name"], "devices": sum(r["n"] for r in rows), "flexible_nameplate_mw": r2(flex, 1),
           "by_kind": {k: {**v, "nameplate_mw": r2(v["nameplate_mw"]), "battery_mwh": r2(v["battery_mwh"])} for k, v in by_kind.items()}, "feeders": feeders, "learned": None, "latest_event": None}
    if m:
        out["learned"] = {"version": m["version"], **m["params"]}
    if ev:
        d = ev["deliverable"]
        out["latest_event"] = {"event_id": ev["event_id"], "external_ref": ev["external_ref"], "status": ev["status"], "p10_mw": d["p10"], "p50_mw": d["p50"], "p90_mw": d["p90"], "nameplate_mw": r2(flex, 1)}
    return jsonable_encoder(out)


# ---------------------------------------------------------------- availability engine and forecast service

class FleetIn(BaseModel):
    fleet_id: uuid.UUID


@app.post("/v1/models/calibrate", status_code=201, tags=["models"], summary="(+) Fit the load forecaster and the device availability models to sixty days of telemetry and eight past events; back-test them; store both as versioned models")
def calibrate(body: FleetIn, ctx: Ctx = Depends(auth("models:calibrate")), idem: str | None = IdemKey):
    def work(c):
        f = fleet(c, body.fleet_id)
        seed = f["seed"]
        t0 = time.perf_counter()
        m = E.calibrate(seed)
        secs = time.perf_counter() - t0
        h, fl = W.history(seed), W.fleet(seed)
        gaps = c.execute("SELECT count(*) FILTER (WHERE mw IS NULL) AS gaps, count(*) AS n FROM telemetry WHERE fleet_id = %s", [f["fleet_id"]]).fetchone()
        ver = f"{E.VERSION}-{int(time.time() * 1000)}"
        d = m["diagnostics"]
        avail_params = {"setpoint_cut": r2(m["cut"], 3), "rebound_share": r2(m["rebound"], 3), "give_up_h0": r2(m["h0"], 4), "give_up_per_degree": r2(m["beta"], 3),
                        "ev_override": r2(m["ev_override"], 3), "battery_optout": r2(m["batt_optout"], 3), "hvac_backtest_scale": r2(m["hvac_scale"], 4),
                        "fleet_battery_mwh_fitted": r2(m["cap"][fl["battery"]].sum() / 1000), "fleet_battery_mwh_nameplate": r2(fl["batt_kwh"][fl["battery"]].sum() / 1000),
                        "reserves_corrected": int((fl["battery"] & (np.abs(m["reserve"] - fl["reg_reserve"]) > .01)).sum()), "performance_factor": r2(m["perf_factor"], 3)}
        for name, params, metrics, inputs in (
                ("load_forecast", {"form": "per feeder and interval: a + b T + c T^2 + d cloud", "temp_forecast_sd": r2(m["temp_sd"]), "cloud_forecast_sd": r2(m["cloud_sd"])},
                 {"quiet_days": m["quiet_days"], "telemetry_gaps": gaps["gaps"]}, ["temperature forecast", "cloud forecast", "interval of day"]),
                ("device_availability", avail_params, {"diagnostics": d, "backtest": m["backtest"]}, ["thermostat draw by day", "past event responses", "charger sessions", "battery state of charge"])):
            c.execute("INSERT INTO model_artifact (model_id, tenant_id, model_name, version, artifact_uri, feature_schema, metrics, fleet_id, params) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                      [uuid.uuid7(), ctx.tenant_id, name, ver, f"memory://calibrate/{name}/{ver}", Jsonb({"inputs": inputs}), Jsonb(jsonable_encoder(metrics)), f["fleet_id"], Jsonb(params)])
        audit.record(c, ctx, "models.calibrated", "model_artifact", ver, {"past_events": m["past_events"], "stale_reserves_found": d["stale_reserves"]["found"]})
        temps = list(range(30, 42))
        return 201, {"version": ver, "seconds": r2(secs, 1), "history": {"days": W.HIST_DAYS, "quiet_days": m["quiet_days"], "telemetry_rows": gaps["n"], "telemetry_gaps": gaps["gaps"],
                                                                         "past_events": [{"date": (DAY0 + datetime.timedelta(days=int(p["day"]))).isoformat(), "high_c": r2(p["T"].max(), 1)} for p in h["past"]]},
                     "fitted": avail_params, "diagnostics": d, "backtest": m["backtest"],
                     "give_up_curve": [{"temp_c": T, "fitted": r2(m["h0"] * np.exp(m["beta"] * (T - 32)), 4), "truth": r2(fl["h0"][fl["hvac"]].mean() * np.exp(W.TRUE["optout_temp"] * (T - 32)), 4)} for T in temps],
                     "simulation_truth": {"what": "the fleet's hidden behaviour, which no fit sees; shown only to judge the fits", "setpoint_cut": r2(fl["cut"][fl["hvac"]].mean(), 3), "rebound_share": r2(fl["rebound"][fl["hvac"]].mean(), 3),
                                          "ev_override": W.TRUE["ev_override"], "battery_mwh": r2((fl["batt_kwh"] * fl["soh"])[fl["battery"]].sum() / 1000), "stale_reserves": d["stale_reserves"]["in_registry"]},
                     "how": "air-conditioner draw per home by least squares on the temperature at 17:30, shrunk to the fleet slope and capped at the registered rating; the setpoint cut, rebound and give-up hazard (discrete-time, log-linear in temperature, with a gamma-Poisson frailty per home) from eight past events; EV charging per interval from ordinary days, shrunk to the fleet profile; battery capacity from kWh delivered per point of charge and the real reserve from where each battery stopped; the load forecaster per feeder and interval on ordinary days only; every fleet-level prediction back-tested on the past events"}
    return run(ctx, idem, body, work)


@app.post("/v1/forecasts", status_code=201, tags=["forecast"], summary="(+) Tomorrow's feeder and portfolio load from the weather forecast, with an 80% band, against each feeder's thermal limit and the 10-in-10 average")
def make_forecast(body: FleetIn, ctx: Ctx = Depends(auth("forecast:run")), idem: str | None = IdemKey):
    def work(c):
        f = fleet(c, body.fleet_id)
        models(c, f["fleet_id"])
        seed = f["seed"]
        m, wx, h = E.calibrate(seed), W.weather(seed), W.history(seed)
        fc = E.forecast(seed, m)
        cf = E.truth_counterfactual(seed)
        fid = uuid.uuid7()
        F = len(W.FEEDERS)
        names = [*W.FEEDERS, "portfolio_meter"]
        db.load(c, "forecast", ["forecast_id", "tenant_id", "fleet_id", "series", "ts", "p10", "p50", "p90", "ten_of_ten", "model_version"],
                [(fid, ctx.tenant_id, f["fleet_id"], names[s], ts(W.HIST_DAYS, t), float(fc["p10"][s, t]), float(fc["p50"][s, t]), float(fc["p90"][s, t]), float(fc["ten_of_ten"][s, t]), m["version"]) for s in range(F + 1) for t in range(W.STEPS)])
        feeders = []
        for i, fd in enumerate(W.FEEDERS):
            t = int(np.argmax(fc["p50"][i]))
            feeders.append({"feeder": fd, "limit_mw": float(h["limit"][i]), "peak_p50_mw": r2(fc["p50"][i, t]), "peak_p90_mw": r2(fc["p90"][i, t]), "peak_at": hhmm(t),
                            "over_mw": r2(fc["p50"][i, t] - h["limit"][i]), "ten_of_ten_peak_mw": r2(np.nanmax(fc["ten_of_ten"][i])), "truth_peak_mw": r2(cf["feeder_mw"][i].max())})
        sys_p50, sys_truth = fc["p50"][:F].sum(0), cf["feeder_mw"].sum(0)
        audit.record(c, ctx, "forecast.made", "forecast", fid, {"date": EVENT_DATE.isoformat(), "feeders_over": sum(x["over_mw"] > 0 for x in feeders)})
        return 201, {"forecast_id": fid, "date": EVENT_DATE.isoformat(), "high_forecast_c": r2(wx["tmax_fc"][W.HIST_DAYS], 1), "cloud_forecast": r2(wx["cloud_fc"][W.HIST_DAYS]),
                     "hottest_day_in_history_c": r2(wx["tmax"][:W.HIST_DAYS].max(), 1), "feeders": feeders,
                     "portfolio": [{"t": hhmm(t), "p10": r2(fc["p10"][F, t]), "p50": r2(fc["p50"][F, t]), "p90": r2(fc["p90"][F, t]), "ten_of_ten": r2(fc["ten_of_ten"][F, t]), "truth": r2(cf["meter_mw"][t])} for t in range(W.STEPS)],
                     "system_peak": {"p50_mw": r2(sys_p50.max()), "at": hhmm(int(np.argmax(sys_p50))), "ten_of_ten_mw": r2(np.nansum(fc["ten_of_ten"][:F], 0).max()), "truth_mw": r2(sys_truth.max()), "truth_at": hhmm(int(np.argmax(sys_truth)))},
                     "simulation_truth": {"what": "the day as it really came, with no event: true weather, true devices", "high_c": r2(wx["tmax"][W.HIST_DAYS], 1)},
                     "model_version": m["version"]}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- grid event manager and market bidder

class EventIn(BaseModel):
    fleet_id: uuid.UUID
    external_ref: str = Field(min_length=1, max_length=60)
    starts_at: datetime.datetime
    ends_at: datetime.datetime


@app.post("/v1/events/demand-response", status_code=201, tags=["events"], summary="Record the utility's call for a demand-response event; returns the feeders over their limits, the fleet's deliverable distribution and the bid it supports")
def create_event(body: EventIn, ctx: Ctx = Depends(auth("events:write")), idem: str | None = IdemKey):
    window = (ts(W.HIST_DAYS, W.EVENT[0]), ts(W.HIST_DAYS, W.EVENT[1]))
    if (body.starts_at, body.ends_at) != window:
        raise Problem(422, "window_not_modelled", f"this slice models one window: {window[0].isoformat()} to {window[1].isoformat()}")

    def work(c):
        f = fleet(c, body.fleet_id)
        models(c, f["fleet_id"])
        if c.execute("SELECT 1 FROM dr_event WHERE external_ref = %s", [body.external_ref]).fetchone():
            raise Problem(409, "event_exists")
        seed = f["seed"]
        m, h = E.calibrate(seed), W.history(seed)
        dl = deliverable(seed)
        fc = E.forecast(seed, m)
        over = [{"feeder": fd, "forecast_peak_mw": r2(fc["p50"][i].max()), "limit_mw": float(h["limit"][i]), "relief_needed_mw": r2(fc["p50"][i].max() - h["limit"][i])}
                for i, fd in enumerate(W.FEEDERS) if fc["p50"][i].max() > h["limit"][i]]
        plate = m["nameplate_mw"]
        hist, edges = np.histogram(dl["draws"], bins=16)
        stored = {k: r2(dl[k]) for k in ("p10", "p25", "p50", "p90")} | {"draws": [r2(x, 3) for x in dl["draws"]], "recommended_bid": dl["recommended_bid"]}
        eid = uuid.uuid5(ctx.tenant_id, f"event-{body.external_ref}")
        c.execute("INSERT INTO dr_event (event_id, tenant_id, fleet_id, external_ref, starts_at, ends_at, status, deliverable, created_by) VALUES (%s,%s,%s,%s,%s,%s,'called',%s,%s)",
                  [eid, ctx.tenant_id, f["fleet_id"], body.external_ref, body.starts_at, body.ends_at, Jsonb(stored), ctx.actor_id])
        audit.record(c, ctx, "event.called", "dr_event", eid, {"window": "17:00-20:00", "feeders_over": len(over), "p50_mw": r2(dl["p50"])})
        return 201, {"event_id": eid, "external_ref": body.external_ref, "window": f"{EVENT_DATE.isoformat()} 17:00-20:00", "feeders_over_limit": over,
                     "deliverable": {**{k: r2(dl[k]) for k in ("p10", "p25", "p50", "p90")}, "by_kind_p50": {k: r2(v) for k, v in dl["by_kind_p50"].items()},
                                     "histogram": [{"mw": r2((edges[i] + edges[i + 1]) / 2), "n": int(hist[i])} for i in range(len(hist))]},
                     "nameplate_mw": r2(plate, 1), "performance_factor_bid_mw": r2(m["perf_factor"] * plate, 1), "performance_factor": r2(m["perf_factor"], 3),
                     "recommended_bid_mw": dl["recommended_bid"], "bid_quantile": E.Q_BID, "prices": W.PRICES, "policy": {"max_bid_without_override_mw": r2(dl["p50"]), "hard_cap_mw": r2(dl["p90"])},
                     "simulation_truth": {"what": "the most the fleet really held flat through 17:00-20:00, found by playing a ladder of bids through the true day", "most_it_could_hold_mw": r2(ladder(seed))},
                     "how": "flat MW the fleet can hold through the window with every thermostat called, every charger throttled and batteries filling the weakest intervals; 300 draws over the temperature and cloud forecast errors, the day-to-day swing in EV plug-ins and the models' own back-tested error; the bid is the 25th percentile, where a marginal MW's capacity payment equals its expected shortfall penalty"}
    return run(ctx, idem, body, work)


class BidIn(BaseModel):
    event_id: uuid.UUID
    mw: float = Field(gt=0, le=500)
    override_reason: str | None = Field(None, min_length=10, max_length=300)


@app.post("/v1/bids", status_code=201, tags=["market"], summary="Submit the capacity bid for each hour of the event; refused above the P50 deliverable without a reason, and above P90 always")
def bid(body: BidIn, ctx: Ctx = Depends(auth("bids:submit")), idem: str | None = IdemKey):
    def work(c):
        e = event(c, body.event_id)
        d = e["deliverable"]
        if body.mw > d["p90"]:
            raise Problem(409, "bid_above_p90", f"{body.mw} MW is above the fleet's 90th percentile ({d['p90']} MW): refused with or without a reason")
        if body.mw > d["p50"] and not body.override_reason:
            raise Problem(409, "bid_exceeds_deliverable", f"{body.mw} MW is more than the fleet delivers on a median day ({d['p50']} MW); send override_reason to bid above it")
        if c.execute("SELECT 1 FROM market_bid WHERE event_id = %s", [e["event_id"]]).fetchone():
            raise Problem(409, "already_bid")
        draws = np.array(d["draws"])
        q = float((draws < body.mw).mean())
        short = np.maximum(0, body.mw - draws).mean() * 3
        for hr in range(3):
            c.execute("INSERT INTO market_bid (bid_id, tenant_id, event_id, hour_start, mw, status, quantile, override_reason, submitted_by) VALUES (%s,%s,%s,%s,%s,'submitted',%s,%s,%s)",
                      [uuid.uuid7(), ctx.tenant_id, e["event_id"], ts(W.HIST_DAYS, W.EVENT[0] + 4 * hr), body.mw, q, body.override_reason, ctx.actor_id])
        c.execute("UPDATE dr_event SET status = 'bid' WHERE event_id = %s", [e["event_id"]])
        audit.record(c, ctx, "bid.submitted", "dr_event", e["event_id"], {"mw": body.mw, "probability_short": r2(q, 3)})
        return 201, {"event_id": e["event_id"], "hours": ["17:00", "18:00", "19:00"], "mw": body.mw, "probability_short": r2(q, 3), "expected_shortfall_mwh": r2(short),
                     "capacity_payment": r2(W.PRICES["capacity"] * body.mw * 3, 0), "expected_penalty": r2(W.PRICES["penalty"] * short, 0)}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- dispatch optimizer

class OptimizeIn(BaseModel):
    event_id: uuid.UUID


def score(seed, o, cf, limits):
    d = E.delivered(seed, o, cf)
    over = o["feeder_mw"][:, E.HORIZON[0]:E.HORIZON[1]] - limits[:, None]
    worst = int(np.argmax(over.max(1)))
    return {"by_hour_mw": [r2(x) for x in E.hourly(d)], "mwh": r2(d[E.EV0:E.EV1].sum() * W.DT), "worst_feeder": W.FEEDERS[worst], "worst_over_mw": r2(over.max()),
            "after_event_peak_over_mw": r2(over[:, E.EV1 - E.HORIZON[0]:].max())}


@app.post("/v1/dispatch/optimize", status_code=201, tags=["dispatch"], summary="Plan the event: a linear programme over device groups that holds the bid at least cost (comfort, deferral, battery wear) and keeps every feeder under its limit through the rebound; stored with every interval")
def optimize(body: OptimizeIn, ctx: Ctx = Depends(auth("dispatch:run")), idem: str | None = IdemKey):
    def work(c):
        e = event(c, body.event_id)
        b = c.execute("SELECT mw FROM market_bid WHERE event_id = %s LIMIT 1", [e["event_id"]]).fetchone()
        if not b:
            raise Problem(409, "no_bid", "submit the bid first: POST /v1/bids")
        f = fleet(c, e["fleet_id"])
        seed = f["seed"]
        m, h, fl = E.calibrate(seed), W.history(seed), W.fleet(seed)
        t0 = time.perf_counter()
        p = plan_for(seed, float(b["mw"]))
        secs = time.perf_counter() - t0
        pid = uuid.uuid7()
        F = len(W.FEEDERS)
        ivals = []
        for fi, fd in enumerate(W.FEEDERS):
            for t in range(E.EV1 - E.EV0):
                tsv = ts(W.HIST_DAYS, E.EV0 + t)
                if p["ev_kw"][fi, t] > 1:
                    ivals.append((pid, tsv, fd, "ev_chargers", float(p["ev_kw"][fi, t]), ctx.tenant_id))
                for g, name in enumerate(("batteries_healthy", "batteries_middling", "batteries_worn")):
                    if p["batt_kw"][fi, g, t] > 1:
                        ivals.append((pid, tsv, fd, name, float(p["batt_kw"][fi, g, t]), ctx.tenant_id))
            for k, (s, en) in enumerate(E.WINDOWS):
                if p["y"][fi, k] > 1e-3:
                    ivals.append((pid, ts(W.HIST_DAYS, s), fd, f"thermostats_{hhmm(s)}-{hhmm(en)}", float(p["y"][fi, k]), ctx.tenant_id))
        fc = E.forecast(seed, m)
        L = fc["p50"][:F]
        exp = E.planned_device_kw(seed, m, p)
        cf = E.truth_counterfactual(seed)
        truth_plan = score(seed, E.execute(seed, m, p), cf, h["limit"])
        T, cloud, u = W.event_day(seed)
        truth_all = score(seed, W.day(fl, T, cloud, u, W.standard_control(fl)), cf, h["limit"])
        policy = {"meets_bid": bool(p["shortfall_mw"].max() < .05), "feeders_within_limits": bool(p["overload_mw"].max() < .05)}
        policy["status"] = "ready" if all(policy.values()) else "review"
        metrics = {"seconds": secs, "policy": policy, "expected_mw": p["expected_mw"].tolist(), "battery_mwh_planned": p["battery_mwh_planned"], "truth_plan": truth_plan}
        c.execute("INSERT INTO dispatch_plan (plan_id, tenant_id, event_id, bid_mw, cost_usd, model_version, metrics, created_by) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                  [pid, ctx.tenant_id, e["event_id"], float(b["mw"]), p["cost"], m["version"], Jsonb(jsonable_encoder(metrics)), ctx.actor_id])
        db.load(c, "dispatch_interval", ["plan_id", "ts", "feeder", "device_group", "kw", "tenant_id"], ivals)
        c.execute("UPDATE dr_event SET status = 'planned' WHERE event_id = %s", [e["event_id"]])
        audit.record(c, ctx, "dispatch.planned", "dispatch_plan", pid, {"bid_mw": float(b["mw"]), "cost_usd": r2(p["cost"], 0), "policy": policy["status"]})
        kinds = {"thermostats": fl["hvac"], "ev_chargers": fl["ev_charger"], "batteries": fl["battery"]}
        return 201, {"plan_id": pid, "event_id": e["event_id"], "bid_mw": float(b["mw"]), "cost_usd": r2(p["cost"], 0), "seconds": r2(secs, 2), "policy": policy,
                     "thermostats_called": p["hvac_called"], "cohorts": [{"window": f"{hhmm(s)}-{hhmm(en)}", "share": r2(p["y"][:, k].mean(), 3)} for k, (s, en) in enumerate(E.WINDOWS) if p["y"][:, k].sum() > 1e-3],
                     "battery_mwh": {"planned": r2(p["battery_mwh_planned"]), "available": r2(p["battery_mwh_available"])}, "battery_cost_per_kwh": [r2(x, 3) for x in p["tiers_cost"]],
                     "ev_deferred_mwh": r2(p["ev_kw"].sum() * W.DT / 1000), "release_spread_minutes": 15 * E.STAGGER,
                     "schedule": [{"t": hhmm(t), **{k: r2(exp[mask, t].sum() / 1000) for k, mask in kinds.items()}} for t in range(E.EV0 - 4, E.HORIZON[1])],
                     "feeders": [{"feeder": fd, "limit_mw": float(h["limit"][i]), "forecast_peak_mw": r2(L[i, E.HORIZON[0]:E.HORIZON[1]].max()), "planned_peak_mw": r2(p["planned_feeder_mw"][i].max()),
                                  "residual_overload_mw": r2(p["overload_mw"][i].max())} for i, fd in enumerate(W.FEEDERS)],
                     "simulation_truth": {"what": "the plan and the program's usual 'call everything, release together' played through the true day, no outage", "plan": truth_plan, "call_everything": truth_all},
                     "how": "scipy linprog (HiGHS): per feeder, six thermostat cohorts (which hours each home is curtailed), charger throttling and batteries by health tier; holds the bid every 15 minutes net of rebound; keeps every feeder under its limit from 17:00 to 23:00 with the rebound modelled as the owed energy coming back over two hours after a release spread over two hours; costs a comfort incentive, a deferral credit and battery wear priced by the fitted capacity (worn batteries cost more per kWh); each battery then follows its tier's profile scaled to its own usable energy"}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- edge control: the event as it runs

class LossIn(BaseModel):
    feeder: str = Field(max_length=10)
    at: str = Field(pattern=r"^\d{2}:\d{2}$")


class ExecuteIn(BaseModel):
    comms_loss: LossIn | None = None
    mode: str = Field("edge", pattern="^(edge|cloud)$", description="edge: devices keep running the schedule they were given; cloud: devices revert when the link drops")
    review_note: str | None = Field(None, min_length=10, max_length=300, description="required when the plan's policy check says review")


@app.post("/v1/events/{event_id}/execute", status_code=202, tags=["events"], summary="(+) Push the plan's schedules to the devices and run the event in a background job, optionally losing the cloud link to one feeder part-way through; the cloud re-plans from what it can still see")
def execute(event_id: uuid.UUID, body: ExecuteIn, ctx: Ctx = Depends(auth("dispatch:run")), idem: str | None = IdemKey):
    at = None
    if body.comms_loss:
        if body.comms_loss.feeder not in W.FEEDERS:
            raise Problem(422, "unknown_feeder")
        hh, mm = map(int, body.comms_loss.at.split(":"))
        at = (hh - 12) * 4 + mm // 15
        if not E.EV0 <= at < E.EV1 or mm % 15:
            raise Problem(422, "loss_outside_event", "give a quarter hour inside 17:00-20:00")

    def work(c):
        e = event(c, event_id)
        pl = c.execute("SELECT plan_id, metrics FROM dispatch_plan WHERE event_id = %s ORDER BY created_at DESC LIMIT 1", [event_id]).fetchone()
        if not pl:
            raise Problem(409, "no_plan", "plan first: POST /v1/dispatch/optimize")
        if e["status"] in ("executed", "settled"):
            raise Problem(409, "already_executed")
        if pl["metrics"]["policy"]["status"] == "review" and not body.review_note:
            raise Problem(409, "plan_needs_review", "the plan does not keep every feeder inside its limit at the forecast peak; a person must accept that with review_note before it runs")
        if body.review_note:
            audit.record(c, ctx, "dispatch.review_accepted", "dispatch_plan", pl["plan_id"], {"note": body.review_note})
        return 202, jobs.enqueue(c, ctx, "event.execute", {"event_id": str(event_id), "lost_feeder": body.comms_loss.feeder if body.comms_loss else None, "at": at, "mode": body.mode})
    return run(ctx, idem, body, work)


@jobs.handler("event.execute")
def execute_job(c, job):
    p = job["payload"]
    t = job["tenant_id"]
    e = event(c, uuid.UUID(p["event_id"]))
    pl = c.execute("SELECT * FROM dispatch_plan WHERE event_id = %s ORDER BY created_at DESC LIMIT 1", [e["event_id"]]).fetchone()
    f = fleet(c, e["fleet_id"])
    seed = f["seed"]
    m, h, fl = E.calibrate(seed), W.history(seed), W.fleet(seed)
    plan = plan_for(seed, float(pl["bid_mw"]))
    lf = W.FEEDERS.index(p["lost_feeder"]) if p["lost_feeder"] else None
    at = p["at"] or W.STEPS
    cf = E.truth_counterfactual(seed)
    o = E.execute(seed, m, plan, lf, at, p["mode"])
    alt = {"cloud" if p["mode"] == "edge" else "edge": E.execute(seed, m, plan, lf, at, "cloud" if p["mode"] == "edge" else "edge")} if lf is not None else {}
    clean = E.execute(seed, m, plan)
    T, cloud, u = W.event_day(seed)
    meter = o["meter_mw"] * (1 + u["meter"])
    asset_ids = [uuid.uuid5(t, f"asset-{PREFIX[W.KINDS[k]]}-{i + 1:05d}") for i, k in enumerate(fl["kind"])]
    ctl = o["control"]
    sent = ts(W.HIST_DAYS, W.PUSH)
    cmds, resp = [], []
    win = slice(E.EV0, E.EV1)
    dk = np.where(fl["hvac"], (cf["hvac"] - o["hvac"])[:, win].sum(1), 0) + np.where(fl["ev_charger"], (cf["ev"] - o["ev"])[:, win].sum(1), 0) + o["batt"][:, win].sum(1)
    for i in range(fl["n"]):
        kind = W.KINDS[fl["kind"][i]]
        if kind == "hvac" and ctl["hvac_start"][i] >= 0:
            payload = {"setpoint_offset_c": 2, "from": hhmm(ctl["hvac_start"][i]), "to": hhmm(ctl["hvac_end"][i]), "release_within_min": 15 * E.STAGGER}
        elif kind == "ev_charger" and ctl["ev_throttle"][i, win].any():
            payload = {"withhold_share": [r2(x) for x in ctl["ev_throttle"][i, win]]}
        elif kind == "battery" and ctl["batt_kw"][i, win].any():
            payload = {"discharge_kw": [r2(x) for x in ctl["batt_kw"][i, win]]}
        else:
            continue
        lost = o["lost"][i] < W.STEPS
        cmds.append((uuid.uuid5(pl["plan_id"], str(i)), t, pl["plan_id"], asset_ids[i], Jsonb({"kind": kind, **payload}), "edge_schedule", sent, ts(W.HIST_DAYS, E.EV1 + E.STAGGER), True))
        resp.append((pl["plan_id"], asset_ids[i], float(dk[i] * W.DT), ts(W.HIST_DAYS, o["hvac_opt"][i]) if kind == "hvac" and o["hvac_opt"][i] >= 0 else None,
                     ts(W.HIST_DAYS, o["lost"][i]) if lost else None, ("edge_schedule" if p["mode"] == "edge" else "reverted") if lost else None, float(o["rebound_kwh"][i]), t))
    db.load(c, "control_command", ["command_id", "tenant_id", "plan_id", "asset_id", "payload", "delivery", "sent_at", "valid_until", "acked"], cmds)
    db.load(c, "response_event", ["plan_id", "asset_id", "delivered_kwh", "gave_up_at", "link_lost_at", "fallback", "rebound_kwh", "tenant_id"], resp)
    db.load(c, "telemetry", ["fleet_id", "series", "ts", "mw", "tenant_id", "source"],
            [(f["fleet_id"], s, ts(W.HIST_DAYS, k), float(v), t, "ami" if s == "portfolio_meter" else "scada") for s, series in [*zip(W.FEEDERS, o["feeder_mw"]), ("portfolio_meter", meter)] for k, v in enumerate(series)])
    c.execute("UPDATE dr_event SET status = 'executed' WHERE event_id = %s", [e["event_id"]])
    d = E.delivered(seed, o, cf)
    sc = score(seed, o, cf, h["limit"])
    outcomes = [{"name": "devices keep their schedule (what ran)" if p["mode"] == "edge" else "devices revert when the link drops (what ran)", **sc, "replan": o["replan"]}]
    for mode, oo in alt.items():
        outcomes.append({"name": "if devices had reverted when the link dropped" if mode == "cloud" else "if devices had kept their schedule", **score(seed, oo, cf, h["limit"]), "replan": oo["replan"]})
    outcomes.append({"name": "no outage", **score(seed, clean, cf, h["limit"]), "replan": None})
    dark = {}
    if lf is not None:
        dark = {"feeder": p["lost_feeder"], "at": hhmm(at), "devices": int((o["lost"] < W.STEPS).sum()), "limit_mw": float(h["limit"][lf]),
                "trace": [{"t": hhmm(k), "ran": r2(o["feeder_mw"][lf, k]), **({"reverted": r2(alt["cloud"]["feeder_mw"][lf, k])} if "cloud" in alt else {}), "no_event": r2(cf["feeder_mw"][lf, k])} for k in range(16, W.STEPS)]}
    result = {"event_id": e["event_id"], "plan_id": pl["plan_id"], "bid_mw": float(pl["bid_mw"]), "commands": len(cmds), "pushed_at": hhmm(W.PUSH), "mode": p["mode"], "dark": dark, "replan": o["replan"],
              "delivered_by_hour_mw": [r2(x) for x in E.hourly(d)], "delivered_mwh": r2(d[win].sum() * W.DT), "outcomes": outcomes,
              "thermostats_gave_up": int((o["hvac_opt"] >= 0).sum()), "thermostats_called": int(o["hvac_called"].sum()), "battery_mwh": r2(o["batt"].sum() * W.DT / 1000),
              "ev_energy_unserved_kwh": r2((o["ev_unserved_kwh"] - cf["ev_unserved_kwh"]).clip(0).sum(), 0),
              "portfolio": [{"t": hhmm(k), "ran": r2(meter[k]), "no_event": r2(cf["meter_mw"][k])} for k in range(8, W.STEPS)],
              "simulation_truth": {"what": "delivered = the load with no event minus the load as it ran, both from the simulation; the market never sees the first"}}
    audit.record(c, worker_ctx(job), "event.executed", "dr_event", e["event_id"], {"commands": len(cmds), "dark_feeder": p["lost_feeder"], "mode": p["mode"], "delivered_mwh": result["delivered_mwh"]})
    return result


# ---------------------------------------------------------------- settlement

class SettleIn(BaseModel):
    event_id: uuid.UUID


@app.post("/v1/settlements", status_code=201, tags=["settlement"], summary="(+) Settle the event from the portfolio meter: the market's 10-in-10 baseline with its day-of adjustment pays; the plain 10-in-10, a weather regression and the simulation's counterfactual are shown beside it")
def settle(body: SettleIn, ctx: Ctx = Depends(auth("settlements:write")), idem: str | None = IdemKey):
    def work(c):
        e = event(c, body.event_id)
        sid = uuid.uuid5(ctx.tenant_id, f"settlement-{e['event_id']}")
        if c.execute("SELECT 1 FROM settlement WHERE settlement_id = %s", [sid]).fetchone():
            raise Problem(409, "already_settled")
        if e["status"] != "executed":
            raise Problem(409, "not_executed", "the event has not run yet")
        f = fleet(c, e["fleet_id"])
        seed = f["seed"]
        m = E.calibrate(seed)
        pl = c.execute("SELECT * FROM dispatch_plan WHERE event_id = %s ORDER BY created_at DESC LIMIT 1", [e["event_id"]]).fetchone()
        meter = np.array([r["mw"] for r in c.execute("SELECT mw FROM telemetry WHERE fleet_id = %s AND series = 'portfolio_meter' AND ts >= %s AND ts < %s ORDER BY ts",
                                                      [f["fleet_id"], ts(W.HIST_DAYS, 0), ts(W.HIST_DAYS + 1, 0)])])
        lines, adj = E.settle(seed, m, float(pl["bid_mw"]), meter)
        totals = {}
        for ln in lines:
            t = totals.setdefault(ln["method"], {"credited_mwh": 0.0, "payment": 0.0, "penalty": 0.0, "net": 0.0})
            for k, src in (("credited_mwh", "reduction_mwh"), ("payment", "payment"), ("penalty", "penalty"), ("net", "net")):
                t[k] += ln[src]
        totals = {k: {kk: r2(vv) for kk, vv in v.items()} for k, v in totals.items()}
        metrics = {"adjustment": adj, "totals": totals}
        c.execute("INSERT INTO settlement (settlement_id, tenant_id, event_id, plan_id, market_method, metrics, created_by) VALUES (%s,%s,%s,%s,'ten_of_ten_adjusted',%s,%s)",
                  [sid, ctx.tenant_id, e["event_id"], pl["plan_id"], Jsonb(metrics), ctx.actor_id])
        db.load(c, "settlement_line", ["settlement_id", "method", "hour_start", "bid_mw", "baseline_mwh", "actual_mwh", "reduction_mwh", "payment", "penalty", "tenant_id"],
                [(sid, ln["method"], ts(W.HIST_DAYS, E.EV0 + 4 * (ln["hour"] - 17)), ln["bid_mw"], ln["baseline_mwh"], ln["actual_mwh"], ln["reduction_mwh"], ln["payment"], ln["penalty"], ctx.tenant_id) for ln in lines])
        c.execute("UPDATE dr_event SET status = 'settled' WHERE event_id = %s", [e["event_id"]])
        audit.record(c, ctx, "event.settled", "settlement", sid, {"market_net": totals["ten_of_ten_adjusted"]["net"], "credited_mwh": totals["ten_of_ten_adjusted"]["credited_mwh"], "true_mwh": totals["truth"]["credited_mwh"]})
        return 201, settlement_body(c, sid)
    return run(ctx, idem, body, work)


def settlement_body(c, sid):
    s = c.execute("SELECT * FROM settlement WHERE settlement_id = %s", [sid]).fetchone()
    if not s:
        raise Problem(404, "settlement_not_found")
    lines = c.execute("SELECT method, hour_start, bid_mw, baseline_mwh, actual_mwh, reduction_mwh, payment, penalty FROM settlement_line WHERE settlement_id = %s ORDER BY method, hour_start", [sid]).fetchall()
    tot = s["metrics"]["totals"]
    return jsonable_encoder({"settlement_id": sid, "event_id": s["event_id"], "plan_id": s["plan_id"], "market_method": s["market_method"], "day_of_adjustment": r2(s["metrics"]["adjustment"], 3),
                             "adjustment_capped": abs(s["metrics"]["adjustment"] - 1) >= .2 - 1e-9, "totals": tot,
                             "lines": [{**ln, "hour": ln["hour_start"].astimezone(TZ).strftime("%H:%M"), **{k: r2(ln[k], 3) for k in ("baseline_mwh", "actual_mwh", "reduction_mwh")}} for ln in lines],
                             "credited_vs_true": {k: r2(v["credited_mwh"] / tot["truth"]["credited_mwh"] - 1, 3) for k, v in tot.items() if k != "truth"},
                             "simulation_truth": {"what": "'truth' measures against the simulation's own day with no event, which no market can see", "true_mwh": tot["truth"]["credited_mwh"]},
                             "how": "baseline per 15 minutes, reduction = baseline - metered load over 17:00-20:00 per hour; the market pays the capacity price on the bid and the energy price on the credited reduction, and charges the penalty price on any hour credited below the bid. 10-in-10: the average of the last ten days without an event; the day-of adjustment scales it by metered over baseline for 13:00-16:00, capped at 20%; the regression is the load forecaster fed the day's actual weather"})


@app.get("/v1/settlements/{settlement_id}", tags=["settlement"], summary="A settlement: every line under every baseline, the totals, and what each baseline credits against the true reduction")
def get_settlement(settlement_id: uuid.UUID, ctx: Ctx = Depends(auth("fleet:read"))):
    with db.tx(ctx.tenant_id) as c:
        return settlement_body(c, settlement_id)
