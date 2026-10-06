"""The simulator's physics and the platform's models, without a database."""
import numpy as np

from vp import engine as E, world as W

SEED = 7


def test_the_day_without_control_is_the_counterfactual_and_controls_obey_physics():
    fl = W.fleet(SEED)
    T, cloud, u = W.event_day(SEED)
    cf = E.truth_counterfactual(SEED)
    assert np.array_equal(W.day(fl, T, cloud, u)["meter_mw"], cf["meter_mw"])
    o = W.day(fl, T, cloud, u, W.standard_control(fl))
    red = cf["meter_mw"] - o["meter_mw"]
    assert red[E.EV0:E.EV1].min() > 0 and red[E.EV0 - 8:E.EV0].max() <= 1e-9          # load drops in the window; pre-cooling raises it before
    ba = fl["battery"]
    assert (o["soc_end"][ba] >= fl["reserve"][ba] - 1e-9).all() and (o["batt"] <= W.BATT_KW + 1e-9).all()
    ev = fl["ev_charger"] & o["plugged"]
    assert np.allclose((o["ev"].sum(1) * W.DT + o["ev_unserved_kwh"])[ev], o["ev_need"][ev])      # deferred charging is energy moved, not lost
    assert (o["rebound_kwh"] <= fl["rebound"] * o["deficit"] + 1e-9).all() and red[E.EV1:].min() < 0   # the rebound comes after


def test_devices_that_keep_their_schedule_lose_nothing_and_reverting_ones_do():
    m = E.calibrate(SEED)
    p = E.plan(SEED, m, 12.0)
    clean, edge, cloud = E.execute(SEED, m, p), E.execute(SEED, m, p, 3, 25, "edge"), E.execute(SEED, m, p, 3, 25, "cloud")
    assert np.allclose(edge["hvac"], clean["hvac"]) and np.allclose(edge["ev"], clean["ev"])
    f4 = W.fleet(SEED)["feeder"] == 3
    assert cloud["reverted"][f4].sum() > 500 and not cloud["reverted"][~f4].any()
    assert cloud["replan"]["battery_topup_mw"] > 0 and E.delivered(SEED, cloud)[25:E.EV1].sum() < E.delivered(SEED, clean)[25:E.EV1].sum()   # the re-plan covers part of it


def test_calibration_recovers_the_hidden_behaviour():
    m = E.calibrate(SEED)
    fl = W.fleet(SEED)
    d = m["diagnostics"]
    assert abs(m["cut"] - fl["cut"][fl["hvac"]].mean()) < .02 and abs(m["ev_override"] - W.TRUE["ev_override"]) < .02
    assert d["battery_capacity_mae_kwh"]["fitted"] < d["battery_capacity_mae_kwh"]["nameplate"] / 4
    assert d["stale_reserves"]["found"] >= .9 * d["stale_reserves"]["in_registry"]
    h = d["hvac_mw_at_18h_event_day"]
    assert abs(h["fitted"] / h["truth"] - 1) < .05 < h["fitted_without_rating_cap"] / h["truth"] - 1     # extrapolating past the history overshoots without the rating cap


def test_bid_plan_and_settlement_arithmetic():
    m = E.calibrate(SEED)
    dl = E.deliverable(SEED, m)
    assert dl["p10"] < dl["p25"] < dl["p50"] < dl["p90"] < m["nameplate_mw"] / 2 and abs(dl["recommended_bid"] - dl["p25"]) < .06
    p = E.plan(SEED, m, dl["recommended_bid"])
    c = p["control"]
    assert (p["expected_mw"] >= dl["recommended_bid"] - 1e-3).all() and p["battery_mwh_planned"] <= p["battery_mwh_available"] + 1e-6
    assert (c["batt_kw"] <= W.BATT_KW + 1e-9).all() and (p["y"].sum(1) <= 1 + 1e-6).all() and ((c["ev_throttle"] >= 0) & (c["ev_throttle"] <= 1)).all()
    lines, adj = E.settle(SEED, m, 10.0, E.truth_counterfactual(SEED)["meter_mw"] - 9.0)
    assert .8 <= adj <= 1.2
    t = [x for x in lines if x["method"] == "truth"]
    assert all(abs(x["reduction_mwh"] - 9.0) < 1e-6 and x["penalty"] == W.PRICES["penalty"] * 1.0 and x["payment"] == W.PRICES["capacity"] * 10 + W.PRICES["energy"] * 9.0 for x in t)
