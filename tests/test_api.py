"""Integration, end-to-end and security tests against a real Postgres."""
import psycopg
import pytest

from core import db, jobs, scenario

from .conftest import bearer

OP, TRADER, VIEWER, OTHER = bearer("vpp", "operator"), bearer("vpp", "trader"), bearer("vpp", "viewer"), bearer("other", "operator")


def test_nothing_runs_before_a_fleet(client):
    assert client.post("/v1/models/calibrate", headers=OP, json={"fleet_id": "00000000-0000-0000-0000-000000000000"}).json()["code"] == "fleet_not_found"
    assert client.post("/v1/assets/register", headers=VIEWER, json={"external_ref": "X", "generate": {"seed": 1}}).status_code == 403
    assert client.post("/v1/assets/register", headers=OP, json={"external_ref": "X"}).json()["code"] == "generate_or_rows"


@pytest.fixture(scope="module")
def demo(client):
    results, _ = scenario.run(client, drain=jobs.drain)
    return results


def one(sql, params=(), tenant=None):
    with db.tx(tenant) as c:
        return c.execute(sql, params).fetchone()


def test_demo_journey(demo):
    assert demo["gen"]["result"]["devices"] == 10000 and one("SELECT count(*) AS n FROM telemetry")["n"] == 60 * 48 * 9 + 48 * 9
    assert len(demo["rows"]["accepted"]) == 2 and len(demo["rows"]["rejected"]) == 3 and demo["avail"]["by_kind"]["battery"]["commissioning"] == 1
    cal = demo["cal"]
    assert len(cal["history"]["past_events"]) == 8 and cal["diagnostics"]["stale_reserves"]["found"] > 60 and one("SELECT count(*) AS n FROM model_artifact")["n"] == 2
    fc = demo["fc"]
    assert fc["high_forecast_c"] > fc["hottest_day_in_history_c"] and fc["system_peak"]["ten_of_ten_mw"] < .8 * fc["system_peak"]["truth_mw"]
    ev = demo["event"]
    d = ev["deliverable"]
    assert d["p10"] < ev["recommended_bid_mw"] < d["p50"] < d["p90"] < ev["nameplate_mw"] / 2 and ev["performance_factor_bid_mw"] < d["p10"]
    assert demo["greedy"]["code"] == "bid_above_p90" and one("SELECT count(*) AS n FROM market_bid")["n"] == 3
    plan = demo["plan"]
    assert plan["policy"]["meets_bid"] and plan["simulation_truth"]["call_everything"]["worst_over_mw"] > plan["simulation_truth"]["plan"]["worst_over_mw"]
    assert demo["unreviewed"]["code"] == "plan_needs_review"
    r = demo["exec"]["result"]
    assert r["commands"] == one("SELECT count(*) AS n FROM control_command")["n"] == one("SELECT count(*) AS n FROM response_event")["n"]
    assert 0 < one("SELECT count(*) AS n FROM response_event WHERE link_lost_at IS NOT NULL AND fallback = 'edge_schedule'")["n"] <= r["dark"]["devices"]
    ran, reverted = r["outcomes"][0], r["outcomes"][1]
    assert ran["mwh"] > reverted["mwh"] + 1 and reverted["worst_over_mw"] > ran["worst_over_mw"]
    s = demo["settle"]
    assert len(s["lines"]) == 12 and s["totals"]["ten_of_ten_adjusted"]["credited_mwh"] < s["totals"]["truth"]["credited_mwh"] and s["adjustment_capped"]
    with db.tx() as c:
        actions = {r["action"] for r in c.execute("SELECT action FROM audit_events")}
    assert demo["audit"]["chain_valid"] and {"fleet.generated", "assets.registered", "models.calibrated", "forecast.made", "event.called", "bid.submitted",
                                             "dispatch.planned", "dispatch.review_accepted", "event.executed", "event.settled"} <= actions


def test_policy_validation_and_replay(client, demo):
    eid, fid = demo["event"]["event_id"], demo["gen"]["result"]["fleet_id"]
    d = demo["event"]["deliverable"]
    assert client.post("/v1/bids", headers=TRADER, json={"event_id": eid, "mw": (d["p50"] + d["p90"]) / 2}).json()["code"] == "bid_exceeds_deliverable"
    assert client.post("/v1/bids", headers=TRADER, json={"event_id": eid, "mw": d["p25"]}).json()["code"] == "already_bid"
    assert client.post("/v1/bids", headers=OP, json={"event_id": eid, "mw": 5}).status_code == 403
    assert client.post(f"/v1/events/{eid}/execute", headers=OP, json={"comms_loss": {"feeder": "F12", "at": "18:15"}}).json()["code"] == "unknown_feeder"
    assert client.post(f"/v1/events/{eid}/execute", headers=OP, json={"comms_loss": {"feeder": "F4", "at": "21:00"}}).json()["code"] == "loss_outside_event"
    assert client.post(f"/v1/events/{eid}/execute", headers=OP, json={"review_note": "running it a second time"}).json()["code"] == "already_executed"
    assert client.post("/v1/settlements", headers=TRADER, json={"event_id": eid}).json()["code"] == "already_settled"
    bad = {"fleet_id": fid, "external_ref": "DR-X", "starts_at": "2026-08-16T15:00:00-05:00", "ends_at": "2026-08-16T20:00:00-05:00"}
    assert client.post("/v1/events/demand-response", headers=OP, json=bad).json()["code"] == "window_not_modelled"
    h = {**OP, "Idempotency-Key": "forecast-replay"}
    a, b = client.post("/v1/forecasts", headers=h, json={"fleet_id": fid}), client.post("/v1/forecasts", headers=h, json={"fleet_id": fid})
    assert a.json() == b.json() and b.headers.get("Idempotent-Replay") == "true"
    assert client.post("/v1/forecasts", headers=h, json={"fleet_id": "00000000-0000-0000-0000-000000000001"}).json()["code"] == "idempotency_key_reused"
    assert client.get(f"/v1/settlements/{demo['settle']['settlement_id']}", headers=VIEWER).json()["totals"] == demo["settle"]["totals"]


def test_tenant_isolation_and_append_only_audit(client, demo):
    fid, sid = demo["gen"]["result"]["fleet_id"], demo["settle"]["settlement_id"]
    assert client.get(f"/v1/fleet/availability?fleet_id={fid}", headers=OTHER).status_code == 404
    assert client.get(f"/v1/settlements/{sid}", headers=OTHER).status_code == 404
    with db.tx() as c:
        other = c.execute("SELECT DISTINCT tenant_id FROM api_tokens WHERE actor_name LIKE '%%Kestrel%%'").fetchone()["tenant_id"]
    assert one("SELECT count(*) AS n FROM asset", tenant=other)["n"] == 0 and one("SELECT count(*) AS n FROM telemetry", tenant=other)["n"] == 0
    with pytest.raises(psycopg.errors.RaiseException), db.tx() as c:
        c.execute("UPDATE audit_events SET action = 'edited'")
