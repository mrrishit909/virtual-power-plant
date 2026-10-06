-- Domain model. Names follow the blueprint's schema; additions are marked (+).
-- Per-device interval data stay out of these tables, as the blueprint asks: telemetry holds 15-minute aggregates per feeder and
-- for the portfolio meter; the per-device history the models learn from is regenerated from the fleet's seed.

CREATE TABLE fleet (fleet_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, external_ref text NOT NULL, name text NOT NULL, seed int NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (tenant_id, external_ref));   -- (+) a territory's enrolled fleet
SELECT enable_tenant_rls('fleet');

-- The blueprint's `constraint`, renamed: CONSTRAINT is a reserved word.
CREATE TABLE feeder_constraint (fleet_id uuid NOT NULL REFERENCES fleet, feeder text NOT NULL, kind text NOT NULL DEFAULT 'thermal', limit_mw double precision NOT NULL CHECK (limit_mw > 0), tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (fleet_id, feeder));
SELECT enable_tenant_rls('feeder_constraint');

CREATE TABLE asset (asset_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, external_ref text, name text, metadata jsonb NOT NULL DEFAULT '{}', created_at timestamptz NOT NULL DEFAULT now(),
                    fleet_id uuid NOT NULL REFERENCES fleet, kind text NOT NULL CHECK (kind IN ('hvac', 'ev_charger', 'battery', 'solar')), feeder text NOT NULL,   -- (+) fleet, kind, feeder
                    UNIQUE (tenant_id, external_ref));
SELECT enable_tenant_rls('asset');
CREATE INDEX asset_fleet ON asset (fleet_id, kind, feeder);

CREATE TABLE asset_capability (asset_capability_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, asset_id uuid REFERENCES asset, status text NOT NULL CHECK (status IN ('enrolled', 'commissioning')), attributes jsonb NOT NULL DEFAULT '{}', observed_at timestamptz, created_at timestamptz NOT NULL DEFAULT now());
SELECT enable_tenant_rls('asset_capability');
CREATE INDEX asset_capability_asset ON asset_capability (asset_id);

CREATE TABLE telemetry (fleet_id uuid NOT NULL REFERENCES fleet, series text NOT NULL, ts timestamptz NOT NULL, mw double precision, tenant_id uuid NOT NULL REFERENCES tenants, source text NOT NULL DEFAULT 'scada', PRIMARY KEY (fleet_id, series, ts));   -- series: a feeder or 'portfolio_meter'
SELECT enable_tenant_rls('telemetry');

CREATE TABLE model_artifact (model_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, model_name text NOT NULL, version text NOT NULL, artifact_uri text NOT NULL, feature_schema jsonb NOT NULL, metrics jsonb NOT NULL DEFAULT '{}', approved boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(),
                             fleet_id uuid NOT NULL REFERENCES fleet, params jsonb NOT NULL, UNIQUE (tenant_id, model_name, version));   -- (+) fleet, params
SELECT enable_tenant_rls('model_artifact');

CREATE TABLE forecast (forecast_id uuid NOT NULL, tenant_id uuid NOT NULL REFERENCES tenants, fleet_id uuid NOT NULL REFERENCES fleet, series text NOT NULL, ts timestamptz NOT NULL, p10 double precision NOT NULL, p50 double precision NOT NULL, p90 double precision NOT NULL, ten_of_ten double precision, model_version text NOT NULL, PRIMARY KEY (forecast_id, series, ts));
SELECT enable_tenant_rls('forecast');

CREATE TABLE dr_event (event_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, fleet_id uuid NOT NULL REFERENCES fleet, external_ref text NOT NULL, starts_at timestamptz NOT NULL, ends_at timestamptz NOT NULL, status text NOT NULL, deliverable jsonb NOT NULL, created_by uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (tenant_id, external_ref));   -- (+) the grid event manager's record of a utility call
SELECT enable_tenant_rls('dr_event');

CREATE TABLE market_bid (bid_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, event_id uuid NOT NULL REFERENCES dr_event, hour_start timestamptz NOT NULL, mw double precision NOT NULL CHECK (mw > 0), status text NOT NULL, quantile double precision, override_reason text, submitted_by uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (event_id, hour_start));
SELECT enable_tenant_rls('market_bid');

CREATE TABLE dispatch_plan (plan_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, event_id uuid NOT NULL REFERENCES dr_event, bid_mw double precision NOT NULL, cost_usd double precision NOT NULL, model_version text NOT NULL, metrics jsonb NOT NULL, created_by uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now());   -- (+) the plan header
SELECT enable_tenant_rls('dispatch_plan');

CREATE TABLE dispatch_interval (plan_id uuid NOT NULL REFERENCES dispatch_plan ON DELETE CASCADE, ts timestamptz NOT NULL, feeder text NOT NULL, device_group text NOT NULL, kw double precision NOT NULL, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (plan_id, ts, feeder, device_group));
SELECT enable_tenant_rls('dispatch_interval');

CREATE TABLE control_command (command_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, plan_id uuid NOT NULL REFERENCES dispatch_plan, asset_id uuid NOT NULL REFERENCES asset, payload jsonb NOT NULL, delivery text NOT NULL, sent_at timestamptz NOT NULL, valid_until timestamptz NOT NULL, acked boolean NOT NULL);
SELECT enable_tenant_rls('control_command');
CREATE INDEX control_command_plan ON control_command (plan_id);

CREATE TABLE response_event (plan_id uuid NOT NULL REFERENCES dispatch_plan, asset_id uuid NOT NULL REFERENCES asset, delivered_kwh double precision NOT NULL, gave_up_at timestamptz, link_lost_at timestamptz, fallback text, rebound_kwh double precision NOT NULL DEFAULT 0, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (plan_id, asset_id));
SELECT enable_tenant_rls('response_event');

CREATE TABLE settlement (settlement_id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, event_id uuid NOT NULL REFERENCES dr_event, plan_id uuid NOT NULL REFERENCES dispatch_plan, market_method text NOT NULL, metrics jsonb NOT NULL, created_by uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now());   -- (+) the header
SELECT enable_tenant_rls('settlement');

CREATE TABLE settlement_line (settlement_id uuid NOT NULL REFERENCES settlement ON DELETE CASCADE, method text NOT NULL, hour_start timestamptz NOT NULL, bid_mw double precision NOT NULL, baseline_mwh double precision NOT NULL, actual_mwh double precision NOT NULL, reduction_mwh double precision NOT NULL, payment double precision NOT NULL, penalty double precision NOT NULL, tenant_id uuid NOT NULL REFERENCES tenants, PRIMARY KEY (settlement_id, method, hour_start));
SELECT enable_tenant_rls('settlement_line');
