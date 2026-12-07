-- =====================================================================
-- PIPELINE TABLES: the pieces our Python code needs on top of
-- db/hospital_db_full.sql. Safe to run many times (nothing is dropped).
-- Run it with:   python -m src.db init
--
--   mlops.monitoring_metrics   one row per metric per check (AUC, drift, latency ...)
--   mlops.sim_clock            the simulated "today" used by the demo
--
-- The 378-column feature table (features.encounter_features) is created by
-- Python from data/processed/feature_schema.json, see src/db.py.
-- =====================================================================

CREATE TABLE IF NOT EXISTS mlops.monitoring_metrics (
    metric_id       BIGSERIAL PRIMARY KEY,
    computed_at     TIMESTAMPTZ NOT NULL DEFAULT now(),   -- real time the check ran
    sim_time        TIMESTAMP,                            -- simulated date the check is for
    model_version   TEXT NOT NULL,
    metric_name     TEXT NOT NULL,   -- auc | brier | calibration_gap | psi_max | latency_p95_ms | error_rate | high_risk_share | ...
    metric_value    DOUBLE PRECISION,
    window_n        INTEGER,         -- how many labelled patients / requests the value rests on
    warn_threshold  DOUBLE PRECISION,
    alert_threshold DOUBLE PRECISION,
    status          TEXT NOT NULL DEFAULT 'ok'
                    CHECK (status IN ('ok', 'warn', 'alert', 'insufficient_data')),
    details         JSONB
);
CREATE INDEX IF NOT EXISTS monitoring_metrics_time  ON mlops.monitoring_metrics (sim_time);
CREATE INDEX IF NOT EXISTS monitoring_metrics_name  ON mlops.monitoring_metrics (metric_name, model_version);

CREATE TABLE IF NOT EXISTS mlops.sim_clock (
    id                 SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),   -- exactly one row
    sim_now            TIMESTAMP NOT NULL,
    week_no            INTEGER   NOT NULL DEFAULT 0,
    scenario           TEXT,                      -- e.g. early_discharge (demo outcome change)
    scenario_from_week INTEGER,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- v1 goes live on 2022-03-31 (see the project plan)
INSERT INTO mlops.sim_clock (id, sim_now, week_no) VALUES (1, '2022-03-31 00:00:00', 0)
ON CONFLICT (id) DO NOTHING;

-- ---------------------------------------------------------------------------
-- Added for the demo replay, monitoring and the retraining loop. Safe to run again.
-- ---------------------------------------------------------------------------

-- where the replay is: which partition, from which day, which scenario is switched on
ALTER TABLE mlops.sim_clock ADD COLUMN IF NOT EXISTS partition TEXT;
ALTER TABLE mlops.sim_clock ADD COLUMN IF NOT EXISTS start_dt  TIMESTAMP;

-- the key features seen at prediction time (for input-drift monitoring) and the discharge time
ALTER TABLE mlops.prediction_log ADD COLUMN IF NOT EXISTS key_features JSONB;
ALTER TABLE mlops.prediction_log ADD COLUMN IF NOT EXISTS discharge_dt TIMESTAMP;
CREATE INDEX IF NOT EXISTS prediction_log_source_time ON mlops.prediction_log (source, predicted_at);

-- one row per retraining attempt: what was compared and what was decided
CREATE TABLE IF NOT EXISTS mlops.retrain_runs (
    run_id           BIGSERIAL PRIMARY KEY,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    sim_time         TIMESTAMP,
    trigger          TEXT NOT NULL,              -- monitoring_alert | manual | scheduled
    champion_version TEXT,
    challenger_version TEXT,
    train_rows       INTEGER,
    holdout_rows     INTEGER,
    champion_auc     DOUBLE PRECISION,
    challenger_auc   DOUBLE PRECISION,
    auc_gain         DOUBLE PRECISION,
    gain_ci_low      DOUBLE PRECISION,           -- 95 percent interval of the paired bootstrap
    gain_ci_high     DOUBLE PRECISION,
    champion_brier   DOUBLE PRECISION,
    challenger_brier DOUBLE PRECISION,
    decision         TEXT NOT NULL CHECK (decision IN ('promoted', 'rejected', 'skipped', 'rolled_back')),
    reason           TEXT,
    details          JSONB
);
CREATE INDEX IF NOT EXISTS retrain_runs_time ON mlops.retrain_runs (created_at);
