-- =====================================================================
-- APP TABLES: login, the stored risk scores the staff dashboard reads,
-- the audit trail of staff predictions, and the retraining job queue.
-- Safe to run many times. Created by:  python -m src.db init
-- =====================================================================

-- Two roles: 'staff' (patient prediction + dashboard) and 'admin' (everything).
-- Passwords are stored as salted PBKDF2 hashes, never as text.
CREATE TABLE IF NOT EXISTS mlops.app_users (
    username      TEXT PRIMARY KEY,
    role          TEXT NOT NULL CHECK (role IN ('staff', 'admin')),
    full_name     TEXT,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login    TIMESTAMPTZ
);

-- The live model's score for every patient in future_dev and future_demo.
-- Rebuilt by python -m src.app_setup, by the admin page, and after a model is promoted.
CREATE TABLE IF NOT EXISTS mlops.patient_scores (
    encounter_id  TEXT PRIMARY KEY,
    cohort        TEXT NOT NULL,
    model_version TEXT NOT NULL,
    risk_score    DOUBLE PRECISION NOT NULL,
    risk_band     TEXT NOT NULL CHECK (risk_band IN ('low', 'medium', 'high')),
    top_reasons   JSONB,
    scored_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS patient_scores_band ON mlops.patient_scores (risk_band);

-- Every prediction a staff member submits in the app. Kept apart from mlops.prediction_log
-- on purpose: edited inputs must not disturb the monitoring statistics.
CREATE TABLE IF NOT EXISTS mlops.staff_predictions (
    prediction_id       BIGSERIAL PRIMARY KEY,
    predicted_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    username            TEXT NOT NULL,
    encounter_id        TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    risk_score          DOUBLE PRECISION NOT NULL,
    risk_band           TEXT NOT NULL,
    original_risk_score DOUBLE PRECISION,
    edited_fields       JSONB,
    top_reasons         JSONB
);
CREATE INDEX IF NOT EXISTS staff_predictions_time ON mlops.staff_predictions (predicted_at);

-- Retraining requests made from the admin page. A separate process (src.retrain_worker)
-- picks each one up, so the page stays responsive and the work survives a page reload.
CREATE TABLE IF NOT EXISTS mlops.retrain_jobs (
    job_id         BIGSERIAL PRIMARY KEY,
    requested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    requested_by   TEXT NOT NULL,
    trigger_type   TEXT NOT NULL DEFAULT 'manual',   -- monitoring_alert | manual
    reason         TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'queued'
                   CHECK (status IN ('queued', 'running', 'done', 'failed')),
    started_at     TIMESTAMPTZ,
    finished_at    TIMESTAMPTZ,
    decision       TEXT,                             -- promoted | rejected | skipped
    result_message TEXT,
    log            TEXT NOT NULL DEFAULT '',
    pid            INTEGER
);
