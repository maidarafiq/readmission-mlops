-- =====================================================================
--  HOSPITAL READMISSION DATABASE: full build script
--  PostgreSQL 16+ (tested on 16; also works on 18)
--
--  Builds five layers in one database:
--    raw        exact copy of the 15 source CSVs (all TEXT) + load log
--    clean      typed, de-duplicated, standardised data (same rules as the ML notebook)
--    features   time-based split (team split: train / valid / future_dev / future_demo / test)
--    warehouse  star schema (fact_encounter, fact_lab, dim_patient, dim_hospital, dim_date,
--               dim_diagnosis) + dashboard views, LACE baseline score
--    mlops      prediction log, delayed labels, model registry, drift, data quality, audit
--
--  HOW TO RUN (psql, from the hospital_db folder, with the CSVs in data/raw):
--    1. As the postgres user, once:
--         CREATE ROLE hospital LOGIN PASSWORD 'hospital';
--         CREATE DATABASE hospital OWNER hospital;
--    2. Then:
--         psql -U hospital -d hospital -h localhost -f hospital_db_full.sql
--       To use another CSV folder:
--         psql -U hospital -d hospital -h localhost -v datadir=D:/path/to/csvs -f hospital_db_full.sql
--
--  Takes about 5 minutes on a laptop for the full data (~6.2 million rows).
--  Safe to run again: it rebuilds every layer from the CSVs.
--  The mlops tables are created empty and are NOT cleared on a re-run.
-- =====================================================================

\set ON_ERROR_STOP on
\if :{?datadir}
\else
  \set datadir data/raw
\endif


-- #####################################################################
-- PART 1: SCHEMAS
-- (from db/init/01_schemas.sql)
-- #####################################################################

-- =====================================================================
-- Hospital Readmission Warehouse: layers
--
--   raw        exact copy of the 15 source CSVs (all TEXT, never fails to load)
--   clean      typed + standardised data (same rules as the ML notebook)
--   features   model input tables (written by the ML pipeline)
--   warehouse  star schema for dashboards
--   mlops      predictions, labels, model versions, drift, audit, data quality
-- =====================================================================
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS clean;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS warehouse;
CREATE SCHEMA IF NOT EXISTS mlops;

COMMENT ON SCHEMA raw       IS 'Untouched copy of source CSVs. Every row tagged with the load batch it came from.';
COMMENT ON SCHEMA clean     IS 'Typed, de-duplicated, standardised tables. Rebuilt from raw by db/sql/10_clean.sql.';
COMMENT ON SCHEMA features  IS 'Model input. encounter_features is written by the ML pipeline (pandas.to_sql).';
COMMENT ON SCHEMA warehouse IS 'Star schema (facts + dimensions) for Metabase dashboards.';
COMMENT ON SCHEMA mlops     IS 'Prediction log, delayed labels, model versions, drift reports, audit and data-quality results.';


-- #####################################################################
-- PART 2: RAW LAYER TABLES
-- (from db/init/02_raw.sql)
-- #####################################################################

-- =====================================================================
-- RAW LAYER
-- Every source column is TEXT on purpose: raw data is messy (mixed date formats,
-- "1.0"/"Yes"/"Y" booleans, "?" and "NULL" strings). Loading as TEXT means a load
-- never fails; typing and fixing happens in the clean layer.
--
-- Metadata columns added to every table:
--   _row_num    original order of the row in the file (used for "keep first" de-duplication)
--   _batch_id   which load batch the row came from (see raw.load_log)
--   _loaded_at  when it was loaded
-- =====================================================================

CREATE TABLE IF NOT EXISTS raw.load_log (
    batch_id     TEXT        NOT NULL,
    table_name   TEXT        NOT NULL,
    source_file  TEXT        NOT NULL,
    file_sha256  TEXT        NOT NULL,   -- fingerprint of the file = data version
    row_count    BIGINT      NOT NULL,
    load_mode    TEXT        NOT NULL,   -- replace | append
    loaded_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (batch_id, table_name)
);

-- helper: the batch id is passed per session with  SET app.batch_id = '...'
CREATE OR REPLACE FUNCTION raw.current_batch() RETURNS TEXT
LANGUAGE sql STABLE AS $$ SELECT coalesce(current_setting('app.batch_id', true), 'manual') $$;

CREATE TABLE IF NOT EXISTS raw.patients (
    patient_id TEXT, birth_year TEXT, sex TEXT, race_ethnicity TEXT, language TEXT,
    marital_status TEXT, insurance_type TEXT, zip3 TEXT, deprivation_index TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.hospitals (
    hospital_id TEXT, bed_size TEXT, teaching_flag TEXT, urban_rural TEXT, ownership TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.index_encounters (
    encounter_id TEXT, patient_id TEXT, hospital_id TEXT, admit_dt TEXT, discharge_dt TEXT,
    admission_type TEXT, admission_source TEXT, service_line TEXT, discharge_disposition TEXT,
    attending_id TEXT, attending_specialty TEXT, admit_weight_kg TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.diagnoses (
    encounter_id TEXT, seq TEXT, icd10_code TEXT, present_on_admission TEXT, is_primary TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.icd10_lookup (
    icd10_code TEXT, description TEXT, chapter TEXT, chronic_flag TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.procedures (
    encounter_id TEXT, code TEXT, code_type TEXT, proc_dt TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.lab_results (
    encounter_id TEXT, lab_code TEXT, lab_name TEXT, collected_dt TEXT, value TEXT, unit TEXT, abnormal_flag TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.vitals (
    encounter_id TEXT, charttime TEXT, vital_type TEXT, value TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.medications (
    encounter_id TEXT, drug_name TEXT, drug_class TEXT, route TEXT, start_dt TEXT, stop_dt TEXT, continued_at_discharge TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.unit_transfers (
    encounter_id TEXT, unit TEXT, in_dt TEXT, out_dt TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.prior_utilization (
    patient_id TEXT, visit_dt TEXT, visit_type TEXT, hospital_id TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.discharge_planning (
    encounter_id TEXT, followup_scheduled_days TEXT, home_health_referral TEXT,
    med_reconciliation_done TEXT, education_done TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.train (
    encounter_id TEXT, readmit_30d TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.test (
    encounter_id TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.data_dictionary (
    "table" TEXT, "column" TEXT, description TEXT, notes TEXT,
    _row_num BIGSERIAL, _batch_id TEXT DEFAULT raw.current_batch(), _loaded_at TIMESTAMPTZ DEFAULT now()
);


-- (Optional, only if you use Metabase with this same server: CREATE DATABASE metabase;)

-- #####################################################################
-- PART 3: MLOPS TABLES
-- (from db/init/03_mlops.sql)
-- #####################################################################

-- =====================================================================
-- MLOPS LAYER: the tables that make monitoring and the feedback loop work.
-- Created empty; the API, training and monitoring code write to them.
-- =====================================================================

-- Every model version that was trained, and whether it was promoted or rejected.
CREATE TABLE IF NOT EXISTS mlops.model_registry_log (
    model_version      TEXT PRIMARY KEY,           -- e.g. 'lgbm-v3' or the MLflow run id
    model_type         TEXT NOT NULL,              -- lightgbm | xgboost | logreg | lace | blend
    mlflow_run_id      TEXT,
    train_period       TEXT,                       -- e.g. '2019-01-01..2020-12-31'
    train_rows         INTEGER,
    data_batch_ids     TEXT[],                     -- raw.load_log batches the training data came from
    feature_version    TEXT,
    metric_auc         NUMERIC(6,4),
    metric_pr_auc      NUMERIC(6,4),
    metric_brier       NUMERIC(8,6),
    capture_top10pct   NUMERIC(6,4),               -- share of readmissions in the top-10% risk band (business KPI)
    fairness_ok        BOOLEAN,
    compared_against   TEXT,                       -- model_version it was compared with
    decision           TEXT NOT NULL DEFAULT 'candidate'
                       CHECK (decision IN ('candidate','promoted','rejected','retired')),
    decision_reason    TEXT,
    stage              TEXT NOT NULL DEFAULT 'none'
                       CHECK (stage IN ('none','staging','production','archived')),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at         TIMESTAMPTZ
);
-- at most one production model at a time
CREATE UNIQUE INDEX IF NOT EXISTS one_production_model
    ON mlops.model_registry_log ((stage)) WHERE stage = 'production';

-- One row per prediction the API serves. Written by FastAPI.
CREATE TABLE IF NOT EXISTS mlops.prediction_log (
    prediction_id   BIGSERIAL PRIMARY KEY,
    request_id      UUID,
    encounter_id    TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    risk_score      NUMERIC(7,6) CHECK (risk_score BETWEEN 0 AND 1),
    risk_band       TEXT CHECK (risk_band IN ('low','medium','high')),
    top_reasons     JSONB,                          -- e.g. [{"feature":"pu_ED_180d","impact":0.04}, ...]
    latency_ms      NUMERIC(10,2),
    status          TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok','error')),
    error_message   TEXT,
    source          TEXT DEFAULT 'api',            -- api | batch | demo_replay
    predicted_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS prediction_log_time   ON mlops.prediction_log (predicted_at);
CREATE INDEX IF NOT EXISTS prediction_log_enc    ON mlops.prediction_log (encounter_id);
CREATE INDEX IF NOT EXISTS prediction_log_model  ON mlops.prediction_log (model_version);

-- The true outcome, which in real life arrives ~30 days after discharge.
-- In the demo, 2023 labels are "released" into this table to measure live performance.
CREATE TABLE IF NOT EXISTS mlops.label_feedback (
    encounter_id    TEXT PRIMARY KEY,
    readmit_30d     SMALLINT NOT NULL CHECK (readmit_30d IN (0,1)),
    label_source    TEXT DEFAULT 'simulated_delay',
    received_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Drift results written by the monitoring job (Evidently or similar).
CREATE TABLE IF NOT EXISTS mlops.drift_reports (
    report_id       BIGSERIAL PRIMARY KEY,
    run_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_version   TEXT,
    reference_period TEXT,                          -- data the model was trained on
    current_period   TEXT,                          -- data being checked
    feature_name    TEXT NOT NULL,                  -- feature, or '__prediction__' / '__dataset__'
    drift_metric    TEXT,                           -- psi | ks | wasserstein | share_drifted
    drift_score     NUMERIC,
    threshold       NUMERIC,
    drift_detected  BOOLEAN NOT NULL,
    report_path     TEXT                            -- link to the HTML report
);
CREATE INDEX IF NOT EXISTS drift_reports_run ON mlops.drift_reports (run_at);

-- Results of each data-quality rule, every time the pipeline runs.
CREATE TABLE IF NOT EXISTS mlops.data_quality_results (
    check_id        BIGSERIAL PRIMARY KEY,
    run_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    check_name      TEXT NOT NULL,
    table_name      TEXT NOT NULL,
    failing_rows    BIGINT NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('info','warn','error')),
    passed          BOOLEAN NOT NULL,
    details         TEXT
);

-- Who asked for what (healthcare traceability).
CREATE TABLE IF NOT EXISTS mlops.audit_log (
    audit_id        BIGSERIAL PRIMARY KEY,
    at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor           TEXT NOT NULL,                  -- username or service name
    role            TEXT,                           -- nurse | manager | system
    action          TEXT NOT NULL,                  -- predict | view_patient | retrain | promote | reject
    encounter_id    TEXT,
    model_version   TEXT,
    details         JSONB
);


-- =====================================================================
-- PART 4: LOAD THE 15 CSV FILES INTO THE RAW LAYER (psql only)
-- \copy runs on YOUR computer and reads the files from the folder set below.
-- In pgAdmin, skip this part and use:  python db/load.py --data-dir data/raw
-- (load.py also records a SHA-256 fingerprint of each file in raw.load_log).
-- =====================================================================
\echo 'Loading CSV files from' :datadir
\cd :datadir
SELECT set_config('app.batch_id', 'psql_' || to_char(now(), 'YYYYMMDD"T"HH24MISS'), false);

TRUNCATE raw.index_encounters RESTART IDENTITY;
\copy raw.index_encounters (encounter_id, patient_id, hospital_id, admit_dt, discharge_dt, admission_type, admission_source, service_line, discharge_disposition, attending_id, attending_specialty, admit_weight_kg) FROM 'index_encounters.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.patients RESTART IDENTITY;
\copy raw.patients (patient_id, birth_year, sex, race_ethnicity, language, marital_status, insurance_type, zip3, deprivation_index) FROM 'patients.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.hospitals RESTART IDENTITY;
\copy raw.hospitals (hospital_id, bed_size, teaching_flag, urban_rural, ownership) FROM 'hospitals.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.diagnoses RESTART IDENTITY;
\copy raw.diagnoses (encounter_id, seq, icd10_code, present_on_admission, is_primary) FROM 'diagnoses.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.icd10_lookup RESTART IDENTITY;
\copy raw.icd10_lookup (icd10_code, description, chapter, chronic_flag) FROM 'icd10_lookup.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.procedures RESTART IDENTITY;
\copy raw.procedures (encounter_id, code, code_type, proc_dt) FROM 'procedures.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.lab_results RESTART IDENTITY;
\copy raw.lab_results (encounter_id, lab_code, lab_name, collected_dt, value, unit, abnormal_flag) FROM 'lab_results.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.vitals RESTART IDENTITY;
\copy raw.vitals (encounter_id, charttime, vital_type, value) FROM 'vitals.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.medications RESTART IDENTITY;
\copy raw.medications (encounter_id, drug_name, drug_class, route, start_dt, stop_dt, continued_at_discharge) FROM 'medications.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.unit_transfers RESTART IDENTITY;
\copy raw.unit_transfers (encounter_id, unit, in_dt, out_dt) FROM 'unit_transfers.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.prior_utilization RESTART IDENTITY;
\copy raw.prior_utilization (patient_id, visit_dt, visit_type, hospital_id) FROM 'prior_utilization.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.discharge_planning RESTART IDENTITY;
\copy raw.discharge_planning (encounter_id, followup_scheduled_days, home_health_referral, med_reconciliation_done, education_done) FROM 'discharge_planning.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.train RESTART IDENTITY;
\copy raw.train (encounter_id, readmit_30d) FROM 'train.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.test RESTART IDENTITY;
\copy raw.test (encounter_id) FROM 'test.csv' WITH (FORMAT csv, HEADER true)
TRUNCATE raw.data_dictionary RESTART IDENTITY;
\copy raw.data_dictionary ("table", "column", description, notes) FROM 'data_dictionary.csv' WITH (FORMAT csv, HEADER true)

INSERT INTO raw.load_log (batch_id, table_name, source_file, file_sha256, row_count, load_mode)
SELECT current_setting('app.batch_id'), t, t || '.csv', 'not computed (psql load)', n, 'replace' FROM (
  SELECT 'index_encounters' AS t, (SELECT count(*) FROM raw.index_encounters) AS n
  UNION ALL SELECT 'patients', (SELECT count(*) FROM raw.patients)
  UNION ALL SELECT 'hospitals', (SELECT count(*) FROM raw.hospitals)
  UNION ALL SELECT 'diagnoses', (SELECT count(*) FROM raw.diagnoses)
  UNION ALL SELECT 'icd10_lookup', (SELECT count(*) FROM raw.icd10_lookup)
  UNION ALL SELECT 'procedures', (SELECT count(*) FROM raw.procedures)
  UNION ALL SELECT 'lab_results', (SELECT count(*) FROM raw.lab_results)
  UNION ALL SELECT 'vitals', (SELECT count(*) FROM raw.vitals)
  UNION ALL SELECT 'medications', (SELECT count(*) FROM raw.medications)
  UNION ALL SELECT 'unit_transfers', (SELECT count(*) FROM raw.unit_transfers)
  UNION ALL SELECT 'prior_utilization', (SELECT count(*) FROM raw.prior_utilization)
  UNION ALL SELECT 'discharge_planning', (SELECT count(*) FROM raw.discharge_planning)
  UNION ALL SELECT 'train', (SELECT count(*) FROM raw.train)
  UNION ALL SELECT 'test', (SELECT count(*) FROM raw.test)
  UNION ALL SELECT 'data_dictionary', (SELECT count(*) FROM raw.data_dictionary)
) x;


-- #####################################################################
-- PART 5: CLEAN LAYER + TIME SPLIT
-- (from db/sql/10_clean.sql)
-- #####################################################################

-- =====================================================================
-- CLEAN LAYER: rebuilt from raw every time (full refresh, deterministic).
--
-- The rules here copy the ones in the ML notebook (06_Final_Pipeline_Experiment),
-- so dashboard numbers and model features agree. If the pipeline team changes a
-- rule in Python, change it here too (or let the pipeline read from clean.*).
--
-- Rules applied, by table:
--   patients     'U' sex, '?'/'Unknown' race -> NULL; MEDICARE/Medicare -> Medicare; Self-pay -> Self_Pay
--   encounters   'Not Available'/'Not Mapped'/'NULL' -> NULL; LOS computed
--   diagnoses    ICD codes normalised (I50.9 / i509 -> I509); duplicate positions dropped (keep first)
--   procedures   '20-Nov-2021' dates parsed; CPT-4 -> CPT
--   medications  exact duplicates dropped; YYYYMMDD dates; missing continued flag rebuilt from stop date
--   labs         exact duplicates dropped; missing unit = hospital's usual unit for that lab;
--                converted to one unit system; x10 decimal typos fixed; implausible values flagged
--   vitals       MM/DD/YYYY dates parsed; Fahrenheit -> Celsius; SpO2 < 50 and HR > 220 = sensor error
--   discharge    'Y'/'N', '1.0'/'0.0', 'Yes'/'No' -> boolean
-- =====================================================================

-- small helper: blank / placeholder strings -> NULL
CREATE OR REPLACE FUNCTION clean.nz(x TEXT) RETURNS TEXT
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN x IS NULL OR btrim(x) IN ('', 'NULL', 'Not Available', 'Not Mapped') THEN NULL ELSE btrim(x) END
$$;

CREATE OR REPLACE FUNCTION clean.icd_norm(x TEXT) RETURNS TEXT
LANGUAGE sql IMMUTABLE AS $$ SELECT NULLIF(upper(regexp_replace(x, '[^A-Za-z0-9]', '', 'g')), '') $$;

-- rows/values the cleaning step rejected, with the reason (shown on the data-quality dashboard)
DROP TABLE IF EXISTS clean.rejected_values;
CREATE TABLE clean.rejected_values (
    table_name TEXT, row_ref TEXT, rule TEXT, raw_value TEXT, rejected_at TIMESTAMPTZ DEFAULT now()
);

-- ---------------------------------------------------------------- hospitals
DROP TABLE IF EXISTS clean.hospitals CASCADE;
CREATE TABLE clean.hospitals AS
SELECT DISTINCT ON (hospital_id)
       hospital_id,
       clean.nz(bed_size)::numeric::int          AS bed_size,
       clean.nz(teaching_flag)::numeric = 1      AS is_teaching,
       clean.nz(urban_rural)                     AS urban_rural,
       clean.nz(ownership)                       AS ownership
FROM raw.hospitals
ORDER BY hospital_id, _row_num;
ALTER TABLE clean.hospitals ADD PRIMARY KEY (hospital_id);

-- ---------------------------------------------------------------- patients
DROP TABLE IF EXISTS clean.patients CASCADE;
CREATE TABLE clean.patients AS
SELECT DISTINCT ON (patient_id)
       patient_id,
       clean.nz(birth_year)::numeric::int                                   AS birth_year,
       clean.nz(birth_year)::numeric::int <= 1900                          AS birth_year_suspect,  -- 1900 looks like a placeholder
       NULLIF(clean.nz(sex), 'U')                                           AS sex,
       CASE WHEN clean.nz(race_ethnicity) IN ('?', 'Unknown') THEN NULL
            ELSE clean.nz(race_ethnicity) END                               AS race_ethnicity,
       clean.nz(language)                                                   AS language,
       clean.nz(marital_status)                                             AS marital_status,
       replace(initcap(clean.nz(insurance_type)), '-', '_')                AS insurance_type,
       clean.nz(zip3)                                                       AS zip3,
       clean.nz(deprivation_index)::numeric                                 AS deprivation_index
FROM raw.patients
ORDER BY patient_id, _row_num;
ALTER TABLE clean.patients ADD PRIMARY KEY (patient_id);

-- ---------------------------------------------------------------- encounters
DROP TABLE IF EXISTS clean.encounters CASCADE;
CREATE TABLE clean.encounters AS
SELECT DISTINCT ON (encounter_id)
       encounter_id,
       patient_id,
       hospital_id,
       clean.nz(admit_dt)::timestamp                                        AS admit_dt,
       clean.nz(discharge_dt)::timestamp                                    AS discharge_dt,
       EXTRACT(EPOCH FROM clean.nz(discharge_dt)::timestamp
                        - clean.nz(admit_dt)::timestamp) / 86400.0          AS los_days,
       EXTRACT(YEAR FROM clean.nz(admit_dt)::timestamp)::int                AS admit_year,
       clean.nz(admission_type)                                             AS admission_type,
       clean.nz(admission_source)                                           AS admission_source,
       clean.nz(service_line)                                               AS service_line,
       clean.nz(discharge_disposition)                                      AS discharge_disposition,
       clean.nz(attending_id)                                               AS attending_id,
       clean.nz(attending_specialty)                                        AS attending_specialty,
       clean.nz(admit_weight_kg)::numeric                                   AS admit_weight_kg,
       _batch_id                                                            AS source_batch_id
FROM raw.index_encounters
ORDER BY encounter_id, _row_num;
ALTER TABLE clean.encounters ADD PRIMARY KEY (encounter_id);
CREATE INDEX ON clean.encounters (patient_id);
CREATE INDEX ON clean.encounters (admit_dt);

-- ---------------------------------------------------------------- labels (train has labels, Kaggle test does not)
DROP TABLE IF EXISTS clean.labels CASCADE;
CREATE TABLE clean.labels AS
SELECT DISTINCT ON (encounter_id) encounter_id, readmit_30d, dataset
FROM (
    SELECT encounter_id, clean.nz(readmit_30d)::numeric::smallint AS readmit_30d, 'train'::text AS dataset, _row_num FROM raw.train
    UNION ALL
    SELECT encounter_id, NULL::smallint, 'kaggle_test', _row_num FROM raw.test
) x
ORDER BY encounter_id, (readmit_30d IS NULL), _row_num DESC;   -- a known label wins; the newest batch wins
ALTER TABLE clean.labels ADD PRIMARY KEY (encounter_id);

-- ---------------------------------------------------------------- icd10 lookup
DROP TABLE IF EXISTS clean.icd10_lookup CASCADE;
CREATE TABLE clean.icd10_lookup AS
SELECT DISTINCT ON (clean.icd_norm(icd10_code))
       clean.icd_norm(icd10_code)                 AS icd_norm,
       icd10_code                                 AS icd10_code_display,
       description,
       chapter,
       clean.nz(chronic_flag)::numeric = 1        AS is_chronic
FROM raw.icd10_lookup
ORDER BY clean.icd_norm(icd10_code), _row_num;
ALTER TABLE clean.icd10_lookup ADD PRIMARY KEY (icd_norm);

-- ---------------------------------------------------------------- diagnoses
DROP TABLE IF EXISTS clean.diagnoses CASCADE;
CREATE TABLE clean.diagnoses AS
SELECT d.encounter_id,
       d.seq,
       d.icd10_code                                AS icd10_code_raw,
       d.icd_norm,
       l.chapter,
       l.is_chronic,
       d.poa                                       AS present_on_admission,
       (d.poa IS NULL OR d.poa IN ('U', 'W'))      AS poa_unknown,
       d.is_primary
FROM (
    SELECT DISTINCT ON (encounter_id, clean.nz(seq)::int)
           encounter_id, clean.nz(seq)::int AS seq, icd10_code, clean.icd_norm(icd10_code) AS icd_norm,
           clean.nz(present_on_admission) AS poa, clean.nz(is_primary)::numeric = 1 AS is_primary
    FROM raw.diagnoses
    ORDER BY encounter_id, clean.nz(seq)::int, _row_num
) d
LEFT JOIN clean.icd10_lookup l USING (icd_norm);
CREATE INDEX ON clean.diagnoses (encounter_id);

-- ---------------------------------------------------------------- procedures
DROP TABLE IF EXISTS clean.procedures CASCADE;
CREATE TABLE clean.procedures AS
SELECT encounter_id,
       clean.nz(code)                                              AS code,
       CASE WHEN clean.nz(code_type) LIKE 'CPT%' THEN 'CPT' ELSE clean.nz(code_type) END AS code_type,
       to_date(clean.nz(proc_dt), 'DD-Mon-YYYY')                   AS proc_dt
FROM raw.procedures;
CREATE INDEX ON clean.procedures (encounter_id);

-- ---------------------------------------------------------------- medications
DROP TABLE IF EXISTS clean.medications CASCADE;
CREATE TABLE clean.medications AS
SELECT encounter_id, drug_name, drug_class, route,
       to_date(start_dt, 'YYYYMMDD')                              AS start_dt,
       to_date(stop_dt,  'YYYYMMDD')                              AS stop_dt,
       -- notebook rule: blank flag -> continued if there is no stop date (true for 95.9% of known rows)
       COALESCE(cont_raw, CASE WHEN stop_dt IS NULL THEN 1 ELSE 0 END)::smallint = 1 AS continued_at_discharge,
       cont_raw IS NULL                                           AS continued_flag_imputed
FROM (
    SELECT DISTINCT encounter_id, clean.nz(drug_name) AS drug_name, clean.nz(drug_class) AS drug_class,
           clean.nz(route) AS route, clean.nz(start_dt) AS start_dt, clean.nz(stop_dt) AS stop_dt,
           clean.nz(continued_at_discharge)::numeric AS cont_raw
    FROM raw.medications
) m;
CREATE INDEX ON clean.medications (encounter_id);

-- ---------------------------------------------------------------- unit transfers
DROP TABLE IF EXISTS clean.unit_transfers CASCADE;
CREATE TABLE clean.unit_transfers AS
SELECT encounter_id,
       clean.nz(unit)                                             AS unit,
       clean.nz(in_dt)::timestamp                                 AS in_dt,
       clean.nz(out_dt)::timestamp                                AS out_dt,
       EXTRACT(EPOCH FROM clean.nz(out_dt)::timestamp - clean.nz(in_dt)::timestamp) / 3600.0 AS hours
FROM raw.unit_transfers;
CREATE INDEX ON clean.unit_transfers (encounter_id);

-- ---------------------------------------------------------------- prior utilization
DROP TABLE IF EXISTS clean.prior_utilization CASCADE;
CREATE TABLE clean.prior_utilization AS
SELECT DISTINCT patient_id,
       clean.nz(visit_dt)::date      AS visit_dt,
       clean.nz(visit_type)          AS visit_type,
       clean.nz(hospital_id)         AS hospital_id
FROM raw.prior_utilization;
CREATE INDEX ON clean.prior_utilization (patient_id);

-- ---------------------------------------------------------------- discharge planning
DROP TABLE IF EXISTS clean.discharge_planning CASCADE;
CREATE TABLE clean.discharge_planning AS
SELECT DISTINCT ON (encounter_id)
       encounter_id,
       clean.nz(followup_scheduled_days)::numeric                              AS followup_scheduled_days,
       CASE clean.nz(home_health_referral) WHEN 'Y' THEN true WHEN 'N' THEN false END AS home_health_referral,
       CASE WHEN clean.nz(med_reconciliation_done) IS NULL THEN NULL
            ELSE clean.nz(med_reconciliation_done)::numeric = 1 END            AS med_reconciliation_done,
       CASE clean.nz(education_done) WHEN 'Yes' THEN true WHEN 'No' THEN false END AS education_done
FROM raw.discharge_planning
ORDER BY encounter_id, _row_num;
ALTER TABLE clean.discharge_planning ADD PRIMARY KEY (encounter_id);

-- ---------------------------------------------------------------- lab results
DROP TABLE IF EXISTS clean.lab_ranges;
CREATE TABLE clean.lab_ranges (lab_name TEXT PRIMARY KEY, lo NUMERIC, hi NUMERIC, std_unit TEXT);
INSERT INTO clean.lab_ranges VALUES
 ('Sodium',100,170,'mmol/L'), ('Potassium',2,8,'mmol/L'), ('Creatinine',0.2,20,'mg/dL'),
 ('Glucose',30,1000,'mg/dL'), ('Hemoglobin',3,22,'g/dL'), ('Albumin',1,6,'g/dL'),
 ('Bun',3,300,'mg/dL'), ('Wbc',0.5,100,'10^3/uL'), ('Inr',0.5,12,'ratio'), ('Lactate',0.2,30,'mmol/L'),
 ('Hba1C',3,20,'%'), ('Bnp',5,40000,'pg/mL'), ('Troponin_I',0,100,'ng/mL');

DROP TABLE IF EXISTS clean.lab_results CASCADE;
CREATE TABLE clean.lab_results AS
WITH dedup AS (                          -- exact duplicate rows removed
    SELECT DISTINCT encounter_id, lab_code, lab_name, collected_dt, value, unit, abnormal_flag FROM raw.lab_results
), j AS (                                -- attach hospital + discharge time (labs for unknown stays are dropped, as in the notebook)
    SELECT d.*, e.hospital_id, e.discharge_dt FROM dedup d JOIN clean.encounters e USING (encounter_id)
), hosp_unit AS (                        -- each hospital's usual unit for each lab (uses no labels)
    SELECT hospital_id, lab_name, mode() WITHIN GROUP (ORDER BY unit) AS unit_h
    FROM j WHERE clean.nz(unit) IS NOT NULL GROUP BY hospital_id, lab_name
), u AS (
    SELECT j.*, COALESCE(clean.nz(j.unit), h.unit_h) AS unit_f, clean.nz(j.unit) IS NULL AS unit_imputed,
           clean.nz(j.value)::numeric AS v_raw
    FROM j LEFT JOIN hosp_unit h USING (hospital_id, lab_name)
), conv AS (                             -- one unit system
    SELECT u.*,
           v_raw * CASE WHEN lab_name = 'Creatinine' AND unit_f = 'umol/L' THEN 1/88.4
                        WHEN lab_name = 'Glucose'    AND unit_f = 'mmol/L' THEN 18.016
                        WHEN lab_name IN ('Hemoglobin','Albumin') AND unit_f = 'g/L' THEN 0.1
                        ELSE 1 END AS v_conv
    FROM u
), shift AS (                            -- x10 decimal-shift typos
    SELECT c.*, r.lo, r.hi, r.std_unit,
           (c.v_conv > r.hi AND c.v_conv/10 BETWEEN r.lo AND r.hi) AS decimal_shift_fixed
    FROM conv c JOIN clean.lab_ranges r USING (lab_name)
)
SELECT encounter_id, hospital_id, lab_code, lab_name,
       clean.nz(collected_dt)::timestamp                                         AS collected_dt,
       EXTRACT(EPOCH FROM discharge_dt - clean.nz(collected_dt)::timestamp)/3600 AS hrs_to_discharge,
       value                                   AS value_raw,
       unit                                    AS unit_raw,
       unit_imputed,
       decimal_shift_fixed,
       CASE WHEN decimal_shift_fixed THEN v_conv/10 ELSE v_conv END
           BETWEEN lo AND hi                   AS is_plausible,
       CASE WHEN (CASE WHEN decimal_shift_fixed THEN v_conv/10 ELSE v_conv END) BETWEEN lo AND hi
            THEN round((CASE WHEN decimal_shift_fixed THEN v_conv/10 ELSE v_conv END)::numeric, 4) END AS value_std,
       std_unit                                AS unit_std,
       clean.nz(abnormal_flag)                 AS abnormal_flag
FROM shift;
CREATE INDEX ON clean.lab_results (encounter_id, lab_name);

INSERT INTO clean.rejected_values (table_name, row_ref, rule, raw_value)
SELECT 'lab_results', encounter_id || ' | ' || lab_name || ' | ' || collected_dt, 'implausible value after unit conversion', value_raw || ' ' || COALESCE(unit_raw, '?')
FROM clean.lab_results WHERE NOT is_plausible;

-- ---------------------------------------------------------------- vitals
DROP TABLE IF EXISTS clean.vitals CASCADE;
CREATE TABLE clean.vitals AS
WITH d AS (
    SELECT DISTINCT encounter_id, charttime, vital_type, clean.nz(value)::numeric AS v FROM raw.vitals
), t AS (
    SELECT d.*, to_timestamp(charttime, 'MM/DD/YYYY HH24:MI')::timestamp AS ct,
           (vital_type = 'TEMP' AND v > 45) AS temp_was_fahrenheit
    FROM d
)
SELECT t.encounter_id,
       t.ct                                                    AS charttime,
       EXTRACT(EPOCH FROM e.discharge_dt - t.ct) / 3600.0      AS hrs_to_discharge,
       t.vital_type,
       t.v                                                     AS value_raw,
       t.temp_was_fahrenheit,
       CASE WHEN t.vital_type = 'SPO2' AND t.v < 50  THEN NULL   -- sensor failure recorded as 0
            WHEN t.vital_type = 'HR'   AND t.v > 220 THEN NULL
            WHEN t.temp_was_fahrenheit THEN round((t.v - 32) * 5 / 9, 2)
            ELSE t.v END                                       AS value_std,
       NOT ((t.vital_type = 'SPO2' AND t.v < 50) OR (t.vital_type = 'HR' AND t.v > 220)) AS is_plausible
FROM t JOIN clean.encounters e USING (encounter_id);
CREATE INDEX ON clean.vitals (encounter_id, vital_type);

INSERT INTO clean.rejected_values (table_name, row_ref, rule, raw_value)
SELECT 'vitals', encounter_id || ' | ' || vital_type || ' | ' || charttime, 'sensor error (SpO2<50 or HR>220)', value_raw::text
FROM clean.vitals WHERE NOT is_plausible;

-- ---------------------------------------------------------------- time-based split for modelling
-- Matches the team's split (Project_DevOps document): the 76,975 labelled stays sorted by
-- DISCHARGE time (oldest first), then cut in this order:
--   train        60%   46,185   2019-01-03 -> 2021-09-19
--   valid        10%    7,698   2021-09-19 -> 2022-03-01
--   future_dev   10,000 stays   2022-03-01 -> 2022-10-02   (developing + testing the MLOps loop)
--   future_demo   5,395 stays   2022-10-02 -> 2023-01-22   (kept for the final live demo only)
--   test         10%    7,697   2023-01-22 -> 2023-07-25   (final, newest, touched once)
-- split_group puts future_dev + future_demo together as 'future' (20%).
-- Kaggle test stays have no labels -> 'unlabelled'.
DROP TABLE IF EXISTS features.encounter_split CASCADE;
CREATE TABLE features.encounter_split AS
WITH lab AS (
    SELECT e.encounter_id, e.admit_dt, e.discharge_dt, e.admit_year, l.dataset, l.readmit_30d,
           row_number() OVER (ORDER BY e.discharge_dt, e.encounter_id) AS rn,
           count(*)     OVER ()                                         AS n
    FROM clean.encounters e JOIN clean.labels l USING (encounter_id)
    WHERE l.dataset = 'train'
), cut AS (
    SELECT *, floor(0.6 * n)                                        AS c_train,   -- 46,185
              floor(0.6 * n) + ceil(0.1 * n)                        AS c_valid,   -- + 7,698
              floor(0.6 * n) + ceil(0.1 * n) + round(n * 10000.0 / 76975) AS c_fdev, -- + 10,000 on full data (scales for --sample)
              n - floor(0.1 * n)                                    AS c_fdemo    -- rest of future; last 7,697 = test
    FROM lab
)
SELECT encounter_id, admit_dt, discharge_dt, admit_year, dataset, readmit_30d, rn AS time_rank,
       CASE WHEN rn <= c_train THEN 'train'
            WHEN rn <= c_valid THEN 'valid'
            WHEN rn <= c_fdev  THEN 'future_dev'
            WHEN rn <= c_fdemo THEN 'future_demo'
            ELSE 'test' END AS split,
       CASE WHEN rn <= c_train THEN 'train'
            WHEN rn <= c_valid THEN 'valid'
            WHEN rn <= c_fdemo THEN 'future'
            ELSE 'test' END AS split_group
FROM cut
UNION ALL
SELECT e.encounter_id, e.admit_dt, e.discharge_dt, e.admit_year, l.dataset, NULL, NULL, 'unlabelled', 'unlabelled'
FROM clean.encounters e JOIN clean.labels l USING (encounter_id)
WHERE l.dataset = 'kaggle_test';
ALTER TABLE features.encounter_split ADD PRIMARY KEY (encounter_id);
CREATE INDEX ON features.encounter_split (split);

ANALYZE;


-- #####################################################################
-- PART 6: WAREHOUSE (STAR SCHEMA) + VIEWS
-- (from db/sql/20_warehouse.sql)
-- #####################################################################

-- =====================================================================
-- WAREHOUSE LAYER: star schema for dashboards. Rebuilt from clean.
--
--   dim_date, dim_hospital, dim_patient (pseudonymised), dim_diagnosis
--   fact_encounter   one row per hospital stay  (includes LACE baseline score)
--   fact_lab         one row per plausible lab result
--   views            ready-made queries for Metabase
-- =====================================================================

DROP TABLE IF EXISTS warehouse.dim_date, warehouse.dim_hospital, warehouse.dim_patient,
                     warehouse.dim_diagnosis, warehouse.fact_encounter, warehouse.fact_lab CASCADE;

-- ---------------------------------------------------------------- dim_date
CREATE TABLE warehouse.dim_date AS
SELECT to_char(d, 'YYYYMMDD')::int        AS date_key,
       d::date                            AS date,
       EXTRACT(YEAR FROM d)::int          AS year,
       EXTRACT(QUARTER FROM d)::int       AS quarter,
       EXTRACT(MONTH FROM d)::int         AS month,
       to_char(d, 'Mon')                  AS month_name,
       to_char(d, 'YYYY-MM')              AS year_month,
       EXTRACT(ISODOW FROM d)::int        AS iso_dow,          -- 1 = Monday
       to_char(d, 'Dy')                   AS day_name,
       EXTRACT(ISODOW FROM d) IN (6, 7)   AS is_weekend
FROM generate_series(
        (SELECT date_trunc('year', min(admit_dt)) FROM clean.encounters),
        (SELECT date_trunc('year', now()) + interval '2 years'),   -- room for "future" prediction dates
        interval '1 day') AS d;
ALTER TABLE warehouse.dim_date ADD PRIMARY KEY (date_key);

-- ---------------------------------------------------------------- dim_hospital
CREATE TABLE warehouse.dim_hospital AS
SELECT hospital_id, bed_size,
       CASE WHEN bed_size IS NULL THEN 'Unknown' WHEN bed_size < 150 THEN 'Small (<150)'
            WHEN bed_size < 400 THEN 'Medium (150-399)' ELSE 'Large (400+)' END AS bed_size_band,
       is_teaching, urban_rural, ownership
FROM clean.hospitals;
ALTER TABLE warehouse.dim_hospital ADD PRIMARY KEY (hospital_id);

-- ---------------------------------------------------------------- dim_patient (no raw patient_id, no zip)
-- patient_key is a hash, so dashboards never show the real identifier.
-- For stronger protection set a secret salt:  ALTER DATABASE hospital SET app.hash_salt = '...';
CREATE TABLE warehouse.dim_patient AS
SELECT md5(coalesce(current_setting('app.hash_salt', true), '') || patient_id) AS patient_key,
       sex, race_ethnicity, language, marital_status, insurance_type,
       CASE WHEN birth_year_suspect THEN NULL ELSE (birth_year / 10) * 10 END AS birth_decade,
       deprivation_index,
       CASE WHEN deprivation_index IS NULL THEN 'Unknown'
            ELSE 'Q' || width_bucket(deprivation_index, 0, 100.0001, 5) END    AS deprivation_quintile
FROM clean.patients;
ALTER TABLE warehouse.dim_patient ADD PRIMARY KEY (patient_key);

-- ---------------------------------------------------------------- dim_diagnosis
CREATE TABLE warehouse.dim_diagnosis AS
SELECT icd_norm AS diagnosis_key, icd10_code_display AS icd10_code, description, chapter, is_chronic
FROM clean.icd10_lookup;
ALTER TABLE warehouse.dim_diagnosis ADD PRIMARY KEY (diagnosis_key);

-- ---------------------------------------------------------------- fact_encounter
CREATE TABLE warehouse.fact_encounter AS
WITH dx AS (
    SELECT encounter_id,
           count(*)                                  AS n_diagnoses,
           count(*) FILTER (WHERE is_chronic)        AS n_chronic_conditions,
           count(DISTINCT chapter)                   AS n_dx_chapters,
           (array_agg(icd_norm ORDER BY seq))[1]     AS primary_diagnosis_key,
           (array_agg(chapter  ORDER BY seq))[1]     AS primary_dx_chapter,
           -- approximate Charlson comorbidity index from the ICD-10 codes present in this dataset
           max(CASE WHEN icd_norm ~ '^(I21|I22|I252)' THEN 1 ELSE 0 END)           -- myocardial infarction
         + max(CASE WHEN icd_norm ~ '^(I50|I110)'     THEN 1 ELSE 0 END)           -- heart failure
         + max(CASE WHEN icd_norm ~ '^(I63|G45|Z8673)' THEN 1 ELSE 0 END)          -- cerebrovascular
         + max(CASE WHEN icd_norm ~ '^F03'            THEN 1 ELSE 0 END)           -- dementia
         + max(CASE WHEN icd_norm ~ '^(J44|J45)'      THEN 1 ELSE 0 END)           -- chronic pulmonary
         + max(CASE WHEN icd_norm ~ '^E1122' THEN 2 WHEN icd_norm ~ '^E11' THEN 1 ELSE 0 END)  -- diabetes
         + max(CASE WHEN icd_norm ~ '^N18'            THEN 2 ELSE 0 END)           -- renal disease
         + max(CASE WHEN icd_norm ~ '^C79' THEN 6 WHEN icd_norm ~ '^C' THEN 2 ELSE 0 END)      -- cancer / metastatic
                                                     AS charlson_approx
    FROM clean.diagnoses GROUP BY encounter_id
), pr AS (
    SELECT encounter_id, count(*) AS n_procedures FROM clean.procedures GROUP BY encounter_id
), md AS (
    SELECT encounter_id, count(*) AS n_medications,
           count(*) FILTER (WHERE continued_at_discharge) AS n_meds_continued,
           count(DISTINCT drug_class) AS n_drug_classes
    FROM clean.medications GROUP BY encounter_id
), ut AS (
    SELECT encounter_id, count(*) AS n_unit_transfers,
           coalesce(sum(hours) FILTER (WHERE unit = 'ICU'), 0) AS icu_hours,
           bool_or(unit = 'ICU') AS had_icu_stay
    FROM clean.unit_transfers GROUP BY encounter_id
), pu AS (                         -- windows anchored on admission date (no future leakage)
    SELECT e.encounter_id,
           count(*) FILTER (WHERE p.visit_type = 'ED' AND p.visit_dt >= e.admit_dt::date - 182) AS prior_ed_visits_6m,
           count(*) FILTER (WHERE p.visit_type = 'IP' AND p.visit_dt >= e.admit_dt::date - 365) AS prior_ip_stays_12m,
           count(*) FILTER (WHERE p.visit_type = 'OP' AND p.visit_dt >= e.admit_dt::date - 365) AS prior_op_visits_12m
    FROM clean.encounters e JOIN clean.prior_utilization p
      ON p.patient_id = e.patient_id AND p.visit_dt < e.admit_dt::date
    GROUP BY e.encounter_id
), base AS (
    SELECT e.encounter_id,
           md5(coalesce(current_setting('app.hash_salt', true), '') || e.patient_id) AS patient_key,
           e.hospital_id,
           to_char(e.admit_dt, 'YYYYMMDD')::int      AS admit_date_key,
           to_char(e.discharge_dt, 'YYYYMMDD')::int  AS discharge_date_key,
           e.admit_year,
           CASE WHEN p.birth_year_suspect THEN NULL ELSE e.admit_year - p.birth_year END AS age,
           round(e.los_days::numeric, 2)             AS los_days,
           e.admission_type, e.admission_source, e.service_line, e.discharge_disposition, e.attending_specialty,
           coalesce(dx.n_diagnoses, 0)               AS n_diagnoses,
           coalesce(dx.n_chronic_conditions, 0)      AS n_chronic_conditions,
           coalesce(dx.n_dx_chapters, 0)             AS n_dx_chapters,
           dx.primary_diagnosis_key, dx.primary_dx_chapter,
           coalesce(dx.charlson_approx, 0)           AS charlson_approx,
           coalesce(pr.n_procedures, 0)              AS n_procedures,
           coalesce(md.n_medications, 0)             AS n_medications,
           coalesce(md.n_meds_continued, 0)          AS n_meds_continued,
           coalesce(md.n_drug_classes, 0)            AS n_drug_classes,
           coalesce(ut.n_unit_transfers, 0)          AS n_unit_transfers,
           coalesce(ut.had_icu_stay, false)          AS had_icu_stay,
           round(coalesce(ut.icu_hours, 0)::numeric, 1) AS icu_hours,
           coalesce(pu.prior_ed_visits_6m, 0)        AS prior_ed_visits_6m,
           coalesce(pu.prior_ip_stays_12m, 0)        AS prior_ip_stays_12m,
           coalesce(pu.prior_op_visits_12m, 0)       AS prior_op_visits_12m,
           dp.encounter_id IS NOT NULL               AS has_discharge_plan,
           dp.followup_scheduled_days,
           dp.followup_scheduled_days <= 7           AS followup_within_7d,
           dp.home_health_referral, dp.med_reconciliation_done, dp.education_done,
           s.dataset, s.split, s.split_group, s.readmit_30d
    FROM clean.encounters e
    LEFT JOIN clean.patients p          USING (patient_id)
    LEFT JOIN dx USING (encounter_id)
    LEFT JOIN pr USING (encounter_id)
    LEFT JOIN md USING (encounter_id)
    LEFT JOIN ut USING (encounter_id)
    LEFT JOIN pu USING (encounter_id)
    LEFT JOIN clean.discharge_planning dp USING (encounter_id)
    LEFT JOIN features.encounter_split s  USING (encounter_id)
)
SELECT b.*,
       CASE WHEN age IS NULL THEN 'Unknown' WHEN age < 45 THEN '<45' WHEN age < 65 THEN '45-64'
            WHEN age < 75 THEN '65-74' WHEN age < 85 THEN '75-84' ELSE '85+' END AS age_band,
       -- LACE index: the standard non-AI readmission score, used as the baseline to beat
       --   L = length of stay, A = acute admission, C = comorbidity (Charlson), E = ED visits in last 6 months
       (CASE WHEN floor(los_days) < 1 THEN 0 WHEN floor(los_days) <= 3 THEN floor(los_days)::int
             WHEN floor(los_days) <= 6 THEN 4 WHEN floor(los_days) <= 13 THEN 5 ELSE 7 END)       AS lace_l,
       (CASE WHEN admission_type IN ('Emergency', 'Urgent', 'Trauma') THEN 3 ELSE 0 END)          AS lace_a,
       (CASE WHEN charlson_approx >= 4 THEN 5 ELSE charlson_approx END)                           AS lace_c,
       LEAST(prior_ed_visits_6m, 4)                                                               AS lace_e
FROM base b;
ALTER TABLE warehouse.fact_encounter ADD COLUMN lace_score INT;
UPDATE warehouse.fact_encounter SET lace_score = lace_l + lace_a + lace_c + lace_e;
ALTER TABLE warehouse.fact_encounter ADD PRIMARY KEY (encounter_id);
CREATE INDEX ON warehouse.fact_encounter (hospital_id);
CREATE INDEX ON warehouse.fact_encounter (admit_date_key);
CREATE INDEX ON warehouse.fact_encounter (split);
COMMENT ON COLUMN warehouse.fact_encounter.lace_score IS
  'LACE readmission index (0-19). Charlson is approximated from the ICD-10 codes in this dataset. Baseline model.';

-- ---------------------------------------------------------------- fact_lab
CREATE TABLE warehouse.fact_lab AS
SELECT l.encounter_id, l.hospital_id, l.lab_name,
       to_char(l.collected_dt, 'YYYYMMDD')::int AS collected_date_key,
       l.collected_dt, round(l.hrs_to_discharge::numeric, 1) AS hrs_to_discharge,
       l.value_std, l.unit_std, l.abnormal_flag, l.unit_imputed, l.decimal_shift_fixed
FROM clean.lab_results l WHERE l.is_plausible;
CREATE INDEX ON warehouse.fact_lab (encounter_id);
CREATE INDEX ON warehouse.fact_lab (lab_name);

-- =====================================================================
-- VIEWS for Metabase
-- =====================================================================

-- Readmission rate by hospital and month (labelled stays only)
CREATE OR REPLACE VIEW warehouse.v_readmission_by_hospital_month AS
SELECT h.hospital_id, h.urban_rural, h.bed_size_band, d.year_month,
       count(*)                                   AS stays,
       sum(f.readmit_30d)                         AS readmissions,
       round(avg(f.readmit_30d)::numeric, 4)      AS readmission_rate,
       round(avg(f.los_days), 2)                  AS avg_los_days
FROM warehouse.fact_encounter f
JOIN warehouse.dim_hospital h USING (hospital_id)
JOIN warehouse.dim_date d ON d.date_key = f.discharge_date_key
WHERE f.readmit_30d IS NOT NULL
GROUP BY 1, 2, 3, 4;

-- Readmission rate by LACE score: shows how well the simple baseline separates risk
CREATE OR REPLACE VIEW warehouse.v_lace_baseline AS
SELECT lace_score, count(*) AS stays, sum(readmit_30d) AS readmissions,
       round(avg(readmit_30d)::numeric, 4) AS readmission_rate
FROM warehouse.fact_encounter WHERE readmit_30d IS NOT NULL
GROUP BY lace_score ORDER BY lace_score;

-- Every prediction with stay details and (once it arrives) the real outcome
CREATE OR REPLACE VIEW warehouse.v_predictions AS
SELECT p.prediction_id, p.predicted_at, p.model_version, p.risk_score, p.risk_band, p.top_reasons,
       p.latency_ms, p.status, p.source,
       f.encounter_id, f.hospital_id, f.service_line, f.age_band, f.discharge_disposition, f.lace_score,
       lf.readmit_30d AS actual_readmit_30d,          -- NULL until the label "arrives"
       lf.received_at AS label_received_at
FROM mlops.prediction_log p
LEFT JOIN warehouse.fact_encounter f USING (encounter_id)
LEFT JOIN mlops.label_feedback lf USING (encounter_id);

-- Live model performance per model and week, once labels arrive.
-- AUC is computed with the rank formula: (sum of positive ranks - n1(n1+1)/2) / (n1 * n0)
CREATE OR REPLACE VIEW mlops.v_live_performance AS
WITH lab AS (
    SELECT p.model_version, date_trunc('week', p.predicted_at)::date AS week, p.risk_score, lf.readmit_30d AS y
    FROM mlops.prediction_log p JOIN mlops.label_feedback lf USING (encounter_id)
    WHERE p.status = 'ok'
), r AS (
    SELECT *, rank() OVER (PARTITION BY model_version, week ORDER BY risk_score) AS rk,
              percent_rank() OVER (PARTITION BY model_version, week ORDER BY risk_score DESC) AS pr
    FROM lab
)
SELECT model_version, week,
       count(*)                                    AS labelled_predictions,
       sum(y)                                      AS readmissions,
       round(avg(risk_score)::numeric, 4)          AS mean_predicted_risk,
       round(avg(y)::numeric, 4)                   AS actual_rate,
       round(((sum(rk) FILTER (WHERE y = 1)) - sum(y) * (sum(y) + 1) / 2.0)
             / NULLIF(sum(y) * (count(*) - sum(y)), 0), 4)           AS auc,
       round((sum(y) FILTER (WHERE pr < 0.10))::numeric / NULLIF(sum(y), 0), 4) AS capture_top10pct
FROM r GROUP BY model_version, week;

-- API health per hour
CREATE OR REPLACE VIEW mlops.v_api_health AS
SELECT date_trunc('hour', predicted_at) AS hour, model_version,
       count(*) AS requests,
       count(*) FILTER (WHERE status = 'error') AS errors,
       round(100.0 * count(*) FILTER (WHERE status = 'error') / count(*), 2) AS error_pct,
       round(percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms)::numeric, 1) AS p50_latency_ms,
       round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 1) AS p95_latency_ms,
       round(avg(risk_score)::numeric, 4) AS mean_risk_score,
       round(avg((risk_band = 'high')::int)::numeric, 4) AS high_risk_share
FROM mlops.prediction_log GROUP BY 1, 2;

-- Latest data-quality run
CREATE OR REPLACE VIEW mlops.v_data_quality_latest AS
SELECT * FROM mlops.data_quality_results
WHERE run_at = (SELECT max(run_at) FROM mlops.data_quality_results)
ORDER BY passed, severity DESC, check_name;

ANALYZE warehouse.fact_encounter;
ANALYZE warehouse.fact_lab;


-- #####################################################################
-- PART 7: DATA-QUALITY CHECKS
-- (from db/sql/30_checks.sql)
-- #####################################################################

-- =====================================================================
-- DATA-QUALITY CHECKS: run after every load. Results go to mlops.data_quality_results.
-- severity: error = pipeline should stop | warn = look at it | info = cleaning that happened
-- (All rows in one run share the same run_at because the file runs in one transaction.)
-- =====================================================================

INSERT INTO mlops.data_quality_results (check_name, table_name, failing_rows, severity, passed, details)
-- passed = no failing rows (info checks always pass: they only report what was cleaned)
SELECT check_name, table_name, failing_rows, severity, (severity = 'info' OR failing_rows = 0), details
FROM (

-- ---------- keys and joins (errors)
SELECT 'duplicate encounter_id in source', 'raw.index_encounters',
       (SELECT count(*) - count(DISTINCT encounter_id) FROM raw.index_encounters), 'error', NULL, 'each stay must appear once'
UNION ALL
SELECT 'encounter without a known patient', 'clean.encounters',
       (SELECT count(*) FROM clean.encounters e LEFT JOIN clean.patients p USING (patient_id) WHERE p.patient_id IS NULL), 'error', NULL, NULL
UNION ALL
SELECT 'encounter without a known hospital', 'clean.encounters',
       (SELECT count(*) FROM clean.encounters e LEFT JOIN clean.hospitals h USING (hospital_id) WHERE h.hospital_id IS NULL), 'error', NULL, NULL
UNION ALL
SELECT 'stay in both train and test', 'raw.train / raw.test',
       (SELECT count(DISTINCT t.encounter_id) FROM raw.train t JOIN raw.test s USING (encounter_id)), 'error', NULL, 'would leak labels'
UNION ALL
SELECT 'label not 0/1', 'clean.labels',
       (SELECT count(*) FROM clean.labels WHERE dataset = 'train' AND (readmit_30d IS NULL OR readmit_30d NOT IN (0, 1))), 'error', NULL, NULL
UNION ALL
SELECT 'labelled/test stay missing from encounters', 'clean.labels',
       (SELECT count(*) FROM clean.labels l LEFT JOIN clean.encounters e USING (encounter_id) WHERE e.encounter_id IS NULL), 'error', NULL, NULL

-- ---------- time logic (errors)
UNION ALL
SELECT 'discharge before admission', 'clean.encounters',
       (SELECT count(*) FROM clean.encounters WHERE discharge_dt < admit_dt), 'error', NULL, NULL
UNION ALL
SELECT 'unit transfer ends before it starts', 'clean.unit_transfers',
       (SELECT count(*) FROM clean.unit_transfers WHERE out_dt < in_dt), 'error', NULL, NULL
UNION ALL
SELECT 'prior visit dated after the admission', 'clean.prior_utilization',
       (SELECT count(*) FROM clean.prior_utilization p JOIN clean.encounters e USING (patient_id) WHERE p.visit_dt > e.admit_dt::date),
       'error', NULL, 'future information would leak into the model'
UNION ALL
SELECT 'prior visit on the same day as admission', 'clean.prior_utilization',
       (SELECT count(*) FROM clean.prior_utilization p JOIN clean.encounters e USING (patient_id) WHERE p.visit_dt = e.admit_dt::date),
       'info', NULL, 'usually the ED visit that led to the admission; excluded from warehouse prior-visit counts'

-- ---------- plausibility (warnings)
UNION ALL
SELECT 'birth year 1900 (placeholder)', 'clean.patients',
       (SELECT count(*) FROM clean.patients WHERE birth_year_suspect), 'warn', NULL, 'age set to NULL in the warehouse'
UNION ALL
SELECT 'age over 110 at admission', 'clean.encounters',
       (SELECT count(*) FROM clean.encounters e JOIN clean.patients p USING (patient_id) WHERE e.admit_year - p.birth_year > 110), 'warn', NULL, NULL
UNION ALL
SELECT 'ICD code not in lookup', 'clean.diagnoses',
       (SELECT count(*) FROM clean.diagnoses WHERE chapter IS NULL), 'warn', NULL, NULL
UNION ALL
SELECT 'lab value implausible (removed)', 'clean.lab_results',
       (SELECT count(*) FROM clean.lab_results WHERE NOT is_plausible), 'warn', NULL, 'see clean.rejected_values'
UNION ALL
SELECT 'vital sensor error (removed)', 'clean.vitals',
       (SELECT count(*) FROM clean.vitals WHERE NOT is_plausible), 'warn', NULL, 'SpO2 < 50 or HR > 220'

-- ---------- cleaning that happened (info)
UNION ALL
SELECT 'lab unit missing, filled with hospital''s usual unit', 'clean.lab_results',
       (SELECT count(*) FROM clean.lab_results WHERE unit_imputed), 'info', NULL, NULL
UNION ALL
SELECT 'lab x10 decimal typo fixed', 'clean.lab_results',
       (SELECT count(*) FROM clean.lab_results WHERE decimal_shift_fixed), 'info', NULL, NULL
UNION ALL
SELECT 'exact duplicate lab rows removed', 'raw.lab_results',
       (SELECT (SELECT count(*) FROM raw.lab_results)
             - (SELECT count(*) FROM (SELECT DISTINCT encounter_id, lab_code, lab_name, collected_dt, value, unit, abnormal_flag FROM raw.lab_results) x)),
       'info', NULL, NULL
UNION ALL
SELECT 'duplicate diagnosis positions removed', 'raw.diagnoses',
       (SELECT (SELECT count(*) FROM raw.diagnoses) - (SELECT count(*) FROM clean.diagnoses)), 'info', NULL, NULL
UNION ALL
SELECT 'temperature converted from Fahrenheit', 'clean.vitals',
       (SELECT count(*) FROM clean.vitals WHERE temp_was_fahrenheit), 'info', NULL, NULL
UNION ALL
SELECT 'medication "continued" flag rebuilt from stop date', 'clean.medications',
       (SELECT count(*) FROM clean.medications WHERE continued_flag_imputed), 'info', NULL, NULL
UNION ALL
SELECT 'stay with no discharge-planning record', 'clean.encounters',
       (SELECT count(*) FROM clean.encounters e LEFT JOIN clean.discharge_planning d USING (encounter_id) WHERE d.encounter_id IS NULL),
       'info', NULL, 'treated as "no plan recorded", not imputed'
) AS q (check_name, table_name, failing_rows, severity, passed_placeholder, details);


-- #####################################################################
-- PART 8: SUMMARY
-- #####################################################################
\echo ''
\echo 'DATA-QUALITY CHECKS (every error line should say passed = t)'
SELECT severity, passed, failing_rows, check_name FROM mlops.v_data_quality_latest;
\echo 'SPLIT'
SELECT split, count(*) AS stays, min(discharge_dt) AS first_discharge, max(discharge_dt) AS last_discharge
FROM features.encounter_split GROUP BY split ORDER BY min(discharge_dt);
\echo 'Done.'
