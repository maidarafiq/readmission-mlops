# Changelog

One line per merged pull request, newest first: date, person, change.

- 2026-12-11 · Claude · New Readmission Risk Console replaces the old dashboard: login with staff and admin roles, patient prediction with readable editable fields and explanations, interactive dashboard, admin model health / alerts / simulation / retraining (retraining runs as a background job)
- 2026-12-10 · Saleem · Deploys are manual by design (SSH stays limited to the team's IPs): the Deploy workflow no longer runs after every CI pass, only by hand; docs/deployment_aws.md gives the manual update commands
- 2026-12-10 · Saleem · Training: MLflow run files now go to mlflow/artifacts (mounted in the containers) instead of ./mlruns, which failed with Permission denied: '/app/mlruns' in Docker on the server
- 2026-12-10 · Saleem · Deploy workflow: the health check now runs curl on the server over SSH (http://localhost:8000/health), because GitHub's machines are not on the security group's allow list for port 8000
- 2026-12-02 · Split, features, model and training moved from 01_ReadmitOps_Training_Pipeline.ipynb into src/ (five-partition split, train-only learning, ReadmissionEnsemble class, MLflow tracking, v1 registered as champion); AUC 0.7630 on validation matches the notebook
- 2026-12-03 · Containers (Step 7): Dockerfile, docker-compose.yml (db, api, tools), requirements-docker.txt, scripts/bootstrap.sh for first-time setup on a server, docs/deploy.md; requirements.txt now asks for dvc[s3] (needed to push to S3). The full test suite passes in a clean environment built only from requirements-docker.txt
- 2026-12-03 · Real prediction API (src/api/main.py): /predict and /predict/batch fetch features from Postgres by encounter id, score with the champion, return risk band and top reasons, and log every request (also failures) to mlops.prediction_log; /health, /model, and a key-protected /admin/reload. Scores match the offline model; 400 patients take about 0.7 s
- 2026-12-03 · Data versioning added: dvc.yaml defines the pipeline (split -> features -> validate); raw data tracked with DVC (data/raw.dvc); storage is the S3 bucket readmission-mlops, with a local folder as a stand-in until AWS keys are set up. dvc repro rebuilds everything, dvc pull restores a past data version
- 2026-12-03 · Central Postgres wired in: db/20_pipeline_tables.sql (monitoring_metrics, sim_clock), src/db.py (connection, 378-column feature table, read/write), src/load_features.py (loads and verifies all five partitions; model scores AUC 0.7630 from the database). DB tests skip when no Postgres is reachable
- 2026-12-03 · Data validation added (src/validation.py, Pandera): 12 raw tables checked for columns, types, allowed values, ranges and links between tables; 5 feature partitions checked against feature_schema.json, labels and split overlap. Run with python -m src.validation
- 2026-11-28 · Feature engineering moved from notebook into src/features.py (109,787 x 382, Parquet), with tests; birth_year 1900 placeholder documented
- 2026-11-28 · Chronological split by discharge date (src/make_split.py) with tests; encounter IDs fixed to text in API, contract and dashboard
- 2026-11-28 · Phase 0: repository structure, config, API contract, placeholder API, smoke tests, CI workflow
