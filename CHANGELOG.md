# Changelog

One line per merged pull request, newest first: date, person, change.

- 2026-12-02 · Split, features, model and training moved from 01_ReadmitOps_Training_Pipeline.ipynb into src/ (five-partition split, train-only learning, ReadmissionEnsemble class, MLflow tracking, v1 registered as champion); AUC 0.7630 on validation matches the notebook
- 2026-11-28 · Feature engineering moved from notebook into src/features.py (109,787 x 382, Parquet), with tests; birth_year 1900 placeholder documented
- 2026-11-28 · Chronological split by discharge date (src/make_split.py) with tests; encounter IDs fixed to text in API, contract and dashboard
- 2026-11-28 · Phase 0: repository structure, config, API contract, placeholder API, smoke tests, CI workflow
