# Readmission MLOps

Production version of our 30-day hospital readmission model (MS Data Science capstone, Production AI & MLOps).

The model is an equal-weight ensemble of LightGBM, XGBoost and logistic regression over 378 features, built from 13 hospital tables (109,787 encounters, 40 hospitals, 2019–2023).

## Team and ownership

| Person | Role | Branch | Owns |
| --- | --- | --- | --- |
| 1 | Data engineer | `data-pipeline` | `src/features.py`, `src/validation.py`, `dvc.yaml` |
| 2 | ML engineer | `training` | `src/model.py`, `src/train.py`, MLflow |
| 3 | Backend / DevOps | `api` | `src/api/`, `Dockerfile`, `.github/workflows/` |
| 4 | Application / QA | `dashboard` | `dashboard/`, `tests/` (coordination) |
| 5 | MLOps / monitoring | `monitoring` | `src/monitoring/` |

Fill in names here once roles are agreed.

## First-time setup (every team member)

You need Python 3.11 and Git installed.

```bash
git clone https://github.com/<owner>/readmission-mlops.git
cd readmission-mlops
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Then:

```bash
pip install -r requirements.txt
pytest -q          # should print "passed"
```

Put the 16 CSV files from `hospital_dataset.zip` into `data/raw/`. They are not stored in Git; Person 1 will set up DVC so `dvc pull` fetches them.

## Daily workflow

```bash
git checkout main && git pull          # start from the latest main
git checkout <your-branch>
git merge main                         # bring your branch up to date
# ... work, then:
git add <files>
git commit -m "Short description of the change"
git push
```

Open a pull request on GitHub into `main`. One teammate reviews it, CI must pass, then merge. Add one line to `CHANGELOG.md` in the same pull request.

## Rules

- Never commit data, models, `.venv/` or `mlruns/` (the `.gitignore` handles this).
- Adding a library: add it to `requirements.txt` in the same pull request.
- `docs/api_contract.md`, the feature column list and the risk-band cut-offs change only with agreement from all five.

## Running things

| What | Command |
| --- | --- |
| Tests | `pytest -q` |
| API (local) | `uvicorn src.api.main:app --reload` then open http://localhost:8000/docs |
| Dashboard (local) | `streamlit run dashboard/app.py` |
| MLflow UI | `mlflow ui` then open http://localhost:5000 |
