# Readmission Risk Console: guide

One Streamlit app (`dashboard/app.py`, code in `webapp/`) with two roles.

| Page | Staff | Admin |
|---|---|---|
| Patient prediction: pick a patient, details fill in, edit if wanted, predict, see the reasons | yes | yes |
| Hospital dashboard: filters and charts over all stored patients | yes | yes |
| Model health: every monitored check against its limits | | yes |
| Alerts: active alerts, history, run a check now | | yes |
| Simulation: replay the hospital week by week | | yes |
| Retraining: reasons, run retraining, history, roll back | | yes |

## Setup (once per database)

    python -m src.db init          # creates the new tables
    # set STAFF_PASSWORD and ADMIN_PASSWORD in .env (see .env.example), then:
    python -m src.app_setup        # creates the two logins and scores all future_dev / future_demo patients
    streamlit run dashboard/app.py

On the server `scripts/bootstrap.sh` does this. Re-run `python -m src.app_setup --users-only` to change a password.

## How the pieces connect

- **Patients.** The picker lists the `future_dev` and `future_demo` patients. Details come from `features.encounter_features`; 24 of the 378 model inputs are editable, with readable names (`webapp/labels.py`). The other inputs come from the stored record.
- **Prediction.** The live model (`models/champion.joblib`) scores the record in the app. Each submitted prediction is saved in `mlops.staff_predictions` (who, when, what was changed). It is kept apart from `mlops.prediction_log`, so edited inputs never disturb monitoring.
- **Dashboard.** Reads `mlops.patient_scores`, one stored score per patient. It is rebuilt by `python -m src.app_setup --scores-only`, by the "Score all patients" button, and automatically after a model is promoted or rolled back.
- **Monitoring and alerts.** Come from the replay: each simulated week scores patients, releases outcomes 30 days after discharge, and runs `src.monitoring.evaluate`. The Alerts page turns the metric history into raised / escalated / cleared events.
- **Retraining.** The button writes a row to `mlops.retrain_jobs` and starts `python -m src.retrain_worker <job>` as a separate process. That runs `src.retrain.retrain()` (train a challenger, test on recent unseen patients, promote only if clearly better), logs progress to the row, and re-scores patients after a promotion. The page shows live progress.

## Demo flow (about 8 minutes)

1. Sign in as staff. Pick a patient (or Random patient), press Predict, walk through the four tabs. Change age or a lab value and predict again: the page shows original vs changed risk.
2. Open the dashboard. Filter by month and risk level. Show the heat map and the highest-risk table.
3. Sign out, sign in as admin. Simulation: start `future_demo`, problem "earlier discharge" from week 1, run 8 + 8 weeks.
4. Model health and Alerts: input drift first, accuracy later, retrain recommended.
5. Retraining: show the reasons, press Retrain model now, watch the log, show the outcome and the history chart. Roll back if you want to repeat.
