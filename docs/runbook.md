# Runbook: what to do when

| What you see | What it means | What to do |
|---|---|---|
| Dashboard, Model health: **input drift** amber/red | Patients look different from the training data. Accuracy may not have dropped yet. | Look at "which inputs moved". Check with the hospital whether practice changed. Prepare to retrain. |
| **AUC** or **calibration** red | Predictions are measurably worse on patients whose outcome is known. | MLOps control, Run retraining. Read the decision and the reason. |
| Retraining **rejected** | The new model was not clearly better. The live model stays. | Wait for more labelled weeks, then try again. Nothing is broken. |
| Retraining **promoted** | New version now serves patients. | Watch Model health for two weeks. If it gets worse, Roll back. |
| **Latency** or **error rate** red | The service is slow or failing, not the model. | `docker compose logs --tail 100 api`; `docker compose ps`; restart with `docker compose restart api`. |
| `/health` says degraded | Database down or model file missing. | `docker compose ps`; check `models/champion.joblib` exists; `docker compose up -d`. |
| Dashboard says wrong password / no password | `.env` is missing `DASHBOARD_PASSWORD`. | Set it, `docker compose up -d dashboard`. |

## Commands (on the server, in the project folder)
```
docker compose ps                         what is running
docker compose logs -f api                watch the API
docker compose up -d --build              apply a code change
docker compose run --rm tools python -m src.retrain --rollback     go back one model
docker compose run --rm tools python -m src.monitoring.evaluate --live    check health now
```
