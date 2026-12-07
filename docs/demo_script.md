# Final demo script (about 10 minutes)

Setup before the audience arrives: server running, dashboard open and logged in, MLOps control page. Start a fresh simulation: data **future_demo**, scenario **early_discharge**, starting in week **1**, click Start.

| Min | Say | Do |
|---|---|---|
| 0 | The model is live and healthy. It scores every discharge and logs every prediction. | Run 3 weeks. Show **Patient risk** (pick a patient, show the reasons), then **Ward overview**. |
| 2 | Now the hospital changes: patients are being sent home earlier and more of them come back. Nobody tells the model. | Run 3 more weeks. Open **Model health**: input drift turns red first, because inputs need no outcomes. AUC still shows "not enough data": outcomes take 30 days. |
| 4 | A month later the outcomes arrive and the accuracy confirms it. | Run 4 more weeks. AUC turns red. Point at the amber and red lines and the banner "retraining recommended". |
| 6 | The loop: detect, retrain, check, decide. | Run 6 more weeks, then **MLOps control, Run retraining**. Read the decision: gain, interval, Brier. If it was rejected, say why that is the system working, run 2 more weeks and try again. |
| 8 | New version is live, the old one is kept. | Show history table, **Model health** (grey line where version changed), and click Roll back to show it is reversible (then retrain again if time allows). |
| 9 | Also production-ready: tests, CI/CD, security. | Show GitHub Actions green run, `docs/security.md`, MLflow runs, S3/DVC. |

Backup if something fails: restart the simulation; every step is deterministic, so it repeats exactly. Rehearsal on this data: drift alert about week 5, accuracy alert about week 8, retraining promotes at about week 16 (+0.02 AUC).

Two other scenarios to mention or show: **service_issue** (errors and slow replies, shows on latency and error rate and does not trigger retraining) and **none** (stays healthy).
