# Model card: 30-day hospital readmission model

**What it does.** Estimates, at discharge, the probability that a patient returns to hospital within 30 days, so that discharge planners can focus follow-up on the patients most likely to return.

**Model.** Equal-weight average of three models: logistic regression, LightGBM and XGBoost, trained on 378 features built from the encounter, patient history and lab data. Registered in MLflow as `readmission-ensemble`; the live version is the alias `champion`.

**Data.** 109,787 stays, split by discharge date so that the model is always tested on later patients than it was trained on: train 46,185, validation 7,698, test 7,697 (sealed until the final report), plus two later partitions (10,000 and 5,395 stays) used to simulate the deployed hospital. Outcomes become known 30 days after discharge, and the system respects that delay.

**Performance (version 1, validation set, 7,698 patients, 9.8% readmitted).**

| Measure | Value |
|---|---|
| AUC (ranking quality) | 0.763 |
| Average precision | 0.342 |
| Brier score | 0.077 |
| Average predicted risk vs actual rate | 9.96% vs 9.81% |
| At the 0.10 flag threshold: share of patients flagged | 31.2% |
| Readmissions caught (recall) / correct flags (precision) | 66.4% / 20.9% |

**Risk bands.** Low below 0.10, medium 0.10 to 0.25, high 0.25 and above.

**Intended use.** Support for staff deciding who gets a follow-up call or earlier clinic visit. Not for deciding whether a patient may be discharged, and not for anything outside the hospital the data came from.

**Limits and risks.**
- Four in five flagged patients are not readmitted; the threshold trades missed readmissions against wasted follow-up work and can be changed by the hospital.
- The model is trained on past practice. When practice changes (for example earlier discharges) its accuracy falls; that is what the monitoring detects, and our demo simulates it.
- Some birth years in the source data are implausible (1900); we left the data as delivered and recorded this as a data-quality finding.
- Fairness across patient groups has not been audited in this project.

**Monitoring and updates.** Inputs, predictions, accuracy, calibration, latency, errors and the share of high-risk patients are checked every week against `src/monitoring/thresholds.yaml`. A retrained model replaces the live one only if it beats it on recent, unseen patients with a statistically clear margin and is no worse calibrated; the previous model stays available for rollback.
