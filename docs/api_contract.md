# API contract

Agreed by all five team members on: ____________

Changes to this file need agreement from the whole team, because the API (Person 3), dashboard (Person 4), feature pipeline (Person 1) and monitoring (Person 5) all depend on it.

## Design choice: precomputed features

Each encounter's 378 features are built from 11 related tables (diagnoses, labs, vitals, medications and others). Rebuilding them per request is slow and complex, so:

- Person 1's pipeline precomputes features for every encounter into `data/processed/features.parquet`.
- The API accepts an `encounter_id` and looks up that row.
- A second endpoint accepts feature values directly, for tests and the drift simulation.

In a real hospital system, features would be computed by a feature store when a patient is discharged. We note this as a limitation in the report.

## Endpoints

### `GET /health`

```json
{"status": "ok", "model_version": "1"}
```

### `POST /predict`

Request:

```json
{"encounter_id": 123456}
```

Response (200):

```json
{
  "encounter_id": 123456,
  "readmission_probability": 0.27,
  "risk_band": "high",
  "model_version": "1",
  "latency_ms": 41.0
}
```

Errors: `404` if the encounter ID is unknown; `422` if the request is malformed.

### `POST /predict_features`

Request: a list of objects, each holding the model's feature columns by name. Missing columns are treated as missing values.

Response (200):

```json
{"probabilities": [0.08, 0.31], "model_version": "1"}
```

## Risk bands

| Band | Probability |
| --- | --- |
| low | below 0.10 |
| medium | 0.10 to below 0.25 |
| high | 0.25 and above |

These cut-offs are provisional. The training data's readmission rate is about 10%. Revisit the cut-offs once Person 2 has cross-validated predictions.

## Excluded columns

Never used as model inputs: `patient_id`, `attending_id`, `discharge_dt`, `zip3`.
