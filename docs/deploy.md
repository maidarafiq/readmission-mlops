# Running the system with Docker

Status: written in Step 7. The containers are built and run for the first time on the AWS
server (Step 11), and the build is checked automatically on every push once the CI pipeline
is extended (Step 10).

## What runs

| Service | What it is | Port |
| --- | --- | --- |
| `db` | Postgres 16: the shared database (raw, clean, features, warehouse, mlops layers) | 5432, server only |
| `api` | The prediction API (`src/api/main.py`) | 8000 |
| `dashboard` | The Streamlit dashboard (patients, ward, model health, MLOps control) | 8501 |
| `tools` | The same image, used for one-off jobs: loading features, training, retraining | none |

All services use one image, built from
`Dockerfile`, with libraries from `requirements-docker.txt`.

## Where the data lives

| Folder on the server | What it holds | How it gets there |
| --- | --- | --- |
| `data/` | raw CSVs and processed features | `dvc pull` from the S3 bucket |
| `models/` | the champion model | written by `src.train`, later by retraining |
| `mlflow/` | experiment runs and the model registry | written by training |
| Docker volume `pgdata` | the database files | created by Postgres |

None of these are in Git.

## First-time setup on a server

1. Install Docker (with the compose plugin), Git and DVC (`pip install "dvc[s3]"`).
2. `git clone` the repository and `cd` into it.
3. `cp .env.example .env`, then edit `.env` and set both passwords.
4. `bash scripts/bootstrap.sh`

The script pulls the data, builds the database from the CSVs, loads the features, trains
version 1 inside the same image that serves it, and starts the API. It can be run again.

The model is trained inside the container on purpose: a model saved on a laptop can fail to
load when library versions differ, and this way training and serving always match.

## Everyday commands

```
docker compose ps                              what is running
docker compose logs -f api                     follow the API log
docker compose up -d --build api               rebuild and restart the API after a code change
docker compose run --rm tools python -m src.db status
docker compose down                            stop (the database keeps its data)
docker compose down -v                         stop and DELETE the database (careful)
```

Switching to a newly promoted model without a restart:
`curl -X POST http://localhost:8000/admin/reload -H "X-Admin-Key: <ADMIN_API_KEY from .env>"`
