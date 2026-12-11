#!/usr/bin/env bash
# First-time setup of the whole system on a server. Safe to run again.
# Needs: Docker with the compose plugin, git, and DVC (pip install "dvc[s3]") on the host.
# Run from anywhere:  bash scripts/bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || { echo "Missing .env. Copy .env.example to .env and set the passwords."; exit 1; }
command -v dvc >/dev/null || { echo 'DVC is missing: pip install "dvc[s3]"'; exit 1; }
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
mkdir -p data models mlflow

echo "1/6  Pulling data from DVC storage"
dvc pull

echo "2/6  Starting the database"
docker compose up -d --wait db

echo "3/6  Building the database layers from the CSVs (about 5 minutes)"
docker compose exec -T db psql -U hospital -d hospital -v datadir=/data/raw -f /db/hospital_db_full.sql > /tmp/db_build.log
tail -n 12 /tmp/db_build.log

echo "4/6  Creating the pipeline tables and loading the features"
docker compose run --rm tools python -m src.db init
docker compose run --rm tools python -m src.load_features

echo "5/6  Training the first model (version 1) inside the same image that will serve it"
docker compose run --rm tools python -m src.train
docker compose run --rm tools python -m src.app_setup   # logins + stored risk scores for the app

echo "6/6  Starting the API and the dashboard"
docker compose up -d --build --wait api dashboard
curl -fsS http://localhost:8000/health && echo
echo "Done. Console: http://<server-address>:8501   API docs: http://<server-address>:8000/docs"
