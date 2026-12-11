# One image for everything we run: the API, the dashboard and the one-off jobs
# (loading features, training, retraining). docker-compose.yml chooses the command.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# libgomp1: needed by LightGBM and XGBoost.  curl: used by the container health check.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Libraries first: this layer is rebuilt only when requirements-docker.txt changes.
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# Then our code. Data, models and the experiment store are mounted at run time, not baked in.
COPY src ./src
COPY db ./db
COPY dashboard ./dashboard
COPY webapp ./webapp
COPY .streamlit ./.streamlit
COPY pytest.ini ./pytest.ini

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
