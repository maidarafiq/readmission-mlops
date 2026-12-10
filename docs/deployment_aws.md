# Deploying on AWS

One server runs everything with Docker Compose: database, API (port 8000) and dashboard (port 8501).

## One-time setup (account owner and DevOps)
1. **Server**: EC2, Ubuntu 24.04, `m7i-flex.large` (8 GB memory), 30 GB gp3 disk, region ap-south-1.
2. **Security group**: allow ports 22, 8000 and 8501 only from the team's IP addresses.
3. **IAM role** on the server with read access to `s3://readmission-mlops` (so DVC can pull the data without keys).
4. **Install**: Docker with the compose plugin, git, and DVC (`pipx install "dvc[s3]"`).
5. **Get the code**: `git clone https://github.com/<team>/readmission-mlops.git ~/readmission-mlops`
6. **Passwords**: `cp .env.example .env`, then set every value to a long random string.
7. **Build everything**: `bash scripts/bootstrap.sh` (about 15 minutes; it pulls data, builds the database, trains version 1, starts the services).

## Every release afterwards
Deploys are manual by design: SSH (port 22) only accepts the team's IP addresses, so GitHub cannot log in to the server. Merge to `main`, wait for CI to pass, then on the server:
```
cd ~/readmission-mlops && git pull --ff-only origin main
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
docker compose up -d --build --wait api dashboard
curl -s http://localhost:8000/health; echo
```
The **Deploy** workflow (`.github/workflows/deploy.yml`) does the same steps, but only works if port 22 is opened to GitHub and the secrets `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY` are set; it runs only when started by hand.

## Going back
On the server: `git checkout <earlier commit or tag>`, then the `docker compose up` line above (`git checkout main` to return). The model itself is rolled back from the dashboard (MLOps control, Roll back).

## Saving money
Stop the instance when nobody is using it (EC2 console, Instance state, Stop). Data on the disk survives. Start it again before the demo and check `http://<address>:8501`.
Set a monthly budget alert in AWS Billing.
