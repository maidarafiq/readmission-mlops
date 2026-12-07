# Security

What protects the system, and what a reviewer can check.

| Area | What we did | Where |
|---|---|---|
| Who may call the API | Every prediction call needs a key in the `X-API-Key` header. Keys come from `API_KEYS` in `.env`; compose refuses to start without them. Compared in constant time. | `src/api/main.py` |
| Admin actions | Reloading the model needs a separate `X-Admin-Key`. | `/admin/reload` |
| Dashboard | Password from `DASHBOARD_PASSWORD`; it refuses to open if none is set. | `dashboard/app.py` |
| Abuse | Rate limit per client (`RATE_LIMIT_PER_MIN`), 1 MB request cap, at most 500 patients per batch, ids checked against a pattern. | API |
| Tampering with the monitoring clock | A caller cannot choose the prediction time unless the operator sets `ALLOW_BACKDATING=1` (only the demo does). | API |
| Browser safety | Security headers on every response (no sniffing, no framing, no referrer). | API |
| Secrets | Passwords and keys live only in `.env` on the server and in GitHub Secrets. `.env`, data, models are in `.gitignore`. AWS keys are never in the code. | repo |
| Containers | `no-new-privileges`, all Linux capabilities dropped, run as an unprivileged user, database only reachable from the server itself. | `docker-compose.yml` |
| AWS | The server uses an IAM role to read S3 (no keys on disk). The security group opens SSH, 8000 and 8501 to the team's addresses only. | AWS console |
| Libraries | `pip-audit` runs in CI and reports known vulnerable packages. | `.github/workflows/ci.yml` |
| Patient privacy | The data is synthetic/anonymised. The prediction log stores encounter ids, scores and a handful of model inputs, never names. | `mlops.prediction_log` |

## Known limits (say these in the report)
- HTTP, not HTTPS. For a real hospital, put the server behind a load balancer or reverse proxy with a certificate.
- One shared password for the dashboard; no per-user accounts or audit of who clicked what.
- Keys are rotated by editing `.env` and restarting; there is no automatic rotation.

## If a key leaks
1. AWS keys: ask the account owner to deactivate and replace them in IAM.
2. API or admin key: change it in `.env` on the server, then `docker compose up -d`.
3. Rewrite nothing in Git history unless the secret was committed; if it was, treat it as leaked and replace it anyway.
