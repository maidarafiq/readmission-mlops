"""One-time setup for the Readmission Risk Console, safe to repeat.

    python -m src.app_setup                 create tables and users, score the reserved patients
    python -m src.app_setup --users-only    only create / reset the two logins
    python -m src.app_setup --scores-only   only re-score the patients with the live model

Logins come from the environment (see .env.example):
    STAFF_USERNAME (default staff)   STAFF_PASSWORD
    ADMIN_USERNAME (default admin)   ADMIN_PASSWORD
If a password is not set, that user is left untouched. Passwords are stored hashed.
"""
import argparse
import json
import os

import joblib

from src import config, db


def create_users(engine) -> list:
    from webapp import auth
    made = []
    for role, default_name, label in (("staff", "staff", "Hospital staff"), ("admin", "admin", "Administrator")):
        pw = os.environ.get(f"{role.upper()}_PASSWORD", "")
        name = os.environ.get(f"{role.upper()}_USERNAME", default_name)
        if pw:
            auth.upsert_user(engine, name, role, pw, label)
            made.append(f"{role}: {name}")
        else:
            print(f"{role.upper()}_PASSWORD is not set: the {role} login was not changed")
    return made


def score_patients(engine):
    from webapp import scoring
    meta = json.loads(config.CHAMPION_META_PATH.read_text())
    return scoring.score_all(engine, joblib.load(config.CHAMPION_PATH), meta)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--users-only", action="store_true")
    ap.add_argument("--scores-only", action="store_true")
    a = ap.parse_args(argv)
    engine = db.get_engine()
    db.init_pipeline_tables(engine)
    if not a.scores_only:
        print("logins ready:", ", ".join(create_users(engine)) or "none")
    if not a.users_only:
        print(f"{score_patients(engine):,} patients scored")


if __name__ == "__main__":
    main()
