"""Login, roles and password storage.

Two roles: 'staff' (patient prediction and dashboard) and 'admin' (also model health, alerts,
simulation and retraining). Passwords are stored as salted PBKDF2-SHA256 hashes in
mlops.app_users; the plain text is never kept. Create or reset users with  python -m src.app_setup.
"""
import hashlib
import hmac
import os
import time

import sqlalchemy as sa
import streamlit as st

from webapp import theme

ITERATIONS = 240_000
MAX_FAILS = 5
LOCK_SECONDS = 30
_dummy = None


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, it, salt, want = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(it))
        return hmac.compare_digest(dk.hex(), want)
    except Exception:
        return False


def upsert_user(engine, username: str, role: str, password: str, full_name: str = None):
    if role not in ("staff", "admin"):
        raise ValueError("role must be 'staff' or 'admin'")
    if len(password) < 8:
        raise ValueError("password must have at least 8 characters")
    with engine.begin() as con:
        con.execute(sa.text("""
            INSERT INTO mlops.app_users (username, role, full_name, password_hash)
            VALUES (:u, :r, :n, :h)
            ON CONFLICT (username) DO UPDATE
              SET role = EXCLUDED.role, full_name = EXCLUDED.full_name, password_hash = EXCLUDED.password_hash"""),
            {"u": username.strip().lower(), "r": role, "n": full_name, "h": hash_password(password)})


def authenticate(engine, username: str, password: str):
    """Return {'username', 'role', 'full_name'} when the credentials are right, else None."""
    global _dummy
    with engine.connect() as con:
        row = con.execute(sa.text(
            "SELECT username, role, full_name, password_hash FROM mlops.app_users WHERE username = :u"),
            {"u": (username or "").strip().lower()}).first()
    if row is None:                      # same work for unknown users, so timing does not reveal them
        _dummy = _dummy or hash_password("not-a-real-password")
        verify_password(password or "", _dummy)
        return None
    if not verify_password(password or "", row.password_hash):
        return None
    with engine.begin() as con:
        con.execute(sa.text("UPDATE mlops.app_users SET last_login = now() WHERE username = :u"),
                    {"u": row.username})
    return {"username": row.username, "role": row.role, "full_name": row.full_name or row.username}


# ----------------------------------------------------------------- screens and guards
def current_user():
    return st.session_state.get("user")


def logout():
    for k in list(st.session_state.keys()):
        del st.session_state[k]


def login_screen(engine):
    left, mid, right = st.columns([1, 1.25, 1])
    with mid:
        st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='page-head' style='text-align:center'><h2>Readmission Risk Console</h2>"
            f"<p>30-day readmission prediction for hospital staff</p></div>", unsafe_allow_html=True)
        locked = st.session_state.get("locked_until", 0) - time.time()
        with st.form("login"):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            go = st.form_submit_button("Sign in", type="primary", width="stretch", disabled=locked > 0)
        if locked > 0:
            st.error(f"Too many failed attempts. Try again in {int(locked) + 1} seconds.")
        elif go:
            user = authenticate(engine, username, password)
            if user:
                st.session_state.pop("fails", None)
                st.session_state["user"] = user
                st.rerun()
            fails = st.session_state.get("fails", 0) + 1
            st.session_state["fails"] = fails
            if fails >= MAX_FAILS:
                st.session_state["locked_until"] = time.time() + LOCK_SECONDS
                st.session_state["fails"] = 0
            st.error("Wrong username or password.")
        st.caption("Access is for authorised hospital staff. Activity is recorded.")


def require_role(role: str):
    u = current_user()
    if not u or (role == "admin" and u["role"] != "admin"):
        st.error("This page is only available to administrators.")
        st.stop()
    return u
