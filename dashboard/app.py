"""Readmission Risk Console (Streamlit).  Start it with:

    streamlit run dashboard/app.py

The app itself lives in the webapp/ package. This file only starts it, so the Docker and AWS
commands keep working unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from webapp.main import run  # noqa: E402

run()
