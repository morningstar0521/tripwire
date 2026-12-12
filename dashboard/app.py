"""Tripwire dashboard (M4 placeholder): header strip from the tripwire DB.

The three panels in DASHBOARD_SPEC.md (score distribution, PSI, champion-challenger
disagreement) arrive in M10. Read-only, no controls. Env: DATABASE_URL.
"""
import os

import psycopg
import streamlit as st

from queries import header

st.set_page_config(page_title="Tripwire", layout="wide")
st.title("Tripwire")
st.caption("Synthetic replay of IEEE-CIS historical data. Not production, not real users, not real INR.")

with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5) as conn:
    h = header(conn)

if not h["schema_ready"]:
    st.info("Waiting for the scorer to apply the tripwire schema.")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Events scored", h["events_scored"])
    c2.metric("Score failures", h["score_failures"])
    c3.metric("Champion version", h["champion_version"] or "none yet")
st.write("Panels (score distribution, PSI, champion vs challenger) come in M10.")
