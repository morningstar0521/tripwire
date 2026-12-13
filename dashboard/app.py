"""Tripwire dashboard: header strip + three panels. Read-only, no controls.

Live mode (default): reads the tripwire DB (DATABASE_URL) and consumer-group lag (STREAM_REDIS_URL).
Snapshot mode (SNAPSHOT_PATH, or snapshot/data.json when no DATABASE_URL is set): aggregate snapshot, for the
hosted copy (Streamlit Community Cloud needs no secrets).
Both modes render the same aggregates: live mode builds a snapshot in memory first.
Colors: champion = categorical slot 1 (blue), challenger = slot 2 (orange), fixed order.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import panels  # noqa: E402
from compat import stretch  # noqa: E402
import snapshot  # noqa: E402

ROLE_COLORS = alt.Scale(domain=["champion", "challenger"], range=["#257de0", "#f47230"])
REF_GRAY = "#8c8c8c"
REPO = "https://github.com/morningstar0521/tripwire"
GLOSSARY = """
- **Replay**: historical IEEE-CIS transactions sent through the payment pipeline as if they were arriving now.
  Synthetic: no real users or money.
- **Champion**: the model whose decisions are used. **Challenger**: a candidate model that scores the same
  events in shadow; its decisions are recorded but never used.
- **Calibrated score**: the model's estimated probability that a transaction is fraud (0 to 1).
- **Review decision**: send to manual review when expected fraud loss (score x amount) beats the review cost.
- **PSI (population stability index)**: how much a feature's distribution has moved away from the training
  data. Below 0.10 normal, 0.10-0.20 watch, above 0.20 retrain review.
- **Promotion test**: the challenger replaces the champion only if it is better on matured labels (bootstrap
  confidence interval and McNemar test) and not more than 1.5x slower.
- **Lag**: events published to the stream but not yet read by a model. 0 means fully caught up.
"""


@st.cache_data(ttl=10)
def live_snapshot() -> dict:
    import psycopg

    import queries

    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5) as conn:
        data = queries.fetch(conn, os.environ.get("STREAM_REDIS_URL"))
    snap = snapshot.build(data)
    snap["label"] = "Live view of a local run. Synthetic replay of IEEE-CIS historical data. Not production."
    return snap


def load() -> dict:
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "snapshot", "data.json")
    path = snapshot.resolve_path(os.environ, os.path.normpath(default))
    if path:
        with open(path) as f:
            return snapshot.load(json.load(f))
    return snapshot.load(live_snapshot())


def header(h: dict) -> None:
    if not h.get("schema_ready", True):
        st.info("Waiting for the scorer to apply the tripwire schema.")
        return
    lag = h.get("group_lag")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Events scored (champion)", f"{h.get('events_scored') or 0:,}",
              help="Replayed payment events the live model scored, exactly once each.")
    c2.metric("Score failures", f"{h.get('score_failures') or 0:,}",
              help="Events that still failed after 5 attempts and were set aside instead of silently dropped.")
    c3.metric("Max group lag (undelivered)", f"{max(v or 0 for v in lag.values()):,}" if lag else "n/a",
              help="Events waiting in the stream for each model. 0 means both are caught up.")
    if lag:
        c3.caption(", ".join(f"{g}: {v}" for g, v in lag.items()))
    version = h.get("champion_version")
    c4.metric("Champion model", version.rsplit("-", 1)[0] if version else "none yet",
              help="The model whose review decisions are used. The suffix is a hash of its files.")
    if version:
        c4.caption(f"version {version}")


def score_panel(hist: pd.DataFrame, progress: pd.DataFrame) -> None:
    st.subheader("1. Calibrated score distribution")
    if hist.empty:
        st.info("No scores yet.")
        return
    st.caption("How to read this: left, how each model's fraud probabilities are spread across scored events. "
               "Most transactions are legitimate, so most scores sit near 0; the log scale keeps the rare high "
               "scores (the ones sent to review) visible. Right, the 90th-percentile score in each twentieth of "
               "the replay: a flat line means scoring stayed stable over time.")
    left, right = st.columns(2)
    # fraud is rare, so most scores sit in the lowest bin: a log y-axis keeps the tail (where reviews happen) visible
    hist = hist.assign(bin_mid=(hist["bin_low"] + hist["bin_high"]) / 2)
    hist = hist[hist["share"] > 0]
    stretch(left.altair_chart, alt.Chart(hist).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
            x=alt.X("bin_mid:Q", title="calibrated score (20 bins)"),
            y=alt.Y("share:Q", title="share of scored events (log scale)", scale=alt.Scale(type="log"),
                    axis=alt.Axis(format="%")),
            color=alt.Color("role:N", scale=ROLE_COLORS, title=None),
            tooltip=["role", alt.Tooltip("bin_low:Q", format=".2f"), alt.Tooltip("bin_high:Q", format=".2f"),
                     "count:Q", alt.Tooltip("share:Q", format=".1%")]))
    stretch(right.altair_chart, alt.Chart(progress).mark_line(strokeWidth=2).encode(
            x=alt.X("bucket:Q", scale=alt.Scale(domain=[1, 20]), axis=alt.Axis(format="d", tickMinStep=1), title="replay progress (20 equal buckets of scored events)"),
            y=alt.Y("p90:Q", title="90th percentile score"),
            color=alt.Color("role:N", scale=ROLE_COLORS, title=None),
            tooltip=["role", "bucket", alt.Tooltip("p50:Q", format=".3f"), alt.Tooltip("p90:Q", format=".3f"),
                     "count:Q"]))


def psi_panel(latest: pd.DataFrame, history: pd.DataFrame, decisions: pd.DataFrame) -> None:
    st.subheader("2. Feature drift (PSI vs the training window)")
    st.caption("How to read this: each bar compares one input feature in the replayed events with the training "
               "data. Short bars (below 0.10) mean the data still looks like what the model learned from; a bar "
               "past 0.20 would log a retrain review. The table lists every decision the automated checks made.")
    if latest.empty:
        st.info("No drift run yet (make drift).")
    else:
        features = latest[latest["feature"] != "score_cal"]
        refs = pd.DataFrame({"psi": [panels.MONITOR, panels.REVIEW], "label": ["0.10 monitor", "0.20 retrain review"]})
        bars = alt.Chart(features).mark_bar(cornerRadiusEnd=4, color="#257de0").encode(
            x=alt.X("psi:Q", title="PSI, latest drift run", scale=alt.Scale(domainMin=0)),
            y=alt.Y("feature:N", sort="-x", title=None, scale=alt.Scale(paddingInner=0.35)),
            tooltip=["feature", alt.Tooltip("psi:Q", format=".4f"), "band"])
        rules = alt.Chart(refs).mark_rule(strokeDash=[4, 4], color=REF_GRAY, strokeWidth=1.5).encode(
            x="psi:Q", tooltip=["label"])
        stretch(st.altair_chart, alt.layer(bars, rules).properties(height=28 * len(features) + 30))
        st.caption("Dashed lines: 0.10 = monitor more often, 0.20 = retrain review. Bars left of 0.10 "
                   "are normal.")
        score_row = latest[latest["feature"] == "score_cal"]
        if not score_row.empty:
            st.caption(f"Score drift (score_cal vs the val window): PSI {score_row['psi'].iloc[0]:.4f}")
    if len(history) > 1:
        line = alt.Chart(history).mark_line(strokeWidth=2, point=True, color="#257de0").encode(
            x=alt.X("window_end:T", title="drift run"), y=alt.Y("psi:Q", title="highest feature PSI"),
            tooltip=["window_end:T", "feature", alt.Tooltip("psi:Q", format=".4f")])
        fired = decisions[decisions["rule"] == "psi_review"] if not decisions.empty else decisions
        layers = [line, alt.Chart(pd.DataFrame({"psi": [panels.REVIEW]})).mark_rule(
            strokeDash=[4, 4], color=REF_GRAY).encode(y="psi:Q")]
        if not fired.empty:
            layers.append(alt.Chart(fired).mark_rule(color="#404040", strokeWidth=2).encode(
                x="created_at:T", tooltip=["rule", "summary"]))
        stretch(st.altair_chart, alt.layer(*layers))
        st.caption("Highest feature PSI per drift run. Dashed line: 0.20. Solid vertical line: a psi_review "
                   "rule fired (hover for details).")
    if not decisions.empty:
        st.markdown("**Rule firings** (decisions_log)")
        stretch(st.dataframe, decisions, hide_index=True)


def disagreement_panel(d: pd.DataFrame) -> None:
    st.subheader("3. Champion vs challenger disagreement")
    st.caption("How to read this: the challenger scores the same events in shadow. This shows how often it would "
               "have made a different review decision. Disagreement alone does not mean better or worse: the "
               "promotion test on matured labels decides that.")
    if d.empty:
        st.info("No challenger scores yet (docker compose --profile shadow up -d).")
        return
    total, differ = int(d["paired"].sum()), int(d["disagreements"].sum())
    st.caption(f"{differ:,} of {total:,} paired events got different decisions ({differ / total:.1%}). "
               "Replay-based shadow on historical data; challenger decisions never feed the review queue.")
    stretch(st.altair_chart, alt.Chart(d).mark_line(strokeWidth=2, point=True, color="#f47230").encode(
            x=alt.X("bucket:Q", scale=alt.Scale(domain=[1, 20]), axis=alt.Axis(format="d", tickMinStep=1), title="replay progress (20 equal buckets of paired events)"),
            y=alt.Y("rate:Q", title="decision disagreement rate", axis=alt.Axis(format="%")),
            tooltip=["bucket", "paired", "disagreements", alt.Tooltip("rate:Q", format=".1%")]))


st.set_page_config(page_title="Tripwire", layout="wide")
data = load()
st.title("Tripwire: real-time fraud risk scoring")
st.caption(data["label"])
with st.container(border=True):
    st.markdown("**What you're looking at.** Historical card transactions were replayed through an exactly-once "
                "payment pipeline and scored for fraud as they arrived. This page shows how the models behaved "
                f"and what the automated checks concluded. Code and full results: [GitHub]({REPO}).")
    st.markdown("\n".join(f"- {line}" for line in panels.takeaways(data)))
header(data["header"])
score_panel(data["score_hist"], data["score_progress"])
psi_panel(data["psi_latest"], data["psi_history"], data["decisions"])
disagreement_panel(data["disagreement"])
with st.expander("Glossary"):
    st.markdown(GLOSSARY)
