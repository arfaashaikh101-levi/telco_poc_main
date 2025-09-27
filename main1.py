# Streamlit Modern UI — Network Ops RFP Demo
# -------------------------------------------------------------
# Purpose: Elegant, leadership‑ready dashboard template with
# clean layout, cards, KPIs, tabs, and map/graph views.
# Works with only: streamlit, pandas, numpy, plotly
# -------------------------------------------------------------
# Run:  streamlit run main_app.py
# -------------------------------------------------------------

from __future__ import annotations
import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# -------------------------- Page Setup --------------------------
st.set_page_config(
    page_title="Network Ops – RFP Demo",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Minimal, tasteful CSS for an executive look ----------
CUSTOM_CSS = """
<style>
/***** Global *****/
:root {
  --card-bg: rgba(255,255,255,0.7);
  --border: rgba(120,120,120,0.15);
  --shadow: 0 8px 30px rgba(0,0,0,0.06);
}
/* Respect Streamlit light/dark via opacity & borders */
html, body, [data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, rgba(0,0,0,0.03), rgba(0,0,0,0.00));
}

/***** Page Title *****/
.huge-title {
  font-size: 28px; font-weight: 800; letter-spacing: .2px; margin-bottom: .25rem;
}
.subtle {
  color: rgba(120,120,120,.9); font-size: 14px; margin-top: 0;
}

/***** Card *****/
.card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 18px 18px;
  box-shadow: var(--shadow);
}

/***** KPI *****/
.kpi {
  display: flex; align-items: center; gap: 14px; padding: 14px 16px;
  border-radius: 16px; border: 1px solid var(--border);
}
.kpi .value { font-size: 26px; font-weight: 800; }
.kpi .label { font-size: 12px; color: rgba(120,120,120,.9); text-transform: uppercase; letter-spacing: .8px; }

/***** Tabs *****/
[data-baseweb="tab-list"] { gap: 6px; }
[data-baseweb="tab"] { border-radius: 12px; }

/***** Tables *****/
.stTable > div { border-radius: 12px; overflow: hidden; border: 1px solid var(--border); }

/***** Footer *****/
.footer { color: rgba(120,120,120,.9); font-size: 12px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -------------------------- Sample Data --------------------------
np.random.seed(7)
random.seed(7)

def make_timeseries(hours: int = 48) -> pd.DataFrame:
    now = datetime.utcnow()
    times = [now - timedelta(hours=(hours - i)) for i in range(hours)]
    base = np.linspace(25, 35, hours)
    noise = np.random.normal(0, 3.5, size=hours)
    spikes = np.zeros(hours)
    for s in [10, 20, 36, 42]:
        if s < hours:
            spikes[s] += np.random.uniform(12, 28)
    latency = np.maximum(5, base + noise + spikes)
    loss = np.clip(np.abs(np.random.normal(0.4, 0.35, hours)), 0, 3.5)
    jitter = np.clip(np.abs(np.random.normal(3.0, 1.3, hours)), 0.5, 12)
    df = pd.DataFrame({"ts": times, "latency_ms": latency, "loss_pct": loss, "jitter_ms": jitter})
    return df

TS = make_timeseries(72)

# Traceroute path (toy)
TR = pd.DataFrame(
    [
        {"hop": 1, "ip": "192.168.0.1",   "lat": 34.0522, "lon": -118.2437},  # LA
        {"hop": 2, "ip": "10.2.31.5",    "lat": 36.1699, "lon": -115.1398},  # Las Vegas
        {"hop": 3, "ip": "100.65.9.21",  "lat": 39.7392, "lon": -104.9903},  # Denver
        {"hop": 4, "ip": "64.12.200.7",  "lat": 41.8781, "lon": -87.6298},   # Chicago
        {"hop": 5, "ip": "23.1.90.14",   "lat": 40.7128, "lon": -74.0060},   # NYC
    ]
)

# Region utilization (toy)
REGIONS = pd.DataFrame({
    "Region": ["US‑West", "US‑Central", "US‑East", "EU", "APAC"],
    "Utilization": [0.62, 0.47, 0.77, 0.54, 0.68],
    "Tickets": [21, 12, 38, 17, 24],
})

# -------------------------- Helpers --------------------------
@dataclass
class Kpi:
    label: str
    value: str
    delta: str | None = None


def kpi_block(k: Kpi):
    delta_html = f"<span class='subtle'>({k.delta})</span>" if k.delta else ""
    st.markdown(
        f"""
        <div class='kpi'>
            <div>
                <div class='value'>{k.value}</div>
                <div class='label'>{k.label} {delta_html}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def simulate_offload(ts_df: pd.DataFrame, pct: int = 15) -> Tuple[float, float, float]:
    """Return (improvement_ms, current_p95, new_p95)."""
    cur = np.percentile(ts_df["latency_ms"], 95)
    new = cur * (1 - pct / 100)
    return round(cur - new, 2), round(cur, 2), round(new, 2)


# -------------------------- Header --------------------------
left, right = st.columns([0.75, 0.25])
with left:
    st.markdown("<div class='huge-title'>📶 Network Operations — Executive Overview</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtle'>RFP demo • Synthetic data • All views are interactive</p>", unsafe_allow_html=True)

with right:
    st.selectbox("Environment", ["Production", "Staging", "Lab"], index=0)
    st.date_input("Date", value=pd.to_datetime(datetime.utcnow()).date())

# -------------------------- KPI Row --------------------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    p95 = np.percentile(TS["latency_ms"], 95)
    kpi_block(Kpi("P95 Latency (ms)", f"{p95:.1f}", "‑3.2 vs last 24h"))
with c2:
    kpi_block(Kpi("Packet Loss (%)", f"{TS['loss_pct'].mean():.2f}", "+0.1 vs yesterday"))
with c3:
    kpi_block(Kpi("Jitter (ms)", f"{TS['jitter_ms'].mean():.1f}", "‑0.4 trend"))
with c4:
    k, c, n = simulate_offload(TS, pct=15)
    kpi_block(Kpi("Offload Gain @15%", f"{k} ms", f"{c} → {n}"))

st.markdown("\n")

# -------------------------- Tabs --------------------------
overview_tab, rca_tab, congestion_tab, checks_tab, assistant_tab = st.tabs(
    ["Overview", "Latency RCA", "Congestion Simulator", "Post‑Outage Checks", "NOC Assistant"]
)

# ===== Overview =====
with overview_tab:
    colA, colB = st.columns([0.62, 0.38])
    with colA:
        st.markdown("### Latency & Packet Loss — Last 72h")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=TS["ts"], y=TS["latency_ms"], name="Latency (ms)", mode="lines"))
        fig.add_trace(go.Scatter(x=TS["ts"], y=TS["loss_pct"] * 10, name="Loss ×10 (%)", mode="lines", yaxis="y2"))
        fig.update_layout(
            margin=dict(l=10, r=10, t=22, b=10),
            hovermode="x unified",
            yaxis=dict(title="Latency (ms)"),
            yaxis2=dict(title="Loss (%) ×10", overlaying="y", side="right"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown("### Load by Region")
        fig2 = px.bar(REGIONS, x="Region", y="Utilization", text=(REGIONS["Utilization"]*100).round(1).astype(str)+"%")
        fig2.update_traces(textposition="outside")
        fig2.update_layout(margin=dict(l=10,r=10,t=22,b=10), yaxis=dict(tickformat=",.0%"))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Traceroute — Quick Path Map")
    fig_map = px.line_geo(TR, lat="lat", lon="lon", hover_name="ip")
    fig_map.update_traces(mode="markers+lines")
    st.plotly_chart(fig_map, use_container_width=True)

# ===== Latency RCA =====
with rca_tab:
    l1, l2 = st.columns([0.55, 0.45])

    with l1:
        st.markdown("#### Suspected Spike Windows")
        # Flag spikes where latency > mean + 2*std
        thr = TS["latency_ms"].mean() + 2 * TS["latency_ms"].std()
        spikes = TS[TS["latency_ms"] > thr].copy()
        spikes["window"] = pd.to_datetime(spikes["ts"]).dt.floor("1H")
        spike_summary = spikes.groupby("window").agg(p95=("latency_ms","median"), count=("latency_ms","size")).reset_index()
        st.dataframe(spike_summary, use_container_width=True, hide_index=True)

        st.markdown("#### Per‑Hop Geography")
        hop_col = st.select_slider("Focus hop", options=TR["hop"].tolist(), value=3)
        hop_df = TR[TR["hop"] <= hop_col]
        fig_hop = px.line_geo(hop_df, lat="lat", lon="lon", hover_name="ip")
        fig_hop.update_traces(mode="markers+lines")
        st.plotly_chart(fig_hop, use_container_width=True)

    with l2:
        st.markdown("#### Per‑Hop Delta Model (toy)")
        # Make synthetic per-hop deltas that sum to last point's latency
        last_latency = TS["latency_ms"].iloc[-1]
        weights = np.array([0.15, 0.2, 0.25, 0.2, 0.2])
        deltas = (weights / weights.sum()) * last_latency * 0.6
        hop_delta = pd.DataFrame({"hop": TR["hop"], "ip": TR["ip"], "delta_ms": deltas})
        figd = px.bar(hop_delta, x="hop", y="delta_ms", hover_name="ip")
        figd.update_layout(margin=dict(l=10,r=10,t=22,b=10), yaxis_title="Delta (ms)")
        st.plotly_chart(figd, use_container_width=True)

        st.markdown("#### What‑if Offload")
        pct = st.slider("Traffic offload %", 0, 40, 15, step=5)
        gain, cur, new = simulate_offload(TS, pct)
        st.success(f"Predicted improvement: **{gain} ms** (P95 {cur} → {new})")

# ===== Congestion Simulator =====
with congestion_tab:
    st.markdown("#### Congestion Heat (toy model)")
    hours = st.slider("Hours forward", 1, 24, 8)
    base = np.linspace(TS["latency_ms"].iloc[-1]*0.8, TS["latency_ms"].iloc[-1]*1.25, hours)
    wave = (np.sin(np.linspace(0, 2*math.pi, hours)) + 1) * 6
    sim = base + wave + np.random.normal(0, 2.0, hours)
    future = pd.DataFrame({"t+hr": list(range(1, hours+1)), "latency_ms": sim})

    figc = px.area(future, x="t+hr", y="latency_ms")
    figc.update_layout(margin=dict(l=10,r=10,t=22,b=10), yaxis_title="Projected Latency (ms)")
    st.plotly_chart(figc, use_container_width=True)

    st.caption("Use this for capacity planning narratives during the RFP.")

# ===== Post‑Outage Checks =====
with checks_tab:
    st.markdown("#### Standard Post‑Outage Checklist")
    checks = [
        "Edge nodes reachable & healthy",
        "BGP sessions re‑established",
        "Error budgets within SLO (last 1h)",
        "Rate‑limits reset for impacted tenants",
        "Synthetic probes green across regions",
    ]

    cols = st.columns(5)
    _state = {}
    for i, item in enumerate(checks):
        with cols[i]:
            _state[item] = st.checkbox(item, value=False)

    done = sum(1 for v in _state.values() if v)
    st.info(f"{done}/{len(checks)} checks completed")

# ===== NOC Assistant (static demo text) =====
with assistant_tab:
    st.markdown("#### Quick Answers")
    q = st.text_input("Ask (e.g., 'Why did P95 spike at 18:00 UTC?')", value="What caused the spike yesterday?")
    if q:
        st.write(
            "Likely transient congestion between hops 2–4 (LV → DEN → CHI). Offloading 15% shows ~\n"
            "**6–10 ms** improvement. Consider temporary route preference and confirm with traceroute snapshots."
        )

# -------------------------- Footer --------------------------
st.markdown("---")
st.markdown(
    "<div class='footer'>Demo data • Plotly for charts/maps • Works offline • Designed for leadership RFP walkthroughs</div>",
    unsafe_allow_html=True,
)
