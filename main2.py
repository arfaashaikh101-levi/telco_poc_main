# main_app.py
"""
Streamlit Modern UI — Network Ops RFP Demo (Enhanced)
Includes: suspect-hop highlighting, interactive hop focus, legends, export,
Ask-AI (local Ollama fallback), timezone toggle, optional Mapbox token.
Run: streamlit run main_app.py
"""
from __future__ import annotations
import os
import io
import json
import math
import random
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta, timezone
import subprocess
import shutil
import textwrap
import base64

# -------------------------- Page Setup --------------------------
st.set_page_config(
    page_title="Network Ops – RFP Demo",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Optional Mapbox token (set env var MAPBOX_TOKEN or leave empty to use carto-positron)
MAPBOX_TOKEN = os.getenv("MAPBOX_TOKEN", "")
if MAPBOX_TOKEN:
    px.set_mapbox_access_token(MAPBOX_TOKEN)

# ---------- Minimal, tasteful CSS for an executive look ----------
CUSTOM_CSS = """
<style>
:root { --card-bg: rgba(255,255,255,0.85); --border: rgba(120,120,120,0.12); --shadow: 0 8px 30px rgba(0,0,0,0.06); }
.huge-title { font-size: 28px; font-weight: 800; letter-spacing: .2px; margin-bottom: .25rem; }
.subtle { color: rgba(88,88,88,.9); font-size: 14px; margin-top: 0; }
.card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 14px; box-shadow: var(--shadow); }
.kpi { display:flex; align-items:center; gap:12px; padding:12px; border-radius:12px; border:1px solid var(--border); }
.kpi .value { font-size:22px; font-weight:700; } .kpi .label { font-size:12px; color: rgba(90,90,90,.9); text-transform:uppercase; letter-spacing:.6px; }
.small-muted { color:#6b7280; font-size:13px; }
.footer { color: rgba(120,120,120,.9); font-size:12px; padding-top:6px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -------------------------- Sample Data --------------------------
np.random.seed(7)
random.seed(7)


def make_timeseries(hours: int = 72) -> pd.DataFrame:
    now = datetime.utcnow().replace(tzinfo=timezone.utc)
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

# Traceroute path (toy) with per-hop coords
TR = pd.DataFrame(
    [
        {"hop": 1, "ip": "192.168.0.1", "lat": 34.0522, "lon": -118.2437},  # LA
        {"hop": 2, "ip": "10.2.31.5", "lat": 36.1699, "lon": -115.1398},   # Las Vegas
        {"hop": 3, "ip": "100.65.9.21", "lat": 39.7392, "lon": -104.9903}, # Denver
        {"hop": 4, "ip": "64.12.200.7", "lat": 41.8781, "lon": -87.6298},  # Chicago
        {"hop": 5, "ip": "23.1.90.14", "lat": 40.7128, "lon": -74.0060},   # NYC
    ]
)

# Add synthetic RTT per hop and a suspect flag for demonstration
TR["rtt_ms"] = [6.2, 9.8, 12.1, 95.2, 102.5]
TR["suspect"] = TR["rtt_ms"] > 50

# Region utilization (toy)
REGIONS = pd.DataFrame({
    "Region": ["US-West", "US-Central", "US-East", "EU", "APAC"],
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


# -------------------------- LLM (local Ollama) helper --------------------------
def call_local_ollama(prompt: str, model: str = "llama2") -> str:
    """
    Try to call a local ollama CLI. Returns text or raises FileNotFoundError.
    Example: ensure 'ollama' CLI is installed & a model named 'llama2' is available.
    """
    if shutil.which("ollama") is None:
        raise FileNotFoundError("ollama CLI not found")
    try:
        proc = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            return proc.stdout.strip()
        return proc.stderr.strip() or "Error running ollama"
    except Exception as e:
        return f"Ollama call failed: {e}"


def safe_llm_response(prompt: str) -> str:
    try:
        return call_local_ollama(prompt)
    except FileNotFoundError:
        return ("[Local LLM unavailable — example answer]\nOne-line: Significant RTT jump at hop 4 (peering).\n"
                "Next steps: 1) Run multi-probe pings; 2) Simulate reroute; 3) Create peering ticket.\nConfidence: Medium.")


# -------------------------- Utility: download helpers --------------------------
def fig_to_png_bytes(fig) -> Optional[bytes]:
    """Try to produce PNG bytes from a Plotly figure using kaleido. Return None if not available."""
    try:
        return fig.to_image(format="png")
    except Exception:
        return None


def make_download_button_bytes(content_bytes: bytes, filename: str, label: str, mime: str):
    b64 = base64.b64encode(content_bytes).decode()
    href = f"data:{mime};base64,{b64}"
    st.markdown(f"[Download {label}]({href})", unsafe_allow_html=True)


# -------------------------- Header --------------------------
left, right = st.columns([0.75, 0.25])
with left:
    st.markdown("<div class='huge-title'>📶 Network Operations — Executive Overview (Enhanced)</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtle'>RFP demo • Synthetic data • Interactive maps & AI (local)</p>", unsafe_allow_html=True)

with right:
    env = st.selectbox("Environment", ["Production", "Staging", "Lab"], index=0)
    tz_choice = st.selectbox("Time zone", ["UTC", "Local"], index=0)
    date_choice = st.date_input("Date", value=pd.to_datetime(datetime.utcnow()).date())

# -------------------------- KPI Row --------------------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    p95 = np.percentile(TS["latency_ms"], 95)
    kpi_block(Kpi("P95 Latency (ms)", f"{p95:.1f}", "-3.2 vs last 24h"))
with c2:
    kpi_block(Kpi("Packet Loss (%)", f"{TS['loss_pct'].mean():.2f}", "+0.1 vs yesterday"))
with c3:
    kpi_block(Kpi("Jitter (ms)", f"{TS['jitter_ms'].mean():.1f}", "-0.4 trend"))
with c4:
    k, c, n = simulate_offload(TS, pct=15)
    kpi_block(Kpi("Offload Gain @15%", f"{k} ms", f"{c} → {n}"))

st.markdown("\n")

# -------------------------- Tabs --------------------------
overview_tab, rca_tab, congestion_tab, checks_tab, assistant_tab = st.tabs(
    ["Overview", "Latency RCA", "Congestion Simulator", "Post-Outage Checks", "NOC Assistant"]
)

# ----- Helper: timezone conversion for display -----
def to_display_time(ts_series: pd.Series, tz_choice: str) -> pd.Series:
    s = pd.to_datetime(ts_series)
    s = s.dt.tz_convert("UTC") if s.dt.tz is not None else s.dt.tz_localize("UTC")
    if tz_choice == "Local":
        try:
            return s.dt.tz_convert(None).dt.tz_localize(None)  # show naive local (best-effort)
        except Exception:
            return s.dt.tz_convert("UTC")
    return s

# ===== Overview =====
with overview_tab:
    colA, colB = st.columns([0.62, 0.38])
    with colA:
        st.markdown("### Latency & Packet Loss — Last 72h")
        disp_ts = TS.copy()
        # show times as UTC or local in chart labels
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=disp_ts["ts"], y=disp_ts["latency_ms"], name="Latency (ms)", mode="lines", line=dict(color="#1f77b4")))
        fig.add_trace(go.Scatter(x=disp_ts["ts"], y=disp_ts["loss_pct"] * 10, name="Loss ×10 (%)", mode="lines", yaxis="y2", line=dict(color="#ff7f0e")))
        fig.update_layout(
            margin=dict(l=10, r=10, t=22, b=10),
            hovermode="x unified",
            yaxis=dict(title="Latency (ms)"),
            yaxis2=dict(title="Loss (%) ×10", overlaying="y", side="right"),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown("### Load by Region")
        fig2 = px.bar(REGIONS, x="Region", y="Utilization", text=(REGIONS["Utilization"]*100).round(1).astype(str)+"%")
        fig2.update_traces(textposition="outside")
        fig2.update_layout(margin=dict(l=10,r=10,t=22,b=10), yaxis=dict(tickformat=",.0%"), height=380)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Traceroute — Quick Path Map (suspect hops highlighted)")
    # color by suspect
    TR_map = TR.copy()
    TR_map["color"] = TR_map["suspect"].map({True: "red", False: "blue"})
    fig_map = go.Figure()
    fig_map.add_trace(go.Scattergeo(
        lon=TR_map["lon"], lat=TR_map["lat"], text=TR_map.apply(lambda r: f"Hop {r.hop}<br>{r.ip}<br>RTT {r.rtt_ms} ms", axis=1),
        mode="markers+text", marker=dict(size=10, color=TR_map["color"]), name="hops"
    ))
    # connect lines
    fig_map.add_trace(go.Scattergeo(
        lon=TR_map["lon"].tolist(), lat=TR_map["lat"].tolist(), mode="lines", line=dict(width=1, color="gray"), showlegend=False
    ))
    fig_map.update_geos(fitbounds="locations", visible=False)
    fig_map.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

# ===== Latency RCA =====
with rca_tab:
    l1, l2 = st.columns([0.55, 0.45])
    with l1:
        st.markdown("#### Suspected Spike Windows")
        thr = TS["latency_ms"].mean() + 2 * TS["latency_ms"].std()
        spikes = TS[TS["latency_ms"] > thr].copy()
        if spikes.empty:
            st.info("No strong spikes detected in sample data.")
        else:
            spikes["window"] = pd.to_datetime(spikes["ts"]).dt.floor("1H")
            spike_summary = spikes.groupby("window").agg(p95=("latency_ms","median"), count=("latency_ms","size")).reset_index()
            st.dataframe(spike_summary, use_container_width=True, hide_index=True)

        st.markdown("#### Per-Hop Geography & Focus")
        # interactive focus: select or auto-detect suspect hop
        suspect_hops = TR[TR["suspect"]]["hop"].tolist()
        default_hop = suspect_hops[0] if suspect_hops else int(TR["hop"].iloc[-1])
        focus_hop = st.select_slider("Focus hop", options=TR["hop"].tolist(), value=default_hop)
        hop_df = TR[TR["hop"] <= focus_hop]
        fig_hop = go.Figure()
        # lines + markers
        fig_hop.add_trace(go.Scattergeo(lon=hop_df["lon"], lat=hop_df["lat"],
                                       text=hop_df.apply(lambda r: f"Hop {r.hop}: {r.ip}<br>RTT {r.rtt_ms} ms", axis=1),
                                       mode="markers+lines",
                                       marker=dict(size=8, color=hop_df["suspect"].map({True:"red", False:"#1f77b4"}))
                                       ))
        fig_hop.update_geos(fitbounds="locations", visible=False)
        fig_hop.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_hop, use_container_width=True)

    with l2:
        st.markdown("#### Per-Hop Delta Model (toy)")
        last_latency = TS["latency_ms"].iloc[-1]
        weights = np.array([0.15, 0.2, 0.25, 0.2, 0.2])
        deltas = (weights / weights.sum()) * last_latency * 0.6
        hop_delta = pd.DataFrame({"hop": TR["hop"], "ip": TR["ip"], "delta_ms": deltas})
        figd = px.bar(hop_delta, x="hop", y="delta_ms", hover_name="ip", color=TR["suspect"].map({True:"Suspect","False":"Normal"}))
        figd.update_layout(margin=dict(l=10, r=10, t=22, b=10), yaxis_title="Delta (ms)", height=300)
        st.plotly_chart(figd, use_container_width=True)

        st.markdown("#### What-if Offload")
        pct = st.slider("Traffic offload %", 0, 40, 15, step=5)
        gain, cur, new = simulate_offload(TS, pct)
        st.success(f"Predicted improvement: **{gain} ms** (P95 {cur} → {new})")

        # Export per-hop evidence & chart
        if st.button("Export per-hop evidence (JSON)"):
            evidence = {"timestamp": datetime.utcnow().isoformat() + "Z", "focus_hop": int(focus_hop), "hop_table": TR.to_dict(orient="records")}
            st.download_button(label="Download evidence (JSON)", data=json.dumps(evidence, indent=2), file_name="per_hop_evidence.json", mime="application/json")

# ===== Congestion Simulator =====
with congestion_tab:
    st.markdown("#### Congestion Heat (toy model)")
    hours = st.slider("Hours forward", 1, 24, 8)
    base = np.linspace(TS["latency_ms"].iloc[-1] * 0.8, TS["latency_ms"].iloc[-1] * 1.25, hours)
    wave = (np.sin(np.linspace(0, 2 * math.pi, hours)) + 1) * 6
    sim = base + wave + np.random.normal(0, 2.0, hours)
    future = pd.DataFrame({"t+hr": list(range(1, hours + 1)), "latency_ms": sim})

    figc = px.area(future, x="t+hr", y="latency_ms")
    figc.update_layout(margin=dict(l=10, r=10, t=22, b=10), yaxis_title="Projected Latency (ms)", height=360)
    st.plotly_chart(figc, use_container_width=True)

    st.caption("Use this for capacity planning narratives during the RFP.")

    st.markdown("#### RTT distribution (histogram)")
    fig_hist = px.histogram(TS, x="latency_ms", nbins=30, title="RTT distribution (48h)")
    fig_hist.update_layout(height=320)
    st.plotly_chart(fig_hist, use_container_width=True)

    # ability to export the congestion chart as PNG if kaleido installed
    if st.button("Export congestion chart PNG"):
        png = figc.to_image(format="png") if hasattr(figc, "to_image") else None
        if png:
            st.download_button("Download congestion.png", data=png, file_name="congestion.png", mime="image/png")
        else:
            st.warning("PNG export requires 'kaleido' (pip install kaleido). Falling back to HTML download.")
            html = figc.to_html()
            st.download_button("Download congestion.html", data=html, file_name="congestion.html", mime="text/html")

# ===== Post-Outage Checks =====
with checks_tab:
    st.markdown("#### Standard Post-Outage Checklist")
    checks = [
        "Edge nodes reachable & healthy",
        "BGP sessions re-established",
        "Error budgets within SLO (last 1h)",
        "Rate-limits reset for impacted tenants",
        "Synthetic probes green across regions",
    ]

    cols = st.columns(5)
    _state = {}
    for i, item in enumerate(checks):
        with cols[i]:
            _state[item] = st.checkbox(item, value=False)

    done = sum(1 for v in _state.values() if v)
    st.info(f"{done}/{len(checks)} checks completed")

    st.markdown("#### Probe results map (pass/warn)")
    probes = TR.copy()
    probes["status"] = probes["rtt_ms"].apply(lambda x: "pass" if x < 50 else "warn")
    fig_probes = px.scatter_mapbox(probes, lat="lat", lon="lon", color="status", size="rtt_ms",
                                  hover_name="ip", zoom=3, mapbox_style="carto-positron", height=420)
    st.plotly_chart(fig_probes, use_container_width=True)

    if st.button("Draft follow-up ticket (JSON)"):
        ticket = {
            "title": "Follow-up: residual latency after outage (INC-123)",
            "body": (f"Residual latency on traceroute suspect hop(s): "
                     f"{[int(h) for h in TR[TR['suspect']]['hop'].tolist()]}. "
                     f"Ping avg (last 6h): {round(TS['latency_ms'].tail(6).mean(), 2)} ms. "
                     f"Timestamp: {datetime.utcnow().isoformat() + 'Z'}")
        }
        st.json(ticket)
        st.download_button("Download ticket.json", data=json.dumps(ticket, indent=2), file_name="ticket_inc123.json", mime="application/json")

# ===== NOC Assistant =====
with assistant_tab:
    st.markdown("#### NOC Assistant (local LLM or fallback canned answer)")
    col1, col2 = st.columns([3, 1])
    with col1:
        user_q = st.text_input("Ask the assistant (e.g., 'Why did P95 spike at 18:00 UTC?')", value="What caused the spike yesterday?")
    with col2:
        use_ollama = st.checkbox("Use local Ollama (if available)", value=False)

    if st.button("Ask AI"):
        prompt = textwrap.dedent(f"""
            You are an operations assistant. Facts: last 12 RTT points: {TS['latency_ms'].tail(12).tolist()}
            Q: {user_q}
            Provide: short diagnosis and 3 next steps.
        """)
        if use_ollama:
            try:
                resp = call_local_ollama(prompt)
            except FileNotFoundError:
                resp = safe_llm_response(prompt)
        else:
            resp = safe_llm_response(prompt)
        st.code(resp)

    st.markdown("#### Quick tools")
    tool_col1, tool_col2, tool_col3 = st.columns(3)
    if tool_col1.button("get_traceroute()"):
        st.dataframe(TR)
    if tool_col2.button("get_timeseries()"):
        st.dataframe(TS.tail(12))
    if tool_col3.button("simulate_reroute()"):
        d, c, n = simulate_offload(TS, pct=15)
        st.info(f"Simulated delta {d} ms (P95 {c} -> {n})")

# -------------------------- Footer --------------------------
st.markdown("---")
st.markdown("<div class='footer'>Demo data • Plotly for charts/maps • Optional Mapbox token via MAPBOX_TOKEN env var • Use 'kaleido' for PNG exports</div>", unsafe_allow_html=True)
