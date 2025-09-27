# app_minimal_llama2.py
"""
Minimal Network Ops POC
- Uses local llama2 via Ollama CLI by default (no API textboxes).
- Auto-loads local probe CSV if present (probe_outputs/all_traces.csv).
- Allows uploading traceroute/timeseries CSVs.
- If LLM fails, deterministic rule-based RCA is shown.
"""

from __future__ import annotations
import os
import json
import shutil
import subprocess
from typing import Optional
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import requests

# -------------------------
# Configuration (edit only if needed)
# -------------------------
OLLAMA_CLI = "ollama"            # change to full path if ollama not on PATH
OLLAMA_DEFAULT_MODEL = "deepseek-r1:1.5b"  # local model name in Ollama
OLLAMA_TIMEOUT = 60             # seconds for subprocess.run

LOCAL_PROBE_DIR = os.path.join(os.getcwd(), "probe_outputs")
LOCAL_COMBINED_CSV = os.path.join(LOCAL_PROBE_DIR, "all_traces.csv")

# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="Network Ops POC (llama2)", layout="wide")
st.title("Network Ops POC — Minimal (llama2)")

# -------------------------
# Helpers: synthetic data (fallback)
# -------------------------
def now_iso():
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

def generate_sample_timeseries(hours=48, seed=42):
    np.random.seed(seed)
    base = 20
    times = [datetime.utcnow() - timedelta(hours=(hours - i)) for i in range(hours)]
    rtts, losses = [], []
    for i in range(hours):
        diurnal = 8 * np.sin(2 * np.pi * (i % 24) / 24)
        noise = np.random.randn() * 3
        peak = np.random.uniform(40, 120) if np.random.rand() < 0.05 else 0
        rtt = max(4, base + diurnal + noise + peak)
        loss = max(0.0, np.random.rand() * 1.5 + (0.5 if peak else 0))
        rtts.append(rtt); losses.append(round(loss,3))
    return pd.DataFrame({"timestamp": times, "rtt_ms": rtts, "loss_pct": losses})

def generate_sample_traceroute(hops=8):
    rows = []
    base_rtt = 5
    suspect = np.random.randint(3, hops-1)
    coords = [(40.71,-74.00),(39.04,-77.49),(41.87,-87.62),(29.76,-95.36),(32.77,-96.79),(34.05,-118.24),(37.77,-122.42),(47.60,-122.33)]
    for h in range(1,hops+1):
        if h==suspect:
            rtt = base_rtt + np.random.uniform(60,110); is_s=True
        else:
            rtt = base_rtt + np.random.uniform(1,8) + (h-1)*1.5; is_s=False
        ip = f"203.0.113.{h}"
        asn = f"AS645{100+h}"
        lat, lon = coords[(h-1) % len(coords)]
        rows.append({"hop": h, "ip": ip, "asn": asn, "rtt_ms": round(rtt,2), "suspect": is_s, "lat": lat, "lon": lon})
    return pd.DataFrame(rows)

# -------------------------
# Ollama (local llama2) wrapper - simple & robust
# -------------------------
def call_ollama_cli(prompt: str, model: str = OLLAMA_DEFAULT_MODEL, cli_path: str = OLLAMA_CLI) -> str:
    """Call local Ollama CLI with safe resource limits (limits OMP/MKL threads)."""
    # locate CLI
    path = shutil.which(cli_path) or cli_path
    if not shutil.which(cli_path) and not os.path.exists(path):
        return f"Ollama CLI not found at '{cli_path}'. Put 'ollama' on PATH or set OLLAMA_CLI correctly."

    # build a safe environment copy with thread limits to avoid spinning up 100+ threads
    env = os.environ.copy()
    # limit OpenMP / MKL / VECLIB threads — safe small values for Mac M2
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "4")
    env.setdefault("NUMEXPR_NUM_THREADS", "4")

    # run subprocess with timeout
    try:
        proc = subprocess.run([path, "run", model, prompt],
                              capture_output=True, text=True, timeout=OLLAMA_TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return f"Ollama CLI timeout after {OLLAMA_TIMEOUT}s (model cold-start may be slow). Try a smaller model or increase timeout."
    except Exception as e:
        return f"Ollama invocation error: {e}"

    out = proc.stdout.strip()
    err = proc.stderr.strip()
    if proc.returncode == 0 and out:
        return out
    # return stderr or helpful message
    return err or f"Ollama CLI exited with code {proc.returncode} and no output."

def safe_llm_response(prompt: str) -> str:
    """Always attempt local Ollama CLI (llama2). Return raw response (could be an error message)."""
    resp = call_ollama_cli(prompt)
    return resp

# -------------------------
# Deterministic RCA fallback (rule-based)
# -------------------------
def rule_based_rca(suspect_row: dict, ts_df: pd.DataFrame):
    hop = suspect_row.get("hop")
    ip = suspect_row.get("ip")
    asn = suspect_row.get("asn") or "Unknown"
    rtt = suspect_row.get("rtt_ms") or 0
    median = float(ts_df["rtt_ms"].median()) if "rtt_ms" in ts_df.columns else None

    if median is not None and rtt > (median + 30):
        cause = f"Inter-domain congestion or problematic peer ({asn}) causing ~{int(rtt)} ms at hop {hop}"
        conf = "High"
    elif median is not None and rtt > (median + 12):
        cause = f"Transient congestion at hop {hop} (possible queueing on {asn})"
        conf = "Medium"
    else:
        cause = f"Minor latency variance at hop {hop} — further probes needed"
        conf = "Low"

    runbook = [
        f"Run multi-vantage pings/traceroutes to {ip} (from laptop + at least 2 probes) and collect timestamps.",
        f"If ASN {asn} looks like a peer/transit, open a peering ticket with traceroute + RTT evidence and request temporary TE.",
        f"Simulate 10–20% traffic offload to alternate peer in sandbox and measure P95 change; if improvement significant, plan traffic shift."
    ]
    summary = f"{cause}. Recommend multi-probe tests and peering escalation."
    return {"summary": summary, "runbook": runbook, "confidence": conf}

# -------------------------
# Local probe loader
# -------------------------
def load_local_traceroute(path: str = LOCAL_COMBINED_CSV) -> Optional[pd.DataFrame]:
    """Load combined CSV and normalize columns to: target, hop, ip, rtt_ms, lat, lon, asn"""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    # mapping detection
    map_ip = "primary_ip" if "primary_ip" in df.columns else ("ip" if "ip" in df.columns else None)
    map_rtt = "rtt_avg" if "rtt_avg" in df.columns else ("rtt_ms" if "rtt_ms" in df.columns else None)
    map_lat = "geo_lat" if "geo_lat" in df.columns else ("lat" if "lat" in df.columns else None)
    map_lon = "geo_lon" if "geo_lon" in df.columns else ("lon" if "lon" in df.columns else None)
    map_asn = "asn" if "asn" in df.columns else None

    out = pd.DataFrame()
    out["target"] = df["target"] if "target" in df.columns else (df.iloc[:,0] if df.shape[1]>0 else "unknown")
    out["hop"] = df["hop"] if "hop" in df.columns else (df.index + 1)
    out["ip"] = df[map_ip] if map_ip and map_ip in df.columns else None
    out["rtt_ms"] = pd.to_numeric(df[map_rtt], errors="coerce") if map_rtt and map_rtt in df.columns else None
    out["lat"] = df[map_lat] if map_lat and map_lat in df.columns else None
    out["lon"] = df[map_lon] if map_lon and map_lon in df.columns else None
    out["asn"] = df[map_asn] if map_asn and map_asn in df.columns else None

    try:
        median = pd.to_numeric(out["rtt_ms"], errors="coerce").median()
        out["suspect"] = pd.to_numeric(out["rtt_ms"], errors="coerce") > (median + 20)
    except Exception:
        out["suspect"] = False

    return out

# -------------------------
# Analysis helpers
# -------------------------
def detect_suspect_hop(tr_df: pd.DataFrame):
    tr = tr_df.copy()
    if "rtt_ms" not in tr.columns:
        tr["rtt_ms"] = 0.0
    tr["prev_rtt"] = tr["rtt_ms"].shift(1).fillna(tr["rtt_ms"])
    tr["delta"] = tr["rtt_ms"] - tr["prev_rtt"]
    if tr["delta"].isna().all():
        return {}, tr
    idx = tr["delta"].idxmax()
    suspect_row = tr.loc[idx].to_dict()
    return suspect_row, tr

def detect_congestion_windows(ts_df: pd.DataFrame, window=6, threshold=18):
    df = ts_df.copy().sort_values("timestamp")
    df["rolling_mean"] = df["rtt_ms"].rolling(window=window, min_periods=1).mean()
    baseline = df["rtt_ms"].median()
    df["is_peak"] = df["rolling_mean"] > (baseline + threshold)
    peaks = df[df["is_peak"]]
    return df, peaks

def simulate_offload(ts_df: pd.DataFrame, offload_pct: float, affected_pct: float = 0.12):
    current_avg = ts_df["rtt_ms"].mean()
    alt_path = max(ts_df["rtt_ms"].median() - 10, 5)
    offload_fraction = (offload_pct/100.0) * affected_pct
    predicted = current_avg * (1 - offload_fraction) + alt_path * offload_fraction
    return round(predicted - current_avg,2), round(current_avg,2), round(predicted,2)

# -------------------------
# Data selection & loading
# -------------------------
# start with synthetic defaults
SAMPLE_TS = generate_sample_timeseries(48)
SAMPLE_TR = generate_sample_traceroute(8)
DATA_MODE_TR = "Synthetic"

# auto-load local combined CSV if exists
if os.path.exists(LOCAL_COMBINED_CSV):
    loaded = load_local_traceroute(LOCAL_COMBINED_CSV)
    if loaded is not None and not loaded.empty:
        # if multiple targets, choose first by default
        targets = loaded["target"].unique().tolist() if "target" in loaded.columns else []
        chosen_target = targets[0] if targets else None
        if chosen_target:
            SAMPLE_TR = loaded[loaded["target"] == chosen_target].reset_index(drop=True)
        else:
            SAMPLE_TR = loaded.reset_index(drop=True)
        DATA_MODE_TR = "Local (auto)"
# allow uploads
uploaded_tr = st.file_uploader("Upload traceroute CSV (optional)", type=["csv"])
uploaded_ts = st.file_uploader("Upload timeseries CSV (optional)", type=["csv"])
if uploaded_ts is not None:
    try:
        tdf = pd.read_csv(uploaded_ts)
        if "timestamp" in tdf.columns and "rtt_ms" in tdf.columns:
            tdf["timestamp"] = pd.to_datetime(tdf["timestamp"])
            SAMPLE_TS = tdf.sort_values("timestamp").reset_index(drop=True)
            DATA_MODE_TR = "Timeseries (uploaded)"
    except Exception:
        pass
if uploaded_tr is not None:
    try:
        dfu = pd.read_csv(uploaded_tr)
        # normalize quickly similar to loader
        if "primary_ip" in dfu.columns:
            dfu = dfu.rename(columns={"primary_ip":"ip"})
        if "rtt_avg" in dfu.columns:
            dfu = dfu.rename(columns={"rtt_avg":"rtt_ms"})
        if "ip" in dfu.columns and "hop" in dfu.columns:
            tr_df = pd.DataFrame({
                "target": dfu["target"] if "target" in dfu.columns else "uploaded",
                "hop": dfu["hop"],
                "ip": dfu["ip"],
                "rtt_ms": dfu["rtt_ms"] if "rtt_ms" in dfu.columns else None,
                "lat": dfu["geo_lat"] if "geo_lat" in dfu.columns else (dfu["lat"] if "lat" in dfu.columns else None),
                "lon": dfu["geo_lon"] if "geo_lon" in dfu.columns else (dfu["lon"] if "lon" in dfu.columns else None),
                "asn": dfu["asn"] if "asn" in dfu.columns else None
            })
            SAMPLE_TR = tr_df
            DATA_MODE_TR = "Traceroute (uploaded)"
    except Exception:
        pass

# -------------------------
# Navigation (simple)
# -------------------------
page = st.sidebar.radio("Page", ["Overview","Latency RCA","Congestion Simulator","Post-Outage Check","NOC Assistant","Live Data"])

# small status
st.sidebar.markdown("---")
st.sidebar.write(f"Traceroute data: **{DATA_MODE_TR}**")
if SAMPLE_TR is not None and not SAMPLE_TR.empty:
    st.sidebar.write(f"Hops loaded: {len(SAMPLE_TR)}")
else:
    st.sidebar.write("No traceroute rows (using synthetic)")

# -------------------------
# Pages
# -------------------------
if page == "Overview":
    st.header("Overview — Executive snapshot")
    st.metric("Avg RTT (sample)", f"{SAMPLE_TS['rtt_ms'].mean():.1f} ms")
    col1, col2 = st.columns([3,7])
    with col1:
        st.subheader("Top incidents (demo)")
        st.write("INC-123: Latency spike — demo — started " + now_iso())
        st.write("INC-124: Packet loss — demo")
    with col2:
        st.subheader("RTT trend (48h)")
        fig = px.line(SAMPLE_TS, x="timestamp", y="rtt_ms", labels={"rtt_ms":"RTT (ms)"})
        fig.update_layout(margin=dict(l=0,r=0,t=0,b=0), height=320)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Traceroute heat (geo-enriched hops)")
    points = SAMPLE_TR[["lat","lon","rtt_ms"]].dropna(subset=["lat","lon"])
    if not points.empty:
        try:
            map_fig = px.density_mapbox(points, lat="lat", lon="lon", z="rtt_ms",
                                        radius=50, center={'lat': points['lat'].mean(), 'lon': points['lon'].mean()},
                                        zoom=3, mapbox_style="open-street-map")
            st.plotly_chart(map_fig, use_container_width=True)
        except Exception as e:
            st.write("Map rendering error:", e)
    else:
        st.info("No geo-enriched traceroute hops. Upload CSV with 'geo_lat'/'geo_lon' or run local probe script.")

elif page == "Latency RCA":
    st.header("Latency Root-Cause Analysis")
    st.write("Data mode:", DATA_MODE_TR)
    if SAMPLE_TR is not None and not SAMPLE_TR.empty:
        st.subheader("Traceroute (enriched if available)")
        st.dataframe(SAMPLE_TR.reset_index(drop=True))
        suspect_row, _ = detect_suspect_hop(SAMPLE_TR)
        if suspect_row:
            st.markdown(f"**Suspect hop:** {int(suspect_row.get('hop'))} — IP {suspect_row.get('ip')} — RTT {suspect_row.get('rtt_ms')}")
        else:
            st.info("No suspect hop detected by heuristic.")
    else:
        st.info("No traceroute data available (using synthetic).")

    st.markdown("---")
    st.subheader("Ask the RCA assistant (llama2)")
    ai_q = st.text_area("Describe what you want (e.g., 'Give 1-line RCA and 3 next steps')", value="Summarize root cause and 3 next steps")
    if st.button("Run RCA (llama2)"):
        # build minimal evidence
        suspect_row, tr_for_prompt = detect_suspect_hop(SAMPLE_TR)
        evidence = {
            "last_rtts": SAMPLE_TS["rtt_ms"].tail(6).tolist(),
            "suspect": suspect_row
        }
        prompt = (
            "You are a NOC assistant. Use only the evidence JSON below.\n\n"
            f"Evidence: {json.dumps(evidence)}\n\n"
            f"Question: {ai_q}\n\n"
            "Output: A one-line RCA followed by 3 concrete next steps (numbered)."
        )
        llm_out = safe_llm_response(prompt)
        # If LLM returned an obvious error message, fall back to deterministic RCA
        if llm_out.strip().lower().startswith("ollama cli") or llm_out.strip().lower().startswith("ollama cli") or llm_out.strip().startswith("Ollama CLI") or ("not found" in llm_out.lower() or "timeout" in llm_out.lower()):
            st.warning("LLM failed or not available — showing rule-based RCA instead.")
            r = rule_based_rca(suspect_row if suspect_row else {}, SAMPLE_TS)
            st.markdown("**Auto RCA (rule-based)**")
            st.write(r["summary"])
            st.write("Runbook:")
            for s in r["runbook"]:
                st.write("-", s)
            st.info(f"Confidence: {r['confidence']}")
        else:
            st.subheader("LLM output")
            st.code(llm_out)

elif page == "Congestion Simulator":
    st.header("Congestion Detection & Simulator")
    ts, peaks = detect_congestion_windows(SAMPLE_TS, window=6, threshold=18)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["timestamp"], y=ts["rtt_ms"], name="RTT"))
    fig.add_trace(go.Scatter(x=ts["timestamp"], y=ts["rolling_mean"], name="Rolling mean"))
    fig.update_layout(height=340, margin=dict(l=0,r=0,t=0,b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"Detected peak windows: {len(peaks)}")
    st.dataframe(peaks[["timestamp","rtt_ms","rolling_mean"]].tail(10))
    off = st.slider("Offload %", 0, 100, 20)
    aff = st.number_input("Affected fraction (0-1)", value=0.12, step=0.01)
    if st.button("Run simulation"):
        d, c, n = simulate_offload(SAMPLE_TS, offload_pct=off, affected_pct=aff)
        st.success(f"Predicted avg RTT delta: {d} ms (current {c} → predicted {n})")

elif page == "Post-Outage Check":
    st.header("Post-Outage Health Check")
    st.write("Demo outage: INC-123 — resolved: " + now_iso())
    if st.button("Run health checks"):
        ping_ok = SAMPLE_TS["rtt_ms"].tail(6).mean() < 40
        residual = False
        try:
            residual = SAMPLE_TR[SAMPLE_TR["suspect"]].shape[0] > 0
        except Exception:
            residual = False
        st.write("Ping avg (last 6):", round(SAMPLE_TS["rtt_ms"].tail(6).mean(),2))
        st.write("Residual traceroute issue:", int(residual))
        if not ping_ok or residual:
            st.error("Needs follow-up — drafting ticket...")
            try:
                suspect = SAMPLE_TR[SAMPLE_TR["suspect"]].iloc[0]
                hop = int(suspect["hop"]); rtt = float(suspect["rtt_ms"])
            except Exception:
                hop = None; rtt = None
            ticket = {
                "title": "Follow-up: residual latency after outage (INC-123)",
                "body": (
                    f"Residual latency on traceroute hop {hop} RTT {rtt} ms. "
                    f"Ping avg (last 6h): {round(SAMPLE_TS['rtt_ms'].tail(6).mean(),2)} ms. "
                    f"Timestamp: {now_iso()}"
                )
            }
            st.json(ticket)
        else:
            st.success("All checks within SLA — archive evidence and close incident")

elif page == "NOC Assistant":
    st.header("NOC Assistant — Ask the LLM (llama2)")
    st.write("Quick evidence injected: last 6 RTTs and suspect hop")
    user_q = st.text_input("Ask the assistant a question (free-form)")
    if st.button("Send") and user_q.strip():
        evidence = {
            "last_rtts": SAMPLE_TS["rtt_ms"].tail(6).tolist(),
            "suspect": SAMPLE_TR[SAMPLE_TR["suspect"]].to_dict(orient="records") if SAMPLE_TR is not None and "suspect" in SAMPLE_TR.columns else []
        }
        prompt = f"You are a helpful NOC assistant. Evidence: {json.dumps(evidence)}. Q: {user_q}\nProvide concise answer."
        out = safe_llm_response(prompt)
        if "Ollama" in out or "timeout" in out.lower() or out.strip()=="":
            st.warning("LLM not available — deterministic fallback used.")
            # very simple deterministic fallback
            suspect_row, _ = detect_suspect_hop(SAMPLE_TR)
            r = rule_based_rca(suspect_row if suspect_row else {}, SAMPLE_TS)
            st.write(r["summary"])
        else:
            st.code(out)

elif page == "Live Data":
    st.header("Live Data / Local probes")
    st.write("Auto-load path (if present):", LOCAL_COMBINED_CSV)
    if os.path.exists(LOCAL_COMBINED_CSV):
        if st.button("Show local combined CSV (first 30 rows)"):
            try:
                st.dataframe(pd.read_csv(LOCAL_COMBINED_CSV).head(30))
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
    else:
        st.info("No local combined CSV found. Run local probe script to produce probe_outputs/all_traces.csv or upload it here.")
    up = st.file_uploader("Upload a local combined traceroute CSV (optional)", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
            st.dataframe(df.head(30))
        except Exception as e:
            st.error(f"Failed to parse uploaded CSV: {e}")

# -------------------------
# End
# -------------------------
st.markdown("---")
st.caption("Minimal POC — uses local llama2 via Ollama CLI by default. Edit OLLAMA_CLI at top if required.")
