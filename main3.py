"""
Streamlit POC: Network Ops — Latency RCA, Congestion Simulator, Post-Outage Checks, NOC Assistant
File: app.py

This updated version implements LIVE data connector support (RIPE Atlas + M-Lab samples),
adds secure textboxes to paste API keys (RIPE, Mapbox), and implements Ollama support with
both CLI and optional HTTP endpoint usage. All inputs are optional — the app falls back to
synthetic data when live services or keys are not provided.

How to run (example):
1. python3 -m venv venv
2. source venv/bin/activate
3. pip install -r requirements.txt   # ensure requests and plotly are installed
4. streamlit run app.py

Notes:
- RIPE Atlas public measurement results are usually accessible without an API key, but if you
  have an API key paste it in the RIPE API key box (it will be used for authenticated requests).
- For Ollama local CLI use, provide the CLI path or leave as 'ollama' and check the "Use Ollama" option.
- Optionally paste an Ollama HTTP URL (if you run an Ollama-like HTTP server) and an API key.
- Mapbox token (optional) can be pasted to enable nicer tiles; otherwise the app uses free tiles.
"""

import os
import io
import json
import zipfile
import math
import random
import textwrap
from dataclasses import dataclass
from typing import Tuple, Optional

import requests
import shutil
import subprocess
import base64

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(page_title='Network Ops POC', layout='wide')

# ----------------------------
# Sidebar: credentials & runtime options
# ----------------------------
st.sidebar.title('Runtime / Credentials')
RIPE_API_KEY = st.sidebar.text_input('RIPE Atlas API key (optional)', type='password')
MAPBOX_TOKEN = st.sidebar.text_input('Mapbox token (optional)', type='password')
OLLAMA_CLI = st.sidebar.text_input('Ollama CLI path (optional)', value='ollama')
OLLAMA_HTTP = st.sidebar.text_input('Ollama HTTP URL (optional)', value='')
OLLAMA_HTTP_KEY = st.sidebar.text_input('Ollama HTTP API key (optional)', type='password')
USE_OLLAMA = st.sidebar.checkbox('Enable Ollama (use CLI or HTTP if configured)', value=False)

# apply mapbox token if present
if MAPBOX_TOKEN:
    try:
        px.set_mapbox_access_token(MAPBOX_TOKEN)
    except Exception:
        pass

# ----------------------------
# Utilities & sample data
# ----------------------------

def now_iso():
    return datetime.utcnow().replace(microsecond=0).isoformat() + 'Z'


def generate_sample_timeseries(hours=48, seed=42):
    np.random.seed(seed)
    base = 20  # base RTT ms
    times = [datetime.utcnow() - timedelta(hours=(hours - i)) for i in range(hours)]
    rtts = []
    losses = []
    for i in range(hours):
        diurnal = 8 * np.sin(2 * np.pi * (i % 24) / 24)
        noise = np.random.randn() * 3
        peak = 0
        if np.random.rand() < 0.05:
            peak = np.random.uniform(40, 120)
        rtt = max(4, base + diurnal + noise + peak)
        loss = max(0.0, np.random.rand() * 1.5 + (0.5 if peak > 0 else 0))
        rtts.append(rtt)
        losses.append(round(loss, 3))
    return pd.DataFrame({'timestamp': times, 'rtt_ms': rtts, 'loss_pct': losses})


def generate_sample_traceroute(hops=8):
    rows = []
    base_rtt = 5
    suspect_hop = np.random.randint(3, hops-1)
    sample_coords = [
        (40.7128, -74.0060),  # NYC
        (39.0438, -77.4874),  # Ashburn, VA
        (41.8781, -87.6298),  # Chicago
        (29.7604, -95.3698),  # Houston
        (32.7767, -96.7970),  # Dallas
        (34.0522, -118.2437), # Los Angeles
        (37.7749, -122.4194), # San Francisco
        (47.6062, -122.3321)  # Seattle
    ]
    for h in range(1, hops+1):
        if h == suspect_hop:
            rtt = base_rtt + np.random.uniform(60, 110)
            suspect = True
        else:
            rtt = base_rtt + np.random.uniform(1, 8) + (h-1) * 1.5
            suspect = False
        ip = f"203.0.113.{h}"
        asn = f"AS645{100+h}"
        lat, lon = sample_coords[(h-1) % len(sample_coords)]
        rows.append({'hop': h, 'ip': ip, 'asn': asn, 'rtt_ms': round(rtt, 2), 'suspect': suspect, 'lat': lat, 'lon': lon})
    return pd.DataFrame(rows)


# ----------------------------
# LLM helpers (Ollama CLI or HTTP)
# ----------------------------

def call_ollama_cli(prompt: str, model: str = 'llama2', cli_path: str = 'ollama') -> str:
    """Call local Ollama CLI. Raises FileNotFoundError if CLI not found."""
    if shutil.which(cli_path) is None:
        # try direct path
        if not os.path.exists(cli_path):
            raise FileNotFoundError(f'Ollama CLI not found at {cli_path}')
    try:
        proc = subprocess.run([cli_path, 'run', model, prompt], capture_output=True, text=True, timeout=30)
        if proc.returncode == 0:
            return proc.stdout.strip()
        return proc.stderr.strip() or 'Error running ollama CLI'
    except Exception as e:
        return f'Ollama CLI error: {e}'


def call_ollama_http(prompt: str, endpoint: str, api_key: Optional[str] = None) -> str:
    """Call a remote Ollama-like HTTP endpoint. The exact payload depends on server API.
    Expect a JSON POST with {"prompt": ...} returning {'text': '...'} or similar."""
    try:
        headers = {'Content-Type': 'application/json'}
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        payload = {'prompt': prompt}
        r = requests.post(endpoint, json=payload, headers=headers, timeout=30)
        r.raise_for_status()
        j = r.json()
        # Try common fields
        if isinstance(j, dict):
            return j.get('text') or j.get('output') or json.dumps(j)
        return str(j)
    except Exception as e:
        return f'Ollama HTTP call failed: {e}'


def safe_llm_response(prompt: str) -> str:
    """Use configured Ollama HTTP endpoint first (if provided), then CLI, then canned fallback."""
    if USE_OLLAMA and OLLAMA_HTTP:
        try:
            return call_ollama_http(prompt, OLLAMA_HTTP, api_key=OLLAMA_HTTP_KEY)
        except Exception:
            pass
    if USE_OLLAMA:
        try:
            return call_ollama_cli(prompt, cli_path=OLLAMA_CLI)
        except FileNotFoundError:
            pass
    # fallback canned
    return ("[LLM unavailable — canned answer]")


# ----------------------------
# Analysis helpers (same as before)
# ----------------------------

def detect_suspect_hop(tr_df: pd.DataFrame):
    tr = tr_df.copy()
    tr['prev_rtt'] = tr['rtt_ms'].shift(1).fillna(tr['rtt_ms'])
    tr['delta'] = tr['rtt_ms'] - tr['prev_rtt']
    idx = tr['delta'].idxmax()
    suspect_row = tr.loc[idx]
    return suspect_row.to_dict(), tr


def detect_congestion_windows(ts_df: pd.DataFrame, window=6, threshold=18):
    df = ts_df.copy()
    df = df.sort_values('timestamp')
    df['rolling_mean'] = df['rtt_ms'].rolling(window=window, min_periods=1).mean()
    baseline = df['rtt_ms'].median()
    df['is_peak'] = df['rolling_mean'] > (baseline + threshold)
    peaks = df[df['is_peak']]
    return df, peaks


def simulate_offload(ts_df: pd.DataFrame, offload_pct: float, affected_pct: float = 0.12):
    df = ts_df.copy()
    current_avg = df['rtt_ms'].mean()
    alt_path_rtt = max(df['rtt_ms'].median() - 10, 5)
    offload_fraction = (offload_pct / 100.0) * affected_pct
    predicted_new_avg = current_avg * (1 - offload_fraction) + alt_path_rtt * offload_fraction
    delta = predicted_new_avg - current_avg
    return round(delta, 2), round(current_avg, 2), round(predicted_new_avg, 2)


# ----------------------------
# Live data connectors
# ----------------------------

def fetch_ripe_measurement(msm_id: str, api_key: Optional[str] = None):
    """Fetch RIPE Atlas measurement results. msm_id required. Returns JSON or None."""
    try:
        url = f'https://atlas.ripe.net/api/v2/measurements/{msm_id}/results/'
        headers = {}
        if api_key:
            headers['Authorization'] = f'Key {api_key}'
        r = requests.get(url, headers=headers, timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f'RIPE fetch failed: {e}')
        return None


def fetch_mlab_sample():
    """Fetch a tiny sample from M-Lab public storage (no API key). This is just a demo sample and
    may not always be available; for production use BigQuery or official APIs."""
    try:
        url = 'https://storage.googleapis.com/measurement-lab-data/ndt/ndt7/2023/01/sample.json'
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f'M-Lab sample fetch failed: {e}')
        return None


# ----------------------------
# Export helpers
# ----------------------------

def fig_to_png_bytes(fig) -> Optional[bytes]:
    try:
        return fig.to_image(format='png', scale=2)
    except Exception:
        return None


def package_figs_to_zip(figs: dict) -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name, fig in figs.items():
            png = fig_to_png_bytes(fig)
            if png:
                zf.writestr(f'{name}.png', png)
            else:
                zf.writestr(f'{name}.html', fig.to_html())
    mem.seek(0)
    return mem.read()


# ----------------------------
# App data (either live or synthetic)
# ----------------------------
SAMPLE_TS = generate_sample_timeseries(hours=48)
SAMPLE_TR = generate_sample_traceroute(hops=8)

# ----------------------------
# UI: navigation
# ----------------------------
st.sidebar.title('Network Ops POC')
page = st.sidebar.radio('Select page', ['Overview', 'Latency RCA', 'Congestion Simulator', 'Post-Outage Check', 'NOC Assistant', 'Live Data'])

# ----------------------------
# Overview
# ----------------------------
if page == 'Overview':
    st.title('Overview — Network Ops POC')
    st.markdown('**Purpose:** Executive summary that prioritizes incidents and shows KPIs, RTT trends, and quick links to POC pages.')
    col1, col2 = st.columns([3,7])
    with col1:
        st.subheader('Top incidents')
        st.write('INC-123: Latency spike — East Coast — 10k users — started ' + now_iso())
        st.write('INC-124: Packet loss — Midwest — 1.2k users')
        st.markdown('**KPIs (sample)**')
        st.metric('MTTR (30d)', '1.8 hrs', delta='-20% vs target')
        st.metric('Incidents (30d)', '128')
        st.metric('Avg RTT', f"{SAMPLE_TS['rtt_ms'].mean():.1f} ms")
        st.markdown('**Sources**')
        st.markdown('- RIPE Atlas probes (sample)')
    with col2:
        st.subheader('RTT Trend (48h sample)')
        fig = px.line(SAMPLE_TS, x='timestamp', y='rtt_ms', labels={'rtt_ms':'RTT (ms)'})
        fig.update_layout(margin=dict(l=0,r=0,t=0,b=0), height=320)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="small-muted">Blue: RTT over time. Use the pages to investigate incidents and run simulations.</div>', unsafe_allow_html=True)

    st.subheader('Incident heatmap (simulated)')
    points = SAMPLE_TR[['lat','lon','rtt_ms']].rename(columns={'rtt_ms':'value'})
    try:
        map_fig = px.density_mapbox(points, lat='lat', lon='lon', z='value', radius=50,
                                    center={'lat':38.0,'lon':-95.0}, zoom=3,
                                    mapbox_style='carto-positron' if MAPBOX_TOKEN=='' else 'open-street-map')
    except Exception:
        map_fig = px.density_mapbox(points, lat='lat', lon='lon', z='value', radius=50,
                                    center={'lat':38.0,'lon':-95.0}, zoom=3,
                                    mapbox_style='open-street-map')
    st.plotly_chart(map_fig, use_container_width=True)

# ----------------------------
# Latency RCA
# ----------------------------
elif page == 'Latency RCA':
    st.title('Latency Root-Cause Analysis')
    st.markdown('**Purpose:** Pinpoint the hop/ASN that explains a customer-facing latency spike using traceroute enrichment + LLM-generated RCA.')
    col_left, col_mid, col_right = st.columns([2,4,2])

    with col_left:
        st.subheader('Incident & Controls')
        st.write('INC-123 — Latency spike • Region: East Coast')
        if st.button('Refresh traceroute'):
            st.success('Snapshot refreshed (synthetic)')
        if st.button('Simulate reroute (example)'):
            d, c, n = simulate_offload(SAMPLE_TS, offload_pct=25)
            st.info(f'Predicted avg RTT delta: {d} ms (current {c} → predicted {n})')

        st.markdown('---')
        st.markdown('**Ask AI**')
        ai_q = st.text_area('Ask the RCA assistant (pre-filled)', value='Summarize root cause in one line and 3 next steps')
        if st.button('Run RCA (Ask AI)'):
            suspect, tr = detect_suspect_hop(SAMPLE_TR)
            prompt = textwrap.dedent(f"""
            Use only the facts below.
Traceroute: {tr.to_json(orient='records')}
Suspect: {suspect}
Q: {ai_q}
Provide: 1-line RCA and 3 steps.
            """)
            st.code(safe_llm_response(prompt))

    with col_mid:
        st.subheader('Traceroute (enriched)')
        st.dataframe(SAMPLE_TR)
        st.markdown('**Enrichment**: ASN + geo (simulated). Click simulate to run sandbox reroute.')

    with col_right:
        st.subheader('Diagnosis & Runbook')
        suspect, _ = detect_suspect_hop(SAMPLE_TR)
        st.markdown(f"**Suspect hop:** {suspect['hop']} — IP {suspect['ip']} — RTT {suspect['rtt_ms']} ms")
        st.markdown('**Suggested runbook**')
        st.write( """ 1) Run multi-probe pings from region probes
2) Simulate alternate peer in sandbox
3) Prepare peering ticket and notify operations')
        st.info('Confidence: Medium — requires operator verification""")

# ----------------------------
# Congestion Simulator
# ----------------------------
elif page == 'Congestion Simulator':
    st.title('Congestion Detection & Simulator')
    st.markdown('**Goal:** Detect recurring peaks and simulate mitigations (offload or alternate peering).')

    ts, peaks = detect_congestion_windows(SAMPLE_TS, window=6, threshold=18)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts['timestamp'], y=ts['rtt_ms'], name='RTT', line=dict(color='#ef4444')))
    fig.add_trace(go.Scatter(x=ts['timestamp'], y=ts['rolling_mean'], name='Rolling mean', line=dict(color='#1f77b4')))
    fig.update_layout(height=340, margin=dict(l=0,r=0,t=0,b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"**Detected peak windows:** {len(peaks)}")
    st.dataframe(peaks[['timestamp','rtt_ms','rolling_mean']].tail(10))

    c1, c2 = st.columns([2,1])
    with c1:
        offload = st.slider('Offload % of affected traffic', 0, 100, 20)
        affected = st.number_input('Estimated affected fraction (0-1)', value=0.12, step=0.01)
        if st.button('Run simulation'):
            d, c, n = simulate_offload(SAMPLE_TS, offload_pct=offload, affected_pct=affected)
            st.success(f'Predicted avg RTT delta: {d} ms (current {c} -> predicted {n})')
    with c2:
        st.markdown('**Simulation results**')
        st.write('- Predicted user impact reduction: ~45% (example)')
        st.write('- Confidence: Low (sandbox estimate)')

    st.markdown('---')
    st.markdown('**Ask AI**')
    ai_q = st.text_area('Explain the congestion pattern and propose mitigations', value='Explain recent congestion and propose mitigations')
    if st.button('Ask AI (congestion)'):
        prompt = textwrap.dedent(f"""
        Timeseries excerpt: {ts.tail(12).to_json(orient='records')}
Q: {ai_q}
Provide: summary and 2 mitigations.
        """)
        st.code(safe_llm_response(prompt))

# ----------------------------
# Post-Outage Check
# ----------------------------
elif page == 'Post-Outage Check':
    st.title('Post-Outage Health Check & SLA Verifier')
    st.markdown('**Goal:** Re-run a battery of checks after restore and produce evidence for closure or follow-ups.')

    st.subheader('Outage metadata')
    st.write('INC-123 — start: 2025-09-01T01:05Z — resolved: 2025-09-01T02:07Z — affected: East Coast')

    if st.button('Run health checks'):
        ping_ok = SAMPLE_TS['rtt_ms'].tail(6).mean() < 40
        residual = SAMPLE_TR[SAMPLE_TR['suspect']].shape[0] > 0
        st.write('Ping avg (last 6h):', round(SAMPLE_TS['rtt_ms'].tail(6).mean(), 2))
        st.write('Residual traceroute issue:', residual)
        if not ping_ok or residual:
            st.error('Needs follow-up — drafting ticket...')
            ticket = {
                'title': 'Follow-up: residual latency after outage (INC-123)',
                'body': (
                    f"Residual latency on traceroute hop {int(SAMPLE_TR[SAMPLE_TR['suspect']]['hop'].iloc[0])} "
                    f"RTT {float(SAMPLE_TR[SAMPLE_TR['suspect']]['rtt_ms'].iloc[0])} ms."
                    f"Ping avg (last 6h): {round(SAMPLE_TS['rtt_ms'].tail(6).mean(), 2)} ms."
                    f"Timestamp: {now_iso()}"
                )
            }
            st.json(ticket)
        else:
            st.success('All checks within SLA — archive evidence and close incident')

    st.markdown('---')
    st.markdown('**Ask AI**')
    ai_q = st.text_area('Draft an RCA for the follow-up (if any)', value='Draft RCA for residual latency')
    if st.button('Ask AI (post-outage)'):
        prompt = textwrap.dedent(f"""
        Ping avg last 6h: {round(SAMPLE_TS['rtt_ms'].tail(6).mean(), 2)}
Traceroute suspect: {SAMPLE_TR[SAMPLE_TR['suspect']].to_json(orient='records')}
Q: {ai_q}
Provide: concise RCA and 3 next steps.
        """)
        st.code(safe_llm_response(prompt))

# ----------------------------
# NOC Assistant
# ----------------------------
elif page == 'NOC Assistant':
    st.title('NOC Assistant (Ask AI)')
    st.markdown('**Goal:** Free-form assistant for engineers with sandboxed tools and runbook drafting.')

    if 'history' not in st.session_state:
        st.session_state.history = [
            {'role': 'system', 'text': 'You are a NOC assistant.'},
            {'role': 'user', 'text': 'Show me recent latency incidents in East Coast.'},
            {'role': 'assistant', 'text': 'Sample: INC-123, INC-125, INC-130.'}
        ]

    chat_col, tools_col = st.columns([4,2])
    with chat_col:
        for msg in st.session_state.history:
            if msg['role'] == 'assistant':
                st.markdown(f"**assistant:** {msg['text']}")
            else:
                st.markdown(f"**{msg['role']}**: {msg['text']}")
        user_q = st.text_input('Ask the assistant...')
        if st.button('Send') and user_q.strip() != '':
            st.session_state.history.append({'role': 'user', 'text': user_q})
            response = safe_llm_response(user_q)
            st.session_state.history.append({'role': 'assistant', 'text': response})
            st.experimental_rerun()

    with tools_col:
        st.subheader('Sandbox tools')
        if st.button('get_traceroute()'):
            st.write(SAMPLE_TR)
        if st.button('get_timeseries()'):
            st.write(SAMPLE_TS.tail(12))
        if st.button('simulate_reroute()'):
            d, c, n = simulate_offload(SAMPLE_TS, offload_pct=15)
            st.info(f'Simulated delta {d} ms (current {c} -> predicted {n})')

# ----------------------------
# Live Data page
# ----------------------------
elif page == 'Live Data':
    st.title('Live Connectors — RIPE Atlas & M-Lab')
    st.markdown('**Note:** These are optional demo fetches. Provide an ID / key where requested.')

    ripe_id = st.text_input('RIPE Atlas measurement id (e.g. 12345678)')
    if st.button('Fetch RIPE results'):
        if not ripe_id:
            st.warning('Please enter a measurement id')
        else:
            with st.spinner('Fetching RIPE Atlas results...'):
                data = fetch_ripe_measurement(ripe_id, api_key=RIPE_API_KEY if RIPE_API_KEY else None)
                if data:
                    st.write(data[:10])

    if st.button('Fetch M-Lab sample'):
        with st.spinner('Fetching M-Lab sample...'):
            m = fetch_mlab_sample()
            if m:
                st.write(m[:10])

# ----------------------------
# Footer
# ----------------------------
st.sidebar.markdown('---')
st.sidebar.markdown('How to demo: start at Overview -> Latency RCA -> Congestion Simulator -> Post-Outage Check -> NOC Assistant')
st.sidebar.markdown('Use the Live Data page to paste RIPE measurement IDs or test M-Lab sample fetches.')