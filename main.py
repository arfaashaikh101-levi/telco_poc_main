"""
Streamlit POC: Network Ops — Latency RCA, Congestion Simulator, Post-Outage Checks, NOC Assistant
File: app.py

Purpose:
- Local, self-contained Streamlit app you can run on a MacBook M2 to demo the POC pages discussed in canvas.
- Uses synthetic/sample data (RIPE/M-Lab style) so no external API keys are required for a demo.
- Includes "Ask AI" boxes wired to a small local LLM wrapper that will try Ollama (if installed) or fall back to a canned response.

Features included (each is a page accessible via sidebar):
- Overview Dashboard (KPIs, RTT trend, incident list)
- Latency Root-Cause Analysis Page (traceroute table, suspect hop detection, LLM diagnosis + simulate reroute)
- Congestion Simulator Page (detects peaks, simulates offload/peer changes with sandboxed estimates)
- Post-Outage Health Check Page (re-run tests vs baseline, produce ticket draft)
- NOC Assistant Page (chat assistant with sandboxed tools: get_traceroute, get_timeseries, simulate_reroute, create_ticket)

How to run:
1. Create a Python 3.10+ venv and activate it.
   python3 -m venv venv
   source venv/bin/activate
2. Install deps:
   pip install streamlit pandas numpy matplotlib plotly requests python-dateutil
   # Optional (for Ollama integration): pip install ollama-client or use subprocess to call ollama CLI
3. Run the app:
   streamlit run app.py

Notes on LLM:
- The app attempts to call a local Ollama instance via `ollama` CLI if available. If not found, it will return a safe canned answer.
- For production demos consider connecting to an on-prem model or a secure cloud model and add RAG grounding for safety.

References (for presenters):
- RIPE Atlas (traceroute probes): https://atlas.ripe.net/
- M-Lab (NDT & scamper traceroute datasets): https://www.measurementlab.net/
- AIOps / industry context: vendors like NETSCOUT, Kyndryl, examples from public outage postmortems.

"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import datetime
import json
import subprocess
import shutil
import textwrap

# ----------------------------
# Utilities & Sample Data
# ----------------------------

def now_iso():
    return datetime.datetime.utcnow().replace(microsecond=0).isoformat() + 'Z'


def generate_sample_timeseries(hours=48, seed=42):
    np.random.seed(seed)
    base = 20  # base RTT ms
    times = [datetime.datetime.utcnow() - datetime.timedelta(hours=(hours - i)) for i in range(hours)]
    rtts = []
    losses = []
    for i in range(hours):
        # diurnal pattern + noise + occasional peaks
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
    # create a synthetic traceroute where one hop has a large spike
    rows = []
    base_rtt = 5
    suspect_hop = np.random.randint(3, hops-1)
    for h in range(1, hops+1):
        if h == suspect_hop:
            rtt = base_rtt + np.random.uniform(60, 110)
            suspect = True
        else:
            rtt = base_rtt + np.random.uniform(1, 8) + (h-1) * 1.5
            suspect = False
        ip = f"203.0.113.{h}"
        asn = f"AS645{100+h}"
        rows.append({'hop': h, 'ip': ip, 'asn': asn, 'rtt_ms': round(rtt, 2), 'suspect': suspect})
    return pd.DataFrame(rows)


# ----------------------------
# Minimal Ollama / Local LLM wrapper
# ----------------------------

def call_local_ollama(prompt: str, model: str = 'llama2') -> str:
    """Try to call local ollama CLI. Returns text or raises FileNotFoundError if ollama not available."""
    if shutil.which('ollama') is None:
        raise FileNotFoundError('ollama CLI not found')
    # Note: this is illustrative; exact CLI args depend on installed ollama version & model names
    try:
        proc = subprocess.run(['ollama', 'run', model, prompt], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            return proc.stdout.strip()
        else:
            return proc.stderr.strip() or 'Error running ollama'
    except Exception as e:
        return f'Ollama call failed: {e}'


def safe_llm_response(prompt: str) -> str:
    # Try ollama, else fall back to canned response
    try:
        return call_local_ollama(prompt)
    except FileNotFoundError:
        # Provide a helpful canned response that is safe and grounded
        return ("[Local LLM unavailable — showing example answer]\n"
                "One-line root cause: Significant RTT increase at hop 4 (likely peering congestion).\n"
                "Top next steps: 1) Run multi-probe ping tests from probes in region; 2) Simulate alternate peer in sandbox; 3) Open peering ticket with evidence.\n"
                "Confidence: Medium. Evidence: traceroute hop 4 RTT = 95 ms, baseline = 11 ms.")


# ----------------------------
# Small helpers for analysis
# ----------------------------

def detect_suspect_hop(tr_df: pd.DataFrame):
    # simple heuristic: hop with maximum rtt delta compared to previous hop
    tr_df = tr_df.copy()
    tr_df['prev_rtt'] = tr_df['rtt_ms'].shift(1).fillna(tr_df['rtt_ms'])
    tr_df['delta'] = tr_df['rtt_ms'] - tr_df['prev_rtt']
    # suspect is the row with largest positive delta
    suspect_row = tr_df.loc[tr_df['delta'].idxmax()]
    return suspect_row.to_dict(), tr_df


def detect_congestion_windows(ts_df: pd.DataFrame, window=6, threshold=20):
    # window in hours - simple rolling mean compared to median baseline
    df = ts_df.copy()
    df['rolling_mean'] = df['rtt_ms'].rolling(window=window, min_periods=1).mean()
    baseline_med = df['rtt_ms'].median()
    df['is_peak'] = df['rolling_mean'] > (baseline_med + threshold)
    peaks = df[df['is_peak']]
    return df, peaks


def simulate_offload(ts_df: pd.DataFrame, offload_pct: float, affected_pct: float = 0.12):
    """Simulate an offload: assume offloaded traffic shifts to an alternate path with lower RTT.
    offload_pct: percentage (0-100) of affected traffic to move to the alternate.
    affected_pct: fraction of traffic affected by congestion.
    Returns predicted avg rtt delta (negative = improvement).
    """
    df = ts_df.copy()
    current_avg = df['rtt_ms'].mean()
    alt_path_rtt = df['rtt_ms'].median() - 10  # assume alt path 10ms better than median
    offload_fraction = (offload_pct/100.0) * affected_pct
    predicted_new_avg = current_avg * (1 - offload_fraction) + alt_path_rtt * offload_fraction
    delta = predicted_new_avg - current_avg
    return round(delta, 2), round(current_avg, 2), round(predicted_new_avg, 2)


# ----------------------------
# Streamlit App UI
# ----------------------------

st.set_page_config(page_title='Network Ops POC', layout='wide')

st.sidebar.title('Network Ops POC')
page = st.sidebar.radio('Select page', ['Overview', 'Latency RCA', 'Congestion Simulator', 'Post-Outage Check', 'NOC Assistant'])

# Global sample datasets
SAMPLE_TS = generate_sample_timeseries(hours=48)
SAMPLE_TR = generate_sample_traceroute(hops=8)

# ----------------------------
# Overview Page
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
        st.metric('Avg RTT', '34 ms')
        st.markdown('**Sources**')
        st.markdown('- RIPE Atlas probes (sample)\n- M-Lab NDT traceroute (sample)\n- Public outage summaries (news)')
    with col2:
        st.subheader('RTT Trend (48h sample)')
        fig, ax = plt.subplots(figsize=(10,3))
        ax.plot(SAMPLE_TS['timestamp'], SAMPLE_TS['rtt_ms'])
        ax.set_xlabel('Time')
        ax.set_ylabel('RTT (ms)')
        ax.xaxis.set_major_locator(MaxNLocator(8))
        st.pyplot(fig)
        st.caption('Blue: RTT over time. Use sidebar to open other pages for deeper analysis.')

# ----------------------------
# Latency RCA Page
# ----------------------------
elif page == 'Latency RCA':
    st.title('Latency Root-Cause Analysis')
    st.markdown('**Purpose:** Pinpoint the hop/ASN that explains a customer-facing latency spike using traceroute enrichment + LLM-generated RCA.')
    col_left, col_mid, col_right = st.columns([2,3,2])

    with col_left:
        st.subheader('Incident & Controls')
        st.write('INC-123 — Latency spike • Region: East Coast')
        if st.button('Refresh traceroute'):
            st.success('Traceroute refreshed (sample)')
        if st.button('Simulate reroute (sandbox)'):
            delta, cur, new = simulate_offload(SAMPLE_TS, offload_pct=20)
            st.info(f'Predicted avg RTT delta: {delta} ms (current={cur} ms -> predicted={new} ms)')
        st.markdown('**Ask AI**')
        ai_query = st.text_area('Ask about this incident', value='Summarize root cause and next steps (concise)')
        if st.button('Ask AI (diagnose)'):
            # Prepare a grounded prompt
            suspect, tr_df = detect_suspect_hop(SAMPLE_TR)
            prompt = textwrap.dedent(f"""
            You are a NOC assistant. Use only facts provided below.
            Traceroute JSON:\n{tr_df.to_json(orient='records')}
            Suspect hop facts: {suspect}\n
            Q: {ai_query}\n
            Provide: 1-line root cause, 3 suggested next steps ordered by safety, and confidence.
            """)
            answer = safe_llm_response(prompt)
            st.code(answer)

    with col_mid:
        st.subheader('Traceroute (sample)')
        st.dataframe(SAMPLE_TR.rename(columns={'rtt_ms':'RTT (ms)'}))
        st.markdown('**Enrichment**: ASN lookup (sample), geolocation (simulated)')

    with col_right:
        st.subheader('LLM Diagnosis (example)')
        suspect, _ = detect_suspect_hop(SAMPLE_TR)
        st.markdown(f"**Suspect hop:** {suspect['hop']} ({suspect['ip']}) — delta {round(suspect['delta'],2)} ms")
        st.markdown('**Suggested Runbook (example)**')
        st.write('1) Run multi-probe ping tests; 2) Simulate alternate peer; 3) Open peering ticket (attach evidence)')
        st.markdown(f"**Evidence snapshot:** traceroute hop {suspect['hop']} RTT {suspect['rtt_ms']} ms")

# ----------------------------
# Congestion Simulator Page
# ----------------------------
elif page == 'Congestion Simulator':
    st.title('Congestion Detection & Simulator')
    st.markdown('**Purpose:** Detect diurnal congestion windows and sandbox mitigate via offload/backhaul changes (simulation only).')

    ts_df, peaks = detect_congestion_windows(SAMPLE_TS, window=6, threshold=18)
    st.subheader('RTT timeseries (with rolling mean)')
    fig2, ax2 = plt.subplots(figsize=(10,3))
    ax2.plot(ts_df['timestamp'], ts_df['rtt_ms'], label='RTT')
    ax2.plot(ts_df['timestamp'], ts_df['rolling_mean'], label='6h rolling mean')
    ax2.legend()
    st.pyplot(fig2)

    st.markdown(f'**Detected peak windows:** {len(peaks)} (rows flagged in table below)')
    st.dataframe(peaks[['timestamp','rtt_ms','rolling_mean']])

    st.subheader('Simulation controls')
    offload = st.slider('Offload % (of affected traffic)', min_value=0, max_value=100, value=20)
    affected = st.number_input('Estimated fraction of traffic affected (0-1)', value=0.12)
    if st.button('Run Simulation (sandbox)'):
        delta, cur, new = simulate_offload(SAMPLE_TS, offload_pct=offload, affected_pct=affected)
        st.success(f'Predicted avg RTT delta {delta} ms (current {cur} → predicted {new})')
        st.info('Confidence: Low (sandbox). This is an estimate — real networks require controlled testing and operator approval.)')

    st.markdown('**Ask AI**')
    ai_q = st.text_area('Explain congestion pattern and propose mitigations', value='Explain recent congestion and propose 2 mitigations')
    if st.button('Ask AI (congestion)'):
        prompt = textwrap.dedent(f"""
        You are a network congestion analyst. Use only the facts below.\nTimeseries excerpt:\n{ts_df.tail(12).to_json(orient='records')}\nQ: {ai_q}\nProvide: one-line summary, two mitigations (ordered), and expected improvement estimate.
        """)
        st.code(safe_llm_response(prompt))

# ----------------------------
# Post-Outage Check Page
# ----------------------------
elif page == 'Post-Outage Check':
    st.title('Post-Outage Health Check & SLA Verifier')
    st.markdown('**Purpose:** After resolving an outage, re-run tests and either close incident with evidence or create targeted follow-ups.')

    st.subheader('Outage metadata')
    st.write('Incident: INC-123 — start: 2025-09-01T01:05Z — resolved: 2025-09-01T02:07Z')
    st.write('Affected: East Coast — approx 10k users')

    if st.button('Run Health Checks'):
        # run synthetic checks
        ping_ok = SAMPLE_TS['rtt_ms'].tail(6).mean() < 40
        traceroute_delay = SAMPLE_TR[SAMPLE_TR['suspect']].shape[0] > 0
        st.write('Ping average (last 6h):', round(SAMPLE_TS['rtt_ms'].tail(6).mean(),2))
        st.write('Traceroute residual delay:', traceroute_delay)
        if not ping_ok or traceroute_delay:
            st.error('Result: Needs follow-up — creating ticket draft')
            # ticket draft
            ticket = {
                'title': 'Follow-up: residual latency after outage (INC-123)',
                'body': (
                    f"Auto-detected residual latency on traceroute hop {int(SAMPLE_TR[SAMPLE_TR['suspect']]['hop'].iloc[0])} "
                    f"with RTT {float(SAMPLE_TR[SAMPLE_TR['suspect']]['rtt_ms'].iloc[0])} ms.\n"
                    f"Ping avg (last 6h): {round(SAMPLE_TS['rtt_ms'].tail(6).mean(),2)} ms.\n"
                    f"Timestamp: {now_iso()}\n\nPlease investigate peering and last-mile congestion."
                )
            }
            st.json(ticket)
        else:
            st.success('All checks within SLA — close incident and archive evidence')

    st.markdown('**Ask AI**')
    ai_q2 = st.text_area('Draft an RCA for the follow-up (if any)', value='Draft an RCA explaining residual latency and next steps')
    if st.button('Ask AI (post-outage)'):
        prompt = textwrap.dedent(f"""
        You are a post-outage verification assistant. Facts: Ping avg last 6h: {round(SAMPLE_TS['rtt_ms'].tail(6).mean(),2)} ms. Traceroute suspect hop(s): {SAMPLE_TR[SAMPLE_TR['suspect']].to_json(orient='records')}\nQ: {ai_q2}\nProvide: concise RCA (3-4 sentences) and 3 follow-up actions.
        """)
        st.code(safe_llm_response(prompt))

# ----------------------------
# NOC Assistant Page
# ----------------------------
elif page == 'NOC Assistant':
    st.title('NOC Assistant (Ask AI)')
    st.markdown('**Purpose:** A general assistant engineers can ask free-form questions and run sandboxed tools (read-only by default).')

    st.subheader('Chat')
    if 'history' not in st.session_state:
        st.session_state.history = [
            {'role':'system','text':'You are a NOC assistant.'},
            {'role':'user','text':'Show me recent latency incidents in East Coast.'},
            {'role':'assistant','text':'Sample answer: region East Coast has 3 incidents (INC-123, INC-125, INC-130).'}
        ]

    for msg in st.session_state.history:
        color = '#f3f4f6' if msg['role']=='assistant' else '#ffffff'
        st.markdown(f"**{msg['role']}**: {msg['text']}")

    user_input = st.text_input('Ask the assistant (examples: "What caused INC-123?", "Draft RCA for INC-123")')
    if st.button('Send') and user_input.strip() != '':
        st.session_state.history.append({'role':'user','text':user_input})
        # Simple router for a small set of queries
        lower = user_input.lower()
        if 'inc-123' in lower and 'cause' in lower:
            st.session_state.history.append({'role':'assistant','text':'INC-123 likely due to peering congestion at hop 4. See RCA page.'})
        elif 'draft rca' in lower or 'draft' in lower:
            st.session_state.history.append({'role':'assistant','text':safe_llm_response('Draft RCA for INC-123 using evidence: ...')})
        else:
            st.session_state.history.append({'role':'assistant','text':safe_llm_response(user_input)})
        st.experimental_rerun()

    st.subheader('Tools (sandboxed)')
    col_a, col_b, col_c = st.columns(3)
    if col_a.button('get_traceroute()'):
        st.write(SAMPLE_TR)
    if col_b.button('get_timeseries()'):
        st.write(SAMPLE_TS.tail(12))
    if col_c.button('simulate_reroute()'):
        delta, cur, new = simulate_offload(SAMPLE_TS, offload_pct=15)
        st.info(f'Simulated reroute predicted delta {delta} ms (current {cur} → predicted {new})')

# ----------------------------
# Footer & help
# ----------------------------
st.sidebar.markdown('---')
st.sidebar.markdown('**How to demo**')
st.sidebar.markdown('- Start on *Overview*, then open *Latency RCA* for incident INC-123 (sample).')
st.sidebar.markdown('- Use *Ask AI* boxes to show LLM summaries (local Ollama if available; otherwise canned examples).')
st.sidebar.markdown('**Dev notes**:')
st.sidebar.markdown('- This app uses synthetic data and simple heuristics; treat simulations as sandboxed estimates.')
st.sidebar.markdown('**References**: RIPE Atlas, M-Lab, industry AIOps docs (NETSCOUT, Kyndryl).')


print('\nStreamlit POC app loaded. Run with `streamlit run app.py`.')
