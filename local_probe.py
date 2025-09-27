#!/usr/bin/env python3
"""
local_probe_demo.py

Run local traceroute/ping probes, enrich hops with ASN & geo, save CSV and map HTML.

Usage:
    python local_probe_demo.py
"""

import subprocess
import platform
import re
import json
import time
import os
from typing import List, Dict, Optional

import pandas as pd
import requests
import plotly.express as px

# ---------- Config ----------
TARGETS = ["1.1.1.1", "8.8.8.8", "google.com"]
IPINFO_TOKEN = os.getenv("IPINFO_TOKEN", None)  # optional: put your ipinfo token here
OUT_DIR = "probe_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- Helpers: system probes ----------
def run_traceroute(target: str, max_hops: int = 30, timeout: int = 60) -> List[Dict]:
    """
    Run traceroute (or tracert on Windows) and return list of hops:
    [{'hop':1, 'raw':'...', 'ips':['x.x.x.x', ...], 'rtts': [ms, ...]}, ...]
    """
    system = platform.system().lower()
    if system == "windows":
        cmd = ["tracert", "-d", target]
    else:
        cmd = ["traceroute", "-n", "-m", str(max_hops), target]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out_lines = proc.stdout.splitlines()
    hops = []
    ip_re = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})")
    rtt_re = re.compile(r"(\d+\.\d+)\s*ms|(\d+)\s*ms")

    hop_index = 0
    for line in out_lines:
        hop_index += 1
        ips = ip_re.findall(line)
        rtts = []
        # find rtt numbers
        for m in rtt_re.findall(line):
            val = m[0] or m[1]
            if val:
                try:
                    rtts.append(float(val))
                except:
                    pass
        hops.append({
            "hop": hop_index,
            "raw": line.strip(),
            "ips": list(dict.fromkeys(ips)),  # unique-preserve order
            "rtts_ms": rtts
        })
    return hops

def run_ping(target: str, count: int = 4, timeout: int = 10) -> Optional[float]:
    """Return average RTT in ms or None."""
    system = platform.system().lower()
    if system == "windows":
        cmd = ["ping", "-n", str(count), target]
    else:
        cmd = ["ping", "-c", str(count), target]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None
    out = proc.stdout
    # unix: rtt min/avg/max/mdev = 10.123/11.234/12.345/0.567 ms
    m = re.search(r"= [\d\.]+/([\d\.]+)/[\d\.]+/[\d\.]+", out)
    if m:
        return float(m.group(1))
    # windows: Average = 12ms
    m2 = re.search(r"Average = (\d+)ms", out)
    if m2:
        return float(m2.group(1))
    return None

# ---------- Enrichment helpers ----------
def bgpview_enrich(ip: str, timeout: int = 8) -> Dict:
    """
    Query bgpview.io for ASN/prefix info (no key needed).
    Returns dict with keys: asn, as_name, prefix, raw.
    """
    url = f"https://api.bgpview.io/ip/{ip}"
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        data = j.get("data", {})
        asn = None
        as_name = None
        prefix = None
        if data:
            asn_info = data.get("as")
            if asn_info:
                asn = asn_info.get("asn")
                as_name = asn_info.get("name")
            prefixes = data.get("prefixes") or []
            if prefixes:
                prefix = prefixes[0].get("prefix")
        return {"asn": asn, "as_name": as_name, "prefix": prefix, "raw": j}
    except Exception as e:
        return {"error": str(e)}

def ipinfo_geo(ip: str, token: Optional[str] = None, timeout: int = 6) -> Dict:
    """
    Query ipinfo.io for lat/lon and city. Token optional but recommended if rate-limited.
    Returns {'lat':..., 'lon':..., 'city':..., 'org':...} or empty dict on failure.
    """
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://ipinfo.io/{ip}/json"
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        loc = j.get("loc")
        if loc:
            lat, lon = map(float, loc.split(","))
            return {"lat": lat, "lon": lon, "city": j.get("city"), "org": j.get("org"), "raw": j}
        return {}
    except Exception as e:
        return {"error": str(e)}

# ---------- Main probe workflow ----------
def probe_targets(targets: List[str]):
    all_traces = []
    summary = []
    for t in targets:
        print(f"\n--- Probing {t} ---")
        ping_avg = run_ping(t)
        print(f"Ping avg: {ping_avg} ms")
        hops = run_traceroute(t)
        # flatten hops into rows for DataFrame; enrich first IP in hop if present
        rows = []
        for h in hops:
            hopnum = h["hop"]
            ips = h["ips"]
            rtts = h["rtts_ms"]
            primary_ip = ips[0] if ips else None
            asn_info = bgpview_enrich(primary_ip) if primary_ip else {}
            geo = ipinfo_geo(primary_ip, token=IPINFO_TOKEN) if primary_ip else {}
            row = {
                "target": t,
                "hop": hopnum,
                "primary_ip": primary_ip,
                "rtt_samples": json.dumps(rtts),
                "rtt_min": min(rtts) if rtts else None,
                "rtt_avg": sum(rtts)/len(rtts) if rtts else None,
                "asn": asn_info.get("asn") if isinstance(asn_info, dict) else None,
                "as_name": asn_info.get("as_name") if isinstance(asn_info, dict) else None,
                "prefix": asn_info.get("prefix") if isinstance(asn_info, dict) else None,
                "geo_lat": geo.get("lat") if isinstance(geo, dict) else None,
                "geo_lon": geo.get("lon") if isinstance(geo, dict) else None,
                "geo_city": geo.get("city") if isinstance(geo, dict) else None,
                "raw_hop": h["raw"],
            }
            rows.append(row)
        df = pd.DataFrame(rows)
        all_traces.append(df)
        summary.append({"target": t, "ping_avg_ms": ping_avg, "hops": len(rows)})
        # save per-target CSV
        csv_path = os.path.join(OUT_DIR, f"traceroute_{t.replace('.', '_').replace('/', '_')}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved traceroute CSV to {csv_path}")
        # quick suspect detection
        if not df.empty:
            # suspect hop = hop with max rtt_avg
            suspect_idx = df["rtt_avg"].idxmax()
            suspect_row = df.loc[suspect_idx].to_dict()
            print("Suspect hop (max avg RTT):", suspect_row.get("hop"), suspect_row.get("primary_ip"), "RTT avg:", suspect_row.get("rtt_avg"))
    # combined
    combined = pd.concat(all_traces, ignore_index=True) if all_traces else pd.DataFrame()
    combined.to_csv(os.path.join(OUT_DIR, "all_traces.csv"), index=False)
    print("\nSummary:", summary)
    return combined, summary

# ---------- Map generation ----------
def save_map_html(df: pd.DataFrame, out_html: str = os.path.join(OUT_DIR, "traceroute_map.html")):
    """
    Build a simple Scatter map of hop points using plotly and save HTML.
    Requires 'geo_lat' and 'geo_lon' columns to be present.
    """
    if df is None or df.empty:
        print("No data for map")
        return None
    geo_df = df.dropna(subset=["geo_lat", "geo_lon"])
    if geo_df.empty:
        print("No geo-enriched hops available for map (try IPINFO_TOKEN or use MaxMind).")
        return None
    fig = px.scatter_mapbox(
        geo_df,
        lat="geo_lat", lon="geo_lon",
        hover_name="primary_ip",
        hover_data={"target": True, "hop": True, "rtt_avg": True, "asn": True},
        zoom=3,
        height=600,
    )
    # choose style based on token
    if IPINFO_TOKEN and False:
        # placeholder if you had a Mapbox token integration
        fig.update_layout(mapbox_style="streets")
    else:
        fig.update_layout(mapbox_style="open-street-map")
    fig.write_html(out_html)
    print(f"Saved map HTML to {out_html}")
    return out_html

# ---------- Run script ----------
if __name__ == "__main__":
    combined_df, summary = probe_targets(TARGETS)
    save_map_html(combined_df)
    print("\nDone. Outputs in folder:", OUT_DIR)
