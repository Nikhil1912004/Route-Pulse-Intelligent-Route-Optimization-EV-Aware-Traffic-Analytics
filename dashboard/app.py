import sys
from pathlib import Path
from datetime import datetime
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import joblib
from sklearn.preprocessing import MinMaxScaler

from data_acquisition import TrafficDataClient, load_historical_data, estimate_congestion_ratio_from_time
from forecasting import SeqForecaster, forecast_next, WINDOW, HORIZON, MODELS_DIR
from ev_module import estimate_energy_kwh, suggest_charging_stations, simulate_scenarios, CHARGING_STATIONS
from rl_agent import TripContext, EVProfile, recommend_best_departure_and_route

st.set_page_config(
    page_title="RoutePulse | Traffic & EV Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="locked",
)

# -----------------------------------------------------------------------------
# Visual system inspired by the supplied reference image:
# dark navy sidebar, black workspace, navy cards, restrained blue/purple accents.
# The design intentionally keeps the accent gradient only for navigation/actions,
# while all analytical content uses solid, high-contrast surfaces.
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
:root{
  --bg:#000000; --sidebar:#0d1628; --surface:#0a1a32; --surface2:#111111;
  --border:#172b49; --border2:#263957; --text:#f7f8fb; --muted:#91a0b8;
  --accent1:#d45de8; --accent2:#4d79ff; --cyan:#39bdf8; --green:#43d39e;
}
html, body, .stApp { background:#000 !important; color:var(--text) !important; }
.block-container{max-width:850px !important; padding:24px 0 34px !important; margin:0 auto !important;}
[data-testid="stHeader"]{display:block !important;background:transparent !important;}
[data-testid="stToolbar"]{display:none !important;} [data-testid="stAppDeployButton"]{display:none !important;}
/* Keep the navigation panel permanently available. Streamlit's `locked` sidebar
   prevents accidental collapse while preserving the reference-style navigation. */
[data-testid="stSidebar"]{display:block !important;visibility:visible !important;opacity:1 !important;
  background:#0d1628 !important; border-right:1px solid #17233a !important; min-width:260px !important; max-width:260px !important;}

/* Reference-style left navigation */
[data-testid="stSidebar"]{display:block !important;visibility:visible !important;opacity:1 !important;background:#0d1628 !important;border-right:1px solid #17233a !important;min-width:260px !important;max-width:260px !important;}
[data-testid="stSidebar"]>div:first-child{padding:30px 18px 20px !important;}
[data-testid="stSidebar"] *{color:#eef3fb !important;}
.sidebar-brand{padding:5px 2px 22px;}
.sidebar-brand-title{font-size:1.35rem;font-weight:900;letter-spacing:-.03em;}
.sidebar-brand-sub{color:#8392ab !important;font-size:.67rem;line-height:1.5;margin-top:5px;}
.sidebar-label{color:#667892 !important;text-transform:uppercase;letter-spacing:.13em;font-size:.59rem;font-weight:850;margin:7px 2px 8px;}
[data-testid="stSidebar"] [data-testid="stRadio"]>div{gap:10px !important; align-items:center !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label{background:transparent;border:0;border-radius:6px;padding:8px 12px;margin:0 auto 2px;width:126px;min-height:30px;box-sizing:border-box;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#16233a;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,var(--accent1),var(--accent2));box-shadow:none;}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{font-size:.70rem !important;font-weight:750 !important;margin:0 !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] input{display:none;}
[data-testid="stSidebar"] .stExpander{background:#0a1323 !important;border:1px solid #1b2d49 !important;border-radius:7px !important;margin-top:18px;}
[data-testid="stSidebar"] .stExpander summary{color:#dfe7f2 !important;font-size:.72rem;font-weight:800;}
[data-testid="stSidebar"] [data-baseweb="input"]>div,[data-testid="stSidebar"] [data-baseweb="select"]>div,[data-testid="stSidebar"] [data-testid="stDateInput"] input,[data-testid="stSidebar"] [data-testid="stTimeInput"] input{background:#111b2c !important;border:1px solid #263957 !important;color:#fff !important;border-radius:5px !important;}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{color:#9cabc0 !important;font-size:.65rem !important;}
.sidebar-card{background:#0a1323;border:1px solid #1b2d49;border-radius:7px;padding:11px;margin-top:14px;}
.sidebar-card .label{color:#74849d !important;font-size:.59rem;text-transform:uppercase;letter-spacing:.08em;font-weight:800;}
.sidebar-card .value{color:#f4f7fb !important;font-size:.78rem;font-weight:850;margin-top:4px;}
.sidebar-card .note{color:#8493ab !important;font-size:.62rem;margin-top:3px;line-height:1.4;}

/* Reference-style main header */
.topbar{display:flex;justify-content:space-between;align-items:center;margin:2px 0 14px;padding:0 3px;}
.topbar-left{display:flex;align-items:center;gap:10px;}
.logo-box{width:22px;height:22px;border-radius:2px;background:#2589d8;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:900;font-size:11px;}
.top-title{color:#f7f8fb;font-size:1.03rem;font-weight:900;letter-spacing:-.02em;}
.top-sub{display:none;}
.top-links{color:#a2acbc;font-size:.61rem;}

.hero{background:#242424;border:1px solid #303030;border-radius:5px;padding:22px 26px;margin-bottom:12px;text-align:center;}
.hero h1{margin:0;color:#fff;font-size:1.08rem;font-weight:850;letter-spacing:-.02em;}
.hero p{margin:7px auto 0;max-width:760px;color:#b8bdc7;font-size:.67rem;line-height:1.4;}

.section-title{color:#f3f5f9;font-size:.86rem;font-weight:850;margin:18px 0 5px;letter-spacing:-.01em;}
.section-sub{color:#77879f;font-size:.64rem;margin-bottom:9px;line-height:1.45;}
.card{background:var(--surface);border:1px solid #142b4a;border-radius:5px;padding:14px 13px;min-height:88px;}
.card-title{color:#f4f7fb;font-weight:850;font-size:.78rem;margin-bottom:6px;}
.card-sub{color:#91a0b8;font-size:.65rem;line-height:1.45;margin-bottom:0;}
.kpi{background:var(--surface);border:1px solid #142b4a;border-radius:5px;padding:12px 13px;min-height:70px;}
.kpi .label{color:#71839e;font-size:.56rem;text-transform:uppercase;letter-spacing:.09em;font-weight:850;}
.kpi .value{color:#f7f9fc;font-size:1rem;font-weight:900;margin-top:5px;line-height:1.2;}
.kpi .sub{color:#8291a9;font-size:.59rem;margin-top:3px;}

.stButton>button{border-radius:5px !important;min-height:35px;background:#12243e;border:1px solid #294363;color:#fff !important;font-weight:800;font-size:.68rem;}
.stButton>button:hover{border-color:#5d7eff;background:#172d4c;}
button[kind="primary"]{background:linear-gradient(90deg,var(--accent1),var(--accent2)) !important;border:0 !important;color:#fff !important;}
[data-baseweb="input"]>div,[data-baseweb="select"]>div,[data-testid="stDateInput"] input,[data-testid="stTimeInput"] input{background:#151515 !important;border:1px solid #39404a !important;color:#f5f6f8 !important;border-radius:4px !important;}
[data-baseweb="input"] input,[data-baseweb="select"] input{color:#f5f6f8 !important;}
label,[data-testid="stWidgetLabel"] p{color:#9aa6b8 !important;font-size:.63rem !important;font-weight:700 !important;}
[data-testid="stDataFrame"]{border:1px solid #17304f;border-radius:5px;overflow:hidden;background:#0a1a32;}
[data-testid="stAlert"]{background:#0a1a32;border:1px solid #203b60;color:#dfe7f1;border-radius:5px;}
.stTabs [data-baseweb="tab-list"]{background:transparent;border-bottom:1px solid #1a2c46;}
.stTabs [data-baseweb="tab"]{color:#8291a8;font-size:.67rem;}
.stTabs [aria-selected="true"]{color:#fff !important;}
.footer{color:#626d7e;text-align:center;font-size:.57rem;padding:18px 0 0;margin-top:24px;border-top:1px solid #151f2e;}

@media(max-width:900px){.block-container{max-width:calc(100vw - 30px) !important;padding:18px 0 30px !important;}.top-links{display:none;}}
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def kpi(label, value, sub=""):
    st.markdown(
        f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def card(title, body):
    st.markdown(
        f'<div class="card"><div class="card-title">{title}</div><div class="card-sub">{body}</div></div>',
        unsafe_allow_html=True,
    )


def load_model(cell, junction):
    path = MODELS_DIR / f"{cell}_junction{junction}.pt"
    if not path.exists():
        return None, None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SeqForecaster(cell=cell)
    model.load_state_dict(ckpt["state_dict"])
    scaler = MinMaxScaler()
    scaler.data_min_ = np.array(ckpt["scaler_min"])
    scaler.data_max_ = np.array(ckpt["scaler_max"])
    scaler.data_range_ = scaler.data_max_ - scaler.data_min_
    scaler.scale_ = np.divide(1, scaler.data_range_, out=np.ones_like(scaler.data_range_), where=scaler.data_range_ != 0)
    scaler.min_ = -scaler.data_min_ * scaler.scale_
    return model, scaler


def load_regression_artifact():
    path = MODELS_DIR / "regression_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def chart_layout(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="#0d1b31",
        plot_bgcolor="#0d1b31",
        font=dict(color="#cbd5e1", size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#cbd5e1")),
        xaxis=dict(showgrid=False, zeroline=False, color="#8fa0b8"),
        yaxis=dict(showgrid=True, gridcolor="#1b304b", zeroline=False, color="#8fa0b8"),
    )
    return fig


def nav_link(origin, destination):
    url = "https://www.google.com/maps/dir/?api=1&origin=" + urllib.parse.quote(origin) + "&destination=" + urllib.parse.quote(destination) + "&travelmode=driving"
    st.markdown(f'<a href="{url}" target="_blank" style="display:inline-block;color:#fff;background:linear-gradient(90deg,#bd5cff,#4d7cff);padding:9px 14px;border-radius:6px;text-decoration:none;font-size:.72rem;font-weight:800;">Open route in Google Maps ↗</a>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Sidebar / shared inputs
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand"><div class="sidebar-brand-title">⚡ RoutePulse</div><div class="sidebar-brand-sub">Intelligent Route Optimization<br>and EV-Aware Traffic Analytics</div></div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Dashboard", "Live Traffic", "ML Forecast", "Route Planner", "EV Intelligence", "Traffic Heatmap"],
        format_func=lambda x: {
            "Dashboard":"▣  Dashboard",
            "Live Traffic":"◉  Live Traffic",
            "ML Forecast":"⌁  ML Forecast",
            "Route Planner":"↗  Route Planner",
            "EV Intelligence":"⚡  EV Intelligence",
            "Traffic Heatmap":"▦  Traffic Heatmap",
        }[x],
        label_visibility="collapsed",
    )

    with st.expander("Trip settings", expanded=False):
        origin = st.text_input("Origin", "Islamabad, Pakistan")
        destination = st.text_input("Destination", "Rawalpindi, Pakistan")
        distance_km = st.number_input("Trip distance (km)", 1.0, 500.0, 22.0, 1.0)
        dep_date = st.date_input("Departure date", value=pd.Timestamp.now().date())
        dep_time = st.time_input("Departure time", value=pd.Timestamp.now().time().replace(second=0, microsecond=0))
        battery_capacity = st.number_input("Battery capacity (kWh)", 20.0, 150.0, 60.0, 1.0)
        battery_pct = st.slider("Battery remaining (%)", 1, 100, 45)
        efficiency = st.number_input("Energy efficiency (kWh/km)", 0.10, 0.40, 0.18, 0.01)

    requested_departure = pd.Timestamp.combine(dep_date, dep_time)
    ev = EVProfile(
        battery_capacity_kwh=battery_capacity,
        battery_pct=battery_pct,
        efficiency_kwh_per_km=efficiency,
    )

    source_key = bool(__import__("os").environ.get("GOOGLE_MAPS_API_KEY"))
    st.markdown(
        f'<div class="sidebar-card"><div class="label">Traffic source</div><div class="value">{"Google Maps ready" if source_key else "OSM / fallback ready"}</div><div class="note">{"Live traffic API available." if source_key else "Add GOOGLE_MAPS_API_KEY for live traffic."}</div></div>',
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Top bar and hero
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="topbar"><div class="topbar-left"><div class="logo-box">⚡</div><div class="top-title">Traffic & EV Intelligence</div></div><div class="top-links">Home &nbsp;&nbsp; Analytics &nbsp;&nbsp; EV</div></div>',
    unsafe_allow_html=True,
)

if page == "Dashboard":
    st.markdown('<div class="hero"><h1>Make every journey smarter</h1><p>Traffic, forecasting, route optimization and EV analytics in one workspace.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Traffic intelligence</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        card("Live Traffic", "Live traffic with Google Maps, plus OSM/OSRM fallback.")
    with b:
        card("ML Forecast", "Compare Random Forest, LSTM and GRU traffic forecasts.")

    c, d = st.columns(2)
    with c:
        card("Route Planner", "Q-learning ranks routes and departure times with EV checks.")
    with d:
        card("EV Intelligence", "Estimate EV energy, range and charging needs.")

    st.markdown('<div class="section-title">Traffic & EV snapshot</div>', unsafe_allow_html=True)
    df = load_historical_data()
    reg = load_regression_artifact()
    q1, q2 = st.columns(2)
    with q1: kpi("Historical records", f"{len(df):,}", f"{df.junction_id.nunique()} junctions")
    with q2: kpi("Forecast horizon", f"{HORIZON} h", f"{WINDOW} h lookback")
    q3, q4 = st.columns(2)
    with q3: kpi("ML pipeline", "Ready" if reg else "Partial", "RF + LSTM + GRU")
    with q4: kpi("Charging network", str(len(CHARGING_STATIONS)), "Available recommendation set")

    st.markdown('<div class="section-title">Current journey</div>', unsafe_allow_html=True)
    r1, r2 = st.columns(2)
    with r1: card("Route", f"{origin.split(',')[0]} → {destination.split(',')[0]}",)
    with r2: card("EV state", f"{battery_pct}% battery · {battery_capacity:.0f} kWh · {distance_km:.0f} km trip")

    st.markdown('<div class="section-title">Proposal workflow</div>', unsafe_allow_html=True)
    w1, w2, w3 = st.columns(3)
    with w1: card("01 · Acquire", "Traffic + historical data")
    with w2: card("02 · Predict", "RF + LSTM + GRU")
    with w3: card("03 · Optimize", "Q-learning + EV")

# -----------------------------------------------------------------------------
# Live Traffic / Data Acquisition
# -----------------------------------------------------------------------------
elif page == "Live Traffic":
    st.markdown('<div class="hero"><h1>Real-time traffic monitoring</h1><p>Acquire route conditions and compare free-flow travel time against the traffic-adjusted journey.</p></div>', unsafe_allow_html=True)
    if st.button("Fetch current traffic", type="primary"):
        with st.spinner("Acquiring route traffic data…"):
            st.session_state["traffic_snapshot"] = TrafficDataClient().get_realtime_traffic(origin, destination)
    snap = st.session_state.get("traffic_snapshot")
    if snap:
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("Distance", f"{snap.distance_km:.1f} km", f"{origin} → {destination}")
        with c2: kpi("Free-flow", f"{snap.duration_min:.0f} min", "Baseline route time")
        with c3: kpi("Traffic time", f"{snap.duration_in_traffic_min:.0f} min", "Traffic-adjusted")
        with c4: kpi("Congestion", f"{snap.congestion_ratio:.2f}×", snap.source.replace("_", " ").title())
        st.markdown('<div class="section-title">Acquisition source</div>', unsafe_allow_html=True)
        if snap.source == "google_maps":
            st.success("Google Maps traffic is active for this request.")
        elif snap.source == "osrm":
            st.info("OSRM routing is active. The public OSRM route does not provide live traffic, so the congestion factor is estimated from the historical time-of-day pattern.")
        else:
            st.warning("Fallback traffic mode is active. Configure GOOGLE_MAPS_API_KEY for live traffic data.")
        x, y = st.columns(2)
        with x:
            card("Data acquisition pipeline", "Route → traffic → congestion → forecast → decision.")
        with y:
            card("Historical source", "Historical CSV is included for the required traffic schema.")
    else:
        st.info("Set the trip in the sidebar and select **Fetch current traffic** to populate the live monitor.")

# -----------------------------------------------------------------------------
# ML Forecast
# -----------------------------------------------------------------------------
elif page == "ML Forecast":
    st.markdown('<div class="hero"><h1>Machine learning & predictive analytics</h1><p>Random Forest baseline with LSTM and GRU forecasting.</p></div>', unsafe_allow_html=True)
    df = load_historical_data()
    reg = load_regression_artifact()
    r1,r2,r3 = st.columns(3)
    with r1: kpi("Regression", "Random Forest", "Baseline artifact")
    with r2: kpi("Sequence model", "LSTM", f"{WINDOW}h → {HORIZON}h")
    with r3: kpi("Sequence model", "GRU", "Alternative forecaster")

    jcol, mcol = st.columns([1,1])
    with jcol: junction_id = st.selectbox("Junction", sorted(df.junction_id.unique()))
    with mcol: cell = st.selectbox("Forecast model", ["lstm", "gru"], format_func=str.upper)
    model, scaler = load_model(cell, junction_id)
    if model is None:
        st.error(f"Missing model artifact: {cell}_junction{junction_id}.pt. Run `python src/forecasting.py` to retrain.")
    else:
        recent_df = df[df.junction_id == junction_id].sort_values("datetime").tail(WINDOW)
        preds = forecast_next(model, scaler, recent_df.vehicle_count.values)
        future = pd.date_range(recent_df.datetime.iloc[-1] + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=recent_df.datetime, y=recent_df.vehicle_count, name="Observed", mode="lines+markers", line=dict(color="#4d7cff", width=2.5), marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=future, y=preds, name=f"{cell.upper()} forecast", mode="lines+markers", line=dict(color="#bd5cff", width=2.5, dash="dash"), marker=dict(size=5)))
        fig = chart_layout(fig, 380)
        fig.update_layout(xaxis_title="Time", yaxis_title="Vehicles / hour", hovermode="x unified")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        p1,p2,p3 = st.columns(3)
        with p1: kpi("Next hour", f"{preds[0]:.0f}", "Predicted vehicles")
        with p2: kpi("Peak forecast", f"{np.max(preds):.0f}", f"Hour +{int(np.argmax(preds))+1}")
        with p3: kpi("Model", cell.upper(), "PyTorch sequence forecaster")
        st.markdown('<div class="section-title">Forecast table</div><div class="section-sub">Exact forecast values for the next six hours.</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"Forecast time": future.strftime("%d %b %H:%M"), "Predicted vehicles / hour": np.round(preds, 1)}), width="stretch", hide_index=True)

# -----------------------------------------------------------------------------
# Route planner / RL
# -----------------------------------------------------------------------------
elif page == "Route Planner":
    st.markdown('<div class="hero"><h1>EV-aware route & departure planner</h1><p>Rank route and departure options with Q-learning and EV constraints.</p></div>', unsafe_allow_html=True)
    if st.button("Optimize my trip", type="primary"):
        with st.spinner("Optimizing trip…"):
            ctx = TripContext(distance_km=distance_km, requested_departure=requested_departure, ev=ev)
            best, top5 = recommend_best_departure_and_route(ctx, episodes=800)
            st.session_state["best"] = best
            st.session_state["top5"] = top5
    best = st.session_state.get("best")
    top5 = st.session_state.get("top5")
    if best:
        congestion = estimate_congestion_ratio_from_time(best["departure_time"])
        energy = estimate_energy_kwh(distance_km, congestion, efficiency_kwh_per_km=efficiency)
        range_km = (battery_pct / 100) * battery_capacity / efficiency
        remaining = max(0, battery_pct - 100 * energy / battery_capacity)
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: kpi("Recommended route", best["route"].title(), "Q-learning")
        with c2: kpi("Departure", best["departure_time"].strftime("%H:%M"), requested_departure.strftime("%d %b"))
        with c3: kpi("Energy use", f"{energy:.1f} kWh", "Congestion-adjusted")
        with c4: kpi("Usable range", f"{range_km:.0f} km", "Current battery")
        with c5: kpi("Battery after trip", f"{remaining:.0f}%", "Estimated")

        st.markdown('<div class="section-title">Recommended route</div>', unsafe_allow_html=True)
        left,right = st.columns([1.15,.85])
        with left:
            card("Decision rationale", f"Selected {best['route']} route · {best['departure_time'].strftime('%H:%M')} departure · {congestion:.2f}× congestion.")
        with right:
            nav_link(origin, destination)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if remaining < ev.min_reserve_pct:
                st.warning("The selected trip falls below the configured reserve; charging support is recommended.")
            else:
                st.success("The selected trip remains above the configured battery reserve.")

        st.markdown('<div class="section-title">Top RL recommendations</div>', unsafe_allow_html=True)
        rec_df = pd.DataFrame(top5).copy()
        rec_df["departure_time"] = pd.to_datetime(rec_df["departure_time"]).dt.strftime("%d %b %H:%M")
        st.dataframe(rec_df, width="stretch", hide_index=True)

        st.markdown('<div class="section-title">Scenario validation</div><div class="section-sub">Compare route types and departure offsets.</div>', unsafe_allow_html=True)
        scenarios = simulate_scenarios(distance_km, requested_departure, battery_pct, battery_capacity, estimate_congestion_ratio_from_time)
        scen_df = pd.DataFrame([s.__dict__ for s in scenarios]).head(9)
        st.dataframe(scen_df, width="stretch", hide_index=True)

        range_km = (battery_pct / 100) * battery_capacity / efficiency
        stops = suggest_charging_stations(range_km, distance_km)
        st.markdown('<div class="section-title">Optimized charging stops</div>', unsafe_allow_html=True)
        if stops:
            st.dataframe(pd.DataFrame(stops), width="stretch", hide_index=True)
        else:
            st.success("No charging stop is required within the configured 10% safety margin.")
    else:
        st.info("Configure the trip in the sidebar and select **Optimize my trip**.")

# -----------------------------------------------------------------------------
# EV intelligence
# -----------------------------------------------------------------------------
elif page == "EV Intelligence":
    st.markdown('<div class="hero"><h1>EV energy, range & charging intelligence</h1><p>Energy, range and charging recommendations from distance and congestion.</p></div>', unsafe_allow_html=True)
    base_congestion = estimate_congestion_ratio_from_time(requested_departure)
    energy = estimate_energy_kwh(distance_km, base_congestion, efficiency_kwh_per_km=efficiency)
    range_km = (battery_pct / 100) * battery_capacity / efficiency
    remaining = max(0, battery_pct - 100 * energy / battery_capacity)
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Current range", f"{range_km:.0f} km", "Battery + efficiency")
    with c2: kpi("Trip energy", f"{energy:.1f} kWh", f"Congestion {base_congestion:.2f}×")
    with c3: kpi("Trip distance", f"{distance_km:.0f} km", "Configured route")
    with c4: kpi("Remaining battery", f"{remaining:.0f}%", "After estimated trip")

    left,right = st.columns(2)
    with left:
        card("Energy model", "Energy = distance + EV efficiency + congestion impact.")
    with right:
        card("Dynamic charging logic", "Charging stations are ranked by detour and charging time when needed.")

    stops = suggest_charging_stations(range_km, distance_km)
    st.markdown('<div class="section-title">Charging recommendations</div>', unsafe_allow_html=True)
    if stops:
        st.dataframe(pd.DataFrame(stops), width="stretch", hide_index=True)
    else:
        st.success("No charging stop is required for the configured route and battery state.")

    st.markdown('<div class="section-title">Departure-time energy comparison</div><div class="section-sub">Energy demand by departure hour.</div>', unsafe_allow_html=True)
    rows=[]
    for h in range(0,24,2):
        ts = requested_departure.normalize() + pd.Timedelta(hours=h)
        cong = estimate_congestion_ratio_from_time(ts)
        rows.append({"Hour": h, "Congestion": cong, "Energy kWh": estimate_energy_kwh(distance_km, cong, efficiency_kwh_per_km=efficiency)})
    edf=pd.DataFrame(rows)
    fig=go.Figure(go.Scatter(x=edf.Hour,y=edf["Energy kWh"],mode="lines+markers",line=dict(color="#42c8ff",width=2.5),marker=dict(size=6),name="Energy"))
    fig=chart_layout(fig,330)
    fig.update_layout(xaxis_title="Departure hour",yaxis_title="Estimated energy (kWh)")
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})

# -----------------------------------------------------------------------------
# Heatmap
# -----------------------------------------------------------------------------
elif page == "Traffic Heatmap":
    st.markdown('<div class="hero"><h1>Traffic intelligence heatmap</h1><p>Traffic demand by junction and hour.</p></div>', unsafe_allow_html=True)
    df = load_historical_data().copy()
    df["hour"] = df.datetime.dt.hour
    df["day_type"] = np.where(df.datetime.dt.dayofweek >= 5, "Weekend", "Weekday")
    junction_id = st.selectbox("Junction", sorted(df.junction_id.unique()))
    heat = df[df.junction_id == junction_id].pivot_table(index="hour", columns="day_type", values="vehicle_count", aggfunc="mean").reindex(index=range(24), columns=["Weekday","Weekend"]).fillna(0)
    heat.index = [f"{h:02d}:00" for h in heat.index]

    st.markdown('<div class="card"><div class="card-title">Junction demand profile</div><div class="card-sub">Average vehicles per hour.</div>', unsafe_allow_html=True)
    fig = px.imshow(
        heat,
        aspect="auto",
        text_auto=".0f",
        color_continuous_scale=["#071321", "#0b2945", "#124d70", "#1d7892", "#38bdf8"],
        labels=dict(x="Day type", y="Hour", color="Vehicles / hour"),
    )
    fig.update_layout(
        height=650,
        margin=dict(l=45,r=35,t=28,b=45),
        paper_bgcolor="#0d1b31",
        plot_bgcolor="#0d1b31",
        font=dict(color="#dbe5f3", size=12),
        coloraxis_colorbar=dict(title=dict(text="Vehicles / hour", font=dict(color="#aab8cc")), tickfont=dict(color="#aab8cc"), thickness=12, len=.75),
        xaxis=dict(side="top", fixedrange=True, tickfont=dict(size=12,color="#dce5f2")),
        yaxis=dict(fixedrange=True, tickfont=dict(size=10,color="#aab8cc"), autorange="reversed"),
    )
    fig.update_traces(textfont=dict(color="#f8fafc", size=11), hovertemplate="<b>%{x}</b><br>%{y}<br>%{z:.0f} vehicles/hour<extra></extra>")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
    st.markdown('</div>', unsafe_allow_html=True)

    left,right=st.columns(2)
    with left:
        st.markdown('<div class="section-title">Network-wide demand</div><div class="section-sub">Average traffic by hour.</div>', unsafe_allow_html=True)
        hourly=df.groupby("hour",as_index=False)["vehicle_count"].mean()
        fig2=go.Figure(go.Scatter(x=hourly.hour,y=hourly.vehicle_count,mode="lines+markers",line=dict(color="#4d7cff",width=2.5),marker=dict(size=5),name="Average traffic"))
        fig2=chart_layout(fig2,320)
        fig2.update_layout(xaxis_title="Hour",yaxis_title="Vehicles / hour")
        st.plotly_chart(fig2,width="stretch",config={"displayModeBar":False})
    with right:
        st.markdown('<div class="section-title">Exact junction values</div><div class="section-sub">Precise junction values.</div>', unsafe_allow_html=True)
        exact=heat.reset_index().rename(columns={"index":"Hour"})
        exact["Weekday"]=exact["Weekday"].round(0).astype(int)
        exact["Weekend"]=exact["Weekend"].round(0).astype(int)
        st.dataframe(exact,width="stretch",hide_index=True,height=320)

    st.markdown('<div class="section-title">Dataset quality snapshot</div>', unsafe_allow_html=True)
    q1,q2,q3,q4=st.columns(4)
    with q1:kpi("Rows",f"{len(df):,}","Historical records")
    with q2:kpi("Junctions",str(df.junction_id.nunique()),"Traffic locations")
    with q3:kpi("Start",df.datetime.min().strftime("%d %b %Y"),"Dataset coverage")
    with q4:kpi("End",df.datetime.max().strftime("%d %b %Y"),"Dataset coverage")

st.markdown('<div class="footer">RoutePulse · Intelligent Route Optimization and EV-Aware Traffic Analytics · Professional dark analytics workspace</div>', unsafe_allow_html=True)