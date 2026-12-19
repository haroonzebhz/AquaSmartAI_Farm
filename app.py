"""
AquaRoof AI — Futuristic Agricultural Intelligence Platform
Streamlit software prototype. Sensor values are simulated/manual unless connected.
Run: streamlit run app.py
Optional secrets:
GROQ_API_KEY = "your-key"
GROQ_MODEL = "openai/gpt-oss-20b"
"""
from __future__ import annotations

import os
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import requests
except ImportError:
    requests = None

try:
    from groq import Groq
except ImportError:
    Groq = None

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "aquaroof.db"

st.set_page_config(
    page_title="AquaRoof AI | Agricultural Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------- THEME ---------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root {
 --bg:#06130f; --panel:rgba(13,35,28,.82); --panel2:rgba(17,48,38,.78);
 --line:rgba(117,255,190,.16); --mint:#72f5b5; --cyan:#56dff5;
 --muted:#9bb9ac; --white:#effff7; --lime:#c8ff70;
}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
 background:
 radial-gradient(ellipse at 12% 0%,rgba(22,125,82,.22),transparent 34%),
 radial-gradient(ellipse at 92% 8%,rgba(26,145,159,.15),transparent 30%),
 linear-gradient(145deg,#06130f 0%,#091b16 48%,#07120f 100%);
 color:var(--white);
}
[data-testid="stHeader"] {background:rgba(4,15,12,.45);}
[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#071b14 0%,#0b241b 55%,#071711 100%);
 border-right:1px solid var(--line);
}
[data-testid="stSidebar"] * {color:#eafff3;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:7px 4px;}
h1,h2,h3,h4 {font-family:'Space Grotesk',sans-serif!important;color:var(--white)!important;letter-spacing:-.5px;}
p,li,label,.stMarkdown {color:#d6e9df;}
small,.muted {color:var(--muted)!important;}
div[data-testid="stMetric"] {
 background:linear-gradient(145deg,rgba(18,55,42,.88),rgba(9,29,23,.92));
 border:1px solid var(--line); border-radius:18px; padding:17px 18px;
 box-shadow:0 12px 35px rgba(0,0,0,.16),inset 0 1px 0 rgba(255,255,255,.035);
}
div[data-testid="stMetricLabel"] p {color:#a6c9b8!important;font-size:.78rem;font-weight:700;letter-spacing:.7px;text-transform:uppercase;}
div[data-testid="stMetricValue"] {color:var(--mint)!important;font-family:'Space Grotesk';}
div[data-testid="stMetricDelta"] {font-size:.75rem;}
.glass {
 background:linear-gradient(135deg,rgba(19,57,43,.83),rgba(9,29,24,.80));
 border:1px solid rgba(117,255,190,.18); border-radius:22px;
 padding:20px 22px; box-shadow:0 18px 55px rgba(0,0,0,.20),inset 0 1px 0 rgba(255,255,255,.045);
 backdrop-filter:blur(14px); margin-bottom:12px;
}
.hero {
 position:relative; overflow:hidden; border-radius:26px; padding:30px 32px;
 background:linear-gradient(112deg,rgba(13,67,46,.97),rgba(10,48,48,.94) 62%,rgba(12,75,78,.91));
 border:1px solid rgba(117,255,190,.28);
 box-shadow:0 22px 65px rgba(0,0,0,.28),0 0 36px rgba(61,245,170,.07);
 margin:4px 0 22px 0;
}
.hero:after {
 content:""; position:absolute; width:330px;height:330px;right:-85px;top:-170px;
 border:1px solid rgba(114,245,181,.26);border-radius:50%;
 box-shadow:0 0 0 28px rgba(114,245,181,.035),0 0 0 58px rgba(114,245,181,.025);
}
.hero-kicker {color:#9fffd0;font-size:.72rem;font-weight:700;letter-spacing:2.2px;text-transform:uppercase;}
.hero-title {font-family:'Space Grotesk';font-size:clamp(2rem,4vw,3.1rem);font-weight:700;line-height:1.08;color:#f3fff8;margin:10px 0;}
.hero-sub {color:#c2e9d6;font-size:1rem;max-width:720px;}
.glow-dot {display:inline-block;width:8px;height:8px;border-radius:50%;background:#72f5b5;box-shadow:0 0 12px #72f5b5;margin-right:8px;animation:pulse 1.8s infinite;}
@keyframes pulse {0%,100%{opacity:1;box-shadow:0 0 5px #72f5b5;}50%{opacity:.55;box-shadow:0 0 17px #72f5b5;}}
.section-kicker {color:#7fe9b4;font-size:.72rem;font-weight:700;letter-spacing:1.7px;text-transform:uppercase;margin-bottom:4px;}
div.stButton>button,div.stFormSubmitButton>button {
 border-radius:12px;border:1px solid rgba(114,245,181,.35);
 background:linear-gradient(110deg,#14734d,#087b82);color:white;font-weight:700;
 padding:.62rem 1rem;transition:all .2s ease;
}
div.stButton>button:hover,div.stFormSubmitButton>button:hover {
 border-color:#72f5b5;box-shadow:0 0 20px rgba(114,245,181,.18);transform:translateY(-1px);color:white;
}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div,textarea {
 background:#10291f!important;border:1px solid rgba(114,245,181,.2)!important;border-radius:10px!important;color:#effff7!important;
}
.stSlider [data-baseweb="slider"] div {color:#72f5b5;}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:14px;overflow:hidden;}
hr {border-color:rgba(117,255,190,.14);}
div[data-testid="stAlert"] {border-radius:14px;}
div[data-testid="stTabs"] button {color:#b9d8c9;}
div[data-testid="stTabs"] button[aria-selected="true"] {color:#72f5b5!important;}
#MainMenu,footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ------------------------------- DATABASE ------------------------------------
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS crops (
            id INTEGER PRIMARY KEY AUTOINCREMENT, crop TEXT NOT NULL,
            area REAL NOT NULL, plants INTEGER NOT NULL, soil TEXT NOT NULL,
            stage TEXT NOT NULL, latitude REAL, longitude REAL,
            created_at TEXT NOT NULL)""")
        # Migrate existing databases without deleting their records.
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(crops)").fetchall()}
        if "latitude" not in cols:
            conn.execute("ALTER TABLE crops ADD COLUMN latitude REAL")
        if "longitude" not in cols:
            conn.execute("ALTER TABLE crops ADD COLUMN longitude REAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS irrigation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, log_date TEXT NOT NULL,
            crop TEXT NOT NULL, litres REAL NOT NULL, source TEXT NOT NULL)""")
        conn.commit()

def load_crops():
    with get_conn() as conn:
        return pd.read_sql_query("SELECT * FROM crops ORDER BY id DESC", conn)

def load_logs():
    with get_conn() as conn:
        return pd.read_sql_query("SELECT * FROM irrigation_log ORDER BY log_date", conn)

def add_crop(crop, area, plants, soil, stage, latitude=None, longitude=None):
    with get_conn() as conn:
        conn.execute("""INSERT INTO crops(crop,area,plants,soil,stage,latitude,longitude,created_at)
        VALUES(?,?,?,?,?,?,?,?)""",
        (crop, area, plants, soil, stage, latitude, longitude, datetime.now().isoformat(timespec="seconds")))
        conn.commit()

def delete_crop(crop_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM crops WHERE id=?", (crop_id,))
        conn.commit()

def add_log(crop, litres, source="Saved irrigation estimate"):
    with get_conn() as conn:
        conn.execute("INSERT INTO irrigation_log(log_date,crop,litres,source) VALUES(?,?,?,?)",
                     (date.today().isoformat(), crop, float(litres), source))
        conn.commit()

init_db()

# ------------------------------- AGRONOMY ------------------------------------
CROP_DATA = {
    "Tomato": {"litres_m2": 3.0, "moisture_target": 55},
    "Spinach": {"litres_m2": 2.5, "moisture_target": 60},
    "Coriander": {"litres_m2": 2.0, "moisture_target": 55},
    "Lettuce": {"litres_m2": 2.5, "moisture_target": 60},
    "Chilli": {"litres_m2": 2.5, "moisture_target": 50},
    "Cucumber": {"litres_m2": 3.2, "moisture_target": 55},
    "Capsicum": {"litres_m2": 2.8, "moisture_target": 55},
    "Eggplant": {"litres_m2": 2.8, "moisture_target": 50},
}
STAGE_FACTOR = {"Seedling": .65, "Vegetative": 1.0, "Flowering/Fruiting": 1.15, "Mature": .85}
SOIL_FACTOR = {"Sandy": 1.15, "Loamy": 1.0, "Clay": .85, "Potting mix": 1.0}

def irrigation_advice(crop, area, moisture, temp, humidity, rainfall, stage, soil, water_available):
    base = CROP_DATA[crop]
    target = base["moisture_target"]
    weather_factor = float(np.clip(1 + (temp-25)*.012 - (humidity-55)*.003, .75, 1.25))
    rain_factor = .65 if rainfall >= 8 else (.85 if rainfall >= 3 else 1.0)
    litres = area * base["litres_m2"] * STAGE_FACTOR[stage] * SOIL_FACTOR[soil] * weather_factor * rain_factor
    litres = round(max(0, litres), 1)
    if moisture >= target + 8:
        status, reason, litres = "Not required", "Soil moisture is already above the illustrative crop target.", 0.0
    elif moisture >= target:
        status, reason, litres = "Monitor", "Moisture is near the target. Recheck before watering.", 0.0
    elif rainfall >= 8 and moisture >= target-10:
        status, reason, litres = "Monitor", "Rainfall may contribute water; verify soil moisture before irrigating.", 0.0
    elif not water_available:
        status, reason, litres = "Water unavailable", "Water availability is insufficient. Prioritise critical plants and inspect the system.", 0.0
    else:
        status, reason = "Irrigation required", "Moisture is below the illustrative target. A measured irrigation may be appropriate."
    emitters = max(1, int(round(area*4)))
    flow_lph = emitters*2.0
    duration = round(litres/flow_lph*60, 1) if litres else 0.0
    return {
        "status":status,"reason":reason,"litres":litres,"duration_min":duration,
        "target":target,"weather_factor":round(weather_factor,2),
        "assumptions":f"{emitters} notional emitters at 2 L/hour each; prototype coefficient {base['litres_m2']} L/m²/day.",
        "tips":[
            "Apply water close to the root zone rather than wetting the whole growing surface.",
            "Check drainage and avoid standing water in containers.",
            "Recheck moisture before repeating irrigation.",
            "Calibrate crop thresholds with local agricultural guidance and measured conditions."
        ]
    }

# ------------------------------- WEATHER -------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(lat, lon):
    if requests is None:
        return None
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {"latitude":lat,"longitude":lon,
                  "current":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                  "daily":"precipitation_probability_max,precipitation_sum",
                  "forecast_days":1,"timezone":"auto"}
        response = requests.get(url, params=params, timeout=8)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None

def get_secret(name, default=""):
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return os.getenv(name, default)

def ask_groq(question, context):
    key = get_secret("GROQ_API_KEY")
    model = get_secret("GROQ_MODEL", "openai/gpt-oss-20b")
    if not key:
        raise RuntimeError("Add GROQ_API_KEY to Streamlit Secrets to enable the AI copilot.")
    if Groq is None:
        raise RuntimeError("Groq package is missing. Install requirements.txt.")
    client = Groq(api_key=key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":(
                "You are AquaRoof AI, a cautious precision-agriculture assistant. "
                "Use supplied crop and environmental context. Clearly distinguish estimates from measured data. "
                "Do not claim certainty about disease or exact agronomic needs. "
                "Never claim to control pumps, valves, or hardware. Give practical, concise recommendations."
            )},
            {"role":"user","content":f"Farm context: {context}\n\nQuestion: {question}"}
        ], temperature=.35, max_tokens=850
    )
    return response.choices[0].message.content or "No response was returned."

# ------------------------------- CHART STYLE --------------------------------
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cfe9dc", family="DM Sans"),
    margin=dict(l=12,r=12,t=42,b=12),
    xaxis=dict(gridcolor="rgba(130,210,170,.10)", zerolinecolor="rgba(130,210,170,.10)"),
    yaxis=dict(gridcolor="rgba(130,210,170,.10)", zerolinecolor="rgba(130,210,170,.10)"),
    legend=dict(bgcolor="rgba(0,0,0,0)")
)

def glass_heading(kicker, title, subtitle=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div><h2 style="margin-top:0">{title}</h2>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)

def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.metric(label, value, delta)

# ------------------------------- NAVIGATION ---------------------------------
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 4px 18px 4px">
      <div style="font-size:2rem">🌿</div>
      <div style="font-family:Space Grotesk;font-size:1.42rem;font-weight:700;color:#effff7">AQUAROOF <span style="color:#72f5b5">AI</span></div>
      <div style="font-size:.67rem;letter-spacing:2px;color:#91bba6">AGRICULTURAL INTELLIGENCE</div>
    </div>""", unsafe_allow_html=True)
    page = st.radio("WORKSPACE", [
        "Command Center","Crop Intelligence","Irrigation Studio",
        "Field Explorer","Water Analytics","AI Copilot","System & Data"
    ], label_visibility="visible")
    st.divider()
    st.markdown('<span class="glow-dot"></span> **CORE ENGINE READY**', unsafe_allow_html=True)
    st.caption("PHASE 2 · SOFTWARE PROTOTYPE")
    st.caption("Sensor readings are simulated or manually entered unless connected.")
    st.markdown("---")
    st.caption("AQUAROOF AI · BUILD 2.0")

crops_df = load_crops()
logs_df = load_logs()
total_area = float(crops_df["area"].sum()) if not crops_df.empty else 0.0
crop_count = len(crops_df)
daily_need = sum(
    float(r.area)*CROP_DATA.get(r.crop,CROP_DATA["Tomato"])["litres_m2"]*STAGE_FACTOR.get(r.stage,1)
    for r in crops_df.itertuples()
) if not crops_df.empty else 0.0
weekly_usage = float(logs_df.tail(7)["litres"].sum()) if not logs_df.empty else 0.0
moisture_now = float(st.session_state.get("moisture",42))

# Global hero
st.markdown("""
<div class="hero">
 <div class="hero-kicker"><span class="glow-dot"></span> Intelligent water · healthier growing · measurable insight</div>
 <div class="hero-title">Grow beyond limits.</div>
 <div class="hero-sub">A unified command environment for crop intelligence, precision irrigation and water analytics.</div>
</div>
""", unsafe_allow_html=True)

# ------------------------------- COMMAND CENTER -----------------------------
if page == "Command Center":
    glass_heading("01 / OVERVIEW","Agricultural command center","Your growing environment at a glance. Values are estimates or manually entered unless otherwise indicated.")
    metric_row([
        ("REGISTERED AREA",f"{total_area:.1f} m²", "Growing footprint"),
        ("CROP PROFILES",str(crop_count),"Registered beds / containers"),
        ("EST. DAILY WATER",f"{daily_need:.1f} L","Before live sensor adjustment"),
        ("LOGGED · 7 DAYS",f"{weekly_usage:.1f} L","Saved estimate records"),
    ])
    st.write("")
    left,right = st.columns([1.55,1], gap="large")
    with left:
        st.markdown('<div class="glass">',unsafe_allow_html=True)
        st.markdown("#### ◈ Water intelligence / recent activity")
        if not logs_df.empty:
            d = logs_df.copy()
            d["log_date"] = pd.to_datetime(d["log_date"])
            daily = d.groupby("log_date",as_index=False)["litres"].sum()
            fig = px.area(daily,x="log_date",y="litres",markers=True,
                          labels={"log_date":"Date","litres":"Estimated litres"})
            fig.update_traces(line_color="#72f5b5",fillcolor="rgba(72,220,155,.13)",marker_color="#56dff5")
            fig.update_layout(**PLOT_LAYOUT,height=290)
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.info("Your water timeline will appear after you save irrigation estimates in Irrigation Studio.")
            demo = pd.DataFrame({"day":["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],"litres":[0,0,0,0,0,0,0]})
            fig = px.bar(demo,x="day",y="litres")
            fig.update_traces(marker_color="#287d61")
            fig.update_layout(**PLOT_LAYOUT,height=230)
            st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="glass">',unsafe_allow_html=True)
        st.markdown("#### ◈ Environment monitor")
        st.metric("Soil moisture",f"{moisture_now:.0f}%","Simulated / manual input")
        st.progress(min(1,max(0,moisture_now/100)))
        st.caption("Moisture is not being read from a physical sensor.")
        st.markdown("**System intelligence**")
        st.markdown('<span class="glow-dot"></span> Rule engine operational',unsafe_allow_html=True)
        st.markdown('<span class="glow-dot"></span> Local database available',unsafe_allow_html=True)
        st.markdown('<span style="color:#56dff5">●</span> Weather API available on request',unsafe_allow_html=True)
        st.markdown('</div>',unsafe_allow_html=True)
    st.markdown("### Your growing portfolio")
    if crops_df.empty:
        st.info("No crop profiles yet. Open Crop Intelligence to register your first growing bed.")
    else:
        display = crops_df[["crop","area","plants","soil","stage"]].rename(
            columns={"crop":"Crop","area":"Area (m²)","plants":"Plants","soil":"Growing medium","stage":"Growth stage"})
        st.dataframe(display,use_container_width=True,hide_index=True)
    st.caption("Prototype note: water demand is based on illustrative crop coefficients, not validated site-specific agronomy.")

# ------------------------------- CROP INTELLIGENCE --------------------------
elif page == "Crop Intelligence":
    glass_heading("02 / CULTIVATION","Crop intelligence","Register growing beds, growing media and optional geospatial coordinates.")
    with st.form("crop_form",clear_on_submit=True):
        a,b,c = st.columns(3)
        with a:
            crop = st.selectbox("Crop variety",list(CROP_DATA))
            area = st.number_input("Growing area (m²)",.1,500.0,1.0,.1)
        with b:
            plants = st.number_input("Number of plants",1,10000,4,1)
            soil = st.selectbox("Growing medium",list(SOIL_FACTOR))
        with c:
            stage = st.selectbox("Growth stage",list(STAGE_FACTOR))
            st.caption("Coordinates are optional; use decimal degrees.")
        with st.expander("Add field coordinates (optional)"):
            lat_col,lon_col = st.columns(2)
            latitude = lat_col.number_input("Latitude",value=0.0,format="%.6f",help="Leave both at 0 if unknown.")
            longitude = lon_col.number_input("Longitude",value=0.0,format="%.6f")
        submitted = st.form_submit_button("＋ Register crop profile",type="primary",use_container_width=True)
        if submitted:
            if (latitude == 0) != (longitude == 0):
                st.error("Enter both latitude and longitude, or leave both at zero.")
            elif latitude and not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                st.error("Coordinates are outside valid latitude/longitude ranges.")
            else:
                add_crop(crop,float(area),int(plants),soil,stage,
                         float(latitude) if latitude else None,float(longitude) if longitude else None)
                st.success(f"{crop} profile registered.")
                st.rerun()
    st.markdown("### Registered crop profiles")
    crops_df = load_crops()
    if crops_df.empty:
        st.info("Your crop registry is empty.")
    else:
        st.dataframe(crops_df[["id","crop","area","plants","soil","stage","created_at"]].rename(
            columns={"id":"ID","crop":"Crop","area":"Area (m²)","plants":"Plants","soil":"Soil","stage":"Stage","created_at":"Created"}
        ),use_container_width=True,hide_index=True)
        ids = crops_df["id"].astype(int).tolist()
        selected_id = st.selectbox("Select profile to remove",ids,
            format_func=lambda x:f"#{x} · {crops_df.loc[crops_df.id==x,'crop'].iloc[0]}")
        if st.button("Delete selected profile"):
            delete_crop(int(selected_id))
            st.success("Profile deleted.")
            st.rerun()

# ------------------------------- IRRIGATION STUDIO --------------------------
elif page == "Irrigation Studio":
    glass_heading("03 / DECISION ENGINE","Precision irrigation studio","Explore how soil and weather inputs influence the transparent irrigation estimate.")
    st.warning("Simulation mode: this page does not activate pumps, valves or physical irrigation hardware.")
    crops_df = load_crops()
    if crops_df.empty:
        st.info("Register a crop in Crop Intelligence before running an irrigation analysis.")
    else:
        selected = st.selectbox("Select crop bed",crops_df["id"].astype(int).tolist(),
            format_func=lambda x:f"{crops_df.loc[crops_df.id==x,'crop'].iloc[0]} · {crops_df.loc[crops_df.id==x,'area'].iloc[0]} m² · profile #{x}")
        row = crops_df.loc[crops_df.id==selected].iloc[0]
        st.markdown(f"**Selected profile:** {row['crop']} · {row['area']} m² · {row['plants']} plants · {row['soil']} soil")
        st.markdown("#### Environmental inputs")
        x1,x2,x3 = st.columns(3)
        with x1:
            moisture = st.slider("Soil moisture (%)",0,100,int(st.session_state.get("moisture",42)))
            temp = st.slider("Temperature (°C)",-5,50,30)
        with x2:
            humidity = st.slider("Relative humidity (%)",0,100,55)
            rainfall = st.number_input("Rainfall (mm)",0.0,100.0,0.0,.5)
        with x3:
            water_available = st.toggle("Water supply available",value=True)
            st.caption("Inputs are illustrative unless measured by calibrated instruments.")
        st.session_state["moisture"] = moisture
        if st.button("✦ Analyse irrigation demand",type="primary",use_container_width=True):
            result = irrigation_advice(row["crop"],float(row["area"]),moisture,temp,humidity,rainfall,
                                       row["stage"],row["soil"],water_available)
            st.session_state["last_result"] = result
            st.session_state["last_crop"] = str(row["crop"])
            st.session_state["last_inputs"] = {"moisture":moisture,"temperature":temp,"humidity":humidity,"rainfall":rainfall}
        result = st.session_state.get("last_result")
        if result:
            st.divider()
            status = result["status"]
            if status == "Irrigation required":
                st.success(f"**{status}** — {result['reason']}")
            elif status == "Water unavailable":
                st.error(f"**{status}** — {result['reason']}")
            else:
                st.info(f"**{status}** — {result['reason']}")
            metric_row([
                ("ESTIMATED WATER",f"{result['litres']:.1f} L","Illustrative daily volume"),
                ("ESTIMATED DURATION",f"{result['duration_min']:.1f} min","Notional emitter flow"),
                ("MOISTURE REFERENCE",f"{result['target']}%","Prototype crop threshold"),
            ])
            st.markdown("#### Decision factors")
            factor_df = pd.DataFrame({"Factor":["Soil moisture","Temperature","Humidity","Rainfall adjustment"],
                "Current value":[f"{moisture}%",f"{temp} °C",f"{humidity}%",f"{rainfall} mm"]})
            st.dataframe(factor_df,use_container_width=True,hide_index=True)
            st.markdown("#### Water-wise actions")
            for tip in result["tips"]:
                st.markdown(f"- {tip}")
            st.caption("Assumptions: "+result["assumptions"])
            if result["litres"] > 0 and st.button("Save estimate to water ledger"):
                add_log(str(row["crop"]),float(result["litres"]))
                st.success("Estimate saved. This is not confirmation of water physically delivered.")
                st.rerun()

# ------------------------------- FIELD EXPLORER ------------------------------
elif page == "Field Explorer":
    glass_heading("04 / SPATIAL INTELLIGENCE","Field explorer","Visualise registered crop beds with coordinates you supply.")
    crops_df = load_crops()
    if crops_df.empty:
        st.info("Register crop profiles first.")
    else:
        mapped = crops_df.dropna(subset=["latitude","longitude"]).copy()
        mapped = mapped[(mapped["latitude"] != 0) | (mapped["longitude"] != 0)]
        if mapped.empty:
            st.info("No crop profiles have coordinates yet. Add latitude and longitude in Crop Intelligence.")
            st.markdown("**How to add a location:** use decimal-degree coordinates from your phone map or GPS device.")
        else:
            st.map(mapped.rename(columns={"latitude":"lat","longitude":"lon"})[["lat","lon"]],color="#72f5b5",size=120)
            st.markdown("### Geospatial crop inventory")
            st.dataframe(mapped[["crop","area","plants","soil","stage","latitude","longitude"]].rename(
                columns={"crop":"Crop","area":"Area (m²)","plants":"Plants","soil":"Soil","stage":"Stage","latitude":"Latitude","longitude":"Longitude"}
            ),use_container_width=True,hide_index=True)
    st.markdown("### Local weather intelligence")
    default_lat = 33.6844
    default_lon = 73.0479
    wc1,wc2,wc3 = st.columns([1,1,1])
    with wc1: weather_lat = st.number_input("Weather latitude",value=default_lat,format="%.4f")
    with wc2: weather_lon = st.number_input("Weather longitude",value=default_lon,format="%.4f")
    with wc3:
        st.write("")
        st.write("")
        fetch_weather = st.button("Retrieve current weather",use_container_width=True)
    if fetch_weather:
        with st.spinner("Requesting weather data..."):
            weather = get_weather(weather_lat,weather_lon)
        if weather and "current" in weather:
            cur = weather["current"]
            metric_row([
                ("AIR TEMPERATURE",f"{cur.get('temperature_2m','—')} °C","Open-Meteo current data"),
                ("RELATIVE HUMIDITY",f"{cur.get('relative_humidity_2m','—')}%","Open-Meteo current data"),
                ("PRECIPITATION",f"{cur.get('precipitation','—')} mm","Current interval"),
            ])
            st.caption(f"Weather timestamp: {cur.get('time','not supplied')} · Wind: {cur.get('wind_speed_10m','—')} km/h")
            st.session_state["weather_snapshot"] = weather
        else:
            st.warning("Weather data could not be retrieved. Check your connection and coordinates.")
    if st.session_state.get("weather_snapshot"):
        st.caption("A previous weather response is available in this session. Weather is external data, not a physical garden sensor.")

# ------------------------------- WATER ANALYTICS -----------------------------
elif page == "Water Analytics":
    glass_heading("05 / PERFORMANCE","Water analytics & resource efficiency","Explore logged estimates, patterns and crop-level demand. No measured savings are claimed without a baseline.")
    logs_df = load_logs()
    if logs_df.empty:
        st.info("No irrigation estimates have been saved yet. Run an analysis in Irrigation Studio and save it to the ledger.")
    else:
        logs_df["log_date"] = pd.to_datetime(logs_df["log_date"])
        total = float(logs_df["litres"].sum())
        active_days = max(1,logs_df["log_date"].nunique())
        avg = total/active_days
        metric_row([
            ("TOTAL LOGGED",f"{total:.1f} L","Saved estimates"),
            ("AVG. ACTIVE DAY",f"{avg:.1f} L","Mean per date with records"),
            ("LEDGER ENTRIES",str(len(logs_df)),"Saved records"),
            ("CROP TYPES",str(logs_df["crop"].nunique()),"Represented in ledger"),
        ])
        daily = logs_df.groupby("log_date",as_index=False)["litres"].sum()
        left,right = st.columns([1.4,1])
        with left:
            st.markdown("#### Daily water profile")
            fig = px.bar(daily,x="log_date",y="litres",labels={"log_date":"Date","litres":"Estimated litres"})
            fig.update_traces(marker_color="#42c99a",marker_line_color="#72f5b5",marker_line_width=1)
            fig.update_layout(**PLOT_LAYOUT,height=320)
            st.plotly_chart(fig,use_container_width=True)
        with right:
            st.markdown("#### Crop distribution")
            by_crop = logs_df.groupby("crop",as_index=False)["litres"].sum()
            fig2 = px.pie(by_crop,names="crop",values="litres",hole=.66)
            fig2.update_traces(textposition="outside",textinfo="percent+label",
                               marker=dict(line=dict(color="#071711",width=3)))
            fig2.update_layout(**PLOT_LAYOUT,height=320,showlegend=False)
            st.plotly_chart(fig2,use_container_width=True)
        st.markdown("#### Records")
        shown = logs_df.rename(columns={"log_date":"Date","crop":"Crop","litres":"Estimated litres","source":"Record type"})
        st.dataframe(shown,use_container_width=True,hide_index=True)
        csv = logs_df.to_csv(index=False).encode("utf-8")
        st.download_button("↓ Download water ledger (CSV)",csv,"aquaroof_water_ledger.csv","text/csv")
        st.info("Water-saving percentages require a measured baseline and actual flow-meter readings. These records are saved recommendation estimates, not verified delivery.")

# ------------------------------- AI COPILOT ----------------------------------
elif page == "AI Copilot":
    glass_heading("06 / GENERATIVE INTELLIGENCE","AquaRoof AI copilot","Ask about irrigation strategy, crop care, soil conditions and interpretation of your data.")
    context = "No crop profiles registered."
    crops_df = load_crops()
    if not crops_df.empty:
        context = crops_df[["crop","area","soil","stage","plants"]].to_dict(orient="records").__str__()
    if st.session_state.get("last_result"):
        context += f"\nLast irrigation analysis: {st.session_state['last_result']}"
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    st.markdown('<div class="glass"><span class="glow-dot"></span> AI assistant available when GROQ_API_KEY is configured<br><span style="color:#9bb9ac;font-size:.85rem">Responses are educational guidance. Validate recommendations with local agronomic expertise.</span></div>',unsafe_allow_html=True)
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    question = st.chat_input("Ask AquaRoof: How can I reduce water stress in tomatoes?")
    if question:
        st.session_state.chat_history.append({"role":"user","content":question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                answer = ask_groq(question,context)
                st.markdown(answer)
            except Exception as exc:
                answer = f"AI service is unavailable: {exc}\n\nThe rule-based irrigation engine remains available in Irrigation Studio."
                st.warning(answer)
        st.session_state.chat_history.append({"role":"assistant","content":answer})
    if st.button("Clear copilot conversation"):
        st.session_state.chat_history = []
        st.rerun()

# ------------------------------- SYSTEM & DATA -------------------------------
elif page == "System & Data":
    glass_heading("07 / PLATFORM","System configuration & data integrity","Understand what is connected, what is estimated and how to extend the prototype safely.")
    col1,col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass">',unsafe_allow_html=True)
        st.markdown("#### Platform status")
        st.markdown('<span class="glow-dot"></span> SQLite database initialized',unsafe_allow_html=True)
        st.markdown('<span class="glow-dot"></span> Crop recommendation engine ready',unsafe_allow_html=True)
        st.markdown(f'<span style="color:{"#72f5b5" if get_secret("GROQ_API_KEY") else "#f5c66d"}">●</span> Groq API {"configured" if get_secret("GROQ_API_KEY") else "not configured"}',unsafe_allow_html=True)
        st.markdown(f"**Crop profiles:** {len(crops_df)}")
        st.markdown(f"**Water ledger records:** {len(logs_df)}")
        st.markdown('</div>',unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="glass">',unsafe_allow_html=True)
        st.markdown("#### Data boundaries")
        st.write("- No physical sensors are connected by default.")
        st.write("- No pump, valve or irrigation hardware is controlled.")
        st.write("- Weather comes from an external forecast API when requested.")
        st.write("- Crop coefficients and thresholds are illustrative.")
        st.write("- SQLite is local to this app instance.")
        st.markdown('</div>',unsafe_allow_html=True)
    st.markdown("### Future IoT payload contract")
    st.code("""{
  "device_id": "aquaroof-bed-01",
  "timestamp": "2026-12-19T10:30:00Z",
  "soil_moisture_pct": 42.5,
  "temperature_c": 29.0,
  "humidity_pct": 58.0,
  "flow_lpm": 0.0
}""",language="json")
    st.caption("A future ESP32 integration should use authenticated HTTPS or MQTT, validate device identity, units, timestamps and sensor calibration. Never expose API keys in source code.")
    st.markdown("### Local database")
    st.code(str(DB_PATH),language="text")
    st.download_button("↓ Export crop registry (CSV)",crops_df.to_csv(index=False).encode("utf-8"),
                       "aquaroof_crop_registry.csv","text/csv",disabled=crops_df.empty)

st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#789c8a;font-size:.76rem">'
    '<span>🌱 AQUAROOF AI · PRECISION AGRICULTURE</span>'
    '<span>SOFTWARE PROTOTYPE · ESTIMATES ARE NOT SENSOR MEASUREMENTS</span></div>',
    unsafe_allow_html=True
)
