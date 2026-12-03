import sys

# --- Windows "Application Control" safeguard -------------------------------------
# Some PCs block pyarrow's DLL files. pandas tries to use pyarrow whenever it is
# installed, so a blocked pyarrow crashes `import pandas`. This app does not need
# pyarrow, so if it cannot be loaded cleanly we tell Python to treat it as absent.
try:
    import pyarrow  # noqa: F401
    import pyarrow.compute  # noqa: F401
except Exception:
    for _name in [m for m in sys.modules if m == "pyarrow" or m.startswith("pyarrow.")]:
        del sys.modules[_name]
    sys.modules["pyarrow"] = None  # later `import pyarrow` raises ImportError, which pandas handles
# ----------------------------------------------------------------------------------

from pathlib import Path
import copy
import json

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from branca.colormap import linear
from shapely import make_valid, set_precision
from shapely.geometry import MultiPolygon, mapping, shape
from shapely.ops import unary_union

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Flood Risk Analytics",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent


def find_file(*names):
    """Find a project file beside app.py (allows the optional '(1)' suffix)."""
    for name in names:
        candidate = APP_DIR / name
        if candidate.exists():
            return candidate
    return None


MODEL_PATH = find_file("Final_RF_Flood_Model.joblib")
DATA_PATH = find_file("Flood_2017_23_Cleaned_V2.csv", "Flood_2017_23_Cleaned_V2(1).csv")
RANKING_PATH = find_file("Final_District_Risk_Ranking_2023.csv")
BOUNDARY_CSV_PATH = find_file("India_LGD_Districts_2024.csv")
BOUNDARY_CACHE_PATH = APP_DIR / "districts_simplified.geojson"

FEATURES = [
    "Rainfall_1day", "Rainfall_3day", "Rainfall_7day",
    "Soil_Moisture", "NDVI", "Elevation", "Slope", "Land_Use",
    "Distance_to_Persistent_Water", "Rainfall_14day",
    "Rainfall_30day", "Rainfall_Max1day_7d", "Wet_Days_7d",
    "Rain7_50km_Mean", "Rain7_50km_Max", "SM_7day_Mean",
    "SM_30day_Mean", "NDVI_Prior", "Rain7_Anomaly",
    "Rain30_Anomaly", "Rain7_Ratio", "Rain30_Ratio",
    "Rain_Prior7", "Rain7_vs_Nbr", "SM_Anomaly",
]

FEATURE_GROUPS = {
    "Rainfall": [
        "Rainfall_1day", "Rainfall_3day", "Rainfall_7day", "Rainfall_14day",
        "Rainfall_30day", "Rainfall_Max1day_7d", "Wet_Days_7d",
        "Rain7_50km_Mean", "Rain7_50km_Max", "Rain_Prior7",
    ],
    "Soil moisture & vegetation": [
        "Soil_Moisture", "SM_7day_Mean", "SM_30day_Mean", "SM_Anomaly",
        "NDVI", "NDVI_Prior",
    ],
    "Terrain & surface": [
        "Elevation", "Slope", "Land_Use", "Distance_to_Persistent_Water",
    ],
    "Anomalies & ratios": [
        "Rain7_Anomaly", "Rain30_Anomaly", "Rain7_Ratio", "Rain30_Ratio",
        "Rain7_vs_Nbr",
    ],
}

DECISION_THRESHOLD = 0.43
LOW_CUT, HIGH_CUT = 0.33, 0.66
RISK_COLORS = {"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"}


def risk_band(p: float) -> str:
    if p < LOW_CUT:
        return "Low"
    if p < HIGH_CUT:
        return "Medium"
    return "High"


# ---------------------------------------------------------
# Theme / styling
# ---------------------------------------------------------
CSS = """
<style>
.stApp {
    background:
        radial-gradient(700px 420px at 8% 4%, rgba(255,255,255,.65), transparent 65%),
        radial-gradient(900px 520px at 95% 0%, rgba(98,176,236,.38), transparent 62%),
        radial-gradient(500px 500px at 50% 105%, rgba(98,176,236,.30), transparent 70%),
        linear-gradient(180deg, #d3e9f9 0%, #e2f1fc 48%, #cde4f6 100%);
    background-attachment: fixed;
    color: #0b2a4a;
}
.stApp::after {
    content: ""; position: fixed; left: 0; right: 0; bottom: 0; height: 150px; z-index: 0; pointer-events: none;
    background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 200' preserveAspectRatio='none'><path fill='%236bb4e6' fill-opacity='.38' d='M0 90 C240 20 480 160 720 90 S1200 20 1440 90 V200 H0Z'/><path fill='%234a9ad9' fill-opacity='.32' d='M0 135 C240 65 480 195 720 135 S1200 75 1440 135 V200 H0Z'/></svg>") bottom / 100% 100% no-repeat;
}
[data-testid="stHeader"] {
    background: rgba(211,233,249,.88);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(26,100,176,.20);
}
.block-container { padding-top: 2.2rem; padding-bottom: 5rem; max-width: 1250px; position: relative; z-index: 1; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }


/* ---------- Navigation text colour ---------- */

[data-testid="stTopNav"] {
    background: #d3e9f9 !important;
}

[data-testid="stTopNav"] a,
[data-testid="stTopNav"] button,
[data-testid="stTopNav"] span,
[data-testid="stPageLink-NavLink"] {
    color: #0b2a4a !important;
    opacity: 1 !important;
}

[data-testid="stTopNav"] svg {
    color: #0b2a4a !important;
}

[data-testid="stTopNav"] [aria-current="page"] {
    background: #b8d9f1 !important;
    color: #064b80 !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
}

[data-testid="stTopNav"] a:hover,
[data-testid="stTopNav"] button:hover {
    background: #c1def3 !important;
    color: #064b80 !important;
}

/* ---------- Map view radio options ---------- */
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stRadio"] label span,
[data-testid="stRadio"] p {
    color: #0b2a4a !important;
    opacity: 1 !important;
    font-weight: 600 !important;}
[data-testid="stRadio"] > div {color: #0b2a4a !important;}
[data-testid="stRadio"] input {accent-color: #0876bd !important;}

/* ---------- hero ---------- */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(115deg, #155fab 0%, #2a86d4 52%, #5fb4ec 100%);
    color: #fff; border-radius: 24px; padding: 30px 36px; margin-bottom: 22px;
    border: 1px solid rgba(255,255,255,.45);
    box-shadow: 0 16px 36px rgba(21,95,171,.28);
}
.hero.tall { padding: 50px 40px 56px 40px; }
.hero.tall h1 { font-size: 3rem; }
.hero svg { position: absolute; pointer-events: none; }
.hero svg.waves { left: 0; right: 0; bottom: 0; width: 100%; height: 62%; }
.hero svg.sky { right: 18px; top: 6px; height: 86%; width: 42%; }
.hero .eyebrow, .hero h1, .hero p { position: relative; z-index: 1; }
.hero .eyebrow { letter-spacing: .14em; text-transform: uppercase; font-size: .74rem; opacity: .9; font-weight: 700; }
.hero h1 { color: #fff !important; font-size: 2.1rem; margin: 6px 0 6px 0; padding: 0; font-weight: 800; line-height: 1.15; text-shadow: 0 2px 10px rgba(11,42,74,.25); }
.hero p { margin: 0; max-width: 640px; opacity: .96; font-size: 1.02rem; }

/* ---------- cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(238,247,254,.90);
    border: 1px solid rgba(26,100,176,.20) !important;
    border-radius: 18px !important;
    box-shadow: 0 8px 22px rgba(26,100,176,.12);
}
.section-title { font-size: 1.05rem; font-weight: 800; color: #0a5a9c; margin: 0 0 4px 0; }
.muted { color: #4d6f8e; font-size: .88rem; }

.prob-label { font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #4d6f8e; }
.prob-value { font-size: 3.4rem; font-weight: 800; line-height: 1.05; color: #0b2a4a; }
.badge { display: inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 700; font-size: .95rem; color: #fff; margin-right: 8px; box-shadow: 0 3px 8px rgba(11,42,74,.18); }
.gauge { margin: 16px 0 4px 0; position: relative; }
.gauge-track {
    height: 14px; border-radius: 999px; position: relative;
    background: linear-gradient(90deg, #22c55e 0%, #84cc16 22%, #facc15 38%, #f59e0b 55%, #ef4444 78%, #b91c1c 100%);
}
.gauge-marker { position: absolute; top: -6px; width: 6px; height: 26px; border-radius: 4px; background: #0b2a4a; transform: translateX(-3px); box-shadow: 0 0 0 3px #eaf5fc; }
.gauge-thr { position: absolute; top: -4px; width: 0; height: 22px; border-left: 2px dashed #0b2a4a; opacity: .55; }
.gauge-labels { display: flex; justify-content: space-between; font-size: .75rem; color: #4d6f8e; margin-top: 8px; }
.pill-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px; }
.info-pill { background: rgba(26,100,176,.09); border: 1px solid rgba(26,100,176,.18); border-radius: 12px; padding: 8px 14px; font-size: .85rem; color: #12385c; }
.info-pill b { color: #0a5a9c; }
.place-pill { display: inline-block; background: rgba(26,100,176,.12); border: 1px solid rgba(26,100,176,.35); color: #0b2a4a; border-radius: 999px; padding: 5px 14px; font-size: .88rem; margin: 2px 0 10px 0; }

/* ---------- KPI tiles ---------- */
.kpi {
    background: linear-gradient(145deg, #f4faff, #dcecf8);
    border: 1px solid rgba(26,100,176,.22); border-radius: 16px; padding: 16px 18px;
    box-shadow: 0 6px 16px rgba(26,100,176,.12); height: 100%; position: relative; overflow: hidden;
}
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: linear-gradient(180deg, #2a86d4, #5fb4ec); }
.kpi .k-label { font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; color: #4d6f8e; font-weight: 700; }
.kpi .k-value { font-size: 1.55rem; font-weight: 800; color: #0b2a4a; margin-top: 4px; line-height: 1.15; }
.kpi .k-sub { font-size: .8rem; color: #4d6f8e; margin-top: 2px; }

.stack { display: flex; height: 16px; border-radius: 999px; overflow: hidden; background: #c3dcee; margin: 8px 0 6px 0; }
.stack div { height: 100%; }
.legend { display: flex; gap: 14px; font-size: .78rem; color: #36597a; flex-wrap: wrap; }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; background: var(--c); }


/* ---------- Dropdown styling ---------- */

div[data-baseweb="select"] > div {
    background-color: #EAF4FB !important;
    border: 1px solid #B7D8E8 !important;
    border-radius: 12px !important;
    color: #174A70 !important;
    box-shadow: none !important;
}

/* Selected dropdown text */
div[data-baseweb="select"] span {
    color: #174A70 !important;
}

/* Dropdown arrow */
div[data-baseweb="select"] svg {
    fill: #174A70 !important;
    color: #174A70 !important;
}

/* Dropdown menu */
div[data-baseweb="popover"] {
    background-color: #F4F9FD !important;
}

/* Dropdown options */
div[role="option"] {
    background-color: #F4F9FD !important;
    color: #174A70 !important;
}

/* Hover effect */
div[role="option"]:hover {
    background-color: #D5EAF5 !important;
}

/* Selected option */
div[aria-selected="true"] {
    background-color: #D5EAF5 !important;
    color: #174A70 !important;
}

/* ---------- Expander styling ---------- */

[data-testid="stExpander"] {
    border-radius: 14px !important;
    border: 1px solid rgba(26,100,176,.25) !important;
    background: #eef7fe !important;
}

/* Expander heading background */
[data-testid="stExpander"] details summary {
    background-color: #c5e0f3 !important;
    color: #0b2a4a !important;
    border-radius: 12px !important;
}

/* Expander heading text */
[data-testid="stExpander"] details summary p,
[data-testid="stExpander"] details summary span,
[data-testid="stExpander"] details summary div {
    color: #0b2a4a !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Expander arrow icon */
[data-testid="stExpander"] details summary svg {
    color: #0b2a4a !important;
    fill: #0b2a4a !important;
}

/* Hover effect */
[data-testid="stExpander"] details summary:hover {
    background-color: #b5d8ef !important;
}

iframe { border-radius: 14px; }
.footer { text-align: center; color: #36597a; font-size: .8rem; margin-top: 26px; position: relative; z-index: 1; }


/* ---------- Feature group tab styling ---------- */
/* All feature group tab buttons */
[data-testid="stTabs"] button[data-baseweb="tab"],
[data-testid="stTabs"] button[role="tab"],
[data-baseweb="tab-list"] button {
    color: #12385c !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #12385c !important;
    background-color: transparent !important;
    font-weight: 700 !important;
}

/* Force all nested tab text to be visible */
[data-testid="stTabs"] button[data-baseweb="tab"] *,
[data-testid="stTabs"] button[role="tab"] *,
[data-baseweb="tab-list"] button * {
    color: #12385c !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #12385c !important;
    visibility: visible !important;
}

/* Selected feature group */
[data-testid="stTabs"] button[aria-selected="true"],
[data-baseweb="tab-list"] button[aria-selected="true"] {
    background-color: #c5e0f3 !important;
    color: #064b80 !important;
    border-bottom: 3px solid #168ac5 !important;
}

/* Selected tab text */
[data-testid="stTabs"] button[aria-selected="true"] *,
[data-baseweb="tab-list"] button[aria-selected="true"] * {
    color: #064b80 !important;
    -webkit-text-fill-color: #064b80 !important;
    opacity: 1 !important;
}

/* Hover */
[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
[data-baseweb="tab-list"] button:hover {
    background-color: #dcecf8 !important;
    color: #064b80 !important;
}
/* ---------- Feature group tabs: force readable labels (all Streamlit versions) ---------- */
div[data-testid="stTabs"] [data-baseweb="tab-list"],
div[data-testid="stTabs"] [role="tablist"] {
    background: transparent !important;
}
div[data-testid="stTabs"] [data-baseweb="tab"],
div[data-testid="stTabs"] [role="tab"],
div[data-testid="stTabs"] [data-testid="stTab"],
div[data-testid="stTabs"] [data-baseweb="tab"] p,
div[data-testid="stTabs"] [data-baseweb="tab"] span,
div[data-testid="stTabs"] [data-baseweb="tab"] div,
div[data-testid="stTabs"] [role="tab"] p,
div[data-testid="stTabs"] [role="tab"] span,
div[data-testid="stTabs"] [role="tab"] div,
div[data-testid="stTabs"] [data-testid="stTab"] p,
div[data-testid="stTabs"] [data-testid="stTab"] span,
div[data-testid="stTabs"] [data-testid="stMarkdownContainer"] p {
    color: #12385c !important;
    -webkit-text-fill-color: #12385c !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
div[data-testid="stTabs"] [aria-selected="true"],
div[data-testid="stTabs"] [aria-selected="true"] p,
div[data-testid="stTabs"] [aria-selected="true"] span,
div[data-testid="stTabs"] [aria-selected="true"] div {
    color: #064b80 !important;
    -webkit-text-fill-color: #064b80 !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: #168ac5 !important; }
div[data-testid="stTabs"] [data-baseweb="tab-border"] { background-color: rgba(26,100,176,.25) !important; }

/* ---------- tables ---------- */
.tbl-wrap { overflow: auto; border-radius: 12px; border: 1px solid rgba(26,100,176,.20); }
.tbl { width: 100%; border-collapse: collapse; font-size: .9rem; }
.tbl th { position: sticky; top: 0; background: #bcd9ee; color: #0a5a9c; text-align: left; padding: 9px 12px; font-weight: 800; }
.tbl td { padding: 8px 12px; border-top: 1px solid #cfe3f1; color: #12385c; background: #f4faff; }
.tbl tr:hover td { background: #e3f0fa; }
.tbar { position: relative; background: #d3e6f3; border-radius: 6px; height: 22px; min-width: 120px; }
.tbar-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; background: linear-gradient(90deg,#fde68a,#f97316,#b91c1c); opacity: .85; }
.tbar span { position: relative; padding-left: 8px; line-height: 22px; font-weight: 700; color: #0b2a4a; }

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html_table(df, bar_col=None, formats=None, max_height=None):
    """Render a DataFrame as a styled HTML table (no pyarrow / st.dataframe needed)."""
    import html as _html
    formats = formats or {}
    head = "".join(f"<th>{_html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            txt = formats[c](v) if c in formats else _html.escape(str(v))
            if c == bar_col:
                w = max(0.0, min(float(v), 1.0)) * 100
                txt = (f'<div class="tbar"><div class="tbar-fill" style="width:{w:.0f}%"></div>'
                       f'<span>{txt}</span></div>')
            cells.append(f"<td>{txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    return (f'<div class="tbl-wrap"{style}><table class="tbl"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


HERO_SVG = """
<svg class="waves" viewBox="0 0 1000 120" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M0 40 C120 10 240 70 360 40 S600 10 720 40 S900 64 1000 36 V120 H0Z" fill="#ffffff" fill-opacity=".16"/>
  <path d="M0 66 C140 38 260 92 400 66 S640 40 780 66 S940 80 1000 62 V120 H0Z" fill="#ffffff" fill-opacity=".24"/>
  <path d="M0 94 C150 76 290 112 450 94 S700 78 840 96 S950 104 1000 92 V120 H0Z" fill="#ffffff" fill-opacity=".38"/>
</svg>
<svg class="sky" viewBox="0 0 300 170" preserveAspectRatio="xMaxYMid meet" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <g fill="#ffffff">
    <g opacity=".95"><circle cx="190" cy="56" r="28"/><circle cx="228" cy="40" r="36"/><circle cx="268" cy="58" r="26"/><rect x="164" y="58" width="130" height="28" rx="14"/></g>
    <g opacity=".5"><circle cx="62" cy="42" r="17"/><circle cx="86" cy="34" r="22"/><circle cx="110" cy="46" r="16"/><rect x="45" y="44" width="82" height="17" rx="8"/></g>
  </g>
  <g stroke="#d6efff" stroke-width="3" stroke-linecap="round" opacity=".9">
    <path d="M180 98l-6 16M202 102l-6 16M224 98l-6 16M246 102l-6 16M268 98l-6 16"/>
    <path d="M190 128l-6 16M212 132l-6 16M234 128l-6 16M256 132l-6 16" opacity=".65"/>
    <path d="M70 74l-5 12M88 78l-5 12M106 74l-5 12" opacity=".55"/>
  </g>
</svg>"""


def hero(eyebrow: str, title: str, text: str, tall: bool = False):
    cls = "hero tall" if tall else "hero"
    st.markdown(
        f"""<div class="{cls}">{HERO_SVG}<div class="eyebrow">{eyebrow}</div>
        <h1>{title}</h1><p>{text}</p></div>""",
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi"><div class="k-label">{label}</div>'
        f'<div class="k-value">{value}</div><div class="k-sub">{sub}</div></div>'
    )


# ---------------------------------------------------------
# Cached loading
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading Random Forest model...")
def load_model(path, modified_time):
    bundle = joblib.load(path)
    pipeline = bundle["pipeline"]
    features = bundle.get("features", FEATURES)
    threshold = float(bundle.get("threshold", DECISION_THRESHOLD))
    return pipeline, features, threshold


@st.cache_data(show_spinner="Loading prediction records...")
def load_prediction_data(path, modified_time):
    frame = pd.read_csv(path, low_memory=False)
    required = set(FEATURES + ["LGD", "District", "date", "Year", "latitude", "longitude"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Prediction CSV is missing required columns: {missing}")

    frame["LGD"] = pd.to_numeric(frame["LGD"], errors="coerce")
    frame["Year"] = pd.to_numeric(frame["Year"], errors="coerce")
    frame["date"] = frame["date"].astype(str)
    frame = frame.dropna(subset=["LGD", "District", "latitude", "longitude"])
    frame["LGD"] = frame["LGD"].astype(int)
    return frame.reset_index(drop=True)


@st.cache_data(show_spinner="Loading district risk information...")
def load_ranking(path, modified_time):
    frame = pd.read_csv(path)
    required = [
        "LGD", "Official_District", "State", "Total_Records",
        "Average_Flood_Probability", "High_Risk_Percentage", "Percentage_Rank",
    ]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"District ranking CSV is missing columns: {missing}")
    frame["LGD"] = pd.to_numeric(frame["LGD"], errors="coerce")
    frame = frame.dropna(subset=["LGD"])
    frame["LGD"] = frame["LGD"].astype(int)
    return frame


def _polygonal(geom):
    """Return only the Polygon/MultiPolygon parts of a geometry (or None).

    Some district boundaries are GeometryCollections (polygons mixed with
    stray lines/points). Those have no 'coordinates' key and crash folium's
    bounds calculation, so only the polygon parts are kept.
    """
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    parts = []
    stack = [geom]
    while stack:
        g = stack.pop()
        if g.is_empty:
            continue
        if g.geom_type == "Polygon":
            parts.append(g)
        elif g.geom_type == "MultiPolygon":
            parts.extend(g.geoms)
        elif g.geom_type == "GeometryCollection":
            stack.extend(g.geoms)
    if not parts:
        return None
    merged = unary_union(parts)
    return merged if not merged.is_empty else None


def _build_geojson_from_csv(csv_path):
    frame = pd.read_csv(csv_path, usecols=["dist_lgd", "dtname", "stname", ".geo"], low_memory=False)
    frame["dist_lgd"] = pd.to_numeric(frame["dist_lgd"], errors="coerce")
    frame = frame.dropna(subset=["dist_lgd", ".geo"])
    frame["dist_lgd"] = frame["dist_lgd"].astype(int)
    frame = frame[frame["dist_lgd"] != 0].drop_duplicates("dist_lgd")

    features = []
    for lgd, name, state, raw in zip(frame["dist_lgd"], frame["dtname"], frame["stname"], frame[".geo"]):
        try:
            geom = _polygonal(shape(json.loads(raw)))
            if geom is None:
                continue
            geom = _polygonal(geom.simplify(0.005, preserve_topology=True))
            if geom is None:
                continue
            geom = _polygonal(set_precision(geom, 0.0001))
            if geom is None:
                continue
            features.append({
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": {"lgd": int(lgd), "district": str(name), "state": str(state)},
            })
        except Exception:
            continue
    return {"type": "FeatureCollection", "features": features}


@st.cache_data(show_spinner="Preparing district boundaries (first run only)...")
def load_boundaries(cache_path, cache_mtime, csv_path, csv_mtime):
    """Load simplified district boundaries, building the small cache file once."""
    cache = Path(cache_path)
    if cache.exists():
        with open(cache, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        if not csv_path:
            raise FileNotFoundError(
                "Neither districts_simplified.geojson nor India_LGD_Districts_2024.csv was found."
            )
        data = _build_geojson_from_csv(csv_path)
        try:
            with open(cache, "w", encoding="utf-8") as fh:
                json.dump(data, fh, separators=(",", ":"))
        except OSError:
            pass  # read-only folder: just use the in-memory copy

    # Safety net: drop anything that is not a clean polygon.
    clean = []
    for feat in data["features"]:
        geom = feat.get("geometry") or {}
        if geom.get("type") in ("Polygon", "MultiPolygon") and geom.get("coordinates"):
            clean.append(feat)
    for feat in clean:
        feat["properties"]["state"] = str(feat["properties"]["state"]).title()
    data["features"] = clean
    return data


@st.cache_data(show_spinner=False)
def feature_bounds(cache_key, _geojson):
    out = {}
    for feat in _geojson["features"]:
        minx, miny, maxx, maxy = shape(feat["geometry"]).bounds
        out[int(feat["properties"]["lgd"])] = [[miny, minx], [maxy, maxx]]
    return out


TOOLTIP_STYLE = "background-color:#f4faff;color:#0b2a4a;border:1px solid #7fb2dc;border-radius:8px;padding:6px 10px;font-size:13px;box-shadow:0 4px 14px rgba(26,100,176,.25);"

MAP_CSS = """
<style>
html, body { background: #cfe6f5; }
.leaflet-container, .folium-map { background: #cfe6f5 !important; font-family: inherit; }
.leaflet-control-zoom a { background: #f4faff; color: #0b2a4a; border-color: #9fc1da; }
.leaflet-control-attribution { background: rgba(244,250,255,.8) !important; color: #4d6f8e !important; }
.leaflet-control-attribution a { color: #36597a !important; }
.leaflet-control-scale-line { background: rgba(244,250,255,.85); color: #0b2a4a; border-color: #4d6f8e; }
.leaflet-tooltip, .foliumtooltip { background: #f4faff !important; color: #0b2a4a !important; border: 1px solid #7fb2dc !important; opacity: 1 !important; }
.leaflet-tooltip table, .leaflet-tooltip th, .leaflet-tooltip td, .foliumtooltip * { color: #0b2a4a !important; background: transparent !important; }
.leaflet-tooltip-left::before, .leaflet-tooltip-right::before, .leaflet-tooltip-top::before, .leaflet-tooltip-bottom::before { display: none; }
.leaflet-popup-content-wrapper, .leaflet-popup-tip { background: #f4faff; color: #0b2a4a; }
.st-label { pointer-events: none; text-align: center; font: 700 10.5px/1.1 sans-serif; letter-spacing: .06em;
  text-transform: uppercase; color: #0b2a4a; text-shadow: 0 0 3px #eaf5fc, 0 0 3px #eaf5fc, 0 0 6px #eaf5fc; white-space: nowrap; }
svg text, .caption { fill: #0b2a4a !important; }
.tick line, .axis path, .axis line { stroke: #4d6f8e !important; }
</style>
"""


def themed_map(**kwargs):
    """Tile-free light-blue map: districts and states are drawn from our own boundaries
    (no external basemap, so there is no API-key watermark)."""
    m = folium.Map(tiles=None, zoom_snap=0.25, **kwargs)
    m.get_root().header.add_child(folium.Element(MAP_CSS))
    return m


@st.cache_data(show_spinner=False)
def load_states(cache_key, _geojson):
    """Dissolve districts into state outlines + a label point per state."""
    groups = {}
    for feat in _geojson["features"]:
        groups.setdefault(feat["properties"]["state"], []).append(shape(feat["geometry"]))
    features, labels = [], []
    for name, geoms in groups.items():
        merged = unary_union([g.buffer(0.002) for g in geoms]).simplify(0.01, preserve_topology=True)
        if merged.is_empty:
            continue
        features.append({"type": "Feature", "geometry": mapping(merged), "properties": {"state": name}})
        pt = max(geoms, key=lambda g: g.area).representative_point() if len(geoms) < 400 else merged.representative_point()
        labels.append((name, pt.y, pt.x))
    return {"type": "FeatureCollection", "features": features}, labels


def add_state_layers(m, states_geo, labels):
    folium.GeoJson(
        states_geo, name="State boundaries", interactive=False,
        style_function=lambda _f: {"fill": False, "color": "#3f7fb5", "weight": 1.4, "opacity": 0.9},
    ).add_to(m)
    for name, lat, lon in labels:
        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(html=f'<div class="st-label">{name}</div>', icon_size=(120, 14), icon_anchor=(60, 7)),
            interactive=False,
        ).add_to(m)


def get_bounds(geojson):
    key = f"{BOUNDARY_CACHE_PATH.stat().st_mtime if BOUNDARY_CACHE_PATH.exists() else 'csv'}-{len(geojson['features'])}"
    return feature_bounds(key, geojson)


def get_states(geojson):
    key = f"{BOUNDARY_CACHE_PATH.stat().st_mtime if BOUNDARY_CACHE_PATH.exists() else 'csv'}-{len(geojson['features'])}"
    return load_states(key, geojson)


INDIA_BOUNDS = [[6.0, 68.0], [37.0, 97.5]]


def show_folium(m, height):
    components.html(m.get_root().render(), height=height, scrolling=False)


# ---------------------------------------------------------
# Startup checks
# ---------------------------------------------------------
def check_files():
    missing = []
    for label, path in [
        ("Final_RF_Flood_Model.joblib", MODEL_PATH),
        ("Flood_2017_23_Cleaned_V2.csv", DATA_PATH),
        ("Final_District_Risk_Ranking_2023.csv", RANKING_PATH),
    ]:
        if path is None:
            missing.append(label)
    if BOUNDARY_CSV_PATH is None and not BOUNDARY_CACHE_PATH.exists():
        missing.append("India_LGD_Districts_2024.csv (or districts_simplified.geojson)")
    if missing:
        st.error(
            "The following project files are missing. Place them in the same "
            "folder as app.py:\n\n- " + "\n- ".join(missing)
        )
        st.stop()


check_files()

try:
    model, model_features, threshold = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    prediction_df = load_prediction_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(
        "The model or prediction data could not be loaded. Check that the files "
        "are in the app folder and that scikit-learn 1.6.1 is installed.\n\n"
        f"Technical detail: {exc}"
    )
    st.stop()

missing_features = sorted(set(model_features) - set(prediction_df.columns))
if missing_features:
    st.error(f"The prediction CSV is missing model features: {missing_features}")
    st.stop()


def get_boundaries():
    cache_m = BOUNDARY_CACHE_PATH.stat().st_mtime if BOUNDARY_CACHE_PATH.exists() else 0
    csv_m = BOUNDARY_CSV_PATH.stat().st_mtime if BOUNDARY_CSV_PATH else 0
    return load_boundaries(
        str(BOUNDARY_CACHE_PATH), cache_m,
        str(BOUNDARY_CSV_PATH) if BOUNDARY_CSV_PATH else "", csv_m,
    )


# ---------------------------------------------------------
# Page 1: Predict flood risk
# ---------------------------------------------------------
def predict_page():
    hero(
        "Random Forest flood model",
        "Predict Flood Risk",
        "Pick a district and one of its recorded sample dates. The 25 environmental "
        "features are loaded automatically and scored by the saved Random Forest pipeline.",
    )

    try:
        boundaries = get_boundaries()
    except Exception:
        boundaries = {"features": []}
    geo_by_lgd = {int(f["properties"]["lgd"]): f for f in boundaries["features"]}
    state_by_lgd = {k: v["properties"]["state"].title() for k, v in geo_by_lgd.items()}

    district_table = (
        prediction_df[["LGD", "District"]].drop_duplicates().sort_values(["District", "LGD"])
    )
    district_options = district_table["LGD"].astype(int).tolist()
    district_names = dict(zip(district_table["LGD"].astype(int), district_table["District"]))

    def district_label(v):
        state = state_by_lgd.get(v)
        return f"{district_names[v]}, {state}" if state else f"{district_names[v]} (LGD {v})"

    with st.container(border=True):
        st.markdown('<div class="section-title">1 · Choose a sample location</div>', unsafe_allow_html=True)
        s1, s2, s3 = st.columns([2, 2, 1.3])
        selected_lgd = s1.selectbox("District", options=district_options, format_func=district_label)

        district_samples = prediction_df[prediction_df["LGD"] == selected_lgd].sort_values(
            ["date", "Year"], ascending=False
        )
        sample_indices = district_samples.index.tolist()
        selected_index = s2.selectbox(
            f"Sample date ({len(sample_indices)} available)",
            options=sample_indices,
            format_func=lambda idx: prediction_df.loc[idx, "date"],
        )
        map_view = s3.radio("Map view", ["State", "District", "All India"], key="p1_view")

    sample = prediction_df.loc[[selected_index]]
    model_input = sample[model_features].copy()

    try:
        probabilities = model.predict_proba(model_input)[0]
        flood_probability = float(probabilities[list(model.classes_).index(1)])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    prediction = "Flood" if flood_probability >= threshold else "Non-Flood"
    risk_category = risk_band(flood_probability)
    location = sample.iloc[0]
    latitude, longitude = float(location["latitude"]), float(location["longitude"])

    left, right = st.columns([1, 1.15], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">2 · Prediction result</div>', unsafe_allow_html=True)
            pred_color = "#dc2626" if prediction == "Flood" else "#0a6fb8"
            st.markdown(
                f"""
                <div class="prob-label">Estimated flood probability</div>
                <div class="prob-value">{flood_probability:.1%}</div>
                <div style="margin-top:10px">
                  <span class="badge" style="background:{RISK_COLORS[risk_category]}">{risk_category} risk</span>
                  <span class="badge" style="background:{pred_color}">{prediction}</span>
                </div>
                <div class="gauge">
                  <div class="gauge-track">
                    <div class="gauge-thr" style="left:{threshold*100:.1f}%"></div>
                    <div class="gauge-marker" style="left:{min(flood_probability,1)*100:.1f}%"></div>
                  </div>
                  <div class="gauge-labels"><span>0%</span><span>Decision threshold {threshold:.0%} (dashed)</span><span>100%</span></div>
                </div>
                <div class="pill-row">
                  <div class="info-pill"><b>District</b> · {location['District']}</div>
                  <div class="info-pill"><b>Date</b> · {location['date']}</div>
                  <div class="info-pill"><b>LGD</b> · {int(location['LGD'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if "Flood" in sample.columns and pd.notna(location.get("Flood")):
                observed = "Flood recorded" if int(location["Flood"]) == 1 else "No flood recorded"
                st.caption(f"Recorded observation for this sample in the dataset: **{observed}**.")
            st.caption(
                f"Flood is predicted when the model score is at or above {threshold:.2f}. "
                f"Risk bands: Low < {LOW_CUT:.2f} · Medium {LOW_CUT:.2f}–{HIGH_CUT:.2f} · High ≥ {HIGH_CUT:.2f}."
            )

    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Sample location</div>', unsafe_allow_html=True)
            feat = geo_by_lgd.get(int(selected_lgd))
            state_name = state_by_lgd.get(int(selected_lgd), "")
            if state_name:
                st.markdown(
                    f'<span class="place-pill">📍 {location["District"]} district · {state_name}</span>',
                    unsafe_allow_html=True,
                )
            states_geo, state_labels = {"features": []}, []
            m = themed_map(location=[22.5, 80.0], zoom_start=4, control_scale=True)
            if boundaries["features"]:
                folium.GeoJson(
                    boundaries, name="Districts",
                    style_function=lambda _f: {"fillColor": "#d9e8f3", "color": "#9fc1da", "weight": 0.5, "fillOpacity": 0.95},
                    highlight_function=lambda _f: {"fillColor": "#c3dcee", "weight": 1},
                    tooltip=folium.GeoJsonTooltip(fields=["district", "state"], aliases=["District:", "State:"], sticky=False, style=TOOLTIP_STYLE),
                ).add_to(m)
                states_geo, state_labels = get_states(boundaries)
                add_state_layers(m, states_geo, state_labels)
            if feat is not None:
                folium.GeoJson(
                    {"type": "FeatureCollection", "features": [feat]},
                    style_function=lambda _f: {
                        "fillColor": RISK_COLORS[risk_category], "color": "#0b2a4a",
                        "weight": 2.5, "fillOpacity": 0.65,
                    },
                    interactive=False,
                ).add_to(m)
            marker_color = "#dc2626" if prediction == "Flood" else "#0a6fb8"
            folium.CircleMarker(
                [latitude, longitude],
                radius=8, color="#ffffff", weight=2.5, fill=True,
                fill_color=marker_color, fill_opacity=1,
                tooltip=f"{location['District']} | {location['date']}",
                popup=folium.Popup(
                    f"<b>{location['District']}</b><br>Date: {location['date']}<br>"
                    f"Flood probability: {flood_probability:.1%}<br>Risk: {risk_category}",
                    max_width=240,
                ),
            ).add_to(m)
            bounds_p1 = get_bounds(boundaries) if boundaries["features"] else {}
            view_bounds = None
            if map_view == "District":
                view_bounds = bounds_p1.get(int(selected_lgd))
                max_zoom = 9
            elif map_view == "State" and state_name:
                state_feat = next((f for f in states_geo["features"] if f["properties"]["state"] == state_name), None)
                if state_feat is not None:
                    minx, miny, maxx, maxy = shape(state_feat["geometry"]).bounds
                    view_bounds = [[miny, minx], [maxy, maxx]]
                max_zoom = 8
            if view_bounds is not None:
                m.fit_bounds(view_bounds, padding=(30, 30), max_zoom=max_zoom)
            elif map_view != "All India":
                m.location, m.options["zoom"] = [latitude, longitude], 8
            else:
                m.fit_bounds(INDIA_BOUNDS)
            show_folium(m, 500)
            st.caption(f"Coordinates: {latitude:.4f}°N, {longitude:.4f}°E")

    with st.expander("View the 25 input features used for this prediction"):
        tabs = st.tabs(list(FEATURE_GROUPS.keys()))
        for tab, (_group, cols) in zip(tabs, FEATURE_GROUPS.items()):
            with tab:
                cols = [c for c in cols if c in model_input.columns]
                view = pd.DataFrame(
                    {"Feature": cols, "Value": [float(model_input.iloc[0][c]) for c in cols]}
                )
                st.markdown(html_table(view, formats={"Value": lambda v: f"{v:,.4g}" if abs(v) < 1e5 else f"{v:,.0f}"}), unsafe_allow_html=True)

    st.info(
        "The probability is the model's estimated score, not a calibrated probability or an "
        "official flood warning. Low / Medium / High are descriptive bands only.",
        icon="ℹ️",
    )


# ---------------------------------------------------------
# Page 2: 2023 district-level map
# ---------------------------------------------------------
def map_page():
    hero(
        "2023 district ranking",
        "Flood Risk Map",
        "Average predicted flood probability for the districts retained in the 2023 "
        "district-level ranking. Choose a district to zoom in and see its details.",
    )

    try:
        ranking_df = load_ranking(str(RANKING_PATH), RANKING_PATH.stat().st_mtime)
        geojson = get_boundaries()
    except Exception as exc:
        st.error(f"Could not prepare the district map: {exc}")
        st.stop()

    if ranking_df.empty or not geojson["features"]:
        st.error("The district ranking or boundary file contains no usable records.")
        st.stop()

    p_min, p_max = float(ranking_df["Average_Flood_Probability"].min()), float(
        ranking_df["Average_Flood_Probability"].max()
    )
    colormap = linear.YlOrRd_09.scale(p_min, p_max)

    risk_lookup = {}
    for row in ranking_df.itertuples(index=False):
        p = float(row.Average_Flood_Probability)
        risk_lookup[int(row.LGD)] = {
            "probability": p,
            "records": int(row.Total_Records),
            "high_risk": float(row.High_Risk_Percentage),
            "rank": int(row.Percentage_Rank),
            "name": str(row.Official_District),
            "state": str(row.State).title(),
            "low": int(getattr(row, "Low_Risk", 0)),
            "medium": int(getattr(row, "Medium_Risk", 0)),
            "high": int(getattr(row, "High_Risk", 0)),
            "max_p": float(getattr(row, "Maximum_Flood_Probability", np.nan)),
            "band": risk_band(p),
        }

    # Per-feature display properties (deep copy: the cached object stays untouched)
    features = copy.deepcopy(geojson["features"])
    for feat in features:
        props = feat["properties"]
        info = risk_lookup.get(int(props["lgd"]))
        props["state"] = str(props["state"]).title()
        if info is None:
            props.update({
                "average_probability": "Not ranked", "risk_band": "—", "records": "—",
                "high_risk_percentage": "—", "rank": "—",
                "fill_color": "#d3e4f0", "is_ranked": False,
            })
        else:
            props.update({
                "average_probability": f"{info['probability']:.3f}",
                "risk_band": info["band"],
                "records": str(info["records"]),
                "high_risk_percentage": f"{info['high_risk']:.1f}%",
                "rank": f"#{info['rank']}",
                "fill_color": colormap(info["probability"])[:7],
                "is_ranked": True,
            })
    display_geojson = {"type": "FeatureCollection", "features": features}

    # ---- KPI strip ----
    top = ranking_df.sort_values("Percentage_Rank").iloc[0]
    bands = pd.Series([v["band"] for v in risk_lookup.values()]).value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Ranked districts", f"{len(ranking_df)}", "min. 5 records each"), unsafe_allow_html=True)
    k2.markdown(
        kpi("Highest average risk", str(top["Official_District"]), f"{top['Average_Flood_Probability']:.3f} · {str(top['State']).title()}"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi("Mean district probability", f"{ranking_df['Average_Flood_Probability'].mean():.3f}", "across ranked districts"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi("Bands (L / M / H)", f"{bands.get('Low',0)} / {bands.get('Medium',0)} / {bands.get('High',0)}", "by average probability"),
        unsafe_allow_html=True,
    )
    st.write("")

    # ---- selection ----
    ranked_options = ranking_df.sort_values("Percentage_Rank")["LGD"].astype(int).tolist()
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        selected_lgd = c1.selectbox(
            "Select a ranked district",
            options=ranked_options,
            format_func=lambda v: f"#{risk_lookup[v]['rank']}  {risk_lookup[v]['name']}, {risk_lookup[v]['state']}",
        )
        zoom_to = c2.toggle("Zoom to district", value=True)

    info = risk_lookup[int(selected_lgd)]
    selected_feature = next((f for f in features if int(f["properties"]["lgd"]) == int(selected_lgd)), None)
    bounds = get_bounds(geojson)

    map_col, detail_col = st.columns([2.1, 1], gap="large")

    with map_col:
        with st.container(border=True):
            m = themed_map(location=[22.5, 80.0], zoom_start=4, control_scale=True)

            folium.GeoJson(
                display_geojson,
                name="District flood risk",
                style_function=lambda f: {
                    "fillColor": f["properties"]["fill_color"],
                    "color": "#f4faff", "weight": 0.5,
                    "fillOpacity": 0.85 if f["properties"]["is_ranked"] else 0.95,
                },
                highlight_function=lambda f: {"weight": 2, "color": "#0b2a4a", "fillOpacity": 0.95},
                tooltip=folium.GeoJsonTooltip(
                    fields=["district", "state", "average_probability", "risk_band", "records", "rank"],
                    aliases=["District:", "State:", "Avg. probability:", "Risk category:", "Sample records:", "Rank:"],
                    sticky=False, style=TOOLTIP_STYLE,
                ),
            ).add_to(m)

            if selected_feature is not None:
                folium.GeoJson(
                    {"type": "FeatureCollection", "features": [selected_feature]},
                    name="Selected district",
                    style_function=lambda _f: {"fillOpacity": 0, "color": "#0b2a4a", "weight": 3},
                    interactive=False,
                ).add_to(m)

            states_geo2, state_labels2 = get_states(geojson)
            add_state_layers(m, states_geo2, state_labels2)

            stops = ", ".join(colormap(p_min + i * (p_max - p_min) / 5)[:7] for i in range(6))
            m.get_root().html.add_child(folium.Element(
                f'<div style="position:absolute;right:12px;bottom:30px;z-index:1000;background:rgba(244,250,255,.94);'
                f'border:1px solid #9fc1da;border-radius:10px;padding:8px 12px;font:12px sans-serif;color:#0b2a4a">'
                f'<div style="font-weight:700;margin-bottom:5px">Avg. flood probability</div>'
                f'<div style="height:10px;width:190px;border-radius:5px;background:linear-gradient(90deg,{stops})"></div>'
                f'<div style="display:flex;justify-content:space-between;margin-top:3px">'
                f'<span>{p_min:.2f}</span><span>{(p_min + p_max) / 2:.2f}</span><span>{p_max:.2f}</span></div></div>'
            ))

            if zoom_to and int(selected_lgd) in bounds:
                m.fit_bounds(bounds[int(selected_lgd)], padding=(30, 30), max_zoom=9)
            else:
                m.fit_bounds(INDIA_BOUNDS)
            show_folium(m, 580)
            st.caption("Pale districts are not in the 2023 ranking (fewer than five prediction records).")

    with detail_col:
        with st.container(border=True):
            band = info["band"]
            st.markdown(
                f"""
                <div class="prob-label">Selected district</div>
                <div style="font-size:1.5rem;font-weight:800;color:#0b2a4a;line-height:1.2">{info['name']}</div>
                <div class="muted">{info['state']}</div>
                <div style="margin:14px 0 4px 0">
                  <span class="badge" style="background:{RISK_COLORS[band]}">{band} risk</span>
                  <span class="badge" style="background:#1d5b7d">Rank #{info['rank']}</span>
                </div>
                <div class="prob-label" style="margin-top:16px">Average predicted probability</div>
                <div class="prob-value" style="font-size:2.6rem">{info['probability']:.1%}</div>
                <div class="pill-row">
                  <div class="info-pill"><b>Sample records</b> · {info['records']}</div>
                  <div class="info-pill"><b>High-risk records</b> · {info['high_risk']:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            tot = max(info["low"] + info["medium"] + info["high"], 1)
            st.markdown(
                f"""
                <div class="prob-label" style="margin-top:18px">Records by risk band</div>
                <div class="stack">
                  <div style="width:{info['low']/tot*100:.1f}%;background:{RISK_COLORS['Low']}"></div>
                  <div style="width:{info['medium']/tot*100:.1f}%;background:{RISK_COLORS['Medium']}"></div>
                  <div style="width:{info['high']/tot*100:.1f}%;background:{RISK_COLORS['High']}"></div>
                </div>
                <div class="legend">
                  <span style="--c:{RISK_COLORS['Low']}">Low {info['low']}</span>
                  <span style="--c:{RISK_COLORS['Medium']}">Medium {info['medium']}</span>
                  <span style="--c:{RISK_COLORS['High']}">High {info['high']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Full district ranking table"):
        table = ranking_df.sort_values("Percentage_Rank")[
            ["Percentage_Rank", "Official_District", "State", "Total_Records",
             "Average_Flood_Probability", "High_Risk_Percentage"]
        ].rename(columns={
            "Percentage_Rank": "Rank", "Official_District": "District", "Total_Records": "Records",
            "Average_Flood_Probability": "Avg. probability", "High_Risk_Percentage": "High-risk %",
        })
        table["State"] = table["State"].str.title()
        st.markdown(
            html_table(
                table, bar_col="Avg. probability", max_height=460,
                formats={"Avg. probability": lambda v: f"{v:.3f}", "High-risk %": lambda v: f"{v:.1f}%"},
            ),
            unsafe_allow_html=True,
        )

    st.info(
        "This map aggregates predictions at sampled locations. It is not complete district-wide "
        "flood coverage or an official warning map.",
        icon="ℹ️",
    )


# ---------------------------------------------------------
# Top navigation
# ---------------------------------------------------------
pages = [
    st.Page(predict_page, title="Predict Flood Risk", icon=":material/water_drop:", default=True),
    st.Page(map_page, title="Flood Risk Map", icon=":material/map:", url_path="risk-map"),
]
try:
    nav = st.navigation(pages, position="top")
except TypeError:  # very old Streamlit: fall back to the sidebar
    nav = st.navigation(pages)
nav.run()

st.markdown(
    '<div class="footer">FloodWatch India · research prototype · Random Forest model · 2023 district map</div>',
    unsafe_allow_html=True,
)
