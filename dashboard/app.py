from pathlib import Path
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st


from supabase import create_client

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="GamingInsights | Gaming Analytics",
    
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "gaming_mental_health_spark_cleaned.parquet"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gaming_addiction_prediction_model_py311.joblib"
)


# ---------------------------------------------------------
# Supabase Configuration
# ---------------------------------------------------------

def get_app_secret(name):
    try:
        return st.secrets.get(name, os.getenv(name, ""))
    except Exception:
        return os.getenv(name, "")


SUPABASE_URL = get_app_secret("SUPABASE_URL")
SUPABASE_KEY = get_app_secret("SUPABASE_KEY")

PREDICTION_TABLE = "prediction_history"


@st.cache_resource
def get_supabase_client():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError(
            "Supabase credentials are missing. Configure SUPABASE_URL "
            "and SUPABASE_KEY in Streamlit Secrets or environment variables."
        )

    return create_client(SUPABASE_URL, SUPABASE_KEY)


try:
    supabase_client = get_supabase_client()
    supabase_connected = True

except Exception as error:
    supabase_connected = False
    supabase_client = None
    st.warning(f"The saved-predictions service is unavailable, so new predictions cannot be saved. (Technical detail: {error})")

# ---------------------------------------------------------
# Retrieve live prediction inputs from Supabase
# ---------------------------------------------------------

@st.cache_data(ttl=60, show_spinner=False)
def load_live_predictions():
    if not supabase_connected or supabase_client is None:
        return pd.DataFrame()

    try:
        response = (
            supabase_client
            .table(PREDICTION_TABLE)
            .select("input_features, predicted_score, addiction_category, created_at")
            .order("created_at", desc=True)
            .limit(5000)
            .execute()
        )
        records = response.data or []

        if not records:
            return pd.DataFrame()

        live_df = pd.json_normalize(records)
        rename_map = {
            f"input_features.{feature}": feature
            for feature in [
                "daily_gaming_hours",
                "weekly_sessions",
                "night_gaming_ratio",
                "toxic_exposure",
                "sleep_hours",
                "exercise_hours",
                "screen_time_total"
            ]
        }
        return live_df.rename(columns=rename_map)

    except Exception as error:
        st.warning(f"Saved predictions could not be loaded for the charts. (Technical detail: {error})")
        return pd.DataFrame()


# ---------------------------------------------------------
# Load resources
# ---------------------------------------------------------

DATA_COLUMNS = [
    "daily_gaming_hours", "weekly_sessions", "years_gaming", "sleep_hours",
    "exercise_hours", "stress_level", "anxiety_score", "depression_score",
    "addiction_level", "multiplayer_ratio", "toxic_exposure",
    "violent_games_ratio", "mobile_gaming_ratio", "night_gaming_ratio",
    "weekend_gaming_hours", "streaming_hours", "microtransactions_spending",
    "loneliness_score", "happiness_score", "screen_time_total",
    "addiction_category"
]


@st.cache_resource(show_spinner="Loading dataset...")
def load_data():
    """Load only the columns the dashboard uses, in smaller number types.

    cache_resource keeps ONE shared copy in memory. (cache_data would copy
    the full table on every click, which can exceed the free-tier memory.)
    The table must be treated as read-only.
    """
    import pyarrow.dataset as ds

    available = set(ds.dataset(str(DATA_PATH)).schema.names)
    columns = [c for c in DATA_COLUMNS if c in available]
    data = pd.read_parquet(DATA_PATH, columns=columns)

    for column in data.select_dtypes(include="float64").columns:
        data[column] = data[column].astype("float32")
    for column in data.select_dtypes(include="int64").columns:
        data[column] = pd.to_numeric(data[column], downcast="integer")
    return data


@st.cache_resource
def load_model_package():
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
    model_package = load_model_package()

except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Unable to load project resources: {error}")
    st.stop()


model = model_package["model"]
model_features = model_package["features"]
model_name = model_package["model_name"]


# Use a sample for interactive charts
chart_sample_size = min(50_000, len(df))

df_chart = df.sample(
    n=chart_sample_size,
    random_state=42
)

# Retrieve saved prediction inputs and create a separate live analytics layer.
live_predictions_df = load_live_predictions()

live_feature_columns = [
    "daily_gaming_hours",
    "weekly_sessions",
    "night_gaming_ratio",
    "toxic_exposure",
    "sleep_hours",
    "exercise_hours",
    "screen_time_total"
]

if not live_predictions_df.empty:
    available_live_features = [
        column for column in live_feature_columns
        if column in live_predictions_df.columns
    ]

    live_gaming_df = live_predictions_df[
        available_live_features
    ].copy()

    # Derive the category/score fields used by the gaming charts.
    if "predicted_score" in live_predictions_df.columns:
        live_gaming_df["addiction_level"] = (
            live_predictions_df["predicted_score"]
        )

    if "addiction_category" in live_predictions_df.columns:
        live_gaming_df["addiction_category"] = (
            live_predictions_df["addiction_category"]
        )

    # Keep only records with a usable value for at least one feature.
    if not live_gaming_df.empty:
        # Only the Gaming Behaviour page needs the full combined table.
        if st.query_params.get("page", "Overview") == "Gaming Behaviour":
            df_gaming_combined = pd.concat(
                [df, live_gaming_df],
                ignore_index=True,
                sort=False
            )
        else:
            df_gaming_combined = df
        df_chart_combined = pd.concat(
            [df_chart, live_gaming_df],
            ignore_index=True,
            sort=False
        )
    else:
        df_gaming_combined = df
        df_chart_combined = df_chart
else:
    df_gaming_combined = df
    df_chart_combined = df_chart


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def convert_addiction_category(score):
    if score <= 3:
        return "Low"
    elif score <= 6:
        return "Moderate"
    else:
        return "High"


def category_colour(category):
    colours = {
        "Low": "#2ECC71",
        "Moderate": "#F1C40F",
        "High": "#E74C3C"
    }

    return colours.get(category, "#3366CC")



LIGHT_CSS = """
:root{--bg:#f3f6fc;--surface:#ffffff;--surface2:#eaf0fa;--border:rgba(27,37,64,.16);--text:#1b2540;--muted:#4a5878}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]{background:#f3f6fc !important;color:#1b2540}
.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6,
[data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"] p,[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"],[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#1b2540 !important}
[data-testid="stCaptionContainer"] p{color:#46536f !important}
.gradient-text{color:#1f6fd1 !important}
.hero,.hero-grid{background:transparent}
.hero{background:#ffffff;border-color:rgba(27,37,64,.14)}
.hero h1,.hero p,.panel h3,.stat-card h3,.stat-card p,.section-title,.lead{color:#1b2540 !important}
.panel,.stat-card,div[data-testid="stMetric"],.gi-mini-chart{background:#ffffff !important;border-color:rgba(27,37,64,.16) !important}
.stat-card p,.hero p,.lead,.note{color:#46536f !important}
.gi-explain{background:rgba(31,111,209,.08) !important;border-color:rgba(31,111,209,.35) !important}
.gi-explain-title{color:#12306a !important}
.gi-explain p{color:#1b2540 !important}
.gi-status-line,.gi-status-line span,.gi-status-line b{color:#46536f !important}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],input,textarea{background:#ffffff !important;color:#1b2540 !important;border-color:rgba(27,37,64,.25) !important}
[data-baseweb="popover"] ul,[data-baseweb="menu"]{background:#ffffff !important;color:#1b2540 !important}
[data-baseweb="popover"] li{color:#1b2540 !important}
[data-testid="stExpander"],[data-testid="stExpander"] details{background:#ffffff !important;border-color:rgba(27,37,64,.18) !important}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{color:#1b2540 !important}
.stButton>button[kind="secondary"],button[data-testid="stBaseButton-secondary"]{background:#ffffff !important;color:#1b2540 !important;border:1px solid rgba(27,37,64,.25) !important}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{color:#ffffff !important}
.st-key-gi_navbar button p{color:#1b2540 !important;-webkit-text-fill-color:#1b2540 !important}
.st-key-gi_navbar button[data-testid="stBaseButton-primary"] p{color:#1f6fd1 !important;-webkit-text-fill-color:#1f6fd1 !important}
.stButton button[data-testid="stBaseButton-secondary"] p{-webkit-text-fill-color:#1b2540 !important}
[data-testid="stTabs"] button p,[data-baseweb="tab"] p{color:#1b2540 !important}
[data-testid="stAlert"] *{color:#1b2540 !important}
[data-testid="stAlert"]>div{background:#e6eefb !important;border:1px solid rgba(27,37,64,.18) !important}
[data-testid="stForm"]{background:#ffffff !important;border-color:rgba(27,37,64,.16) !important}
[data-testid="stNumberInput"] button{background:#e6eefb !important;color:#1b2540 !important;border-color:rgba(27,37,64,.2) !important}
[data-testid="stNumberInput"] button svg{fill:#1b2540 !important;color:#1b2540 !important}
[data-testid="stTooltipIcon"] svg,[data-testid="stTooltipHoverTarget"] svg{color:#46536f !important;fill:#46536f !important;stroke:#46536f !important}
.stDataFrame,[data-testid="stDataFrame"]{background:#ffffff}
"""


def format_variable_name(variable):
    return variable.replace("_", " ").title()


# Plain-language names, descriptions and chart helpers -------------------------
VARIABLE_INFO = {
    "daily_gaming_hours": "Hours the person plays on a normal day (0 to 24).",
    "weekly_sessions": "How many separate times the person sits down to play in a week.",
    "years_gaming": "Number of years the person has been playing games.",
    "night_gaming_ratio": "Share of gaming that happens late at night. 0 means never at night, 1 means always at night.",
    "weekend_gaming_hours": "Total hours played over a weekend (0 to 48).",
    "multiplayer_ratio": "Share of gaming time spent in multiplayer games (0 to 1).",
    "toxic_exposure": "How often the person meets rude or hostile players. 0 means never, 1 means almost always.",
    "violent_games_ratio": "Share of gaming time spent on violent games (0 to 1).",
    "mobile_gaming_ratio": "Share of gaming time spent on a mobile phone (0 to 1).",
    "streaming_hours": "Hours spent watching or streaming games.",
    "microtransactions_spending": "Money spent on in-game purchases.",
    "screen_time_total": "All screen time in a day, including gaming, study, work and video (0 to 24 hours).",
    "stress_level": "Self-reported stress score from 1 (low) to 10 (high).",
    "anxiety_score": "Anxiety score from 0 (low) to 10 (high).",
    "depression_score": "Depression score from 0 (low) to 10 (high).",
    "loneliness_score": "Loneliness score from 0 (low) to 10 (high).",
    "happiness_score": "Happiness score from 0 (low) to 10 (high).",
}

CHART_LABELS = {column: format_variable_name(column) for column in df.columns}
CHART_LABELS.update({
    "addiction_level": "Addiction score (0 to 10)",
    "addiction_category": "Category",
    "daily_gaming_hours": "Daily gaming hours",
    "screen_time_total": "Total screen time (hours)",
    "count": "Number of records",
    "Addiction Level": "Addiction score (0 to 10)",
})


def _share(category):
    return f"{(df['addiction_category'] == category).mean() * 100:.0f}%"


def _name(variable):
    return format_variable_name(variable).lower()


# One plain-language sentence under each chart. A function is evaluated when the chart is drawn.
CHART_CAPTIONS = {
    "category_figure": lambda: (
        "Each slice is the share of records in one category. "
        f"About {_share('Low')} of records are Low, {_share('Moderate')} are Moderate and {_share('High')} are High."
    ),
    "addiction_figure": (
        "Each bar counts how many records have a given addiction score. "
        "Tall bars on the left mean most people score low, and only a few score above 6."
    ),
    "distribution_figure": lambda: (
        f"Each bar counts the records in one range of {_name(selected_variable)}. "
        "Taller bars mean more people. A long tail to the right means a few people have very high values."
    ),
    "box_figure": lambda: (
        "Each box covers the middle half of the records in a category and the line inside is the middle value. "
        f"If the High box sits far above the Low box, {_name(selected_variable)} is strongly linked to the category."
    ),
    "scatter_figure": lambda: (
        f"Each dot is one record and the straight line is the overall trend. If the line rises from left to right, "
        f"higher values of {_name(selected_variable)} go with a higher addiction score. "
        "Dots lined up along the top are scores capped at 10."
    ),
    "mental_distribution": lambda: (
        f"Each bar counts how many records have each {_name(selected_indicator)} value. "
        "A flat set of bars means all values are about equally common."
    ),
    "mental_box": (
        "If the three boxes sit at the same height, the score is the same in every category, "
        "so this indicator does not change with the addiction category."
    ),
    "correlation_figure": (
        "Each square shows how strongly two things move together, from -1 to 1. A dark red square near 1 means they rise "
        "together. A pale square near 0 means no clear link. The diagonal is always 1 because each item matches itself."
    ),
    "gauge": "The needle shows your estimated score. Green is Low (0 to 3), yellow is Moderate (3 to 6) and red is High (6 to 10).",
    "history_chart": "Each bar counts how many saved predictions fell in that category.",
    "score_chart": "Each bar counts the saved predictions that have a given score.",
    "fig_scatter": "Each dot is one record. The cloud rises from left to right, which means more daily gaming hours goes with a higher addiction score.",
    "fig_corr": "Longer bars mean a stronger link with the addiction score. Only daily gaming hours and screen time show a clear link. The other habits are close to zero.",
    "fig_indicators": "Bars of the same height in Low, Moderate and High mean the indicator does not change with the category.",
}


def show_chart(fig, caption=None):
    """Draw a Plotly chart with plain labels, the chosen colour mode and a one-line explanation."""
    light = st.session_state.get("gi_light", False)
    text_colour = "#1b2540" if light else "#e7eaf6"
    grid_colour = "rgba(27,37,64,.12)" if light else "rgba(255,255,255,.10)"
    fig.update_layout(
        template="plotly_white" if light else "plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_colour, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
    )
    fig.update_xaxes(gridcolor=grid_colour)
    fig.update_yaxes(gridcolor=grid_colour)
    for axis in list(fig.select_xaxes()) + list(fig.select_yaxes()):
        title = axis.title.text if axis.title is not None else None
        if title:
            axis.update(title_text=CHART_LABELS.get(title, title))
    for trace in fig.data:
        if getattr(trace, "name", None) == "Trend line":
            trace.update(line=dict(color=text_colour, width=3))
    st.plotly_chart(fig, use_container_width=True, theme=None)
    text = caption() if callable(caption) else caption
    if text:
        st.caption(text)




def generate_prescriptive_recommendations(
    daily_gaming_hours,
    weekly_sessions,
    night_gaming_ratio,
    toxic_exposure,
    sleep_hours,
    exercise_hours,
    screen_time_total
):
    """
    Generate recommendations only for input factors that cross
    the project's initial rule-based review thresholds.

    These are configurable project rules, not clinical cut-offs.
    """
    recommendations = []

    # Gaming duration: prioritise reducing unusually long daily play.
    if daily_gaming_hours >= 8:
        recommendations.append({
            "factor": "Daily gaming hours",
            "current": f"{daily_gaming_hours:.1f} hours/day",
            "advice": (
                "Your daily gaming duration is high. Gradually reduce "
                "your gaming time towards a suggested target of 3 hours "
                "per day. You could first reduce it to 5 hours, then "
                "work towards the 3-hour target."
            )
        })
    elif daily_gaming_hours >= 6:
        recommendations.append({
            "factor": "Daily gaming hours",
            "current": f"{daily_gaming_hours:.1f} hours/day",
            "advice": (
                "Your daily gaming duration is elevated. Try reducing "
                "your gaming time by around 1 hour and schedule "
                "non-gaming activities."
            )
        })

    # Repeated sessions may indicate frequent gaming throughout the week.
    if weekly_sessions >= 21:
        recommendations.append({
            "factor": "Weekly gaming sessions",
            "current": f"{weekly_sessions} sessions/week",
            "advice": (
                "You report frequent gaming sessions. Consider reducing "
                "the number of sessions and setting gaming-free periods "
                "during the week."
            )
        })

    if night_gaming_ratio >= 0.50:
        recommendations.append({
            "factor": "Night gaming ratio",
            "current": f"{night_gaming_ratio:.0%}",
            "advice": (
                "A large proportion of your gaming takes place at night. "
                "Move gaming sessions earlier and set a cut-off time "
                "before bedtime."
            )
        })

    if toxic_exposure >= 0.50:
        recommendations.append({
            "factor": "Toxic gaming exposure",
            "current": f"{toxic_exposure:.0%}",
            "advice": (
                "Your reported exposure to toxic gaming interactions "
                "is high. Use mute/block/report tools, avoid hostile "
                "sessions and choose more supportive gaming communities."
            )
        })

    # Only mention sleep or exercise when the user's own input suggests
    # that the factor may need attention. Do not advise changes when okay.
    if sleep_hours < 7:
        recommendations.append({
            "factor": "Sleep duration",
            "current": f"{sleep_hours:.1f} hours/day",
            "advice": (
                "Your reported sleep duration is below the 7-hour "
                "review threshold. Consider protecting a consistent "
                "sleep schedule and avoiding gaming close to bedtime."
            )
        })

    if exercise_hours < 1:
        recommendations.append({
            "factor": "Exercise duration",
            "current": f"{exercise_hours:.1f} hours/day",
            "advice": (
                "Your reported exercise time is low. Consider adding "
                "short walks or other physical activities between "
                "gaming sessions."
            )
        })

    if screen_time_total >= 12:
        recommendations.append({
            "factor": "Total screen time",
            "current": f"{screen_time_total:.1f} hours/day",
            "advice": (
                "Your total daily screen time is high. Review non-essential "
                "screen activities and schedule regular screen-free breaks."
            )
        })

    return recommendations

# ---------------------------------------------------------
# Light / Dark mode and original GamingInsight styling
# ---------------------------------------------------------

CSS_PATH = Path(__file__).resolve().parent / "styles" / "style.css"
if CSS_PATH.exists():
    base_css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{base_css}</style>", unsafe_allow_html=True)
else:
    st.warning(f"Website stylesheet not found: {CSS_PATH}")

# ---------------------------------------------------------
# Horizontal website navigation (same browser tab)
# ---------------------------------------------------------

# Read the selected page from the URL. Navigation is handled by
# Streamlit buttons below, not HTML links/window.open().
VALID_PAGES = [
    "Overview",
    "Gaming Behaviour",
    "Mental Health Indicators",
    "Addiction Prediction",
    "Prediction History",
    "Stakeholder Insights",
    "About Project",
]

page = st.query_params.get("page", "Overview")
if page not in VALID_PAGES:
    page = "Overview"

# Fixed dark appearance: the theme switcher has been removed.
pio.templates.default = "plotly_dark"
px.defaults.template = "plotly_dark"

st.markdown(
    """
    <div class="gi-topbar gi-topbar-brand">
      <div class="gi-brand">
        <span class="gi-logo-icon">GI</span>
        <span>Gaming<span class="gradient-text">Insights</span></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Streamlit buttons navigate in the current browser tab.
# The selected page is stored in the URL query parameter.
NAV_ITEMS = [
    ("Home / Overview", "Overview"),
    ("Gaming Behaviour", "Gaming Behaviour"),
    ("Mental Health Indicators", "Mental Health Indicators"),
    ("Addiction Prediction", "Addiction Prediction"),
    ("Prediction History", "Prediction History"),
    ("Stakeholder Insights", "Stakeholder Insights"),
    ("About Project", "About Project"),
]

# CSS styles the native Streamlit buttons to resemble the original navbar.
st.markdown(
    """
    <style>
    .st-key-gi_navbar div[data-testid="stButton"] button {
        width: 100%;
        min-height: 42px;
        border: 0 !important;
        border-radius: 0 !important;
        background: transparent !important;
        color: var(--muted) !important;
        font-size: 0.88rem !important;
        font-weight: 650 !important;
        padding: 0.55rem 0.35rem !important;
        white-space: nowrap !important;
        box-shadow: none !important;
        border-bottom: 2px solid transparent !important;
    }
    .st-key-gi_navbar div[data-testid="stButton"] button:hover {
        color: var(--text) !important;
        background: rgba(124, 92, 255, 0.10) !important;
        border-bottom-color: #8b6cff !important;
    }
    .st-key-gi_navbar div[data-testid="stButton"] button[kind="primary"] {
        color: var(--text) !important;
        background: transparent !important;
        border-bottom: 2px solid #8b6cff !important;
    }
    .st-key-gi_navbar div[data-testid="stButton"] button:focus {
        box-shadow: none !important;
        outline: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container(key="gi_navbar"):
    nav_columns = st.columns([0.95, 1.05, 1.38, 1.20, 1.12, 1.25, 0.92], gap="small")

    for column, (label, target_page) in zip(nav_columns, NAV_ITEMS):
        with column:
            is_active = page == target_page
            if st.button(
                label,
                key=f"nav_{target_page.lower().replace(' ', '_').replace('/', '_')}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.query_params["page"] = target_page
                st.rerun()

# Compact project status line and colour mode switch
status_column, theme_column = st.columns([5, 1.3], vertical_alignment="center")
with status_column:
    st.markdown(
        f'<div class="gi-status-line"><span>Dataset records: <b>{len(df):,}</b></span>'
        f'<span>Saved prediction records: <b>{len(live_predictions_df):,}</b></span>'
        f'<span>Model: <b>{model_name}</b></span></div>',
        unsafe_allow_html=True
    )
with theme_column:
    st.toggle("Light mode", key="gi_light", help="Switch between dark and light colours.")

if st.session_state.get("gi_light", False):
    st.markdown(f"<style>{LIGHT_CSS}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------


def explain_box(title, text):
    """Plain-language box shown at the top of a page."""
    st.markdown(
        f'<div class="gi-explain" style="background:rgba(67,165,255,.09);border:1px solid rgba(67,165,255,.30);'
        f'border-left:5px solid #43a5ff;border-radius:12px;padding:16px 22px;margin:8px 0 24px">'
        f'<div class="gi-explain-title" style="font-weight:700;margin-bottom:6px">{title}</div>'
        f'<p style="margin:0;line-height:1.7">{text}</p></div>',
        unsafe_allow_html=True
    )


if page == "Overview":

    st.markdown(
        f"""
        <section class="hero">
          <div class="hero-grid">
            <div>
              <div class="eyebrow">● GAMING ANALYTICS &amp; INSIGHTS PLATFORM</div>
              <h1>Understand Your<br><span class="gradient-text">Gaming Behaviour.</span></h1>
              <p>Explore gaming patterns, examine selected mental health indicators, and understand potential gaming addiction risks through big data analytics, interactive visualisation and machine learning.</p>
              <p class="hero-tagline">Data-driven insights. Better gaming awareness.</p>
            </div>
            <div class="panel">
              <div class="panel-head"><h3>Analytics at a Glance</h3><span class="pill">Live platform</span></div>
              <div class="stats-grid gi-hero-stats">
                <div class="stat-card"><div class="stat-bar"></div><h3>{len(df):,}</h3><p>Gaming records analysed</p></div>
                <div class="stat-card"><div class="stat-bar"></div><h3>3</h3><p>Topics: gaming habits, mental health and addiction score</p></div>
                <div class="stat-card"><div class="stat-bar"></div><h3>Big data</h3><p>Tools used to clean and store the data</p></div>
                <div class="stat-card"><div class="stat-bar"></div><h3>Interactive</h3><p>Charts you can change and explore</p></div>
              </div>
              <div class="gi-mini-chart">
                <h3>Gaming Behaviour Analysis</h3>
                <div class="mini-bars">
                  <span style="height:38%"></span><span style="height:58%"></span>
                  <span style="height:45%"></span><span style="height:76%"></span>
                  <span style="height:52%"></span><span style="height:88%"></span>
                  <span style="height:66%"></span>
                </div>
                <p class="note">Illustrative visual preview · Actual dataset analysis below</p>
              </div>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True
    )

    def go_to_page(target_page):
        """Open another page in the same browser tab (keeps the session)."""
        st.query_params["page"] = target_page

    with st.container(key="gi_hero_actions"):
        action_one, action_two, _action_space = st.columns([1.3, 1.3, 3.4])
        action_one.button(
            "Explore Analytics",
            key="hero_explore",
            type="primary",
            use_container_width=True,
            on_click=go_to_page,
            args=("Gaming Behaviour",)
        )
        action_two.button(
            "About the Project",
            key="hero_about",
            use_container_width=True,
            on_click=go_to_page,
            args=("About Project",)
        )

    st.markdown(
        """
        <div class="section-head gi-platform-head">
          <div class="section-label">PLATFORM AT A GLANCE</div>
          <h2 class="section-title">Your Gaming Data, <span class="gradient-text">Decoded.</span></h2>
          <p class="lead">Explore data-driven insights across gaming behaviour, mental health indicators and addiction prediction.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    explain_box(
        "New here? Start with this page",
        f"This dashboard studies a very large set of gaming records (about {len(df):,}). "
        "It shows how gaming habits, daily routines and mood scores relate to an "
        "addiction score from 0 to 10. Scores are grouped as Low (0 to 3), "
        "Moderate (3 to 6) and High (6 to 10). Use the menu at the top to open each page. "
        "Everything here is for learning and awareness. It is not a medical diagnosis."
    )

    with st.expander("About the data and how the scores work"):
        st.markdown(
            f"**Where the data comes from.** A public gaming and mental health dataset of 1,000,000 records. "
            f"After checking, {1_000_000 - len(df):,} records with impossible values (for example more than 24 hours of play in a day) "
            f"were removed, leaving {len(df):,} records.\n\n"
            "**The addiction score.** A number from 0 to 10 in the dataset. A higher number means a higher addiction level. "
            "It is an educational indicator and not a medical diagnosis.\n\n"
            "**The three categories.** Low means a score up to 3, Moderate means above 3 up to 6, and High means above 6.\n\n"
            "**What each page shows.** Gaming Behaviour looks at how people play. Mental Health Indicators looks at stress, anxiety, "
            "depression, loneliness and happiness scores. Addiction Prediction estimates a score from your own habits. "
            "Prediction History lists the predictions made on this site. Stakeholder Insights explains the findings for different groups."
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df) + len(live_predictions_df):,}"
    )

    col2.metric(
        "Average Gaming Hours",
        f"{df['daily_gaming_hours'].mean():.2f}"
    )

    col3.metric(
        "Average Addiction Score (0 to 10)",
        f"{df['addiction_level'].mean():.2f}"
    )

    col4.metric(
        "Average Screen Time",
        f"{df['screen_time_total'].mean():.2f}"
    )

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        category_counts = (
            df["addiction_category"]
            .value_counts()
            .reindex(
                ["Low", "Moderate", "High"]
            )
            .reset_index()
        )

        category_counts.columns = [
            "Addiction Category",
            "Number of Records"
        ]

        category_figure = px.pie(
            category_counts,
            names="Addiction Category",
            values="Number of Records",
            hole=0.55,
            title="Share of Records in Each Category",
            color="Addiction Category",
            color_discrete_map={
                "Low": "#2ECC71",
                "Moderate": "#F1C40F",
                "High": "#E74C3C"
            }
        )

        show_chart(category_figure, caption=CHART_CAPTIONS.get("category_figure"))

    with chart_col2:

        addiction_figure = px.histogram(
            df_chart,
            x="addiction_level",
            nbins=40,
            title="How Common Each Addiction Score Is",
            labels={
                "addiction_level":
                    "Addiction Level"
            },
            color_discrete_sequence=[
                "#3366CC"
            ]
        )

        addiction_figure.update_layout(
            yaxis_title="Number of Records",
            showlegend=False
        )

        show_chart(addiction_figure, caption=CHART_CAPTIONS.get("addiction_figure"))

    st.info(
        f"Some charts use a random sample of {chart_sample_size:,} records "
        "so the page stays fast. The summary numbers use all records."
    )


# ---------------------------------------------------------
# Page 2: Gaming Behaviour
# ---------------------------------------------------------

elif page == "Gaming Behaviour":

    st.markdown(
        '<p class="main-title">'
        'Gaming Behaviour Analysis'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'See how much and how often people play, and how that lines up '
        'with the addiction score.'
        '</p>',
        unsafe_allow_html=True
    )

    explain_box(
        "How to use this page",
        "Pick a gaming habit in the box below. The numbers and charts update straight away."
    )
    with st.expander("How to read these charts"):
        st.markdown(
            "- **Bar chart (histogram):** shows how many people fall in each range. Taller bars mean more people.\n"
            "- **Box plot:** compares the Low, Moderate and High groups. The line inside the box is the middle value, "
            "the box holds the middle half of people, and the dots are unusual cases.\n"
            "- **Dot chart (scatter plot):** each dot is one person. Dots that rise from left to right mean the two things go up together."
        )

    if not live_predictions_df.empty:
        st.info(
            f"Live prediction overlay: {len(live_predictions_df):,} "
            "saved prediction inputs are included in these gaming "
            "behaviour metrics and charts. Historical Parquet data "
            "remains unchanged."
        )
    else:
        st.caption(
            "No saved live prediction inputs are available yet. "
            "Charts currently reflect the historical dataset."
        )

    gaming_variables = [
        "daily_gaming_hours",
        "weekly_sessions",
        "years_gaming",
        "night_gaming_ratio",
        "weekend_gaming_hours",
        "multiplayer_ratio",
        "toxic_exposure",
        "violent_games_ratio",
        "mobile_gaming_ratio",
        "streaming_hours",
        "microtransactions_spending",
        "screen_time_total"
    ]

    selected_variable = st.selectbox(
        "Select a gaming variable",
        gaming_variables,
        format_func=format_variable_name
    )
    st.caption(VARIABLE_INFO.get(selected_variable, ""))

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Mean",
        f"{df_gaming_combined[selected_variable].mean():.2f}"
    )

    metric2.metric(
        "Median",
        f"{df_gaming_combined[selected_variable].median():.2f}"
    )

    metric3.metric(
        "Minimum",
        f"{df_gaming_combined[selected_variable].min():.2f}"
    )

    metric4.metric(
        "Maximum",
        f"{df_gaming_combined[selected_variable].max():.2f}"
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        distribution_figure = px.histogram(
            df_chart_combined,
            x=selected_variable,
            nbins=40,
            title=(
                f"Distribution of "
                f"{format_variable_name(selected_variable)}"
            ),
            color_discrete_sequence=["#3366CC"]
        )

        show_chart(distribution_figure, caption=CHART_CAPTIONS.get("distribution_figure"))

    with chart_col2:

        box_figure = px.box(
            df_chart_combined,
            x="addiction_category",
            y=selected_variable,
            category_orders={
                "addiction_category": [
                    "Low",
                    "Moderate",
                    "High"
                ]
            },
            color="addiction_category",
            color_discrete_map={
                "Low": "#2ECC71",
                "Moderate": "#F1C40F",
                "High": "#E74C3C"
            },
            title=(
                f"{format_variable_name(selected_variable)} "
                "by Addiction Category"
            )
        )

        show_chart(box_figure, caption=CHART_CAPTIONS.get("box_figure"))

    scatter_figure = px.scatter(
        df_chart_combined.sample(
            min(10_000, len(df_chart_combined)),
            random_state=42
        ),
        x=selected_variable,
        y="addiction_level",
        opacity=0.35,
        title=(
            f"{format_variable_name(selected_variable)} "
            "and Addiction Level"
        ),
        labels={
            "addiction_level":
                "Addiction Level"
        }
    )

    # Simple straight-line trend (numpy), so the app does not need statsmodels
    trend_data = df_chart_combined[[selected_variable, "addiction_level"]].dropna()
    if len(trend_data) > 1 and trend_data[selected_variable].nunique() > 1:
        slope, intercept = np.polyfit(
            trend_data[selected_variable],
            trend_data["addiction_level"],
            1
        )
        trend_x = np.array([
            trend_data[selected_variable].min(),
            trend_data[selected_variable].max()
        ])
        scatter_figure.add_scatter(
            x=trend_x,
            y=slope * trend_x + intercept,
            mode="lines",
            name="Trend line",
            line=dict(color="#ffffff", width=2)
        )

    show_chart(scatter_figure, caption=CHART_CAPTIONS.get("scatter_figure"))


# ---------------------------------------------------------
# Page 3: Mental Health Indicators
# ---------------------------------------------------------

elif page == "Mental Health Indicators":

    st.markdown(
        '<p class="main-title">'
        'Mental Health Indicator Analysis'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'See how stress, anxiety, depression, loneliness and happiness scores '
        'compare across the Low, Moderate and High groups.'
        '</p>',
        unsafe_allow_html=True
    )

    explain_box(
        "Please read first",
        "These are scores recorded in the dataset. They are not a health check. "
        "In this dataset the scores look very similar across the three groups, so please do "
        "not read them as proof that gaming causes stress, anxiety or low mood."
    )
    with st.expander("How to read these charts"):
        st.markdown(
            "- **Bar chart (histogram):** shows how many people have each score.\n"
            "- **Box plot:** compares the three groups. If the boxes sit at the same height, the groups are alike.\n"
            "- **Colour grid (heatmap):** shows how strongly two things are linked. "
            "A number near 1 means they rise together, near -1 means one rises as the other falls, "
            "and near 0 means there is no clear link."
        )

    mental_health_variables = [
        "stress_level",
        "anxiety_score",
        "depression_score",
        "loneliness_score",
        "happiness_score"
    ]

    selected_indicator = st.selectbox(
        "Select a mental health indicator",
        mental_health_variables,
        format_func=format_variable_name
    )
    st.caption(VARIABLE_INFO.get(selected_indicator, ""))

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean",
        f"{df[selected_indicator].mean():.2f}"
    )

    col2.metric(
        "Median",
        f"{df[selected_indicator].median():.2f}"
    )

    col3.metric(
        "Standard Deviation",
        f"{df[selected_indicator].std():.2f}"
    )

    mental_col1, mental_col2 = st.columns(2)

    with mental_col1:

        mental_distribution = px.histogram(
            df_chart,
            x=selected_indicator,
            nbins=40,
            title=(
                f"Distribution of "
                f"{format_variable_name(selected_indicator)}"
            ),
            color_discrete_sequence=["#8E44AD"]
        )

        show_chart(mental_distribution, caption=CHART_CAPTIONS.get("mental_distribution"))

    with mental_col2:

        mental_box = px.box(
            df_chart,
            x="addiction_category",
            y=selected_indicator,
            color="addiction_category",
            category_orders={
                "addiction_category": [
                    "Low",
                    "Moderate",
                    "High"
                ]
            },
            color_discrete_map={
                "Low": "#2ECC71",
                "Moderate": "#F1C40F",
                "High": "#E74C3C"
            },
            title=(
                f"{format_variable_name(selected_indicator)} "
                "by Addiction Category"
            )
        )

        show_chart(mental_box, caption=CHART_CAPTIONS.get("mental_box"))

    correlation_columns = (
        mental_health_variables
        + [
            "daily_gaming_hours",
            "screen_time_total",
            "addiction_level"
        ]
    )

    mental_correlation = (
        df[correlation_columns]
        .corr()
        .round(2)
    )
    mental_correlation = mental_correlation.rename(
        index=format_variable_name,
        columns=format_variable_name
    )
    link_gaming = mental_correlation.loc["Daily Gaming Hours", "Addiction Level"]
    link_screen = mental_correlation.loc["Screen Time Total", "Addiction Level"]
    explain_box(
        "What this chart tells you",
        f"Daily gaming hours has a strong link with the addiction level ({link_gaming:.2f}) and screen time has a moderate link "
        f"({link_screen:.2f}). Stress, anxiety, depression, loneliness and happiness have no clear link with gaming or with the "
        "addiction level (numbers close to 0.00)."
    )

    correlation_figure = px.imshow(
        mental_correlation,
        text_auto=".2f",
        aspect="auto",
        labels=dict(color="Link strength"),
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=(
            "Correlation of Gaming, Addiction and "
            "Mental Health Indicators"
        )
    )

    show_chart(correlation_figure, caption=CHART_CAPTIONS.get("correlation_figure"))

    st.warning(
        "These values are analysed as dataset indicators. "
        "They do not provide a clinical mental health "
        "assessment, and correlation does not prove causation."
    )


# ---------------------------------------------------------
# Page 4: Prediction
# ---------------------------------------------------------

elif page == "Addiction Prediction":

    st.markdown(
        '<p class="main-title">'
        'Gaming Addiction Level Prediction'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Enter your usual gaming and lifestyle habits to get an estimated '
        'addiction score from 0 to 10.'
        '</p>',
        unsafe_allow_html=True
    )

    explain_box(
        "How it works",
        "Fill in the seven boxes with your usual habits and press Generate Prediction. "
        "You will see a score from 0 to 10 and a category (Low, Moderate or High), "
        "with suggestions you can act on. The form does not ask for your name or any personal details. "
        "Hover over the small question mark next to a box to see what it means. "
        "The result is an estimate based on patterns in the dataset. It is not a diagnosis."
    )

    with st.form("prediction_form"):

        input_col1, input_col2 = st.columns(2)

        with input_col1:

            daily_gaming_hours = st.number_input(
                "Daily gaming hours",
                help="Hours you usually play on a normal day.",
                min_value=0.0,
                max_value=24.0,
                value=4.0,
                step=0.5
            )

            weekly_sessions = st.number_input(
                "Weekly gaming sessions",
                help="How many separate times you sit down to play in a week.",
                min_value=0,
                max_value=50,
                value=20,
                step=1
            )

            night_gaming_ratio = st.slider(
                "Night gaming ratio",
                help="Share of your gaming that happens late at night. 0 means never at night, 1 means always at night.",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.01
            )

            toxic_exposure = st.slider(
                "Toxic gaming exposure",
                help="How often you meet rude or hostile players. 0 means never, 1 means almost always.",
                min_value=0.0,
                max_value=1.0,
                value=0.25,
                step=0.01
            )

        with input_col2:

            sleep_hours = st.number_input(
                "Daily sleep hours",
                help="Hours you usually sleep each day.",
                min_value=0.0,
                max_value=24.0,
                value=7.0,
                step=0.5
            )

            exercise_hours = st.number_input(
                "Daily exercise hours",
                help="Hours of exercise or sport you usually do each day.",
                min_value=0.0,
                max_value=24.0,
                value=1.5,
                step=0.5
            )

            screen_time_total = st.number_input(
                "Total daily screen time",
                help="All screen time in a day (gaming, study, work, video, social media). It cannot be lower than your gaming hours.",
                min_value=0.0,
                max_value=24.0,
                value=8.0,
                step=0.5
            )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        if screen_time_total < daily_gaming_hours:

            st.error(
                "Total screen time cannot be lower than "
                "daily gaming hours. Please correct the values."
            )

        else:

            input_data = pd.DataFrame({
                "daily_gaming_hours": [
                    daily_gaming_hours
                ],
                "weekly_sessions": [
                    weekly_sessions
                ],
                "night_gaming_ratio": [
                    night_gaming_ratio
                ],
                "toxic_exposure": [
                    toxic_exposure
                ],
                "sleep_hours": [
                    sleep_hours
                ],
                "exercise_hours": [
                    exercise_hours
                ],
                "screen_time_total": [
                    screen_time_total
                ]
            })

            input_data = input_data[
                model_features
            ]

            prediction = model.predict(
                input_data
            )[0]

            prediction = float(
                np.clip(
                    prediction,
                    0,
                    10
                )
            )

            category = convert_addiction_category(
                prediction
            )

            # Save the generated prediction to Supabase.
            if supabase_connected and supabase_client is not None:
                prediction_record = {
                    "input_features": {
                        "daily_gaming_hours": float(daily_gaming_hours),
                        "weekly_sessions": int(weekly_sessions),
                        "night_gaming_ratio": float(night_gaming_ratio),
                        "toxic_exposure": float(toxic_exposure),
                        "sleep_hours": float(sleep_hours),
                        "exercise_hours": float(exercise_hours),
                        "screen_time_total": float(screen_time_total)
                    },
                    "predicted_score": float(prediction),
                    "addiction_category": category,
                    "model_name": model_name,
                    "created_at": datetime.now(timezone.utc).isoformat()
                }

                try:
                    (
                        supabase_client
                        .table(PREDICTION_TABLE)
                        .insert(prediction_record)
                        .execute()
                    )
                    load_live_predictions.clear()
                    st.success("Your prediction was saved and will appear on the Prediction History page.")
                except Exception as error:
                    st.warning(
                        f"Your result is shown below, but it could not be saved to the history page. (Technical detail: {error})"
                    )
            else:
                st.warning(
                    "Your result is shown below, but it could not be saved because the history service is unavailable."
                )

            result_colour = category_colour(
                category
            )

            result_col1, result_col2 = st.columns(
                [1.4, 1]
            )

            with result_col1:

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prediction,
                        number={
                            "suffix": " / 10",
                            "valueformat": ".2f"
                        },
                        title={
                            "text":
                                "Predicted Addiction Level"
                        },
                        gauge={
                            "axis": {
                                "range": [0, 10]
                            },
                            "bar": {
                                "color": result_colour
                            },
                            "steps": [
                                {
                                    "range": [0, 3],
                                    "color": "#D5F5E3"
                                },
                                {
                                    "range": [3, 6],
                                    "color": "#FCF3CF"
                                },
                                {
                                    "range": [6, 10],
                                    "color": "#FADBD8"
                                }
                            ],
                            "threshold": {
                                "line": {
                                    "color": result_colour,
                                    "width": 5
                                },
                                "value": prediction
                            }
                        }
                    )
                )

                gauge.update_layout(
                    height=350,
                    margin=dict(
                        l=30,
                        r=30,
                        t=70,
                        b=20
                    )
                )

                show_chart(gauge, caption=CHART_CAPTIONS.get("gauge"))

            with result_col2:

                st.markdown("### Your Result")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <h2 style="color:{result_colour};">
                            {category}
                        </h2>
                        <p>
                            Predicted addiction score:
                            <strong>{prediction:.2f}/10</strong>
                        </p>
                        <p>
                            Method used:
                            <strong>{model_name}</strong>
                            (a machine-learning model)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            if category == "Low":

                st.success(
                    "Your habits point to a low addiction score "
                    "compared with the people in the dataset."
                )

            elif category == "Moderate":

                st.warning(
                    "Your habits point to a moderate addiction score "
                    "compared with the people in the dataset. "
                    "It may help to review your gaming and screen time."
                )

            else:

                st.error(
                    "Your habits point to a high addiction score "
                    "compared with the people in the dataset. "
                    "Consider cutting back, and talk to someone you trust or a "
                    "professional if gaming is affecting your daily life."
                )

            # ---------------------------------------------------------
            # Prescriptive Analytics: personalised recommendations
            # ---------------------------------------------------------
            st.markdown("### Suggestions for You")
            st.caption(
                "These suggestions come from the numbers you entered. "
                "Only habits that are above or below the recommended level are listed."
            )

            recommendations = generate_prescriptive_recommendations(
                daily_gaming_hours=daily_gaming_hours,
                weekly_sessions=weekly_sessions,
                night_gaming_ratio=night_gaming_ratio,
                toxic_exposure=toxic_exposure,
                sleep_hours=sleep_hours,
                exercise_hours=exercise_hours,
                screen_time_total=screen_time_total
            )

            if recommendations:
                for item in recommendations:
                    with st.container(border=True):
                        st.markdown(f"**{item['factor']}**")
                        st.caption(f"Your input: {item['current']}")
                        st.write(item["advice"])
            else:
                st.success(
                    "None of your habits are above or below the recommended level. "
                    "Keep up your routine and check it from time to time."
                )

            st.caption(
                "These are general educational suggestions, not medical advice. "
                "Following them does not guarantee a lower score."
            )

            st.markdown(
                """
                <div class="disclaimer">
                    <strong>Important:</strong>
                    This result comes from patterns in the project dataset.
                    It is not a medical diagnosis and does not replace
                    advice from a qualified professional.
                </div>
                """,
                unsafe_allow_html=True
            )



# ---------------------------------------------------------
# Page 5: Prediction History
# ---------------------------------------------------------

elif page == "Prediction History":

    st.markdown(
        '<p class="main-title">Prediction History</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Review the predictions that were generated on this dashboard.'
        '</p>',
        unsafe_allow_html=True
    )

    explain_box(
        "What you see here",
        "Each row is one prediction made on this dashboard. Only the numbers entered and the result are saved. "
        "No names or personal details are stored."
    )

    if not supabase_connected or supabase_client is None:
        st.warning(
            "Saved predictions cannot be loaded right now. Please try again later."
        )
    else:
        try:
            history_response = (
                supabase_client
                .table(PREDICTION_TABLE)
                .select("*")
                .order("created_at", desc=True)
                .limit(500)
                .execute()
            )
            history_documents = history_response.data or []

            if not history_documents:
                st.info(
                    "No prediction records found yet. Generate a prediction "
                    "to create the first history record."
                )
            else:
                history_df = pd.DataFrame(history_documents)
                total_predictions = len(history_df)
                average_score = history_df["predicted_score"].mean()
                latest_category = history_df.iloc[0]["addiction_category"]

                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("Records shown", f"{total_predictions:,}")
                metric_col2.metric("Average predicted score", f"{average_score:.2f}/10")
                metric_col3.metric("Latest category", latest_category)

                st.divider()

                category_counts = (
                    history_df["addiction_category"]
                    .value_counts()
                    .reindex(["Low", "Moderate", "High"], fill_value=0)
                    .rename_axis("Addiction Category")
                    .reset_index(name="Predictions")
                )

                history_col1, history_col2 = st.columns(2)
                with history_col1:
                    history_chart = px.bar(
                        category_counts,
                        x="Addiction Category",
                        y="Predictions",
                        color="Addiction Category",
                        color_discrete_map={
                            "Low": "#2ECC71",
                            "Moderate": "#F1C40F",
                            "High": "#E74C3C"
                        },
                        title="Prediction Categories"
                    )
                    show_chart(history_chart, caption=CHART_CAPTIONS.get("history_chart"))

                with history_col2:
                    score_chart = px.histogram(
                        history_df,
                        x="predicted_score",
                        nbins=20,
                        title="Distribution of Predicted Scores",
                        labels={"predicted_score": "Predicted score"}
                    )
                    show_chart(score_chart, caption=CHART_CAPTIONS.get("score_chart"))

                display_df = history_df.copy()
                if "created_at" in display_df.columns:
                    display_df["created_at"] = pd.to_datetime(
                        display_df["created_at"], utc=True, errors="coerce"
                    ).dt.strftime("%Y-%m-%d %H:%M:%S UTC")

                if "input_features" in display_df.columns:
                    display_df["input_features"] = display_df[
                        "input_features"
                    ].apply(
                        lambda values: ", ".join(
                            f"{key}: {value}" for key, value in values.items()
                        ) if isinstance(values, dict) else str(values)
                    )

                st.markdown("### Saved Prediction Records")
                st.dataframe(
                    display_df[
                        [
                            column for column in [
                                "created_at",
                                "predicted_score",
                                "addiction_category",
                                "model_name",
                                "input_features"
                            ]
                            if column in display_df.columns
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

                if st.button("Refresh Prediction History"):
                    st.rerun()

        except Exception as error:
            st.error(f"Saved predictions could not be loaded. Please try again later. (Technical detail: {error})")



# ---------------------------------------------------------
# Page: Stakeholder Insights
# ---------------------------------------------------------

elif page == "Stakeholder Insights":

    st.markdown(
        '<p class="main-title">Stakeholder Insights</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="subtitle">See what the findings mean for gamers, parents, public health workers and researchers. Choose the tab that fits you.</p>',
        unsafe_allow_html=True
    )

    # Use the project dataset directly; no illustrative or fabricated records.
    stakeholder_df = df   # read-only: never modify this table in place
    numeric_columns = stakeholder_df.select_dtypes(include=np.number).columns.tolist()

    if "addiction_level" not in stakeholder_df.columns:
        st.warning("The dataset does not contain the addiction_level field required for this page.")
    else:
        if "addiction_category" not in stakeholder_df.columns:
            stakeholder_df = stakeholder_df.assign(
                addiction_category=np.select(
                    [stakeholder_df["addiction_level"] <= 3,
                     stakeholder_df["addiction_level"] <= 6],
                    ["Low", "Moderate"],
                    default="High"
                )
            )

        total_records = len(stakeholder_df)
        avg_gaming = stakeholder_df["daily_gaming_hours"].mean() if "daily_gaming_hours" in stakeholder_df else np.nan
        avg_addiction = stakeholder_df["addiction_level"].mean()
        high_share = (stakeholder_df["addiction_category"] == "High").mean() * 100

        st.markdown("### Key findings from the dataset")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Dataset records", f"{total_records:,}")
        metric_cols[1].metric("Average addiction score", f"{avg_addiction:.2f} / 10")
        metric_cols[2].metric("High category", f"{high_share:.1f}%")
        metric_cols[3].metric(
            "Average daily gaming",
            f"{avg_gaming:.2f} hrs" if pd.notna(avg_gaming) else "N/A"
        )
        st.caption("Metrics are calculated from the project dataset currently loaded by the application. Addiction categories use the project's score bands: Low (≤3), Moderate (>3 to 6), and High (>6).")

        st.markdown("### What the data shows")
        chart_left, chart_right = st.columns(2)

        with chart_left:
            if {"daily_gaming_hours", "addiction_level"}.issubset(stakeholder_df.columns):
                corr_value = stakeholder_df[["daily_gaming_hours", "addiction_level"]].corr().iloc[0, 1]
                scatter_df = stakeholder_df[["daily_gaming_hours", "addiction_level"]].dropna()
                if len(scatter_df) > 5000:
                    scatter_df = scatter_df.sample(5000, random_state=42)
                fig_scatter = px.scatter(
                    scatter_df,
                    x="daily_gaming_hours",
                    y="addiction_level",
                    opacity=0.35,
                    labels={"daily_gaming_hours": "Daily gaming hours", "addiction_level": "Addiction level score"},
                    title=f"Daily Gaming Hours and Addiction Level (r = {corr_value:.2f})"
                )
                show_chart(fig_scatter, caption=CHART_CAPTIONS.get("fig_scatter"))
            else:
                st.info("Daily gaming hours data is unavailable for this visualisation.")

        with chart_right:
            correlation_features = [
                col for col in [
                    "daily_gaming_hours", "weekly_sessions", "night_gaming_ratio",
                    "toxic_exposure", "sleep_hours", "exercise_hours",
                    "screen_time_total", "addiction_level"
                ] if col in numeric_columns
            ]
            if len(correlation_features) >= 2:
                corr_target = (
                    stakeholder_df[correlation_features]
                    .corr(numeric_only=True)["addiction_level"]
                    .drop("addiction_level", errors="ignore")
                    .sort_values()
                    .reset_index()
                )
                corr_target.columns = ["Attribute", "Correlation"]
                corr_target["Attribute"] = corr_target["Attribute"].map(format_variable_name)
                fig_corr = px.bar(
                    corr_target,
                    x="Correlation",
                    y="Attribute",
                    orientation="h",
                    title="Correlation with Addiction Level",
                    range_x=[-1, 1],
                    color="Correlation",
                    color_continuous_scale="RdBu"
                )
                show_chart(fig_corr, caption=CHART_CAPTIONS.get("fig_corr"))
            else:
                st.info("There are not enough selected numerical fields to calculate correlations.")

        if {"stress_level", "anxiety_score", "happiness_score"}.intersection(stakeholder_df.columns):
            st.markdown("### Mental health indicators across addiction categories")
            indicator_columns = [
                col for col in ["stress_level", "anxiety_score", "happiness_score"]
                if col in stakeholder_df.columns and pd.api.types.is_numeric_dtype(stakeholder_df[col])
            ]
            if indicator_columns:
                indicator_summary = (
                    stakeholder_df.groupby("addiction_category")[indicator_columns]
                    .mean()
                    .reindex(["Low", "Moderate", "High"])
                    .reset_index()
                    .melt(id_vars="addiction_category", var_name="Indicator", value_name="Average")
                )
                indicator_summary["Indicator"] = indicator_summary["Indicator"].map(format_variable_name)
                fig_indicators = px.bar(
                    indicator_summary,
                    x="addiction_category",
                    y="Average",
                    color="Indicator",
                    barmode="group",
                    category_orders={"addiction_category": ["Low", "Moderate", "High"]},
                    title="Average Selected Indicators by Addiction Category",
                    labels={"addiction_category": "Addiction category", "Average": "Average value"}
                )
                show_chart(fig_indicators, caption=CHART_CAPTIONS.get("fig_indicators"))

        st.markdown("### Insights for different stakeholders")
        gamer_tab, parent_tab, health_tab, research_tab = st.tabs([
            "Gamers", "Parents", "Public Health", "Researchers"
        ])

        with gamer_tab:
            st.markdown("**Understanding personal gaming habits**")
            st.write("Gamers can use the dashboard findings to reflect on daily gaming duration, weekly sessions, night gaming and overall screen time. The addiction prediction page provides an estimated score based on the selected gaming and lifestyle inputs.")
            st.info("Suggested use: review gaming patterns regularly, set personal time boundaries and balance gaming with sleep, exercise, study, work and social activities.")

        with parent_tab:
            st.markdown("**Supporting healthy digital boundaries**")
            st.write("Parents can explore dataset-level patterns to better understand gaming habits that may warrant discussion, such as extended daily gaming and high screen time. The charts are intended to support awareness and communication, not to label or diagnose a child.")
            st.info("Suggested use: discuss reasonable gaming schedules, encourage breaks and maintain a balanced routine that includes sleep, physical activity and offline interests.")

        with health_tab:
            st.markdown("**Informing awareness and further investigation**")
            st.write("Public health stakeholders may use the aggregated findings as supplementary information when considering problematic gaming behaviour and selected mental health indicators. The dataset can help identify patterns for awareness activities and further research.")
            st.info("Limitation: these dataset associations do not establish causation and should not be treated as clinical evidence or population-wide prevalence estimates.")

        with research_tab:
            st.markdown("**Demonstrating a Big Data analytics workflow**")
            st.write("The project demonstrates the use of PySpark for data preparation and large-scale processing, a trained regression model for estimating addiction levels, and Streamlit with interactive visualisations for communicating analytical results.")
            st.info("Researchers can use the presented workflow and findings as a reference point for further investigation, while considering dataset quality, feature limitations and model evaluation results.")

        st.markdown("### Practical recommendations")
        recommendation_cols = st.columns(3)
        with recommendation_cols[0]:
            st.markdown("**Balanced gaming routine**")
            st.write("Encourage planned gaming periods, regular breaks and a balance with daily responsibilities.")
        with recommendation_cols[1]:
            st.markdown("**Healthy digital habits**")
            st.write("Pay attention to late-night gaming, sleep routines, screen time and exposure to toxic interactions.")
        with recommendation_cols[2]:
            st.markdown("**Evidence-aware decisions**")
            st.write("Use dashboard findings as supplementary insights and avoid interpreting predictions as medical diagnoses.")

        st.caption("Methodological note: correlation indicates association rather than causation. Predicted addiction scores are model estimates for educational and analytical purposes, not clinical diagnoses.")

# ---------------------------------------------------------
# Page 7: About
# ---------------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<p class="main-title">About the Project</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        ### In Simple Words

        This dashboard looks at a very large set of gaming records.
        It shows how much people play, how they sleep, exercise and feel,
        and how this relates to an addiction score from 0 to 10.
        You can explore the charts, try the prediction page with your own
        habits, and read what the findings mean for gamers, parents,
        health workers and researchers.

        ### Project Title

        **Big Data Analytics and Visualization of Gaming
        Behaviours and Impact on Mental Health**

        ### What the System Does

        - Prepares a very large set of records using big data tools
        - Explores the data to find patterns
        - Shows the patterns in charts you can change
        - Uses a model that estimates an addiction score from 0 to 10
        - Gives simple suggestions based on your answers

        ### What the Prediction Uses

        The score is estimated from seven things: daily gaming hours,
        weekly sessions, night gaming, toxic gaming exposure, sleep,
        exercise and total screen time. Age and the mental health
        scores are not used to make the prediction.

        ### Please Remember

        All results are for education and awareness. They are not a
        medical diagnosis. The charts show patterns, and a pattern does
        not prove that one thing causes another. If gaming is affecting
        your life, please speak to a professional you trust.
        """
    )

    with st.expander("Glossary: words used in this dashboard"):
        st.markdown(
            "- **Addiction score:** a number from 0 to 10 in the dataset. Higher means a higher addiction level.\n"
            "- **Low, Moderate, High:** groups of the score (up to 3, above 3 to 6, above 6).\n"
            "- **Correlation or link strength:** a number from -1 to 1 showing whether two things rise together (near 1), "
            "move in opposite directions (near -1) or are unrelated (near 0). It does not prove one causes the other.\n"
            "- **Histogram (bar chart):** shows how many records fall in each range of values.\n"
            "- **Box plot:** shows the middle half of the values in a box, with a line at the middle value.\n"
            "- **Prediction:** an estimate made by a model that learned patterns from the dataset. It is not a diagnosis."
        )

    with st.expander("Data dictionary: what each variable means"):
        dictionary = pd.DataFrame(
            [(format_variable_name(name), text) for name, text in VARIABLE_INFO.items()],
            columns=["Variable", "Meaning"]
        )
        st.dataframe(dictionary, use_container_width=True, hide_index=True)
