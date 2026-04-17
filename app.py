# =============================================================================
#  DataOps Cleaner  |  app.py
#  Run : streamlit run app.py
# =============================================================================

import io
import sys
import os
import tempfile
import traceback

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Safe import of the pipeline
# ---------------------------------------------------------------------------
_PIPELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cleaning_pipeline.py")


def _import_pipeline_functions():
    """Dynamically import only the functions from data_cleaning_pipeline.py."""
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location("data_cleaning_pipeline", _PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot locate pipeline at: {_PIPELINE_PATH}")

    mod = types.ModuleType("data_cleaning_pipeline")
    mod.__spec__ = spec
    mod.__file__ = _PIPELINE_PATH

    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.stdout = old_stdout

    return mod


try:
    _pipeline = _import_pipeline_functions()
    load_data               = _pipeline.load_data
    handling_missing        = _pipeline.handling_missing
    fix_types               = _pipeline.fix_types
    remove_dublicates       = _pipeline.remove_dublicates
    remove_outliers         = _pipeline.remove_outliers
    standardize_column_name = _pipeline.standardize_column_name
    drop_empty_columns      = _pipeline.drop_empty_columns
    save_data               = _pipeline.save_data
    full_pipeline           = _pipeline.full_pipeline
    PIPELINE_LOADED = True
    _PIPELINE_ERROR = ""
except Exception as _e:
    PIPELINE_LOADED = False
    _PIPELINE_ERROR = str(_e)


# ===========================================================================
#  Page config  (MUST be the first Streamlit call)
# ===========================================================================
st.set_page_config(
    page_title="DataOps Cleaner | Enterprise Data Cleaning Platform",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ===========================================================================
#  Session-state initialisation
# ===========================================================================
NAV_PAGES = ["Upload Data", "Data Overview", "Cleaning Results", "Export"]
NAV_ICONS = {
    "Upload Data":     "⬆",
    "Data Overview":   "📊",
    "Cleaning Results":"✨",
    "Export":          "⬇",
}


def _init_state():
    defaults = {
        "raw_df":          None,
        "clean_df":        None,
        "file_name":       None,
        "pipeline_ran":    False,
        "pipeline_error":  None,
        "page":            "Upload Data",
        "_uploaded_bytes": None,
        "_uploaded_name":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ===========================================================================
#  CSS — Enterprise / Corporate Design System
# ===========================================================================
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

* { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ── Root Variables ── */
:root {
    --bg-primary:    #0a0e1a;
    --bg-secondary:  #0f1525;
    --bg-surface:    #141c2e;
    --bg-elevated:   #1a2540;
    --accent:        #3b82f6;
    --accent-light:  #60a5fa;
    --accent-dark:   #2563eb;
    --success:       #10b981;
    --warning:       #f59e0b;
    --danger:        #ef4444;
    --text-primary:  #f1f5f9;
    --text-secondary:#94a3b8;
    --text-muted:    #64748b;
    --border:        rgba(59,130,246,0.12);
    --border-hover:  rgba(59,130,246,0.30);
    --shadow-sm:     0 1px 3px rgba(0,0,0,0.4);
    --shadow-md:     0 4px 16px rgba(0,0,0,0.5);
    --shadow-lg:     0 8px 32px rgba(0,0,0,0.6);
    --radius-sm:     6px;
    --radius-md:     10px;
    --radius-lg:     16px;
}

/* ── App Background ── */
.stApp {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary);
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer { visibility: hidden !important; }
header[data-testid="stHeader"] { visibility: hidden !important; height: 0 !important; }

/* ── Completely hide sidebar ── */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
section[data-testid="stSidebar"] {
    display: none !important;
    width: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
}
[data-testid="stAppViewContainer"] > .main {
    margin-left: 0 !important;
}

/* ── Main content area — clear space for fixed navbar ── */
.block-container {
    padding-top: 88px !important;
    padding-left: 40px !important;
    padding-right: 40px !important;
    max-width: 1400px !important;
}

/* ════════════════════════════════════════════
   FIXED TOP NAVIGATION BAR
════════════════════════════════════════════ */
#fixed-topnav {
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 64px;
    z-index: 99999;
    background: rgba(9, 12, 22, 0.97);
    backdrop-filter: blur(20px) saturate(180%);
    -webkit-backdrop-filter: blur(20px) saturate(180%);
    border-bottom: 1px solid rgba(59,130,246,0.15);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 32px;
    box-shadow: 0 4px 32px rgba(0,0,0,0.6);
}

/* Animated shimmer accent line */
#fixed-topnav::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #1d4ed8 0%, #3b82f6 25%, #60a5fa 50%, #a78bfa 75%, #3b82f6 100%);
    background-size: 300% 100%;
    animation: shimmer 4s linear infinite;
}
@keyframes shimmer {
    0%   { background-position: 300% 0; }
    100% { background-position: -300% 0; }
}

/* ── Brand (left) ── */
.topnav-brand {
    display: flex;
    align-items: center;
    gap: 13px;
    flex-shrink: 0;
    margin-right: 40px;
}
.topnav-logo-box {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.9rem; color: #fff;
    letter-spacing: -1px;
    box-shadow: 0 0 14px rgba(59,130,246,0.5);
    flex-shrink: 0;
    transition: box-shadow 0.3s, transform 0.3s;
}
.topnav-logo-box:hover {
    box-shadow: 0 0 24px rgba(59,130,246,0.8);
    transform: scale(1.06);
}
.topnav-title {
    font-size: 1.02rem; font-weight: 700;
    color: #f1f5f9; letter-spacing: -0.3px;
    line-height: 1.2; white-space: nowrap;
}
.topnav-sub {
    font-size: 0.66rem; color: #4b5e7a; letter-spacing: 0.3px;
}

/* ── Center nav links ── */
.topnav-links {
    display: flex;
    align-items: center;
    gap: 4px;
    flex: 1;
    justify-content: center;
}
.topnav-link {
    position: relative;
    display: flex; align-items: center; gap: 7px;
    padding: 7px 16px;
    border-radius: 8px;
    font-size: 0.85rem; font-weight: 500;
    color: #64748b;
    cursor: pointer;
    text-decoration: none !important;
    transition: color 0.2s, background 0.2s, border-color 0.2s;
    white-space: nowrap;
    border: 1px solid transparent;
    letter-spacing: 0.1px;
    user-select: none;
}
.topnav-link .nav-icon { font-size: 0.9rem; transition: transform 0.2s; }
.topnav-link:hover {
    color: #cbd5e1;
    background: rgba(59,130,246,0.08);
    border-color: rgba(59,130,246,0.12);
}
.topnav-link:hover .nav-icon { transform: scale(1.15); }
.topnav-link.active {
    color: #f1f5f9;
    background: rgba(59,130,246,0.14);
    border-color: rgba(59,130,246,0.3);
    font-weight: 600;
}
.topnav-link.active::after {
    content: '';
    position: absolute;
    bottom: -1px; left: 20%; right: 20%;
    height: 2px;
    background: linear-gradient(90deg, #3b82f6, #60a5fa);
    border-radius: 2px 2px 0 0;
}

/* ── Right side ── */
.topnav-right {
    display: flex; align-items: center; gap: 12px;
    flex-shrink: 0; margin-left: 32px;
}
.topnav-status-chip {
    display: flex; align-items: center; gap: 6px;
    padding: 5px 13px; border-radius: 99px;
    font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.2px; white-space: nowrap;
}
.topnav-status-chip.no-file {
    background: rgba(100,116,139,0.1);
    border: 1px solid rgba(100,116,139,0.2);
    color: #64748b;
}
.topnav-status-chip.file-loaded {
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.25);
    color: #34d399;
}
.topnav-status-chip.cleaned {
    background: rgba(59,130,246,0.1);
    border: 1px solid rgba(59,130,246,0.25);
    color: #93c5fd;
}
.topnav-status-dot {
    width: 6px; height: 6px;
    border-radius: 50%; flex-shrink: 0;
}
.dot-grey  { background: #64748b; }
.dot-green {
    background: #10b981;
    box-shadow: 0 0 6px rgba(16,185,129,0.7);
    animation: pulse-green 2s infinite;
}
.dot-blue  {
    background: #3b82f6;
    box-shadow: 0 0 6px rgba(59,130,246,0.7);
    animation: pulse-blue 2s infinite;
}
@keyframes pulse-green {
    0%,100% { box-shadow: 0 0 4px rgba(16,185,129,0.6); }
    50%      { box-shadow: 0 0 10px rgba(16,185,129,1.0); }
}
@keyframes pulse-blue {
    0%,100% { box-shadow: 0 0 4px rgba(59,130,246,0.6); }
    50%      { box-shadow: 0 0 10px rgba(59,130,246,1.0); }
}
.topnav-enterprise-badge {
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.25);
    color: #93c5fd;
    font-size: 0.62rem; font-weight: 700;
    letter-spacing: 1.2px; text-transform: uppercase;
    padding: 4px 10px; border-radius: 99px;
}

/* ════════════════════════════════════════════
   Metric cards
════════════════════════════════════════════ */
[data-testid="metric-container"] {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 20px 24px;
    transition: border-color 0.2s, transform 0.2s;
    position: relative; overflow: hidden;
}
[data-testid="metric-container"]::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent-light));
    opacity: 0; transition: opacity 0.2s;
}
[data-testid="metric-container"]:hover { border-color: var(--border-hover); transform: translateY(-2px); }
[data-testid="metric-container"]:hover::before { opacity: 1; }
[data-testid="stMetricLabel"]  { color: var(--text-muted) !important; font-size: 0.75rem !important; font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.8px; }
[data-testid="stMetricValue"]  { color: var(--text-primary) !important; font-size: 1.8rem !important; font-weight: 700 !important; letter-spacing: -0.5px; }
[data-testid="stMetricDelta"]  { font-size: 0.78rem !important; font-weight: 500 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    gap: 2px; padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: var(--radius-sm);
    color: var(--text-secondary);
    font-weight: 500; font-size: 0.85rem;
    transition: all 0.15s; letter-spacing: 0.2px;
}
.stTabs [aria-selected="true"] { background: var(--accent) !important; color: #fff !important; }

/* ── Primary Button ── */
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important; font-size: 0.875rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s !important;
    box-shadow: 0 2px 8px rgba(59,130,246,0.35) !important;
}
.stButton > button:hover {
    background: var(--accent-dark) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(59,130,246,0.5) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Download Button ── */
.stDownloadButton > button {
    background: var(--success) !important;
    color: #fff !important; border: none !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important; font-size: 0.875rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 2px 8px rgba(16,185,129,0.35) !important;
}
.stDownloadButton > button:hover {
    background: #059669 !important; transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(16,185,129,0.5) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: var(--bg-surface);
    border: 2px dashed var(--border-hover);
    border-radius: var(--radius-lg); padding: 32px;
    transition: border-color 0.2s, background 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent);
    background: rgba(59,130,246,0.04);
}
[data-testid="stFileUploaderDropzone"] { color: var(--text-secondary) !important; }

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border-radius: var(--radius-md);
    border: 1px solid var(--border); overflow: hidden;
}

/* ── Expanders ── */
details {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}
summary { color: var(--text-secondary) !important; font-weight: 500 !important; }

/* ── Alerts ── */
.stAlert { border-radius: var(--radius-md) !important; border-left-width: 3px !important; }

/* ── Divider ── */
hr { border: none !important; border-top: 1px solid var(--border) !important; margin: 24px 0 !important; }

/* ── Spinner ── */
.stSpinner { color: var(--accent) !important; }

/* ════════════════════════════════════════════
   Custom Layout Components
════════════════════════════════════════════ */
.page-header { padding: 32px 0 24px; border-bottom: 1px solid var(--border); margin-bottom: 32px; }
.page-header h1 { font-size: 1.75rem; font-weight: 700; color: var(--text-primary); margin: 0 0 4px; letter-spacing: -0.4px; }
.page-header p  { font-size: 0.9rem; color: var(--text-muted); margin: 0; }

.section-heading {
    font-size: 0.72rem; font-weight: 700;
    letter-spacing: 1.0px; text-transform: uppercase;
    color: var(--text-muted); margin-bottom: 12px; margin-top: 28px;
}

.badge {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 10px; border-radius: 99px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.3px;
}
.badge-green { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.25); }
.badge-red   { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.25); }
.badge-blue  { background: rgba(59,130,246,0.15); color: #93c5fd; border: 1px solid rgba(59,130,246,0.25); }
.badge-amber { background: rgba(245,158,11,0.15); color: #fcd34d; border: 1px solid rgba(245,158,11,0.25); }

.col-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
    background: var(--bg-elevated); border: 1px solid var(--border);
    color: var(--accent-light); padding: 3px 8px; border-radius: 4px; margin: 2px;
}

.panel-label {
    font-size: 0.72rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.8px;
    padding: 6px 12px; border-radius: var(--radius-sm);
    display: inline-block; margin-bottom: 12px;
}
.panel-before { background: rgba(239,68,68,0.12);  color: #f87171; }
.panel-after  { background: rgba(16,185,129,0.12); color: #34d399; }

.app-footer {
    font-size: 0.72rem; color: var(--text-muted);
    padding: 20px 0; text-align: center;
    border-top: 1px solid var(--border); margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)


# ===========================================================================
#  Helper utilities
# ===========================================================================
@st.cache_data(show_spinner=False)
def _compute_profile(df_json: str) -> dict:
    # orient='split' correctly round-trips NaN values;
    # the default orient fills missing numerics with 0 in pd.read_json.
    df = pd.read_json(io.StringIO(df_json), orient="split")
    num_cols  = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols  = df.select_dtypes(include="object").columns.tolist()
    date_cols = df.select_dtypes(include="datetime").columns.tolist()

    missing     = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    outlier_flags = {}
    for col in num_cols:
        series = df[col].dropna()
        if series.empty:
            outlier_flags[col] = 0
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        outlier_flags[col] = n_out

    return {
        "shape":       df.shape,
        "num_cols":    num_cols,
        "cat_cols":    cat_cols,
        "date_cols":   date_cols,
        "missing":     missing.to_dict(),
        "missing_pct": missing_pct.to_dict(),
        "duplicates":  int(df.duplicated().sum()),
        "outliers":    outlier_flags,
        "dtypes":      df.dtypes.astype(str).to_dict(),
        "describe":    df.describe(include="all").to_dict(),
    }


def _run_pipeline(uploaded_file):
    suffix = ".csv" if uploaded_file.name.endswith(".csv") else ".xlsx"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            df = full_pipeline(tmp_path)
        finally:
            sys.stdout = old_stdout

        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return df, None
    except Exception:
        return None, traceback.format_exc()


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _colour_missing(val):
    """Cell-level styler: red for > 0, green otherwise."""
    if isinstance(val, (int, float)) and val > 0:
        return "color: #f87171; font-weight: 600"
    return "color: #34d399"


def _page_header(title: str, subtitle: str = ""):
    subtitle_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
#  Top Navigation  — pure HTML + Streamlit button routing
# ===========================================================================
def render_topnav():
    """
    Render the fixed top navbar.
    Navigation is handled via *invisible* st.button widgets whose clicks update
    session_state.page and trigger a rerun. The visual nav items execute those
    buttons via JS querySelector so no postMessage iframe hacks are needed.
    """
    current = st.session_state.page

    # ── Status chip ─────────────────────────────────────────────────────────
    if st.session_state.pipeline_ran and st.session_state.clean_df is not None:
        r2, c2 = st.session_state.clean_df.shape
        status_html = (
            f'<div class="topnav-status-chip cleaned">'
            f'<span class="topnav-status-dot dot-blue"></span>'
            f'Cleaned &nbsp;{r2:,}&times;{c2}'
            f'</div>'
        )
    elif st.session_state.raw_df is not None:
        fname = st.session_state.file_name or "file"
        r, c  = st.session_state.raw_df.shape
        short = fname if len(fname) <= 18 else fname[:15] + "…"
        status_html = (
            f'<div class="topnav-status-chip file-loaded">'
            f'<span class="topnav-status-dot dot-green"></span>'
            f'{short} &nbsp;{r:,}&times;{c}'
            f'</div>'
        )
    else:
        status_html = (
            '<div class="topnav-status-chip no-file">'
            '<span class="topnav-status-dot dot-grey"></span>'
            'No file loaded'
            '</div>'
        )

    # ── Pipeline badge ───────────────────────────────────────────────────────
    pipeline_dot = (
        '<span style="color:#10b981;font-size:0.68rem;" title="Pipeline Connected">● Connected</span>'
        if PIPELINE_LOADED else
        '<span style="color:#ef4444;font-size:0.68rem;" title="Pipeline Unavailable">● Unavailable</span>'
    )

    # ── Nav link HTML ────────────────────────────────────────────────────────
    links_html = ""
    for pg in NAV_PAGES:
        icon       = NAV_ICONS[pg]
        active_cls = " active" if pg == current else ""
        btn_key    = f"_stnavbtn_{pg.replace(' ', '_')}"
        links_html += (
            f'<div class="topnav-link{active_cls}" '
            f'id="navlink-{pg.replace(" ", "-").lower()}" '
            f'onclick="triggerNavBtn(\'{btn_key}\')">'
            f'<span class="nav-icon">{icon}</span>{pg}'
            f'</div>'
        )

    # ── Render the fixed navbar HTML ─────────────────────────────────────────
    st.markdown(f"""
    <div id="fixed-topnav">
        <div class="topnav-brand">
            <div class="topnav-logo-box">DO</div>
            <div>
                <div class="topnav-title">DataOps Cleaner</div>
                <div class="topnav-sub">Enterprise &nbsp;·&nbsp; {pipeline_dot}</div>
            </div>
        </div>
        <div class="topnav-links">
            {links_html}
        </div>
        <div class="topnav-right">
            {status_html}
            <div class="topnav-enterprise-badge">v2.0</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Hidden Streamlit proxy buttons — one per page ─────────────────────────
    # They are rendered off-screen so they don't affect layout.
    st.markdown("""
    <style>
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] > div > div > div > button._stnavbtn_ {
        position: fixed !important;
        top: -9999px !important; left: -9999px !important;
        width: 1px !important; height: 1px !important;
        opacity: 0 !important; pointer-events: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

    nav_cols = st.columns(len(NAV_PAGES))
    for i, pg in enumerate(NAV_PAGES):
        btn_key = f"_stnavbtn_{pg.replace(' ', '_')}"
        with nav_cols[i]:
            if st.button(pg, key=btn_key, use_container_width=True):
                st.session_state.page = pg
                st.rerun()

    # ── JS: wire visual links → hidden Streamlit buttons ────────────────────
    # triggerNavBtn finds the button by its data-testid sibling text and clicks it.
    st.markdown("""
    <script>
    function triggerNavBtn(btnKey) {
        // Find all buttons and match by aria-label or inner text
        var allButtons = Array.from(document.querySelectorAll('button'));
        var target = allButtons.find(function(b) {
            return b.innerText.trim() !== '' &&
                   btnKey.includes(b.innerText.trim().replace(/ /g, '_'));
        });
        if (target) {
            target.click();
        }
    }
    // Hide proxy buttons from layout without removing them from DOM
    (function hideProxyButtons() {
        var style = document.createElement('style');
        style.textContent = [
            'div[data-testid="column"] > div[data-testid="stVerticalBlock"] > div > div > div > button {',
            '  position: fixed !important;',
            '  top: -9999px !important; left: -9999px !important;',
            '  width: 1px !important; height: 1px !important;',
            '  opacity: 0 !important; pointer-events: auto !important;',
            '}'
        ].join('\\n');
        document.head.appendChild(style);
    })();
    </script>
    """, unsafe_allow_html=True)

    return st.session_state.page


# ===========================================================================
#  Page 1 — Upload Data
# ===========================================================================
def page_upload():
    _page_header(
        "Upload Dataset",
        "Import a structured dataset in CSV or Excel format to begin processing.",
    )

    uploaded = st.file_uploader(
        label="Select or drag a file",
        type=["csv", "xlsx"],
        help="Accepted formats: CSV (.csv) and Excel (.xlsx). Maximum file size: 200 MB.",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        if uploaded.size == 0:
            st.error("The uploaded file is empty. Please provide a valid dataset file.")
            return

        try:
            if uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
        except Exception as e:
            st.error(f"Failed to parse file: {e}")
            return

        if df.empty:
            st.error("The file was read successfully but contains no data rows.")
            return

        # Persist to session state
        st.session_state.raw_df          = df
        st.session_state.file_name       = uploaded.name
        st.session_state.pipeline_ran    = False
        st.session_state.clean_df        = None
        st.session_state.pipeline_error  = None
        st.session_state._uploaded_bytes = uploaded.getvalue()
        st.session_state._uploaded_name  = uploaded.name

        st.success(f"✅ File **{uploaded.name}** imported successfully.")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows",    f"{df.shape[0]:,}")
        col2.metric("Total Columns", f"{df.shape[1]}")
        col3.metric("File Size",     f"{uploaded.size / 1024:.1f} KB")
        col4.metric("Missing Cells", f"{int(df.isnull().sum().sum()):,}")

        st.markdown('<div class="section-heading">Data Preview — First 10 Rows</div>', unsafe_allow_html=True)
        st.dataframe(df.head(10), width='stretch')

        st.markdown('<div class="section-heading">Column Schema</div>', unsafe_allow_html=True)
        col_info = pd.DataFrame({
            "Column":         df.columns.tolist(),
            "Data Type":      df.dtypes.astype(str).tolist(),
            "Non-Null Count": df.notnull().sum().tolist(),
            "Null Count":     df.isnull().sum().tolist(),
            "Null %":         (df.isnull().mean() * 100).round(2).tolist(),
            "Cardinality":    df.nunique().tolist(),
        })
        st.dataframe(col_info, width='stretch', hide_index=True)

    else:
        st.markdown("""
        <div style="
            text-align:center; padding: 60px 40px;
            color: #475569; font-size: 0.9rem; line-height: 1.7;
        ">
            <div style="font-size:2.5rem;margin-bottom:16px;opacity:0.35;">🗂️</div>
            <div style="font-weight:600;color:#64748b;margin-bottom:6px;font-size:1rem;">No file selected</div>
            <div>Drag and drop a CSV or Excel file above, or click <strong>Browse Files</strong> to get started.</div>
        </div>
        """, unsafe_allow_html=True)


# ===========================================================================
#  Page 2 — Data Overview
# ===========================================================================
def page_overview():
    _page_header(
        "Data Overview",
        "Comprehensive statistical profile and quality assessment of the loaded dataset.",
    )

    df = st.session_state.raw_df
    if df is None:
        st.warning("No dataset is currently loaded. Please upload a file from the **Upload Data** page.")
        return

    # orient='split' keeps NaN values through the JSON round-trip
    profile = _compute_profile(df.to_json(orient="split"))
    total_missing       = sum(profile["missing"].values())
    missing_pct_overall = total_missing / max(df.shape[0] * df.shape[1], 1) * 100

    # ── Overview CSS ─────────────────────────────────────────────────────────
    st.markdown("""
    <style>
    .kpi-strip{display:flex;gap:16px;margin-bottom:28px;flex-wrap:wrap;}
    .kpi-card{flex:1;min-width:160px;background:linear-gradient(135deg,#141c2e,#1a2540);
      border:1px solid rgba(59,130,246,.14);border-radius:14px;padding:20px 24px;
      position:relative;overflow:hidden;transition:transform .2s,border-color .2s;}
    .kpi-card:hover{transform:translateY(-3px);border-color:rgba(59,130,246,.35);}
    .kpi-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;border-radius:14px 14px 0 0;}
    .kpi-card.blue::before {background:linear-gradient(90deg,#3b82f6,#60a5fa);}
    .kpi-card.green::before{background:linear-gradient(90deg,#10b981,#34d399);}
    .kpi-card.amber::before{background:linear-gradient(90deg,#f59e0b,#fcd34d);}
    .kpi-card.red::before  {background:linear-gradient(90deg,#ef4444,#f87171);}
    .kpi-icon{font-size:1.4rem;margin-bottom:8px;opacity:.85;}
    .kpi-val{font-size:2rem;font-weight:800;color:#f1f5f9;letter-spacing:-1px;line-height:1;}
    .kpi-lbl{font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:.9px;color:#64748b;margin-top:6px;}
    .kpi-sub{font-size:.7rem;color:#475569;margin-top:4px;}

    .ov-panel{background:#0f1525;border:1px solid rgba(59,130,246,.10);border-radius:14px;padding:22px 26px;margin-bottom:18px;}
    .ov-panel-title{font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:1px;
      color:#3b82f6;margin-bottom:16px;padding-bottom:10px;border-bottom:1px solid rgba(59,130,246,.12);}

    .ct-card{background:#141c2e;border:1px solid rgba(59,130,246,.12);border-radius:10px;padding:16px 18px;}
    .ct-header{display:flex;align-items:center;gap:8px;font-size:.78rem;font-weight:700;
      text-transform:uppercase;letter-spacing:.7px;margin-bottom:12px;padding-bottom:10px;
      border-bottom:1px solid rgba(255,255,255,.05);}
    .ct-count{margin-left:auto;font-size:.72rem;font-weight:600;padding:3px 10px;border-radius:99px;}
    .ct-num .ct-header{color:#60a5fa;} .ct-num .ct-count{background:rgba(59,130,246,.15);color:#93c5fd;}
    .ct-cat .ct-header{color:#34d399;} .ct-cat .ct-count{background:rgba(16,185,129,.15);color:#6ee7b7;}
    .ct-dat .ct-header{color:#a78bfa;} .ct-dat .ct-count{background:rgba(167,139,250,.15);color:#c4b5fd;}

    .chip{display:inline-block;font-family:'JetBrains Mono',monospace;font-size:.75rem;
      padding:4px 10px;border-radius:6px;margin:3px 2px;line-height:1.4;}
    .chip-n{background:rgba(59,130,246,.10);border:1px solid rgba(59,130,246,.22);color:#93c5fd;}
    .chip-c{background:rgba(16,185,129,.10);border:1px solid rgba(16,185,129,.22);color:#6ee7b7;}
    .chip-d{background:rgba(167,139,250,.10);border:1px solid rgba(167,139,250,.22);color:#c4b5fd;}
    .chip-none{color:#475569;font-style:italic;font-size:.78rem;}

    .sr{display:flex;align-items:center;padding:10px 14px;border-bottom:1px solid rgba(255,255,255,.04);gap:10px;transition:background .15s;}
    .sr:last-child{border-bottom:none;}
    .sr:hover{background:rgba(59,130,246,.05);border-radius:6px;}
    .sr-name{font-family:'JetBrains Mono',monospace;font-size:.79rem;color:#93c5fd;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
    .sr-dtype{font-size:.72rem;padding:3px 10px;border-radius:99px;background:rgba(59,130,246,.1);border:1px solid rgba(59,130,246,.2);color:#60a5fa;flex-shrink:0;}
    .sr-nn{font-size:.72rem;color:#64748b;width:100px;text-align:right;flex-shrink:0;}
    .bw{height:6px;border-radius:3px;overflow:hidden;flex-shrink:0;background:rgba(255,255,255,.06);}
    .bf{height:6px;border-radius:3px;}

    .mr{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid rgba(255,255,255,.04);transition:background .15s;}
    .mr:hover{background:rgba(59,130,246,.04);border-radius:6px;}
    .mr-name{font-family:'JetBrains Mono',monospace;font-size:.79rem;color:#cbd5e1;width:150px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
    .mr-bw{flex:1;height:8px;background:rgba(255,255,255,.06);border-radius:4px;overflow:hidden;}
    .mr-bf{height:8px;border-radius:4px;}
    .mr-cnt{font-size:.75rem;font-weight:600;width:60px;text-align:right;flex-shrink:0;}
    .mr-pct{font-size:.72rem;color:#64748b;width:52px;text-align:right;flex-shrink:0;}
    .mr-badge{font-size:.68rem;font-weight:700;padding:2px 8px;border-radius:99px;flex-shrink:0;}

    .sc{background:#141c2e;border:1px solid rgba(59,130,246,.12);border-radius:10px;padding:16px 20px;margin-bottom:12px;}
    .sc-title{font-family:'JetBrains Mono',monospace;font-size:.8rem;color:#60a5fa;font-weight:600;margin-bottom:12px;padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,.05);}
    .sc-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;}
    .sc-item{text-align:center;padding:10px 4px;background:rgba(59,130,246,.04);border-radius:8px;border:1px solid rgba(59,130,246,.08);}
    .sc-val{font-size:1rem;font-weight:700;color:#f1f5f9;letter-spacing:-.3px;}
    .sc-lbl{font-size:.63rem;text-transform:uppercase;letter-spacing:.7px;color:#64748b;margin-top:4px;}

    .or{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid rgba(255,255,255,.04);transition:background .15s;}
    .or:hover{background:rgba(59,130,246,.04);border-radius:6px;}
    .or-name{font-family:'JetBrains Mono',monospace;font-size:.79rem;color:#cbd5e1;width:170px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;}
    .or-bw{flex:1;height:8px;background:rgba(255,255,255,.06);border-radius:4px;overflow:hidden;}
    .or-bf{height:8px;border-radius:4px;}
    .or-cnt{font-size:.75rem;font-weight:600;width:60px;text-align:right;flex-shrink:0;}
    .or-pct{font-size:.72rem;color:#64748b;width:52px;text-align:right;flex-shrink:0;}
    .or-badge{font-size:.68rem;font-weight:700;padding:2px 9px;border-radius:99px;flex-shrink:0;}
    </style>
    """, unsafe_allow_html=True)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _sev(pct):
        if pct == 0:  return "#10b981", "rgba(16,185,129,.15)", "#10b981", "Clean"
        if pct < 5:   return "#f59e0b", "rgba(245,158,11,.15)",  "#f59e0b", "Low"
        if pct < 20:  return "#f97316", "rgba(249,115,22,.15)",  "#f97316", "Medium"
        return             "#ef4444", "rgba(239,68,68,.15)",    "#ef4444", "High"

    miss_color = "#ef4444" if total_missing > 0 else "#10b981"
    dup_color  = "#f59e0b" if profile["duplicates"] > 0 else "#10b981"

    # ── KPI strip ─────────────────────────────────────────────────────────────
    kpi_card_class = 'red' if total_missing > 0 else 'green'
    kpi_miss_icon  = '⚠️'  if total_missing > 0 else '✅'
    kpi_dup_class  = 'amber' if profile["duplicates"] > 0 else 'green'
    kpi_dup_icon   = '♊'   if profile["duplicates"] > 0 else '✅'
    dup_pct        = profile["duplicates"] / max(profile["shape"][0], 1) * 100

    st.markdown(f"""
    <div class="kpi-strip">
      <div class="kpi-card blue">
        <div class="kpi-icon">📋</div>
        <div class="kpi-val">{profile['shape'][0]:,}</div>
        <div class="kpi-lbl">Total Rows</div>
        <div class="kpi-sub">{profile['shape'][1]} columns detected</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-icon">🔢</div>
        <div class="kpi-val">{len(profile['num_cols'])}</div>
        <div class="kpi-lbl">Numeric Columns</div>
        <div class="kpi-sub">{len(profile['cat_cols'])} text &middot; {len(profile['date_cols'])} date</div>
      </div>
      <div class="kpi-card {kpi_card_class}">
        <div class="kpi-icon">{kpi_miss_icon}</div>
        <div class="kpi-val" style="color:{miss_color};">{total_missing:,}</div>
        <div class="kpi-lbl">Missing Values</div>
        <div class="kpi-sub">{missing_pct_overall:.1f}% of all cells</div>
      </div>
      <div class="kpi-card {kpi_dup_class}">
        <div class="kpi-icon">{kpi_dup_icon}</div>
        <div class="kpi-val" style="color:{dup_color};">{profile['duplicates']:,}</div>
        <div class="kpi-lbl">Duplicate Rows</div>
        <div class="kpi-sub">{dup_pct:.1f}% of rows</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["\U0001f3f7\ufe0f  Column Types", "\U0001f50d  Missing Values",
         "\U0001f4ca  Descriptive Stats", "\U0001f4c8  Outlier Analysis"]
    )

    # ════ TAB 1 — Column Types ════════════════════════════════════════════════
    with tab1:
        def _chips(cols, cls):
            if not cols:
                return '<span class="chip-none">None detected</span>'
            return "".join(f'<span class="chip {cls}">{c}</span>' for c in cols)

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:22px;">
          <div class="ct-card ct-num">
            <div class="ct-header"><span>🔢</span>Numerical
              <span class="ct-count">{len(profile['num_cols'])}</span></div>
            <div style="line-height:2.1;">{_chips(profile['num_cols'], 'chip-n')}</div>
          </div>
          <div class="ct-card ct-cat">
            <div class="ct-header"><span>🔤</span>Categorical
              <span class="ct-count">{len(profile['cat_cols'])}</span></div>
            <div style="line-height:2.1;">{_chips(profile['cat_cols'], 'chip-c')}</div>
          </div>
          <div class="ct-card ct-dat">
            <div class="ct-header"><span>📅</span>Date / Datetime
              <span class="ct-count">{len(profile['date_cols'])}</span></div>
            <div style="line-height:2.1;">{_chips(profile['date_cols'], 'chip-d')}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        rows = ""
        for col_name, dtype in profile["dtypes"].items():
            nc   = profile["missing"].get(col_name, 0)
            nn   = df.shape[0] - nc
            npct = profile["missing_pct"].get(col_name, 0.0)
            bc   = "#ef4444" if npct > 0 else "#10b981"
            rows += (
                f'<div class="sr">'
                f'<span class="sr-name" title="{col_name}">{col_name}</span>'
                f'<span class="sr-dtype">{dtype}</span>'
                f'<span class="sr-nn">{nn:,} / {df.shape[0]:,}</span>'
                f'<div class="bw" style="width:80px;">'
                f'<div class="bf" style="width:{min(npct,100):.1f}%;background:{bc};"></div></div>'
                f'<span style="font-size:.7rem;color:#64748b;width:58px;text-align:right;flex-shrink:0;">'
                f'{npct:.1f}% null</span></div>'
            )
        st.markdown(
            '<div class="ov-panel">'
            '<div class="ov-panel-title">📂 Full Column Schema</div>'
            f'<div style="background:#141c2e;border-radius:10px;border:1px solid rgba(59,130,246,.10);overflow:hidden;">{rows}</div>'
            '</div>',
            unsafe_allow_html=True
        )

    # ════ TAB 2 — Missing Values ══════════════════════════════════════════════
    with tab2:
        miss_items = sorted(profile["missing"].items(), key=lambda x: x[1], reverse=True)
        affected   = sum(1 for _, v in miss_items if v > 0)

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:22px;">
          <div class="ov-panel" style="margin-bottom:0;text-align:center;">
            <div style="font-size:1.75rem;font-weight:800;color:{miss_color};">{total_missing:,}</div>
            <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.8px;color:#64748b;margin-top:6px;">Total Missing Cells</div>
          </div>
          <div class="ov-panel" style="margin-bottom:0;text-align:center;">
            <div style="font-size:1.75rem;font-weight:800;color:#f59e0b;">{affected}</div>
            <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.8px;color:#64748b;margin-top:6px;">Affected Columns</div>
          </div>
          <div class="ov-panel" style="margin-bottom:0;text-align:center;">
            <div style="font-size:1.75rem;font-weight:800;color:#60a5fa;">{missing_pct_overall:.2f}%</div>
            <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.8px;color:#64748b;margin-top:6px;">Overall Missing Rate</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        mrows = ""
        for col_name, cnt in miss_items:
            pct = profile["missing_pct"].get(col_name, 0.0)
            bar_col, badge_bg, badge_txt, label = _sev(pct)
            clr = bar_col if cnt > 0 else "#10b981"
            mrows += (
                f'<div class="mr">'
                f'<span class="mr-name" title="{col_name}">{col_name}</span>'
                f'<div class="mr-bw"><div class="mr-bf" style="width:{min(pct,100):.1f}%;background:{bar_col};"></div></div>'
                f'<span class="mr-cnt" style="color:{clr};">{cnt:,}</span>'
                f'<span class="mr-pct">{pct:.1f}%</span>'
                f'<span class="mr-badge" style="background:{badge_bg};color:{badge_txt};">{label}</span>'
                f'</div>'
            )
        st.markdown(
            '<div class="ov-panel">'
            '<div class="ov-panel-title">🔍 Missing Values by Column</div>'
            f'<div style="background:#141c2e;border-radius:10px;border:1px solid rgba(59,130,246,.10);overflow:hidden;">{mrows}</div>'
            '</div>',
            unsafe_allow_html=True
        )

    # ════ TAB 3 — Descriptive Statistics ════════════════════════════════════
    with tab3:
        if not profile["num_cols"]:
            st.info("No numerical columns detected in the dataset.")
        else:
            cards = ""
            for col in profile["num_cols"]:
                s    = df[col].describe()
                med  = df[col].median()
                skw  = df[col].skew()
                cntv = int(s["count"])
                cards += (
                    f'<div class="sc">'
                    f'<div class="sc-title">{col} '
                    f'<span style="font-weight:400;color:#475569;font-size:.72rem;">{cntv:,} non-null</span></div>'
                    f'<div class="sc-grid">'
                    f'<div class="sc-item"><div class="sc-val">{s["mean"]:.4g}</div><div class="sc-lbl">Mean</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{med:.4g}</div><div class="sc-lbl">Median</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{s["std"]:.4g}</div><div class="sc-lbl">Std Dev</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{skw:.3g}</div><div class="sc-lbl">Skewness</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{s["min"]:.4g}</div><div class="sc-lbl">Min</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{s["25%"]:.4g}</div><div class="sc-lbl">Q1</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{s["75%"]:.4g}</div><div class="sc-lbl">Q3</div></div>'
                    f'<div class="sc-item"><div class="sc-val">{s["max"]:.4g}</div><div class="sc-lbl">Max</div></div>'
                    f'</div></div>'
                )
            st.markdown(
                '<div class="ov-panel">'
                '<div class="ov-panel-title">📊 Per-Column Descriptive Statistics</div>'
                f'{cards}</div>',
                unsafe_allow_html=True
            )

    # ════ TAB 4 — Outlier Analysis ════════════════════════════════════════════
    with tab4:
        out_items    = sorted(profile["outliers"].items(), key=lambda x: x[1], reverse=True)
        total_out    = sum(v for _, v in out_items)
        affected_out = sum(1 for _, v in out_items if v > 0)
        max_out      = max((v for _, v in out_items), default=1) or 1
        out_miss_col = "#ef4444" if total_out > 0 else "#10b981"

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:22px;">
          <div class="ov-panel" style="margin-bottom:0;text-align:center;">
            <div style="font-size:1.75rem;font-weight:800;color:{out_miss_col};">{total_out:,}</div>
            <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.8px;color:#64748b;margin-top:6px;">Total Flagged Outliers</div>
          </div>
          <div class="ov-panel" style="margin-bottom:0;text-align:center;">
            <div style="font-size:1.75rem;font-weight:800;color:#f59e0b;">{affected_out}</div>
            <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.8px;color:#64748b;margin-top:6px;">Affected Columns</div>
          </div>
          <div class="ov-panel" style="margin-bottom:0;text-align:center;">
            <div style="font-size:1.75rem;font-weight:800;color:#60a5fa;">{len(profile['num_cols'])}</div>
            <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:.8px;color:#64748b;margin-top:6px;">Numeric Cols Scanned</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if not out_items or total_out == 0:
            st.success("✅ No outliers detected across all numerical columns.")
        else:
            orows = ""
            for col_name, cnt in out_items:
                pct = cnt / max(df.shape[0], 1) * 100
                _, badge_bg, badge_txt, label = _sev(pct)
                bar_w = cnt / max_out * 100
                orows += (
                    f'<div class="or">'
                    f'<span class="or-name" title="{col_name}">{col_name}</span>'
                    f'<div class="or-bw"><div class="or-bf" style="width:{bar_w:.1f}%;background:{badge_txt};"></div></div>'
                    f'<span class="or-cnt" style="color:{badge_txt};">{cnt:,}</span>'
                    f'<span class="or-pct">{pct:.1f}%</span>'
                    f'<span class="or-badge" style="background:{badge_bg};color:{badge_txt};">{label}</span>'
                    f'</div>'
                )
            st.markdown(
                '<div class="ov-panel">'
                '<div class="ov-panel-title">📈 Outlier Count by Column — IQR × 1.5 Method</div>'
                f'<div style="background:#141c2e;border-radius:10px;border:1px solid rgba(59,130,246,.10);overflow:hidden;">{orows}</div>'
                '</div>',
                unsafe_allow_html=True
            )
            st.caption(
                "⚡ Detection: IQR rule — values outside Q1−1.5×IQR or Q3+1.5×IQR are flagged. "
                "These rows will be removed during the cleaning pass."
            )





# ===========================================================================
#  Page 3 — Cleaning Results
# ===========================================================================
def page_cleaning():
    _page_header(
        "Cleaning Results",
        "Execute the automated cleaning pipeline and review before/after comparisons.",
    )

    if st.session_state.raw_df is None:
        st.warning("No dataset loaded. Please upload a file from the **Upload Data** page first.")
        return

    if not PIPELINE_LOADED:
        st.error(
            f"Pipeline module unavailable.\n\n"
            f"Ensure `data_cleaning_pipeline.py` is in the same directory as `app.py`.\n\n"
            f"**Error:** `{_PIPELINE_ERROR}`"
        )
        return

    col_btn, col_hint = st.columns([1, 4])
    with col_btn:
        clean_clicked = st.button("▶ Run Cleaning Pipeline", use_container_width=True)
    with col_hint:
        st.markdown(
            '<div style="padding-top:12px;font-size:0.82rem;color:#64748b;">'
            'Applies missing-value imputation, type coercion, duplicate removal, '
            'outlier filtering, and column standardisation.'
            '</div>',
            unsafe_allow_html=True,
        )

    if clean_clicked:
        uploaded_bytes = st.session_state.get("_uploaded_bytes")
        uploaded_name  = st.session_state.get("_uploaded_name", "data.csv")

        if uploaded_bytes is None:
            st.error("Upload bytes not found in session. Please re-upload the file.")
            return

        class _FakeFile:
            def __init__(self, data, name):
                self.name  = name
                self._data = data
            def getvalue(self):
                return self._data

        with st.spinner("Running pipeline — this may take a moment for large datasets…"):
            clean_df, err = _run_pipeline(_FakeFile(uploaded_bytes, uploaded_name))

        if err:
            st.session_state.pipeline_ran   = False
            st.session_state.pipeline_error = err
            st.error("The pipeline encountered an error. Details below:")
            st.code(err, language="python")
        else:
            st.session_state.clean_df       = clean_df
            st.session_state.pipeline_ran   = True
            st.session_state.pipeline_error = None
            st.success("✅ Pipeline completed successfully. Results are ready below.")

    # ── Results ──────────────────────────────────────────────────────────────
    if st.session_state.pipeline_ran and st.session_state.clean_df is not None:
        raw_df   = st.session_state.raw_df
        clean_df = st.session_state.clean_df

        st.markdown('<div class="section-heading">Before vs After — Key Metrics</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows",           f"{clean_df.shape[0]:,}",
                  delta=f"{clean_df.shape[0] - raw_df.shape[0]:+,}", delta_color="normal")
        m2.metric("Columns",        f"{clean_df.shape[1]}",
                  delta=f"{clean_df.shape[1] - raw_df.shape[1]:+}", delta_color="normal")
        m3.metric("Missing Values", f"{int(clean_df.isnull().sum().sum()):,}",
                  delta=f"{int(clean_df.isnull().sum().sum()) - int(raw_df.isnull().sum().sum()):+,}",
                  delta_color="inverse")
        m4.metric("Duplicate Rows", f"{int(clean_df.duplicated().sum()):,}",
                  delta=f"{int(clean_df.duplicated().sum()) - int(raw_df.duplicated().sum()):+,}",
                  delta_color="inverse")

        st.markdown("---")
        tab_prev, tab_miss, tab_cols = st.tabs(
            ["Side-by-Side Preview", "Missing Value Resolution", "Column Changes"]
        )

        with tab_prev:
            col_before, col_after = st.columns(2)
            with col_before:
                st.markdown('<span class="panel-label panel-before">Before Cleaning</span>', unsafe_allow_html=True)
                st.dataframe(raw_df.head(8), width='stretch')
            with col_after:
                st.markdown('<span class="panel-label panel-after">After Cleaning</span>', unsafe_allow_html=True)
                st.dataframe(clean_df.head(8), width='stretch')

        with tab_miss:
            raw_miss   = raw_df.isnull().sum()
            clean_miss = clean_df.reindex(columns=raw_df.columns).isnull().sum()
            comparison = pd.DataFrame({
                "Column":           raw_miss.index.tolist(),
                "Before (Missing)": raw_miss.values.tolist(),
                "After (Missing)":  clean_miss.values.tolist(),
                "Reduced By":       (raw_miss.values - clean_miss.values).tolist(),
            }).sort_values("Before (Missing)", ascending=False)
            styled_cmp = comparison.style.map(
                _colour_missing, subset=["Before (Missing)", "After (Missing)"]
            )
            st.dataframe(styled_cmp, width='stretch', hide_index=True)

        with tab_cols:
            raw_standardised = {c.strip().lower().replace(" ", "_") for c in raw_df.columns}
            clean_cols       = set(clean_df.columns)
            dropped          = raw_standardised - clean_cols
            added            = clean_cols - raw_standardised

            col_x, col_y = st.columns(2)
            with col_x:
                st.markdown(
                    f'<div class="section-heading">Dropped Columns ({len(dropped)})</div>',
                    unsafe_allow_html=True,
                )
                if dropped:
                    for c in sorted(dropped):
                        st.markdown(f'<span class="badge badge-red">&#8722;&nbsp;{c}</span>', unsafe_allow_html=True)
                else:
                    st.success("No columns were dropped.")
            with col_y:
                st.markdown(
                    f'<div class="section-heading">Output Columns ({len(clean_cols)})</div>',
                    unsafe_allow_html=True,
                )
                for c in sorted(clean_df.columns):
                    st.markdown(f'<span class="badge badge-green">&#10003;&nbsp;{c}</span>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-heading">Full Cleaned Dataset</div>', unsafe_allow_html=True)
        st.dataframe(clean_df, width='stretch')


# ===========================================================================
#  Page 4 — Export
# ===========================================================================
def page_download():
    _page_header(
        "Export Cleaned Data",
        "Download the processed dataset for use in downstream workflows or reporting tools.",
    )

    if st.session_state.clean_df is None:
        st.warning(
            "No cleaned dataset is available. "
            "Navigate to **Cleaning Results** and run the pipeline first."
        )
        return

    clean_df  = st.session_state.clean_df
    csv_bytes = _df_to_csv_bytes(clean_df)
    file_stem = os.path.splitext(st.session_state.file_name or "dataset")[0]
    out_name  = f"Cleaned_{file_stem}.csv"

    c1, c2, c3 = st.columns(3)
    c1.metric("Cleaned Rows",     f"{clean_df.shape[0]:,}")
    c2.metric("Output Columns",   f"{clean_df.shape[1]}")
    c3.metric("Output File Size", f"{len(csv_bytes) / 1024:.1f} KB")

    st.markdown("---")
    st.markdown('<div class="section-heading">Download</div>', unsafe_allow_html=True)

    dl_col, info_col = st.columns([1, 3])
    with dl_col:
        st.download_button(
            label="⬇ Download CSV",
            data=csv_bytes,
            file_name=out_name,
            mime="text/csv",
            use_container_width=True,
        )  # st.download_button still supports use_container_width
    with info_col:
        st.markdown(
            f'<div style="padding-top:12px;font-size:0.82rem;color:#64748b;">'
            f'Output file: <code style="color:#93c5fd;">{out_name}</code>&nbsp;&nbsp;|&nbsp;&nbsp;'
            f'Format: CSV · UTF-8 · comma-delimited · no index column'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown('<div class="section-heading">Dataset Preview — First 20 Rows</div>', unsafe_allow_html=True)
    st.dataframe(clean_df.head(20), width='stretch')

    with st.expander("Final Dataset — Descriptive Statistics"):
        num_cols = clean_df.select_dtypes(include=np.number).columns
        if len(num_cols):
            st.dataframe(clean_df[num_cols].describe().T, width='stretch')
        else:
            st.info("No numerical columns present in the cleaned dataset.")

    st.markdown(
        '<div class="app-footer">DataOps Cleaner &nbsp;&middot;&nbsp; '
        'Automated Data Quality Pipeline &nbsp;&middot;&nbsp; Enterprise Edition v2.0</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
#  Main entrypoint
# ===========================================================================
def main():
    if not PIPELINE_LOADED:
        st.error(
            f"**Pipeline module not found or could not be loaded.**\n\n"
            f"Ensure `data_cleaning_pipeline.py` is present in the same directory as `app.py`, "
            f"then restart the application.\n\n"
            f"**Error:** `{_PIPELINE_ERROR}`"
        )

    page = render_topnav()

    if page == "Upload Data":
        page_upload()
    elif page == "Data Overview":
        page_overview()
    elif page == "Cleaning Results":
        page_cleaning()
    elif page == "Export":
        page_download()


if __name__ == "__main__":
    main()
