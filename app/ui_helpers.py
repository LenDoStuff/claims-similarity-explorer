from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.chroma_store import collection_to_frame, get_collection
from src.config import AppConfig


def app_header_html(index_ready: bool) -> str:
    status_class = "app-status-ready" if index_ready else "app-status-needed"
    status_text = "Index ready" if index_ready else "Index needed"
    status_path = "M7.5 12.4 10.6 15.5 16.8 8.8" if index_ready else "M12 7.2v5l3.4 2"
    return f"""
    <header class="app-shell-header">
      <div class="app-brand">
        <div class="app-brand-mark" aria-hidden="true">
          <svg viewBox="0 0 64 64" role="img">
            <path d="M17 19 31 10l17 10-3 20-17 13-15-10z" />
            <path d="m17 19 11 34M17 19l28 21M31 10l14 30" />
            <circle cx="17" cy="19" r="5" />
            <circle cx="31" cy="10" r="5" />
            <circle cx="48" cy="20" r="5" />
            <circle cx="45" cy="40" r="5" />
            <circle cx="28" cy="53" r="5" />
          </svg>
        </div>
        <div class="app-brand-copy">
          <h1>Claims Similarity Explorer</h1>
        </div>
      </div>
      <div class="app-status {status_class}">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="10" />
          <path d="{status_path}" />
        </svg>
        <span>{status_text}</span>
      </div>
    </header>
    """


def page_intro_html(title: str, subtitle: str) -> str:
    return f"""
    <section class="app-page-intro">
      <h2>{title}</h2>
      <p>{subtitle}</p>
    </section>
    """


def local_data_version(config: AppConfig, model_key: str) -> str:
    parts = [
        str(path.stat().st_mtime_ns)
        for path in [
            config.index_manifest_path_for_model(model_key),
            config.clusters_path_for_model(model_key),
            config.cluster_map_path_for_model(model_key),
        ]
        if path.exists()
    ]
    return ":".join(parts) or "empty"


@st.cache_data(show_spinner=False)
def load_claims_frame(chroma_dir: str, collection_name: str, version: str) -> pd.DataFrame:
    collection = get_collection(Path(chroma_dir), collection_name)
    return collection_to_frame(collection)


def format_amount(value: float) -> str:
    return f"{value:,.0f}"


def pattern_claim_columns(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "claim_id",
        "document",
        "portfolio_pattern_id",
        "portfolio_pattern_status",
        "portfolio_membership_strength",
        "portfolio_anomaly_score",
        "line_pattern_id",
        "line_pattern_status",
        "line_membership_strength",
        "line_anomaly_score",
        "line_of_business",
        "claim_type",
        "cause_of_loss",
        "damaged_object",
        "policy_type",
        "country",
        "claim_status",
        "loss_year",
        "reserve_amount",
        "paid_amount",
        "currency",
    ]
    return frame[[column for column in columns if column in frame]].copy()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --app-ink: #14213a;
            --app-muted: #687386;
            --app-blue: #2367ed;
            --app-blue-soft: #f2f6ff;
            --app-line: #dde3eb;
            --app-canvas: #f7f9fc;
        }
        .stApp {
            background:
                radial-gradient(circle at 8% 0%, rgba(35,103,237,.045), transparent 25rem),
                var(--app-canvas);
        }
        .block-container {
            max-width: 1600px;
            padding-top: .55rem;
            padding-bottom: 2rem;
        }
        .app-shell-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
            min-height: 64px;
            padding: .55rem 1rem;
            border: 1px solid var(--app-line);
            border-radius: 12px;
            background: rgba(255,255,255,.94);
            box-shadow: 0 12px 34px rgba(30,47,76,.055);
        }
        .app-brand {display:flex;align-items:center;gap:.75rem;min-width:0}
        .app-brand-mark {width:38px;height:38px;flex:0 0 38px;color:var(--app-blue)}
        .app-brand-mark svg {width:100%;height:100%;overflow:visible}
        .app-brand-mark path {fill:none;stroke:currentColor;stroke-width:3.5;stroke-linecap:round;stroke-linejoin:round}
        .app-brand-mark circle {fill:#fff;stroke:currentColor;stroke-width:3.5}
        .app-brand-copy h1 {margin:0;color:var(--app-ink);font-size:1.05rem;line-height:1.1;letter-spacing:-.02em;font-weight:750;white-space:nowrap}
        .app-status {display:flex;align-items:center;gap:.45rem;flex:0 0 auto;padding:.45rem .7rem;border:1px solid;border-radius:9px;font-size:.82rem;font-weight:650;white-space:nowrap}
        .app-status svg {width:1rem;height:1rem;flex:0 0 1rem}
        .app-status svg circle {fill:currentColor}
        .app-status svg path {fill:none;stroke:#fff;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
        .app-status-ready {color:#25833d;background:#f1fbef;border-color:#cfeaca}
        .app-status-needed {color:#926516;background:#fff8e8;border-color:#f1dfb0}
        div[class*="st-key-page_navigation"] {position:relative;z-index:2;width:min(760px,calc(100% - 430px));margin:-64px auto 0}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] {
            display:grid;
            grid-template-columns:repeat(4,minmax(0,1fr));
            gap:0;
            width:100%;
            padding:0;
            overflow:hidden;
            border:0;
            border-radius:0;
            background:transparent;
            box-shadow:none;
        }
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label {
            position:relative;
            display:flex;
            align-items:center;
            justify-content:center;
            min-height:64px;
            margin:0;
            padding:.75rem 1rem;
            border-right:1px solid var(--app-line);
            color:var(--app-ink);
            cursor:pointer;
            transition:background .16s ease,color .16s ease;
        }
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:last-child {border-right:0}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:hover {background:#f8faff}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:has(input:checked) {
            color:var(--app-ink);
            background:linear-gradient(180deg,#f6f9ff 0%,#edf4ff 100%);
            box-shadow:inset 0 -3px 0 var(--app-blue);
            font-weight:700;
        }
        div[class*="st-key-page_navigation"] [data-testid="stRadioOption"] > div > div > div:first-child {display:none}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] p {display:flex;align-items:center;justify-content:center;gap:.55rem;margin:0;font-size:.88rem;white-space:nowrap}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] p::before {
            font-family:"Material Symbols Rounded";
            font-size:1.3rem;
            font-weight:400;
            line-height:1;
            color:currentColor;
        }
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(1) p::before {content:"database"}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(2) p::before {content:"search"}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(3) p::before {content:"hub";color:var(--app-blue)}
        div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(4) p::before {content:"bar_chart"}
        .app-page-intro {
            margin:1.25rem 0 .65rem;
            padding:.35rem 0 0;
        }
        .app-page-intro h2 {margin:0;color:var(--app-ink);font-size:clamp(1.65rem,2.4vw,2rem);line-height:1.08;letter-spacing:-.035em;font-weight:760}
        .app-page-intro p {margin:.42rem 0 0;color:var(--app-muted);font-size:.92rem}
        h1,h2,h3 {color:var(--app-ink)}
        p,.stCaption {color:var(--app-muted)}
        div[data-baseweb="select"] > div,
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {border-radius:10px}
        .stButton button {border-radius:10px;min-height:2.65rem}
        .stDownloadButton button {border-radius:10px}
        @media (max-width: 1120px) {
            div[class*="st-key-page_navigation"] {width:100%;margin:.55rem 0 0}
            div[class*="st-key-page_navigation"] div[role="radiogroup"] {overflow:hidden;border:1px solid var(--app-line);border-radius:12px;background:#fff}
            .app-page-intro {margin-top:.75rem}
        }
        @media (max-width: 760px) {
            .block-container {padding-left:1rem;padding-right:1rem}
            .app-shell-header {align-items:flex-start;padding:1.2rem}
            .app-brand-mark {width:45px;height:45px;flex-basis:45px}
            .app-status {padding:.5rem;font-size:0}
            .app-status svg {width:1.25rem;height:1.25rem}
            div[class*="st-key-page_navigation"] div[role="radiogroup"] {grid-template-columns:repeat(2,minmax(0,1fr))}
            div[class*="st-key-page_navigation"] div[role="radiogroup"] > label {min-height:60px;border-bottom:1px solid var(--app-line)}
            div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(2) {border-right:0}
            div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(3),
            div[class*="st-key-page_navigation"] div[role="radiogroup"] > label:nth-child(4) {border-bottom:0}
            div[class*="st-key-page_navigation"] div[role="radiogroup"] p {font-size:.88rem}
        }
        div[data-testid="stMetric"] {
            background: #fff;
            border: 1px solid var(--app-line);
            border-radius: 12px;
            padding: 0.8rem 1rem;
        }
        section[data-testid="stSidebar"] {
            background: #f7f9fc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
