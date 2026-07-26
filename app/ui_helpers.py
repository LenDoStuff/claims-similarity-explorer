from __future__ import annotations

import streamlit as st


def app_header_html() -> str:
    return """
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
          <h1>Claims Search</h1>
        </div>
      </div>
      <div class="app-status">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="10" />
          <path d="M7.5 12.4 10.6 15.5 16.8 8.8" />
        </svg>
        <span>Snowflake Cortex</span>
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


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --app-ink: #14213a;
            --app-muted: #687386;
            --app-blue: #2367ed;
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
        .app-status {display:flex;align-items:center;gap:.45rem;flex:0 0 auto;padding:.45rem .7rem;border:1px solid #cfeaca;border-radius:9px;color:#25833d;background:#f1fbef;font-size:.82rem;font-weight:650;white-space:nowrap}
        .app-status svg {width:1rem;height:1rem;flex:0 0 1rem}
        .app-status svg circle {fill:currentColor}
        .app-status svg path {fill:none;stroke:#fff;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
        .app-page-intro {margin:1.25rem 0 .65rem;padding:.35rem 0 0}
        .app-page-intro h2 {margin:0;color:var(--app-ink);font-size:clamp(1.65rem,2.4vw,2rem);line-height:1.08;letter-spacing:-.035em;font-weight:760}
        .app-page-intro p {margin:.42rem 0 0;color:var(--app-muted);font-size:.92rem}
        h1,h2,h3 {color:var(--app-ink)}
        p,.stCaption {color:var(--app-muted)}
        div[data-baseweb="select"] > div,
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {border-radius:10px}
        .stButton button {border-radius:10px;min-height:2.65rem}
        section[data-testid="stSidebar"] {background:#f7f9fc}
        @media (max-width: 760px) {
            .block-container {padding-left:1rem;padding-right:1rem}
            .app-shell-header {align-items:flex-start;padding:1.2rem}
            .app-brand-mark {width:45px;height:45px;flex-basis:45px}
            .app-status {padding:.5rem;font-size:0}
            .app-status svg {width:1.25rem;height:1.25rem}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
