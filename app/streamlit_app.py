from __future__ import annotations

import streamlit as st

from app.search_page import render_search_field_selector, render_search_page
from app.ui_helpers import app_header_html, inject_css, page_intro_html
from src.config import AppConfig


st.set_page_config(
    page_title="Claims Search",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main(config: AppConfig | None = None) -> None:
    config = config or AppConfig.from_app_config()
    inject_css()
    st.markdown(app_header_html(), unsafe_allow_html=True)
    st.markdown(
        page_intro_html(
            "Find relevant claims",
            "Search claims with Snowflake Cortex Search by meaning, keywords, or both.",
        ),
        unsafe_allow_html=True,
    )
    st.subheader("Search Configuration")
    render_search_page(config, render_search_field_selector())


if __name__ == "__main__":
    main()
