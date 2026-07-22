from __future__ import annotations

import hashlib
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui_helpers import load_claims_frame, pattern_claim_columns
from src.cluster_build import build_cluster_artifacts, pattern_analysis_config
from src.clustering import (
    DEFAULT_PATTERN_FIELD_WEIGHTS,
    DEFAULT_SEMANTIC_WEIGHT,
    PATTERN_ARTIFACT_SCHEMA_VERSION,
    PATTERN_TEXT_FIELDS,
    PATTERN_TEXT_FIELD_LABELS,
    derive_hdbscan_parameters,
)
from src.config import AppConfig, ModelConfig
from src.pattern_profiles import (
    adaptive_trend_analysis,
    currency_financials,
    scope_claims,
)
from src.pattern_review_store import load_pattern_reviews
from src.text_preprocessing import clean_text


RESOLUTIONS = ["balanced", "broad", "detailed"]


def render_pattern_page(
    config: AppConfig,
    selected_model: ModelConfig,
    collection: Any,
    frame: pd.DataFrame,
    manifest: dict[str, Any],
    patterns: dict[str, Any],
    pattern_map: dict[str, Any],
) -> None:
    inject_pattern_css()
    if collection is None or frame.empty or not manifest.get("index_hash"):
        st.info("Build or load a local Chroma index before discovering claim patterns.")
        return
    if len(frame) < 3:
        st.info("At least three indexed claims are required to discover patterns.")
        return

    analysis_config, selected_count, analyze = render_analysis_setup(frame, patterns)
    if analyze:
        run_pattern_analysis(
            config,
            selected_model,
            collection,
            manifest,
            analysis_config=analysis_config,
            force=True,
        )
        return

    artifact_current = is_current_pattern_artifact(
        patterns,
        pattern_map,
        manifest,
        analysis_config=analysis_config,
        source_record_count=len(frame),
    )
    if not artifact_current:
        st.info(
            f"No current result exists for this configuration ({selected_count:,} claims). "
            "Select the settings above and click Analyze patterns."
        )
        return
    scope = patterns["scopes"][0]
    render_method_details(patterns, scope)
    if scope.get("status") == "insufficient_data":
        parameters = scope.get("parameters", {})
        st.info(
            "There are not enough claims to distinguish stable patterns. "
            f"At least {2 * int(parameters.get('min_cluster_size', 3))} claims are required."
        )
    elif scope.get("status") == "no_stable_patterns":
        st.info(
            "No stable recurring patterns were detected. Unclassified claims remain available "
            "in the indexed portfolio."
        )

    scoped, display_mode = render_pattern_filters(scope_claims(frame, scope), scope)
    if scoped.empty:
        st.warning("No claims match the selected filters.")
        return

    prefix = "portfolio"
    pattern_column = f"{prefix}_pattern_id"
    status_column = f"{prefix}_pattern_status"
    membership_column = f"{prefix}_membership_strength"
    reviews = load_pattern_reviews(config.pattern_reviews_path)
    overview = build_pattern_overview(
        scoped,
        scope,
        reviews,
        model_key=selected_model.key,
        build_id=clean_text(patterns.get("build_id")),
        pattern_column=pattern_column,
        status_column=status_column,
        membership_column=membership_column,
    )
    trend_frame = scoped.copy()
    if status_column in trend_frame:
        trend_frame.loc[trend_frame[status_column] != "assigned", pattern_column] = ""
    trend = adaptive_trend_analysis(trend_frame, pattern_column)

    render_patterns(
        scoped,
        scope,
        overview,
        trend,
        pattern_map,
        pattern_column,
        membership_column,
        display_mode,
    )


def run_pattern_analysis(
    config: AppConfig,
    selected_model: ModelConfig,
    collection: Any,
    manifest: dict[str, Any],
    *,
    analysis_config: dict[str, Any],
    force: bool,
) -> None:
    try:
        with st.spinner("Discovering recurring claim patterns and unusual losses..."):
            result = build_cluster_artifacts(
                config,
                selected_model,
                collection,
                manifest,
                resolution=analysis_config["resolution"],
                scope_type=analysis_config["scope_type"],
                scope_value=analysis_config["scope_value"],
                min_cluster_size=analysis_config["min_cluster_size"],
                min_samples=analysis_config["min_samples"],
                text_fields=tuple(analysis_config["text_fields"]),
                field_weights=analysis_config["field_weights"],
                semantic_weight=analysis_config["semantic_weight"],
                force=force,
            )
    except Exception as exc:
        st.error(f"Pattern analysis failed: {exc}")
        if st.button("Retry pattern analysis", type="primary"):
            st.rerun()
        return
    load_claims_frame.clear()
    scope = result.summary["scopes"][0]
    count = int(scope.get("metrics", {}).get("pattern_count", 0))
    scope_label = clean_text(scope.get("scope_value")) or "the full portfolio"
    st.success(f"Discovered {count} patterns in {scope_label}.")
    st.rerun()


def render_analysis_setup(
    frame: pd.DataFrame,
    patterns: dict[str, Any],
) -> tuple[dict[str, Any], int, bool]:
    current = patterns.get("analysis_config", {})
    current_scope_type = clean_text(current.get("scope_type")) or "portfolio"
    current_scope_label = (
        "One line of business"
        if current_scope_type == "line_of_business"
        else "All indexed claims"
    )
    lines = sorted(
        clean_text(value)
        for value in frame.get("line_of_business", pd.Series(dtype=str)).dropna().unique()
        if clean_text(value)
    )
    scope_options = ["All indexed claims"]
    if lines:
        scope_options.append("One line of business")
    if current_scope_label not in scope_options:
        current_scope_label = "All indexed claims"
    with st.container(border=True, key="pattern_analysis_setup"):
        st.markdown(
            '<div class="pattern-setup-heading"><strong>Analysis setup</strong>'
            '<span>Choose the claims to cluster and how sensitive HDBSCAN should be.</span></div>',
            unsafe_allow_html=True,
        )
        setup_columns = st.columns([1.5, 1.25, 1], gap="medium")
        with setup_columns[0]:
            scope_label = st.selectbox(
                "Scope",
                scope_options,
                index=scope_options.index(current_scope_label),
                key="pattern_analysis_scope",
            )
        scope_type = (
            "line_of_business"
            if scope_label == "One line of business"
            else "portfolio"
        )
        with setup_columns[1]:
            if scope_type == "line_of_business":
                current_line = clean_text(current.get("scope_value"))
                line_index = lines.index(current_line) if current_line in lines else 0
                scope_value = st.selectbox(
                    "Line of business",
                    lines,
                    index=line_index,
                    disabled=not lines,
                    key="pattern_analysis_line",
                ) if lines else None
            else:
                scope_value = None
                st.text_input(
                    "Line of business",
                    "Not used for portfolio scope",
                    disabled=True,
                    key="pattern_analysis_line_disabled",
                )
        with setup_columns[2]:
            current_resolution = clean_text(current.get("resolution")) or "balanced"
            resolution = st.selectbox(
                "Resolution",
                RESOLUTIONS,
                index=(
                    RESOLUTIONS.index(current_resolution)
                    if current_resolution in RESOLUTIONS
                    else 0
                ),
                format_func=str.title,
                help="Broad finds larger groups; Detailed allows smaller groups.",
                key="pattern_analysis_resolution",
            )

        st.markdown("**Feature recipe**")
        field_options = [PATTERN_TEXT_FIELD_LABELS[field] for field in PATTERN_TEXT_FIELDS]
        current_fields = [
            field
            for field in current.get("text_fields", PATTERN_TEXT_FIELDS)
            if field in PATTERN_TEXT_FIELDS
        ] or list(PATTERN_TEXT_FIELDS)
        selected_field_labels = st.multiselect(
            "Text fields",
            field_options,
            default=[PATTERN_TEXT_FIELD_LABELS[field] for field in current_fields],
            help=(
                "Each selected field is treated as free text. No field is one-hot encoded "
                "or used as a categorical clustering feature."
            ),
            key="pattern_text_fields",
        )
        text_fields = tuple(
            field
            for field in PATTERN_TEXT_FIELDS
            if PATTERN_TEXT_FIELD_LABELS[field] in selected_field_labels
        )
        current_field_weights = current.get("field_weights", DEFAULT_PATTERN_FIELD_WEIGHTS)
        field_weights: dict[str, float] = {}
        if text_fields:
            weight_columns = st.columns(len(text_fields), gap="small")
            for column, field in zip(weight_columns, text_fields):
                default_weight = float(
                    current_field_weights.get(field, DEFAULT_PATTERN_FIELD_WEIGHTS[field])
                )
                with column:
                    field_weights[field] = float(
                        st.number_input(
                            f"{PATTERN_TEXT_FIELD_LABELS[field]} weight",
                            min_value=1,
                            max_value=100,
                            value=max(1, min(100, round(default_weight * 100))),
                            step=5,
                            help="Relative weight; selected field weights are normalized automatically.",
                            key=f"pattern_field_weight_{field}",
                        )
                    )
        semantic_percent = st.slider(
            "Semantic versus keyword weight",
            min_value=0,
            max_value=100,
            value=round(float(current.get("semantic_weight", DEFAULT_SEMANTIC_WEIGHT)) * 100),
            step=5,
            help=(
                "Semantic embeddings capture meaning. TF-IDF keyword features preserve exact "
                "words and short phrases."
            ),
            key="pattern_semantic_weight",
        )
        semantic_weight = semantic_percent / 100
        st.caption(
            f"Representation balance: {semantic_percent}% semantic · "
            f"{100 - semantic_percent}% keyword."
        )

        selected_count = (
            len(frame)
            if scope_type == "portfolio"
            else int(
                (
                    frame.get("line_of_business", pd.Series("", index=frame.index))
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    == clean_text(scope_value)
                ).sum()
            )
        )
        automatic = (
            derive_hdbscan_parameters(selected_count, resolution)
            if selected_count >= 3
            else {"min_cluster_size": 2, "min_samples": 1}
        )
        current_manual = (
            current.get("min_cluster_size") is not None
            or current.get("min_samples") is not None
        )
        manual = st.toggle(
            "Set HDBSCAN parameters manually",
            value=current_manual,
            key="pattern_manual_parameters",
        )
        min_cluster_size: int | None = None
        min_samples: int | None = None
        if manual:
            scope_token = hashlib.sha1(
                f"{scope_type}:{scope_value}:{resolution}".encode("utf-8")
            ).hexdigest()[:8]
            parameter_columns = st.columns(2)
            max_cluster_size = max(2, selected_count // 2)
            default_cluster_size = min(
                int(current.get("min_cluster_size") or automatic["min_cluster_size"]),
                max_cluster_size,
            )
            with parameter_columns[0]:
                min_cluster_size = int(
                    st.number_input(
                        "Minimum cluster size",
                        min_value=2,
                        max_value=max_cluster_size,
                        value=max(2, default_cluster_size),
                        step=1,
                        key=f"pattern_min_cluster_size_{scope_token}",
                        help="Smallest group HDBSCAN may recognize as a stable pattern.",
                    )
                )
            max_samples = max(1, selected_count - 1)
            default_samples = min(
                int(current.get("min_samples") or automatic["min_samples"]),
                max_samples,
            )
            with parameter_columns[1]:
                min_samples = int(
                    st.number_input(
                        "Minimum samples",
                        min_value=1,
                        max_value=max_samples,
                        value=max(1, default_samples),
                        step=1,
                        key=f"pattern_min_samples_{scope_token}",
                        help="Higher values classify more borderline claims as unclassified.",
                    )
                )
        else:
            st.caption(
                f"Preset parameters for {selected_count:,} claims: minimum cluster size "
                f"{automatic['min_cluster_size']}, minimum samples {automatic['min_samples']}."
            )

        config_error = ""
        try:
            analysis_config = pattern_analysis_config(
                resolution=resolution,
                scope_type=scope_type,
                scope_value=scope_value,
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                text_fields=text_fields,
                field_weights=field_weights,
                semantic_weight=semantic_weight,
            )
        except ValueError as exc:
            config_error = str(exc)
            analysis_config = {
                "scope_type": scope_type,
                "scope_value": clean_text(scope_value) or None,
                "resolution": resolution,
                "min_cluster_size": min_cluster_size,
                "min_samples": min_samples,
                "text_fields": list(text_fields),
                "field_weights": field_weights,
                "semantic_weight": semantic_weight,
                "keyword_weight": 1 - semantic_weight,
            }
            st.warning(config_error)
        manual_invalid = bool(
            manual
            and min_cluster_size is not None
            and 2 * min_cluster_size > selected_count
        )
        if manual_invalid:
            st.warning(
                "Minimum cluster size must be no more than half the claims in the selected scope."
            )
        actions = st.columns([1, 2], vertical_alignment="center")
        with actions[0]:
            analyze = st.button(
                "Analyze patterns",
                type="primary",
                use_container_width=True,
                disabled=selected_count < 3 or manual_invalid or bool(config_error),
            )
        with actions[1]:
            if text_fields:
                normalized_total = sum(field_weights.values())
                recipe = " · ".join(
                    f"{PATTERN_TEXT_FIELD_LABELS[field]} "
                    f"{field_weights[field] / normalized_total:.0%}"
                    for field in text_fields
                )
                st.caption(f"{selected_count:,} claims selected. Field mix: {recipe}.")
            else:
                st.caption(f"{selected_count:,} claims selected.")
    return analysis_config, selected_count, analyze


def render_method_details(patterns: dict[str, Any], scope: dict[str, Any]) -> None:
    with st.expander("Method details"):
        st.caption(
            "The scope limits which claims enter analysis. Each selected field is represented "
            "by both fresh local embeddings and TF-IDF keyword features according to the saved "
            "weights. UMAP is visual only."
        )
        st.json(
            {
                "algorithm": patterns.get("algorithm"),
                "build_id": patterns.get("build_id"),
                "created_at_utc": patterns.get("created_at_utc"),
                "analysis_config": patterns.get("analysis_config"),
                "resolved_parameters": scope.get("parameters"),
                "features": patterns.get("features"),
            },
            expanded=False,
        )


def render_pattern_filters(
    frame: pd.DataFrame,
    scope: dict[str, Any],
) -> tuple[pd.DataFrame, str]:
    filtered = frame.copy()
    controls = st.columns([2.4, 0.75, 1.25], gap="small", vertical_alignment="bottom")
    with controls[0]:
        search = st.text_input(
            "Search patterns or claims",
            placeholder="Search patterns or claims",
            label_visibility="collapsed",
            key="pattern_workspace_search",
        )
    with controls[1]:
        with st.popover(
            "Filters",
            icon=":material/filter_alt:",
            use_container_width=True,
        ):
            st.markdown("**Filter claims in view**")
            if scope.get("scope_type") == "portfolio":
                filtered = apply_multiselect_filter(
                    filtered,
                    "line_of_business",
                    "Line of business",
                )
            for column, label in [
                ("country", "Country"),
                ("claim_type", "Claim type"),
                ("cause_of_loss", "Cause of loss"),
                ("claim_status", "Claim status"),
            ]:
                filtered = apply_multiselect_filter(filtered, column, label)
            filtered = apply_numeric_filter(filtered, "loss_year", "Loss year", integer=True)
            filtered = apply_numeric_filter(filtered, "reserve_amount", "Reserve amount")
            filtered = apply_numeric_filter(filtered, "paid_amount", "Paid amount")
    with controls[2]:
        display_mode = st.segmented_control(
            "Display",
            ["Clusters", "Claims"],
            default="Clusters",
            label_visibility="collapsed",
            width="stretch",
            key="pattern_display_mode",
        )
    if search:
        search_value = search.casefold()
        searchable_columns = [
            column
            for column in [
                "document",
                "claim_id",
                "line_of_business",
                "claim_type",
                "cause_of_loss",
                "damaged_object",
            ]
            if column in filtered
        ]
        matched = pd.Series(False, index=filtered.index)
        for column in searchable_columns:
            matched |= (
                filtered[column]
                .fillna("")
                .astype(str)
                .str.casefold()
                .str.contains(search_value, regex=False)
            )
        filtered = filtered[matched]
    return filtered.reset_index(drop=True), clean_text(display_mode) or "Clusters"


def build_pattern_overview(
    frame: pd.DataFrame,
    scope: dict[str, Any],
    reviews: pd.DataFrame,
    *,
    model_key: str,
    build_id: str,
    pattern_column: str,
    status_column: str,
    membership_column: str,
) -> pd.DataFrame:
    if pattern_column not in frame or status_column not in frame:
        return pd.DataFrame()
    info_by_id = {
        clean_text(pattern.get("pattern_id")): pattern
        for pattern in scope.get("patterns", [])
    }
    assigned = frame[frame[status_column] == "assigned"]
    rows: list[dict[str, Any]] = []
    for pattern_id, claims in assigned.groupby(pattern_column):
        pattern_id = clean_text(pattern_id)
        info = info_by_id.get(pattern_id, {})
        review = matching_review(
            reviews,
            model_key=model_key,
            build_id=build_id,
            scope_id=clean_text(scope.get("scope_id")),
            pattern_id=pattern_id,
        )
        membership = pd.to_numeric(
            claims.get(membership_column, pd.Series(index=claims.index, dtype=float)),
            errors="coerce",
        )
        rows.append(
            {
                **info,
                "pattern_id": pattern_id,
                "display_label": clean_text(review.get("manual_label"))
                or clean_text(info.get("label"))
                or pattern_id,
                "review_status": clean_text(review.get("review_status")) or "unreviewed",
                "review_notes": clean_text(review.get("notes")),
                "visible_size": int(len(claims)),
                "visible_share": float(len(claims) / len(frame)) if len(frame) else 0.0,
                "mean_membership_strength": (
                    float(membership.mean()) if membership.notna().any() else 0.0
                ),
                "mean_anomaly_score": _mean_numeric(
                    claims,
                    membership_column.removesuffix("_membership_strength") + "_anomaly_score",
                ),
                "dominant_damaged_object": _dominant_value(claims, "damaged_object"),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["visible_size", "display_label"], ascending=[False, True])


def _mean_numeric(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return 0.0
    values = pd.to_numeric(frame[column], errors="coerce")
    return float(values.mean()) if values.notna().any() else 0.0


def _dominant_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame:
        return ""
    values = frame[column].fillna("").astype(str).str.strip()
    values = values[values != ""]
    return str(values.value_counts().index[0]) if not values.empty else ""


def render_patterns(
    frame: pd.DataFrame,
    scope: dict[str, Any],
    overview: pd.DataFrame,
    trend: Any,
    pattern_map: dict[str, Any],
    pattern_column: str,
    membership_column: str,
    display_mode: str,
) -> None:
    if display_mode == "Claims":
        st.markdown('<div class="pattern-section-title">Claims in view</div>', unsafe_allow_html=True)
        st.caption(f"Showing {len(frame):,} claims after the active search and filters.")
        st.dataframe(pattern_claim_columns(frame), width="stretch", hide_index=True)
        return
    if overview.empty:
        st.info("No stable recurring patterns are available for the current perspective and filters.")
        return
    overview = enrich_pattern_financials(overview, frame, pattern_column)
    signals = trend.signals.set_index("pattern_id") if not trend.signals.empty else pd.DataFrame()
    with st.sidebar:
        st.divider()
        sort_by = st.selectbox(
            "Sort patterns",
            ["Largest", "Rising", "Least cohesive", "Name"],
        )
    ordered = overview.copy()
    if not signals.empty:
        ordered = ordered.merge(
            signals[[column for column in ["share_change", "is_rising", "is_emerging"] if column in signals]],
            left_on="pattern_id",
            right_index=True,
            how="left",
        )
    if sort_by == "Rising" and "share_change" in ordered:
        ordered = ordered.sort_values("share_change", ascending=False)
    elif sort_by == "Least cohesive":
        ordered = ordered.sort_values("mean_membership_strength")
    elif sort_by == "Name":
        ordered = ordered.sort_values("display_label")
    else:
        ordered = ordered.sort_values("visible_size", ascending=False)

    selection_key = pattern_selection_key(scope)
    available_patterns = ordered["pattern_id"].tolist()
    if st.session_state.get(selection_key) not in available_patterns:
        st.session_state[selection_key] = available_patterns[0]
    with st.sidebar:
        selected = st.selectbox(
            "Selected pattern",
            available_patterns,
            format_func=lambda value: pattern_option_label(ordered, value),
            key=selection_key,
        )

    profile = overview[overview["pattern_id"] == selected].iloc[0].to_dict()
    claims = frame[frame[pattern_column].astype(str) == str(selected)].copy()
    if membership_column in claims:
        claims = claims.sort_values(membership_column, ascending=False)
    with st.container(key="pattern_workspace"):
        workspace = st.columns([2.2, 0.9], gap="medium")
        with workspace[0]:
            with st.container(border=True, key="pattern_map_surface"):
                map_heading = st.columns([4, 1], vertical_alignment="center")
                with map_heading[0]:
                    st.markdown(
                        '<div class="pattern-map-heading"><strong>UMAP cluster view</strong>'
                        '<span>Each point is a claim · gray × = unclassified</span></div>',
                        unsafe_allow_html=True,
                    )
                with map_heading[1]:
                    show_hulls = st.toggle(
                        "Cluster outlines",
                        value=True,
                        help="Show convex outlines around stable patterns.",
                    )
                render_pattern_landscape(
                    frame,
                    scope,
                    overview,
                    pattern_map,
                    selected,
                    compact=False,
                    show_hulls=show_hulls,
                )
        with workspace[1]:
            st.markdown(
                selected_pattern_panel_html(profile, claims),
                unsafe_allow_html=True,
            )

    st.markdown('<div class="pattern-section-title">Pattern library</div>', unsafe_allow_html=True)
    render_pattern_cards(ordered, selected, selection_key)

    financials = pd.DataFrame(profile.get("currency_financials", []))

    st.markdown('<div class="pattern-section-title pattern-claims-title">Claims in selected pattern</div>', unsafe_allow_html=True)
    search = st.text_input(
        "Search descriptions in selected pattern",
        placeholder="Search this pattern",
    )
    if search:
        claims = claims[
            claims["document"].fillna("").astype(str).str.casefold().str.contains(search.casefold(), regex=False)
        ]
    downloads = st.columns(2)
    with downloads[0]:
        st.download_button(
            "Download pattern claims CSV",
            pattern_claim_columns(claims).to_csv(index=False).encode("utf-8"),
            file_name=f"pattern_{selected}_claims.csv",
            mime="text/csv",
        )
    with downloads[1]:
        st.download_button(
            "Download evidence report Markdown",
            pattern_report(profile, financials).encode("utf-8"),
            file_name=f"pattern_{selected}_report.md",
            mime="text/markdown",
        )
    st.caption(f"Showing all {len(claims):,} claims assigned to the selected pattern after the active filters.")
    st.dataframe(pattern_claim_columns(claims), width="stretch", hide_index=True)


def enrich_pattern_financials(
    overview: pd.DataFrame,
    frame: pd.DataFrame,
    pattern_column: str,
) -> pd.DataFrame:
    """Add filtered-view financial totals and currency-safe shares to pattern rows."""
    enriched = overview.copy()
    scope_financials = currency_financials(frame).set_index("currency")
    for index, row in enriched.iterrows():
        claims = frame[frame[pattern_column].astype(str) == str(row["pattern_id"])]
        financials = currency_financials(claims)
        if financials.empty:
            enriched.at[index, "currency_financials"] = []
            continue
        records = []
        for record in financials.to_dict("records"):
            currency = record["currency"]
            denominator = scope_financials.loc[currency] if currency in scope_financials.index else {}
            reserve_total = float(record.get("total_reserve", 0.0))
            paid_total = float(record.get("total_paid", 0.0))
            reserve_denominator = float(denominator.get("total_reserve", 0.0)) if hasattr(denominator, "get") else 0.0
            paid_denominator = float(denominator.get("total_paid", 0.0)) if hasattr(denominator, "get") else 0.0
            record["reserve_share"] = reserve_total / reserve_denominator if reserve_denominator else 0.0
            record["paid_share"] = paid_total / paid_denominator if paid_denominator else 0.0
            records.append(record)
        enriched.at[index, "currency_financials"] = records
    return enriched


def render_pattern_landscape(
    frame: pd.DataFrame,
    scope: dict[str, Any],
    overview: pd.DataFrame,
    pattern_map: dict[str, Any],
    selected: str,
    *,
    compact: bool = False,
    show_hulls: bool = True,
) -> None:
    points = pd.DataFrame(pattern_map.get("points", []))
    if points.empty:
        st.info("No pattern landscape is available.")
        return
    prefix = "portfolio"
    pattern_column = f"{prefix}_pattern_id"
    points["claim_id"] = points["claim_id"].astype(str)
    visible_ids = set(frame["claim_id"].astype(str))
    points = points[points["claim_id"].isin(visible_ids)]
    if points.empty or pattern_column not in points:
        st.info("No mapped claims match the current perspective and filters.")
        return
    fig = build_pattern_diagram_figure(
        points,
        overview,
        pattern_column,
        selected,
        compact=compact,
        show_hulls=show_hulls,
    )
    st.plotly_chart(fig, width="stretch", key=f"pattern_cluster_diagram_{scope.get('scope_id')}")


def build_pattern_diagram_figure(
    points: pd.DataFrame,
    overview: pd.DataFrame,
    pattern_column: str,
    selected: str,
    *,
    compact: bool = False,
    show_hulls: bool = True,
) -> go.Figure:
    diagram = points.copy()
    diagram["x"] = pd.to_numeric(diagram["x"], errors="coerce")
    diagram["y"] = pd.to_numeric(diagram["y"], errors="coerce")
    diagram = diagram.dropna(subset=["x", "y"])
    labels = {
        clean_text(pattern_id): clean_text(label)
        for pattern_id, label in overview.set_index("pattern_id")["display_label"].to_dict().items()
    }
    diagram["_pattern_id"] = diagram[pattern_column].map(clean_text)
    diagram["_pattern_label"] = diagram["_pattern_id"].map(labels).fillna("Unclassified")
    membership_column = (
        pattern_column.removesuffix("_pattern_id") + "_membership_strength"
        if pattern_column.endswith("_pattern_id")
        else "membership_strength"
    )
    if membership_column in diagram:
        diagram["_membership"] = pd.to_numeric(
            diagram[membership_column],
            errors="coerce",
        ).fillna(0.0).clip(0.0, 1.0)
    else:
        diagram["_membership"] = (diagram["_pattern_id"] != "").astype(float)

    ordered_ids = [clean_text(value) for value in overview["pattern_id"]]
    if (diagram["_pattern_id"] == "").any():
        ordered_ids.append("")
    ordered_ids = list(dict.fromkeys(ordered_ids))
    ordered_ids.sort(key=lambda value: value == clean_text(selected))
    palette = [
        "#8F72D6",
        "#3BAAA4",
        "#E78491",
        "#76A9EA",
        "#9A67D1",
        "#E4AA4A",
        "#8AAF62",
        "#B982D7",
        "#D8738A",
    ]
    color_by_id = {
        pattern_id: palette[index % len(palette)]
        for index, pattern_id in enumerate(value for value in ordered_ids if value)
    }

    figure = go.Figure()
    for pattern_id in ordered_ids:
        cluster = diagram[diagram["_pattern_id"] == pattern_id]
        if cluster.empty:
            continue
        pattern_label = labels.get(pattern_id, "Unclassified")
        is_selected = pattern_id == clean_text(selected)
        is_unclassified = not pattern_id
        color = (
            "#246BEB"
            if is_selected
            else "#8A96A8"
            if is_unclassified
            else color_by_id[pattern_id]
        )
        if show_hulls and not is_unclassified:
            hull = convex_hull_points(cluster["x"], cluster["y"])
            if hull:
                hull_x, hull_y = zip(*hull)
                figure.add_trace(
                    go.Scatter(
                        x=hull_x,
                        y=hull_y,
                        mode="lines",
                        line={
                            "color": hex_rgba(color, 0.9 if is_selected else 0.5),
                            "width": 2.2 if is_selected else 1.2,
                        },
                        fill="toself",
                        fillcolor=hex_rgba(color, 0.10 if is_selected else 0.035),
                        hoverinfo="skip",
                        showlegend=False,
                        name=f"{pattern_label} outline",
                    )
                )
        customdata = cluster[
            ["claim_id", "description", "_pattern_label", "_membership"]
        ].fillna("").to_numpy()
        membership = cluster["_membership"].to_numpy(dtype=float)
        marker_size = 8.0 + 5.0 * membership
        marker_opacity = (
            0.78 + 0.22 * membership
            if is_selected
            else np.full(len(cluster), 0.72)
            if is_unclassified
            else 0.28 + 0.42 * membership
        )
        figure.add_trace(
            go.Scatter(
                x=cluster["x"],
                y=cluster["y"],
                mode="markers",
                name=pattern_label,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>%{customdata[1]}"
                    "<br><span style='color:#60736a'>%{customdata[2]}</span>"
                    "<br>Membership: %{customdata[3]:.0%}<extra></extra>"
                ),
                marker={
                    "color": color,
                    "size": marker_size,
                    "opacity": marker_opacity,
                    "symbol": "x" if is_unclassified else "circle",
                    "line": {
                        "color": "#ffffff" if is_selected else color,
                        "width": 1.4 if is_selected else 0.5,
                    },
                },
                showlegend=False,
            )
        )
        size = len(cluster)
        if pattern_id and "visible_size" in overview:
            size = int(
                overview.loc[
                    overview["pattern_id"].map(clean_text) == pattern_id,
                    "visible_size",
                ].iloc[0]
            )
        label = f"{escape(pattern_short_label(pattern_label))} · {size}"
        if is_selected:
            label = f"<b>{label}</b>"
        figure.add_annotation(
            x=float(cluster["x"].median()),
            y=float(cluster["y"].median()),
            text=label,
            showarrow=False,
            bgcolor="#246BEB" if is_selected else "rgba(255,255,255,.92)",
            bordercolor="#246BEB" if is_selected else hex_rgba(color, 0.65),
            borderwidth=2 if is_selected else 1,
            borderpad=4,
            font={"color": "#ffffff" if is_selected else "#14213A", "size": 11 if is_selected else 10},
            opacity=1.0 if is_selected else 0.9,
            yshift=0,
            yanchor="middle",
        )

    figure.update_layout(
        height=370 if compact else 535,
        margin={"l": 24, "r": 14, "t": 10, "b": 26},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hovermode="closest",
        dragmode="zoom",
        uirevision="claims-pattern-umap",
        xaxis={
            "title": "UMAP 1",
            "showgrid": True,
            "gridcolor": "#edf1f5",
            "zeroline": False,
            "showline": True,
            "linecolor": "#d8dee8",
        },
        yaxis={
            "title": "UMAP 2",
            "showgrid": True,
            "gridcolor": "#edf1f5",
            "zeroline": False,
            "showline": True,
            "linecolor": "#d8dee8",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )
    return figure


def convex_hull_points(
    x_values: pd.Series,
    y_values: pd.Series,
) -> list[tuple[float, float]]:
    points = sorted(
        {
            (float(x_value), float(y_value))
            for x_value, y_value in zip(x_values, y_values)
        }
    )
    if len(points) < 3:
        return []

    def cross(
        origin: tuple[float, float],
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return []
    return [*hull, hull[0]]


def hex_rgba(color: str, opacity: float) -> str:
    value = color.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red},{green},{blue},{opacity})"


def pattern_short_label(label: str) -> str:
    return clean_text(label).split(" / ", 1)[0] or "Unclassified"


def pattern_selection_key(scope: dict[str, Any]) -> str:
    scope_id = clean_text(scope.get("scope_id")) or "portfolio"
    token = hashlib.sha1(scope_id.encode("utf-8")).hexdigest()[:10]
    return f"selected_pattern_{token}"


def render_pattern_cards(
    overview: pd.DataFrame,
    selected: str,
    selection_key: str,
) -> None:
    cards = overview.head(30).reset_index(drop=True)
    with st.container(
        key="pattern_library_scroll",
        horizontal=True,
        horizontal_alignment="left",
        gap="small",
    ):
        for _, row in cards.iterrows():
            pattern_id = clean_text(row.get("pattern_id"))
            label = clean_text(row.get("display_label")) or pattern_id
            token = hashlib.sha1(pattern_id.encode("utf-8")).hexdigest()[:12]
            selected_card = pattern_id == clean_text(selected)
            shell_key = (
                f"pattern_card_shell_selected_{token}"
                if selected_card
                else f"pattern_card_shell_{token}"
            )
            with st.container(key=shell_key, width=225, height=92):
                st.markdown(pattern_card_html(row, selected_card), unsafe_allow_html=True)
                st.button(
                    f"Select and highlight {label}",
                    key=f"pattern_card_click_{token}",
                    help=f"Select {label} and highlight it in the diagram.",
                    on_click=select_pattern,
                    args=(selection_key, pattern_id),
                    use_container_width=True,
                )


def select_pattern(selection_key: str, pattern_id: str) -> None:
    st.session_state[selection_key] = pattern_id


def is_current_pattern_artifact(
    patterns: dict[str, Any],
    pattern_map: dict[str, Any],
    manifest: dict[str, Any],
    *,
    analysis_config: dict[str, Any],
    source_record_count: int,
) -> bool:
    build_id = clean_text(patterns.get("build_id"))
    index_hash = clean_text(manifest.get("index_hash"))
    return bool(
        patterns.get("schema_version") == PATTERN_ARTIFACT_SCHEMA_VERSION
        and pattern_map.get("schema_version") == PATTERN_ARTIFACT_SCHEMA_VERSION
        and build_id
        and build_id == clean_text(pattern_map.get("build_id"))
        and index_hash
        and clean_text(patterns.get("index_hash")) == index_hash
        and clean_text(pattern_map.get("index_hash")) == index_hash
        and patterns.get("analysis_config") == analysis_config
        and pattern_map.get("analysis_config") == analysis_config
        and int(patterns.get("source_record_count") or 0) == source_record_count
        and patterns.get("scopes")
        and pattern_map.get("points")
    )


def apply_multiselect_filter(frame: pd.DataFrame, column: str, label: str) -> pd.DataFrame:
    if column not in frame:
        return frame
    options = sorted(clean_text(value) for value in frame[column].dropna().unique() if clean_text(value))
    selected = st.multiselect(label, options, key=f"pattern_filter_{column}")
    return frame[frame[column].isin(selected)] if selected else frame


def apply_numeric_filter(
    frame: pd.DataFrame,
    column: str,
    label: str,
    *,
    integer: bool = False,
) -> pd.DataFrame:
    if column not in frame:
        return frame
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return frame
    low = int(values.min()) if integer else float(values.min())
    high = int(values.max()) if integer else float(values.max())
    if low == high:
        return frame
    selected = st.slider(
        label,
        min_value=low,
        max_value=high,
        value=(low, high),
        key=f"pattern_range_{column}",
    )
    if selected == (low, high):
        return frame
    numeric = pd.to_numeric(frame[column], errors="coerce")
    return frame[(numeric >= selected[0]) & (numeric <= selected[1])]


def matching_review(
    reviews: pd.DataFrame,
    *,
    model_key: str,
    build_id: str,
    scope_id: str,
    pattern_id: str,
) -> dict[str, Any]:
    if reviews.empty:
        return {}
    matched = reviews[
        (reviews["model_key"] == model_key)
        & (reviews["build_id"] == build_id)
        & (reviews["scope_id"] == scope_id)
        & (reviews["pattern_id"] == pattern_id)
    ]
    return matched.iloc[0].to_dict() if not matched.empty else {}


def pattern_option_label(overview: pd.DataFrame, pattern_id: str) -> str:
    row = overview[overview["pattern_id"] == pattern_id].iloc[0]
    return f"{row['display_label']} ({int(row['visible_size'])} claims)"


def pattern_card_html(row: pd.Series, selected: bool) -> str:
    classes = "pattern-card pattern-card-selected" if selected else "pattern-card"
    label = clean_text(row.get("display_label"))
    return (
        f'<div class="{classes}">'
        '<span class="pattern-card-icon">◇</span>'
        '<div class="pattern-card-copy">'
        f'<strong>{escape(pattern_short_label(label))} · {int(row["visible_size"])}</strong>'
        f'<span>{float(row.get("mean_membership_strength", 0)):.0%} cohesion</span>'
        '</div></div>'
    )


def selected_pattern_panel_html(profile: dict[str, Any], claims: pd.DataFrame) -> str:
    full_label = clean_text(profile.get("display_label"))
    label_parts = [part.strip() for part in full_label.split(" / ") if part.strip()]
    subtitle = " · ".join(label_parts[1:])
    if not subtitle:
        subtitle = clean_text(profile.get("dominant_damaged_object"))
    summary = (
        "Claims grouped by the selected semantic and keyword text recipe."
    )
    previews = "".join(claim_preview_html(row) for _, row in claims.head(3).iterrows())
    if not previews:
        previews = '<div class="pattern-panel-empty">No claims remain after filtering.</div>'
    terms = chips_html(profile.get("distinctive_terms", [])[:4])
    return (
        '<aside class="pattern-side-panel">'
        '<div class="pattern-side-title">'
        '<span class="pattern-side-icon"><svg viewBox="0 0 32 32" aria-hidden="true">'
        '<path d="M16 3C12 10 7 15 7 21a9 9 0 0 0 18 0c0-6-5-11-9-18Z"/>'
        '<path d="M12 21c.5 2 2 3.2 4 3.6"/></svg></span>'
        '<span><small>Selected pattern</small>'
        f'<strong>{escape(pattern_short_label(full_label))}</strong>'
        f'<em>{escape(subtitle)}</em></span></div>'
        '<div class="pattern-metric-grid">'
        f'<div class="pattern-metric"><strong>{int(profile.get("visible_size", 0)):,}</strong><span>claims</span></div>'
        f'<div class="pattern-metric"><strong>{float(profile.get("mean_membership_strength", 0)):.0%}</strong><span>cohesion</span></div>'
        f'<div class="pattern-metric"><strong>{float(profile.get("visible_share", 0)):.1%}</strong><span>of view</span></div>'
        '</div>'
        f'<p class="pattern-side-summary">{escape(summary)}</p>{terms}'
        '<h4>Financials by currency</h4>'
        f'{financial_panel_html(profile.get("currency_financials"))}'
        '<h4>Claims in this pattern</h4>'
        f'<div class="pattern-claim-previews">{previews}</div>'
        f'<div class="pattern-view-all">View all {int(profile.get("visible_size", 0)):,} claims below ↓</div>'
        '</aside>'
    )


def financial_panel_html(financials: Any) -> str:
    records = financials.to_dict("records") if isinstance(financials, pd.DataFrame) else financials or []
    if not records:
        return '<div class="pattern-financial-empty">No reserve or paid amounts recorded.</div>'
    rows = []
    for record in records:
        currency = escape(clean_text(record.get("currency")) or "Unknown")
        rows.append(
            '<div class="pattern-financial-row">'
            f'<strong>{currency}</strong>'
            f'<span><b>{float(record.get("total_reserve", 0.0)):,.0f}</b> reserve'
            f' · {float(record.get("reserve_share", 0.0)):.1%} of view</span>'
            f'<span><b>{float(record.get("total_paid", 0.0)):,.0f}</b> paid'
            f' · {float(record.get("paid_share", 0.0)):.1%} of view</span>'
            '</div>'
        )
    return f'<div class="pattern-financial-list">{"".join(rows)}</div>'


def claim_preview_html(row: pd.Series) -> str:
    claim_id = escape(clean_text(row.get("claim_id")) or "Unknown claim")
    description = escape(claim_description(row.get("document")))
    currency = escape(clean_text(row.get("currency")))
    reserve = pd.to_numeric(pd.Series([row.get("reserve_amount")]), errors="coerce").iloc[0]
    paid = pd.to_numeric(pd.Series([row.get("paid_amount")]), errors="coerce").iloc[0]
    amounts = []
    if pd.notna(reserve):
        amounts.append(f"Reserve {currency} {float(reserve):,.0f}".strip())
    if pd.notna(paid):
        amounts.append(f"Paid {currency} {float(paid):,.0f}".strip())
    loss_date = clean_text(row.get("loss_date"))
    detail = " · ".join(amounts + ([loss_date] if loss_date else []))
    return (
        '<div class="pattern-claim-preview">'
        f'<strong>{claim_id}</strong><span>{description}</span>'
        f'<small>{escape(detail)}</small></div>'
    )


def claim_description(value: Any) -> str:
    text = str(value or "").strip()
    first_line = text.splitlines()[0] if text else "No description"
    prefix = "Claim description:"
    if first_line.casefold().startswith(prefix.casefold()):
        first_line = first_line[len(prefix) :].strip()
    return first_line[:120]


def chips_html(values: list[Any]) -> str:
    chips = "".join(
        f'<span class="pattern-chip">{escape(clean_text(value))}</span>'
        for value in values
        if clean_text(value)
    )
    return f'<div class="pattern-chip-row">{chips}</div>'


def pattern_report(profile: dict[str, Any], financials: pd.DataFrame) -> str:
    lines = [
        f"# {clean_text(profile.get('display_label'))}",
        "",
        clean_text(profile.get("explanation")),
        "",
        f"Visible claims: {int(profile.get('visible_size', 0))}",
        f"Mean membership strength: {float(profile.get('mean_membership_strength', 0)):.3f}",
        "",
        "## Distinctive terms",
        ", ".join(profile.get("distinctive_terms", [])),
        "",
        "## Financials by currency",
    ]
    if financials.empty:
        lines.append("No financial data.")
    else:
        lines.extend(["```csv", financials.to_csv(index=False).strip(), "```"])
    return "\n".join(lines)


def inject_pattern_css() -> None:
    st.markdown(
        """
        <style>
        div[class*="st-key-pattern_analysis_setup"]{border-color:#dce3ed!important;border-radius:12px!important;background:linear-gradient(135deg,#fbfdff,#f7faff);padding:1rem 1.1rem .75rem!important;margin-bottom:.8rem}
        .pattern-setup-heading{display:flex;align-items:baseline;gap:.75rem;margin-bottom:.7rem}.pattern-setup-heading strong{color:#14213a;font-size:1rem}.pattern-setup-heading span{color:#6d788b;font-size:.76rem}
        div[class*="st-key-pattern_map_surface"]{border-color:#dce3ed!important;border-radius:12px!important;background:#fff;padding:.65rem .75rem .15rem!important}
        .pattern-map-heading{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.15rem .2rem .4rem;color:#657085;font-size:.72rem}
        .pattern-map-heading strong{color:#14213a;font-size:.9rem}.pattern-map-heading span{display:flex;align-items:center;gap:.35rem}
        .pattern-side-panel{min-height:592px;border:1px solid #dce3ed;border-radius:12px;background:#fff;padding:1rem;box-shadow:0 8px 24px rgba(35,54,86,.035)}
        .pattern-side-title{display:flex;align-items:center;gap:.75rem}.pattern-side-title>span:last-child{display:flex;min-width:0;flex-direction:column}.pattern-side-title small{text-transform:uppercase;letter-spacing:.05em;color:#738097;font-size:.65rem;font-weight:700}.pattern-side-title strong{margin:.12rem 0;color:#14213a;font-size:1.3rem;line-height:1.08}.pattern-side-title em{overflow:hidden;color:#687386;font-size:.77rem;font-style:normal;text-overflow:ellipsis;white-space:nowrap}
        .pattern-side-icon{display:grid!important;place-items:center;width:48px;height:48px;flex:0 0 48px;border-radius:10px;background:linear-gradient(145deg,#2875f5,#185fd9);box-shadow:0 8px 18px rgba(36,107,235,.22)}.pattern-side-icon svg{width:26px;height:26px}.pattern-side-icon path{fill:none;stroke:#fff;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
        .pattern-metric-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.45rem;margin:1rem 0}.pattern-metric{display:flex;min-width:0;flex-direction:column;align-items:center;border:1px solid #e0e6ef;border-radius:9px;background:#fff;padding:.7rem .25rem}.pattern-metric strong{color:#14213a;font-size:1.15rem;line-height:1.1}.pattern-metric span{margin-top:.2rem;color:#718096;font-size:.67rem;text-align:center}
        .pattern-side-summary{margin:.65rem 0;color:#566176;font-size:.78rem;line-height:1.45}.pattern-side-panel h4{margin:.85rem 0 .4rem;color:#17233b;font-size:.82rem}
        .pattern-financial-list{display:grid;gap:.35rem}.pattern-financial-row{display:grid;grid-template-columns:2.4rem 1fr;gap:.05rem .45rem;border:1px solid #e5eaf1;border-radius:8px;background:#fafbfd;padding:.48rem .55rem;color:#667287;font-size:.66rem}.pattern-financial-row strong{grid-row:1/3;color:#17233b;font-size:.73rem}.pattern-financial-row span{white-space:nowrap}.pattern-financial-row b{color:#28364d}.pattern-financial-empty,.pattern-panel-empty{color:#718096;font-size:.72rem}
        .pattern-claim-previews{display:grid;gap:.38rem}.pattern-claim-preview{display:flex;flex-direction:column;border:1px solid #e0e6ef;border-radius:8px;padding:.5rem .6rem}.pattern-claim-preview:first-child{border-color:#246beb;background:#f7faff;box-shadow:0 0 0 1px rgba(36,107,235,.08)}.pattern-claim-preview strong{color:#14213a;font-size:.73rem}.pattern-claim-preview span{overflow:hidden;margin:.14rem 0;color:#4e5b70;font-size:.68rem;text-overflow:ellipsis;white-space:nowrap}.pattern-claim-preview small{overflow:hidden;color:#7b8799;font-size:.61rem;text-overflow:ellipsis;white-space:nowrap}.pattern-view-all{margin-top:.5rem;border:1px solid #246beb;border-radius:7px;padding:.42rem;color:#246beb;font-size:.68rem;font-weight:700;text-align:center}
        .pattern-section-title{margin:.9rem 0 .45rem;color:#17233b;font-size:.9rem;font-weight:750}.pattern-claims-title{margin-top:1.25rem}
        .pattern-chip-row{display:flex;flex-wrap:wrap;gap:.25rem;margin:.45rem 0}.pattern-chip{display:inline-block;border-radius:999px;background:#f0f5ff;color:#315f9d;padding:.18rem .45rem;font-size:.62rem}
        div[class*="st-key-pattern_library_scroll"]{overflow-x:auto;padding:.15rem .05rem .5rem;scrollbar-width:thin}
        div[class*="st-key-pattern_library_scroll"]>div{flex-wrap:nowrap!important}
        div[class*="st-key-pattern_card_shell_"]{position:relative;flex:0 0 225px!important;height:92px!important;border:1px solid #dfe5ee;border-radius:10px;padding:.65rem!important;background:#fff;transition:border-color .15s ease,box-shadow .15s ease,transform .15s ease}
        div[class*="st-key-pattern_card_shell_"]:hover{border-color:#7da6ef;box-shadow:0 7px 18px rgba(36,107,235,.09);transform:translateY(-1px)}
        div[class*="st-key-pattern_card_shell_selected_"]{border-color:#246beb;box-shadow:0 0 0 1px #246beb;background:#f7faff}
        div[class*="st-key-pattern_card_shell_"] .pattern-card{height:100%;border:0;border-radius:0;padding:0;background:transparent;box-shadow:none}
        .pattern-card{display:flex;align-items:center;gap:.55rem;height:100%}.pattern-card-icon{display:grid;place-items:center;width:32px;height:32px;flex:0 0 32px;border-radius:7px;background:#edf4ff;color:#246beb;font-size:1.05rem}.pattern-card-copy{display:flex;min-width:0;flex-direction:column}.pattern-card-copy strong{overflow:hidden;color:#17233b;font-size:.72rem;text-overflow:ellipsis;white-space:nowrap}.pattern-card-copy span{margin-top:.2rem;color:#788499;font-size:.64rem}
        div[class*="st-key-pattern_card_shell_"] div[class*="st-key-pattern_card_click_"]{position:absolute;inset:0;z-index:5;height:100%;margin:0}
        div[class*="st-key-pattern_card_shell_"] div[class*="st-key-pattern_card_click_"] div[data-testid="stButton"],div[class*="st-key-pattern_card_shell_"] div[class*="st-key-pattern_card_click_"] button{width:100%;height:100%;min-height:100%;margin:0}
        div[class*="st-key-pattern_card_shell_"] div[class*="st-key-pattern_card_click_"] button{opacity:0;cursor:pointer}
        div[class*="st-key-pattern_display_mode"]{margin-bottom:.05rem}
        @media(max-width:1100px){div[class*="st-key-pattern_workspace"] div[data-testid="stHorizontalBlock"]{flex-wrap:wrap}div[class*="st-key-pattern_workspace"] div[data-testid="stColumn"]{width:100%!important;flex:1 1 100%!important}.pattern-side-panel{min-height:auto}.pattern-financial-row span{white-space:normal}}
        @media(max-width:700px){.pattern-map-heading span,.pattern-setup-heading span{display:none}}
        </style>
        """,
        unsafe_allow_html=True,
    )
