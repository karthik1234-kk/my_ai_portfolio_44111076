"""Call Centre Transcript Quality Scorer (AI-51).

Streamlit web application that ingests call_transcripts.csv, masks PII,
computes agent and call metrics with Pandas, and uses the Groq API
(openai/gpt-oss-20b) for 3-bullet call summaries, quote-verified 5-item
quality checklists, and constructive coaching tips.
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_analyzer import (
    AIAnalysisError,
    DEFAULT_MODEL,
    analyze_single_call,
    get_groq_api_key,
    get_model_name,
)
from src.data_handler import (
    CSVValidationError,
    MIN_RECOMMENDED_ROWS,
    REQUIRED_COLUMNS,
    compute_agent_analytics,
    compute_kpis,
    filter_calls_dataframe,
    load_and_validate_csv,
    results_dict_to_dataframe,
)
from src.quote_validator import CHECKLIST_ITEMS, CHECKLIST_LABELS

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "call_transcripts.csv"


def _format_duration(seconds: float) -> str:
    """Format seconds into Xm Ys string."""
    total_sec = int(round(seconds))
    mins, secs = divmod(total_sec, 60)
    return f"{mins}m {secs:02d}s"


def _inject_custom_css() -> None:
    """Apply clean, modern, responsive CSS styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .hero-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-header p {
            margin: 0.35rem 0 0 0;
            color: #DBEAFE;
            font-size: 0.95rem;
        }
        .responsible-banner {
            background-color: #EFF6FF;
            border-left: 4px solid #1D4ED8;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin-bottom: 1.2rem;
            color: #1E3A8A;
            font-size: 0.88rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        .summary-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
        }
        .coaching-card {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-left: 4px solid #16A34A;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #14532D;
            margin-top: 0.6rem;
        }
        .badge-yes {
            display: inline-block;
            background: #DCFCE7;
            color: #166534;
            font-weight: 700;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
        }
        .badge-no {
            display: inline-block;
            background: #FEE2E2;
            color: #991B1B;
            font-weight: 700;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
        }
        .quote-box {
            background: #F8FAFC;
            border-left: 3px solid #94A3B8;
            padding: 0.45rem 0.75rem;
            border-radius: 6px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.84rem;
            color: #1E293B;
            margin-top: 0.3rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "df" not in st.session_state:
        st.session_state.df = None
    if "dataset_meta" not in st.session_state:
        st.session_state.dataset_meta = None
    if "dataset_name" not in st.session_state:
        st.session_state.dataset_name = ""
    if "analysis_results" not in st.session_state:
        st.session_state.analysis_results = {}
    if "analysis_errors" not in st.session_state:
        st.session_state.analysis_errors = {}
    if "upload_error" not in st.session_state:
        st.session_state.upload_error = ""


def _load_dataset(source: Any, label: str) -> None:
    """Validate and store dataset in session state, resetting stale AI results."""
    df, meta = load_and_validate_csv(source)
    st.session_state.df = df
    st.session_state.dataset_meta = meta
    st.session_state.dataset_name = label
    st.session_state.analysis_results = {}
    st.session_state.analysis_errors = {}
    st.session_state.upload_error = ""


def _run_batch_analysis(
    rows_df: pd.DataFrame,
    api_key: str,
    model_name: str,
    max_calls: int,
) -> None:
    """Analyze up to max_calls unanalyzed rows with progress feedback."""
    analyzed_ids = set(st.session_state.analysis_results.keys())
    pending_df = rows_df[~rows_df["call_id"].isin(analyzed_ids)]
    if max_calls > 0:
        pending_df = pending_df.head(max_calls)

    total = len(pending_df)
    if total == 0:
        st.info("All filtered calls have already been analyzed.")
        return

    progress_bar = st.progress(0.0, text="Starting AI transcript analysis...")
    status_box = st.empty()
    successes = 0
    failures = 0

    for idx, (_, row) in enumerate(pending_df.iterrows(), start=1):
        call_id = str(row["call_id"])
        status_box.caption(f"Analyzing `{call_id}` ({idx}/{total}) via `{model_name}`...")
        try:
            res = analyze_single_call(
                call_id=call_id,
                duration_sec=int(row["duration_sec"]),
                resolved=str(row["resolved_norm"]),
                masked_transcript=str(row["masked_transcript"]),
                api_key=api_key,
                model=model_name,
            )
            st.session_state.analysis_results[call_id] = res
            st.session_state.analysis_errors.pop(call_id, None)
            successes += 1
        except AIAnalysisError as exc:
            st.session_state.analysis_errors[call_id] = str(exc)
            failures += 1
            # Stop immediately on invalid API key so we don't spam failed requests
            if "401" in str(exc) or "GROQ_API_KEY" in str(exc):
                progress_bar.empty()
                status_box.empty()
                st.error(str(exc))
                return

        progress_bar.progress(idx / total, text=f"Processed {idx}/{total} calls")
        if idx < total:
            time.sleep(0.25)

    progress_bar.empty()
    status_box.empty()
    if successes > 0 and failures == 0:
        st.success(f"Completed AI analysis for {successes} call(s).")
    elif successes > 0 and failures > 0:
        st.warning(
            f"Analyzed {successes} call(s), with {failures} error(s). Check Call Details for error messages."
        )
    else:
        st.error(f"Batch analysis failed for all {failures} call(s). Check API key/rate limits.")


def _render_kpi_card(col: Any, label: str, value: str, sub: str) -> None:
    """Render a styled KPI card inside a Streamlit column."""
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_dashboard_tab(
    filtered_df: pd.DataFrame,
    results_df: pd.DataFrame,
    kpis: Dict[str, Any],
    agent_df: pd.DataFrame,
) -> None:
    """Render Executive Dashboard with KPI cards and Agent Performance charts."""
    c1, c2, c3, c4, c5 = st.columns(5)
    _render_kpi_card(c1, "Total Calls", f"{kpis['total_calls']}", "Filtered records")
    _render_kpi_card(c2, "Total Agents", f"{kpis['total_agents']}", "Unique masked IDs")
    _render_kpi_card(
        c3,
        "Avg Call Duration",
        f"{kpis['avg_duration_sec']}s",
        _format_duration(kpis["avg_duration_sec"]),
    )
    _render_kpi_card(
        c4,
        "Resolution Rate",
        f"{kpis['resolution_rate_pct']}%",
        "Resolved = Yes",
    )
    q_val = (
        f"{kpis['overall_quality_score_pct']}%"
        if kpis["overall_quality_score_pct"] is not None
        else "—"
    )
    q_sub = (
        f"Across {kpis['analyzed_count']} analyzed call(s)"
        if kpis["analyzed_count"] > 0
        else "Run AI analysis to score"
    )
    _render_kpi_card(c5, "Overall Quality Score", q_val, q_sub)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if agent_df.empty:
        st.info("No records match the current filters.")
        return

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Resolution Rate vs Quality Score by Agent")
        has_quality = (
            "avg_quality_score_pct" in agent_df.columns
            and agent_df["avg_quality_score_pct"].notna().any()
        )
        fig1 = go.Figure()
        fig1.add_trace(
            go.Bar(
                name="Resolution Rate (%)",
                x=agent_df["agent_id"],
                y=agent_df["resolution_rate_pct"],
                marker_color="#2563EB",
                text=agent_df["resolution_rate_pct"].astype(str) + "%",
                textposition="outside",
            )
        )
        if has_quality:
            q_series = pd.to_numeric(
                agent_df["avg_quality_score_pct"], errors="coerce"
            ).fillna(0.0)
            fig1.add_trace(
                go.Bar(
                    name="Quality Score (%)",
                    x=agent_df["agent_id"],
                    y=q_series,
                    marker_color="#10B981",
                    text=[
                        f"{v:.1f}%" if pd.notna(orig) else "N/A"
                        for v, orig in zip(q_series, agent_df["avg_quality_score_pct"])
                    ],
                    textposition="outside",
                )
            )
        fig1.update_layout(
            barmode="group",
            yaxis=dict(title="Percentage (%)", range=[0, 115]),
            xaxis=dict(title="Agent ID"),
            height=370,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig1, width="stretch")

    with chart_col2:
        st.subheader("Average Call Duration & Call Volume by Agent")
        fig2 = px.bar(
            agent_df,
            x="agent_id",
            y="avg_duration_sec",
            color="total_calls",
            color_continuous_scale="Blues",
            text="avg_duration_sec",
            labels={
                "agent_id": "Agent ID",
                "avg_duration_sec": "Avg Duration (sec)",
                "total_calls": "Calls",
            },
        )
        fig2.update_traces(texttemplate="%{text:.1f}s", textposition="outside")
        fig2.update_layout(
            yaxis=dict(
                title="Avg Duration (sec)",
                range=[0, max(agent_df["avg_duration_sec"].max() * 1.22, 60)],
            ),
            height=370,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig2, width="stretch")

    if not results_df.empty:
        st.subheader("Checklist Item Pass Rates (Quote-Verified)")
        merged_res = filtered_df[["call_id"]].merge(results_df, on="call_id", how="inner")
        if not merged_res.empty:
            pass_rates = []
            for item in CHECKLIST_ITEMS:
                rate = round(float((merged_res[f"{item}_score"] == "Yes").mean() * 100.0), 1)
                pass_rates.append({"Checklist Item": CHECKLIST_LABELS[item], "Pass Rate (%)": rate})
            pr_df = pd.DataFrame(pass_rates)
            fig3 = px.bar(
                pr_df,
                x="Checklist Item",
                y="Pass Rate (%)",
                color="Pass Rate (%)",
                color_continuous_scale="Tealgrn",
                text="Pass Rate (%)",
            )
            fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig3.update_layout(
                yaxis=dict(range=[0, 115]),
                height=320,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig3, width="stretch")


def _render_data_tab(df: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Render CSV Upload validation summary and masked DataFrame preview."""
    st.subheader("Dataset Validation & Masked Preview")

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Rows Loaded", meta["row_count"])
    v2.metric(
        f"Min {MIN_RECOMMENDED_ROWS} Rows Check",
        "Passed" if meta["meets_min_rows"] else f"Below {MIN_RECOMMENDED_ROWS}",
    )
    v3.metric("Required Columns", f"{len(REQUIRED_COLUMNS)}/{len(REQUIRED_COLUMNS)} Valid")
    v4.metric("PII Items Masked", meta["total_pii_masked"])

    if not meta["meets_min_rows"]:
        st.warning(
            f"Assignment requires a minimum of {MIN_RECOMMENDED_ROWS} records for full evaluation; "
            f"this file currently has {meta['row_count']} row(s)."
        )

    pii = meta["pii_totals"]
    st.caption(
        f"PII Masking Breakdown — Cards: {pii['cards']} | Phones: {pii['phones']} | "
        f"Addresses: {pii['addresses']} | Emails: {pii['emails']}"
    )

    preview_cols = [
        "call_id",
        "agent_id",
        "call_date",
        "duration_sec",
        "resolved",
        "pii_masked_count",
        "transcript",
    ]
    st.dataframe(df[preview_cols], width="stretch", height=440)

    csv_bytes = df[REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download PII-Masked CSV",
        data=csv_bytes,
        file_name="masked_call_transcripts.csv",
        mime="text/csv",
    )


def _render_agent_analytics_tab(agent_df: pd.DataFrame) -> None:
    """Render agent-wise analytics table and coaching insights."""
    st.subheader("Agent-Wise Performance & Coaching Analytics")
    st.caption(
        "All averages, totals, and resolution rates are computed deterministically with Pandas. "
        "Quality scores support coaching only."
    )

    if agent_df.empty:
        st.info("No agent records match the current filters.")
        return

    display_df = agent_df.copy()
    rename_map = {
        "agent_id": "Agent ID",
        "total_calls": "Total Calls",
        "avg_duration_sec": "Avg Duration (s)",
        "resolution_rate_pct": "Resolution Rate (%)",
        "analyzed_calls": "Analyzed Calls",
        "avg_quality_score_pct": "Avg Quality Score (%)",
        "checklist_greeting_rate_pct": "Greeting (%)",
        "checklist_verification_rate_pct": "Verification (%)",
        "checklist_empathy_rate_pct": "Empathy (%)",
        "checklist_resolution_rate_pct": "Checklist Resolution (%)",
        "checklist_closing_rate_pct": "Closing (%)",
    }

    cols_to_show = [
        "agent_id",
        "total_calls",
        "avg_duration_sec",
        "resolution_rate_pct",
        "analyzed_calls",
        "avg_quality_score_pct",
    ]
    for item in CHECKLIST_ITEMS:
        col_name = f"checklist_{item}_rate_pct"
        if col_name in display_df.columns:
            cols_to_show.append(col_name)

    nice_df = display_df[cols_to_show].rename(columns=rename_map)
    st.dataframe(nice_df, width="stretch", hide_index=True)

    checklist_rate_cols = [
        f"checklist_{item}_rate_pct"
        for item in CHECKLIST_ITEMS
        if f"checklist_{item}_rate_pct" in agent_df.columns
    ]
    if checklist_rate_cols and agent_df["analyzed_calls"].sum() > 0:
        st.markdown("#### Coaching Focus Areas by Agent")
        focus_rows: List[Dict[str, Any]] = []
        for _, r in agent_df.iterrows():
            if int(r.get("analyzed_calls", 0)) == 0:
                continue
            item_scores = {
                CHECKLIST_LABELS[c.replace("checklist_", "").replace("_rate_pct", "")]: float(r[c])
                for c in checklist_rate_cols
                if pd.notna(r[c])
            }
            if item_scores:
                weakest_item = min(item_scores, key=item_scores.get)
                focus_rows.append(
                    {
                        "Agent ID": r["agent_id"],
                        "Analyzed Calls": int(r["analyzed_calls"]),
                        "Avg Quality Score": f"{r['avg_quality_score_pct']:.1f}%",
                        "Primary Coaching Opportunity": f"{weakest_item} ({item_scores[weakest_item]:.1f}%)",
                    }
                )
        if focus_rows:
            st.dataframe(pd.DataFrame(focus_rows), width="stretch", hide_index=True)


def _render_call_details_tab(
    filtered_df: pd.DataFrame,
    api_key: str,
    model_name: str,
) -> None:
    """Render individual call summary, quote-backed checklist, coaching tip, and transcript."""
    st.subheader("Individual Call Review & Coaching Recommendations")

    if filtered_df.empty:
        st.info("No calls match your current filter selection.")
        return

    options = filtered_df["call_id"].tolist()
    row_lookup = filtered_df.set_index("call_id").to_dict(orient="index")

    def _format_option(cid: str) -> str:
        info = row_lookup[cid]
        return f"{cid} — {info['agent_id']} ({info['duration_sec']}s, Resolved: {info['resolved_norm']})"

    selected_id = st.selectbox("Select a Call to Inspect", options, format_func=_format_option)
    call_row = row_lookup[selected_id]

    meta_c1, meta_c2, meta_c3, meta_c4, meta_c5 = st.columns([1, 1, 1, 1, 1.3])
    meta_c1.metric("Call ID", selected_id)
    meta_c2.metric("Agent ID", call_row["agent_id"])
    meta_c3.metric("Date", call_row["call_date"])
    meta_c4.metric("Duration", f"{call_row['duration_sec']}s")
    with meta_c5:
        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        existing = st.session_state.analysis_results.get(selected_id)
        btn_label = "Re-analyze Call" if existing else "Analyze This Call"
        if st.button(btn_label, type="primary", width="stretch"):
            with st.spinner(f"Analyzing {selected_id} with {model_name}..."):
                try:
                    result = analyze_single_call(
                        call_id=selected_id,
                        duration_sec=int(call_row["duration_sec"]),
                        resolved=str(call_row["resolved_norm"]),
                        masked_transcript=str(call_row["masked_transcript"]),
                        api_key=api_key,
                        model=model_name,
                    )
                    st.session_state.analysis_results[selected_id] = result
                    st.session_state.analysis_errors.pop(selected_id, None)
                    st.rerun()
                except AIAnalysisError as exc:
                    st.session_state.analysis_errors[selected_id] = str(exc)

    if selected_id in st.session_state.analysis_errors:
        st.error(st.session_state.analysis_errors[selected_id])

    result = st.session_state.analysis_results.get(selected_id)
    left_col, right_col = st.columns([1.25, 1])

    with left_col:
        if result:
            st.markdown(
                f"#### Quality Score: **{result['yes_count']} / {result['total_items']}** "
                f"({result['quality_score_pct']}%)"
            )
            if result.get("downgraded_items"):
                names = ", ".join(CHECKLIST_LABELS[i] for i in result["downgraded_items"])
                st.warning(
                    f"Quote Verification Rule Applied: {names} marked 'No' because a verbatim "
                    "supporting quote was missing or did not exactly match the transcript."
                )

            summary = result["summary"]
            st.markdown(
                f"""
                <div class="summary-card">
                    <strong>3-Point Call Summary</strong>
                    <ul style="margin-top: 0.45rem; margin-bottom: 0;">
                        <li><strong>Issue:</strong> {html.escape(summary['issue'])}</li>
                        <li><strong>Action:</strong> {html.escape(summary['action'])}</li>
                        <li><strong>Outcome:</strong> {html.escape(summary['outcome'])}</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Quality Checklist (Quote-Verified)")
            for item in CHECKLIST_ITEMS:
                chk = result["checklist"][item]
                badge = (
                    '<span class="badge-yes">YES</span>'
                    if chk["score"] == "Yes"
                    else '<span class="badge-no">NO</span>'
                )
                quote_html = (
                    f'<div class="quote-box">"{html.escape(chk["quote"])}"</div>'
                    if chk["quote"]
                    else f'<div style="color:#64748B;font-size:0.82rem;margin-top:0.2rem;">{html.escape(chk["note"])}</div>'
                )
                st.markdown(
                    f"""
                    <div class="summary-card" style="padding: 0.7rem 1rem; margin-bottom: 0.55rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong>{CHECKLIST_LABELS[item]}</strong>
                            {badge}
                        </div>
                        {quote_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="coaching-card">
                    <strong>Coaching Recommendation (Developmental Only)</strong>
                    <p style="margin: 0.35rem 0 0 0;">{html.escape(result['coaching_tip'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(
                "This call has not been analyzed yet. Click **Analyze This Call** above "
                "or run a batch analysis from the sidebar."
            )

    with right_col:
        st.markdown("#### PII-Masked Transcript")
        st.caption(
            f"PII replacements in this call: {call_row['pii_masked_count']} | "
            f"Reported Resolved: {call_row['resolved_norm']}"
        )
        lines = str(call_row["masked_transcript"]).splitlines()
        numbered = "\n".join(f"{i:02d} | {line}" for i, line in enumerate(lines, start=1))
        st.text_area(
            "Transcript",
            value=numbered,
            height=540,
            disabled=True,
            label_visibility="collapsed",
        )

    # Export analyzed results
    if st.session_state.analysis_results:
        st.divider()
        exp_c1, exp_c2 = st.columns(2)
        res_df = results_dict_to_dataframe(st.session_state.analysis_results)
        with exp_c1:
            st.download_button(
                "Export Analyzed Results (CSV)",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="quality_scores_report.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp_c2:
            export_json = json.dumps(
                list(st.session_state.analysis_results.values()), indent=2
            ).encode("utf-8")
            st.download_button(
                "Export Full Audit Report (JSON)",
                data=export_json,
                file_name="quality_scores_audit.json",
                mime="application/json",
                width="stretch",
            )


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="Call Centre Transcript Quality Scorer",
        page_icon="🎧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()

    st.markdown(
        """
        <div class="hero-header">
            <h1>Call Centre Transcript Quality Scorer</h1>
            <p>AI-51 · Quote-Verified QA Scoring, 3-Bullet Summaries &amp; Constructive Agent Coaching</p>
        </div>
        <div class="responsible-banner">
            <strong>Responsible AI Policy:</strong> All phone numbers, card numbers, and addresses are masked prior to AI processing.
            Quality scores and tips are strictly for <strong>agent coaching and development</strong> — never for disciplinary decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("1. Dataset Upload")
        uploaded_file = st.file_uploader(
            "Upload call_transcripts.csv",
            type=["csv"],
            help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}. Minimum {MIN_RECOMMENDED_ROWS} rows recommended.",
        )

        if uploaded_file is not None:
            file_token = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.dataset_name != file_token:
                try:
                    _load_dataset(uploaded_file, file_token)
                except CSVValidationError as exc:
                    st.session_state.df = None
                    st.session_state.dataset_meta = None
                    st.session_state.dataset_name = file_token
                    st.session_state.analysis_results = {}
                    st.session_state.analysis_errors = {}
                    st.session_state.upload_error = str(exc)
                    st.error(f"CSV Validation Error: {exc}")
        else:
            # If user cleared an invalid upload, clear upload_error and fall back cleanly
            if st.session_state.upload_error:
                st.session_state.upload_error = ""
                st.session_state.dataset_name = ""

        if SAMPLE_CSV_PATH.exists():
            if st.button("Load Sample Dataset (100 calls)", width="stretch"):
                try:
                    _load_dataset(SAMPLE_CSV_PATH, "sample:call_transcripts.csv")
                    st.rerun()
                except CSVValidationError as exc:
                    st.error(str(exc))

        # Auto-load sample dataset on first visit if nothing is loaded and no upload error is active
        if (
            st.session_state.df is None
            and uploaded_file is None
            and not st.session_state.upload_error
            and SAMPLE_CSV_PATH.exists()
        ):
            try:
                _load_dataset(SAMPLE_CSV_PATH, "sample:call_transcripts.csv")
            except CSVValidationError as exc:
                st.error(str(exc))

        st.divider()
        st.header("2. Groq API Settings")
        configured_key = get_groq_api_key()
        session_key = ""
        if configured_key:
            st.success("GROQ_API_KEY detected (.env / Secrets)")
        else:
            st.warning("GROQ_API_KEY not found in .env or Secrets")
            session_key = st.text_input(
                "Enter Groq API Key (session only)",
                type="password",
                help="Never hardcoded or saved to disk.",
            )
        active_api_key = configured_key or session_key
        active_model = get_model_name() or DEFAULT_MODEL
        st.caption(f"Active Model: `{active_model}`")

        if st.session_state.df is not None:
            df_all: pd.DataFrame = st.session_state.df
            st.divider()
            st.header("3. Filters (Pandas)")
            all_agents = sorted(df_all["agent_id"].unique().tolist())
            selected_agents = st.multiselect(
                "Filter by Agent", options=all_agents, default=all_agents
            )
            resolved_choice = st.selectbox(
                "Resolution Status", options=["All", "Yes", "No"], index=0
            )
            search_kw = st.text_input("Search Call ID / Transcript", value="")

            filtered_df = filter_calls_dataframe(
                df_all,
                agents=selected_agents if selected_agents else [],
                resolved_filter=resolved_choice,
                search_query=search_kw,
            )

            st.divider()
            st.header("4. Batch AI Scoring")
            analyzed_in_view = int(
                filtered_df["call_id"].isin(st.session_state.analysis_results.keys()).sum()
            )
            st.caption(
                f"Analyzed in current view: **{analyzed_in_view} / {len(filtered_df)}**"
            )
            batch_option = st.selectbox(
                "Batch Size",
                options=["Next 5 Calls", "Next 10 Calls", "Next 20 Calls", "All Remaining"],
                index=1,
            )
            batch_map = {
                "Next 5 Calls": 5,
                "Next 10 Calls": 10,
                "Next 20 Calls": 20,
                "All Remaining": 0,
            }
            if st.button("Run AI Quality Analysis", type="primary", width="stretch"):
                if not active_api_key:
                    st.error("Please configure GROQ_API_KEY before running AI analysis.")
                else:
                    _run_batch_analysis(
                        filtered_df,
                        api_key=active_api_key,
                        model_name=active_model,
                        max_calls=batch_map[batch_option],
                    )
        else:
            filtered_df = pd.DataFrame()

    if st.session_state.upload_error:
        st.error(f"CSV Validation Error: {st.session_state.upload_error}")
        st.info(
            "Please upload a valid `call_transcripts.csv` containing all required columns "
            f"({', '.join(REQUIRED_COLUMNS)}) or click **Load Sample Dataset (100 calls)** in the sidebar."
        )
        return

    if st.session_state.df is None:
        st.info("Upload a valid `call_transcripts.csv` file from the sidebar to begin.")
        return

    results_df = results_dict_to_dataframe(st.session_state.analysis_results)
    kpis = compute_kpis(filtered_df, results_df)
    agent_df = compute_agent_analytics(filtered_df, results_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Dashboard",
            "CSV Upload & Data Preview",
            "Agent Analytics",
            "Call Details & Coaching",
        ]
    )

    with tab1:
        _render_dashboard_tab(filtered_df, results_df, kpis, agent_df)
    with tab2:
        _render_data_tab(filtered_df, st.session_state.dataset_meta)
    with tab3:
        _render_agent_analytics_tab(agent_df)
    with tab4:
        _render_call_details_tab(filtered_df, active_api_key, active_model)


if __name__ == "__main__":
    main()
