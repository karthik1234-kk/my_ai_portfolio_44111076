"""CSV loading, validation, PII masking, and Pandas-only analytics."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from src.pii_masker import mask_pii
from src.quote_validator import CHECKLIST_ITEMS

REQUIRED_COLUMNS: List[str] = [
    "call_id",
    "agent_id",
    "call_date",
    "duration_sec",
    "transcript",
    "resolved",
]

MIN_RECOMMENDED_ROWS = 100
MIN_REQUIRED_ROWS = MIN_RECOMMENDED_ROWS


class CSVValidationError(ValueError):
    """Raised when an uploaded CSV file fails structural or content validation."""


def load_and_validate_csv(
    source: Union[str, Path, BytesIO, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load a CSV file into a Pandas DataFrame, validate it, and mask transcript PII.

    Args:
        source: File path or Streamlit UploadedFile / file-like object.

    Returns:
        Tuple of (validated_df, metadata_dict).

    Raises:
        CSVValidationError: If the file is empty, unreadable, malformed, or missing
            required columns.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise CSVValidationError(f"CSV file not found: {path}")
            if path.stat().st_size == 0:
                raise CSVValidationError("The CSV file is empty (0 bytes).")
            df = pd.read_csv(path, dtype={"call_id": str, "agent_id": str})
        else:
            raw_bytes = source.getvalue() if hasattr(source, "getvalue") else source.read()
            if not raw_bytes:
                raise CSVValidationError("The uploaded file is empty (0 bytes).")
            if isinstance(raw_bytes, bytes):
                try:
                    text = raw_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = raw_bytes.decode("latin-1")
            else:
                text = str(raw_bytes)
            if not text.strip():
                raise CSVValidationError("The uploaded CSV contains no data.")
            df = pd.read_csv(StringIO(text), dtype={"call_id": str, "agent_id": str})
    except CSVValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise CSVValidationError("The CSV file has no columns or rows.") from exc
    except pd.errors.ParserError as exc:
        raise CSVValidationError(f"Could not parse CSV format: {exc}") from exc
    except Exception as exc:
        raise CSVValidationError(f"Failed to read CSV file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise CSVValidationError("The CSV file contains headers but zero call records.")

    # Normalize column whitespace
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise CSVValidationError(
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Expected columns: "
            + ", ".join(REQUIRED_COLUMNS)
        )

    # Drop completely empty rows
    df = df.dropna(how="all").copy()
    if df.empty:
        raise CSVValidationError("All rows in the CSV file are blank.")

    # Clean fields using Pandas
    df["call_id"] = df["call_id"].fillna("").astype(str).str.strip()
    df["agent_id"] = df["agent_id"].fillna("UNKNOWN").astype(str).str.strip()
    df["transcript"] = df["transcript"].fillna("").astype(str)
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce")

    if df["duration_sec"].isna().all():
        raise CSVValidationError(
            "Column 'duration_sec' must contain numeric values in seconds."
        )

    invalid_duration_count = int(df["duration_sec"].isna().sum())
    df["duration_sec"] = df["duration_sec"].fillna(0).clip(lower=0).astype(int)

    # Normalize resolved column to Yes / No
    df["resolved_norm"] = (
        df["resolved"]
        .fillna("No")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda v: "Yes" if v in {"yes", "true", "1", "y", "resolved"} else "No")
    )
    df["resolved"] = df["resolved_norm"]

    # Parse call_date cleanly while keeping ISO string representation
    parsed_dates = pd.to_datetime(df["call_date"], errors="coerce")
    df["call_date_dt"] = parsed_dates
    df["call_date"] = df["call_date"].fillna("").astype(str).str.strip()

    # Mask PII in transcripts prior to display or AI processing
    masked_texts: List[str] = []
    pii_totals = {"cards": 0, "phones": 0, "addresses": 0, "emails": 0}
    row_pii_counts: List[int] = []

    for raw_t in df["transcript"].tolist():
        m_text, counts = mask_pii(raw_t)
        masked_texts.append(m_text)
        row_total = sum(counts.values())
        row_pii_counts.append(row_total)
        for k, v in counts.items():
            pii_totals[k] += v

    df["masked_transcript"] = masked_texts
    df["pii_masked_count"] = row_pii_counts

    # Replace raw transcript with masked transcript so unmasked PII never leaks into UI/session
    df["transcript"] = df["masked_transcript"]

    row_count = int(len(df))
    meets_min_rows = row_count >= MIN_RECOMMENDED_ROWS

    metadata = {
        "row_count": row_count,
        "meets_min_rows": meets_min_rows,
        "min_required_rows": MIN_RECOMMENDED_ROWS,
        "invalid_duration_count": invalid_duration_count,
        "pii_totals": pii_totals,
        "total_pii_masked": sum(pii_totals.values()),
        "extra_columns": [c for c in df.columns if c not in REQUIRED_COLUMNS + ["resolved_norm", "call_date_dt", "masked_transcript", "pii_masked_count"]],
    }
    return df, metadata


def results_dict_to_dataframe(results_by_call_id: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Convert per-call AI analysis dictionary into a structured Pandas DataFrame."""
    if not results_by_call_id:
        return pd.DataFrame(
            columns=[
                "call_id",
                "quality_score_pct",
                "yes_count",
                "issue",
                "action",
                "outcome",
                "coaching_tip",
                "downgraded_count",
                "status",
            ]
            + [f"{item}_score" for item in CHECKLIST_ITEMS]
        )

    records: List[Dict[str, Any]] = []
    for call_id, res in results_by_call_id.items():
        if res.get("error"):
            continue
        row: Dict[str, Any] = {
            "call_id": call_id,
            "quality_score_pct": float(res.get("quality_score_pct", 0.0)),
            "yes_count": int(res.get("yes_count", 0)),
            "issue": res.get("summary", {}).get("issue", ""),
            "action": res.get("summary", {}).get("action", ""),
            "outcome": res.get("summary", {}).get("outcome", ""),
            "coaching_tip": res.get("coaching_tip", ""),
            "downgraded_count": len(res.get("downgraded_items", [])),
            "status": "Analyzed",
        }
        checklist = res.get("checklist", {})
        for item in CHECKLIST_ITEMS:
            row[f"{item}_score"] = checklist.get(item, {}).get("score", "No")
        records.append(row)

    if not records:
        return pd.DataFrame(
            columns=[
                "call_id",
                "quality_score_pct",
                "yes_count",
                "issue",
                "action",
                "outcome",
                "coaching_tip",
                "downgraded_count",
                "status",
            ]
            + [f"{item}_score" for item in CHECKLIST_ITEMS]
        )

    return pd.DataFrame(records)


def filter_calls_dataframe(
    df: pd.DataFrame,
    agents: Optional[List[str]] = None,
    resolved_filter: str = "All",
    search_query: str = "",
) -> pd.DataFrame:
    """Filter calls DataFrame strictly using Pandas boolean indexing."""
    filtered = df.copy()
    if agents:
        filtered = filtered[filtered["agent_id"].isin(agents)]
    if resolved_filter in {"Yes", "No"}:
        filtered = filtered[filtered["resolved_norm"] == resolved_filter]
    if search_query and search_query.strip():
        q = search_query.strip()
        mask = (
            filtered["call_id"].str.contains(q, case=False, na=False)
            | filtered["agent_id"].str.contains(q, case=False, na=False)
            | filtered["masked_transcript"].str.contains(q, case=False, na=False)
        )
        filtered = filtered[mask]
    return filtered


def compute_kpis(
    df: pd.DataFrame, results_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """Compute dashboard KPIs strictly using Pandas."""
    if df.empty:
        return {
            "total_calls": 0,
            "total_agents": 0,
            "avg_duration_sec": 0.0,
            "resolution_rate_pct": 0.0,
            "overall_quality_score_pct": None,
            "analyzed_count": 0,
        }

    total_calls = int(df["call_id"].count())
    total_agents = int(df["agent_id"].nunique())
    avg_duration_sec = round(float(df["duration_sec"].mean()), 1)
    resolution_rate_pct = round(
        float((df["resolved_norm"] == "Yes").mean() * 100.0), 1
    )

    overall_quality: Optional[float] = None
    analyzed_count = 0
    if results_df is not None and not results_df.empty:
        merged = df[["call_id"]].merge(
            results_df[["call_id", "quality_score_pct"]], on="call_id", how="inner"
        )
        analyzed_count = int(len(merged))
        if analyzed_count > 0:
            overall_quality = round(float(merged["quality_score_pct"].mean()), 1)

    return {
        "total_calls": total_calls,
        "total_agents": total_agents,
        "avg_duration_sec": avg_duration_sec,
        "resolution_rate_pct": resolution_rate_pct,
        "overall_quality_score_pct": overall_quality,
        "analyzed_count": analyzed_count,
    }


def compute_agent_analytics(
    df: pd.DataFrame, results_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Compute agent-wise metrics strictly using Pandas groupby & aggregations."""
    if df.empty:
        return pd.DataFrame()

    base = df.assign(is_resolved=(df["resolved_norm"] == "Yes").astype(float))
    agent_stats = (
        base.groupby("agent_id", as_index=False)
        .agg(
            total_calls=("call_id", "count"),
            avg_duration_sec=("duration_sec", "mean"),
            resolution_rate_pct=("is_resolved", "mean"),
        )
    )
    agent_stats["avg_duration_sec"] = agent_stats["avg_duration_sec"].round(1)
    agent_stats["resolution_rate_pct"] = (
        agent_stats["resolution_rate_pct"] * 100.0
    ).round(1)

    if results_df is not None and not results_df.empty:
        merged = df[["call_id", "agent_id"]].merge(
            results_df, on="call_id", how="inner"
        )
        if not merged.empty:
            for item in CHECKLIST_ITEMS:
                merged[f"{item}_pass"] = (
                    merged[f"{item}_score"] == "Yes"
                ).astype(float) * 100.0

            agg_spec: Dict[str, Tuple[str, str]] = {
                "analyzed_calls": ("call_id", "count"),
                "avg_quality_score_pct": ("quality_score_pct", "mean"),
            }
            for item in CHECKLIST_ITEMS:
                agg_spec[f"checklist_{item}_rate_pct"] = (f"{item}_pass", "mean")

            ai_agent = merged.groupby("agent_id", as_index=False).agg(**agg_spec)
            ai_agent["avg_quality_score_pct"] = ai_agent[
                "avg_quality_score_pct"
            ].round(1)
            for item in CHECKLIST_ITEMS:
                ai_agent[f"checklist_{item}_rate_pct"] = ai_agent[
                    f"checklist_{item}_rate_pct"
                ].round(1)

            agent_stats = agent_stats.merge(ai_agent, on="agent_id", how="left")
            agent_stats["analyzed_calls"] = (
                agent_stats["analyzed_calls"].fillna(0).astype(int)
            )
        else:
            agent_stats["analyzed_calls"] = 0
            agent_stats["avg_quality_score_pct"] = float("nan")
    else:
        agent_stats["analyzed_calls"] = 0
        agent_stats["avg_quality_score_pct"] = float("nan")

    return agent_stats.sort_values("agent_id").reset_index(drop=True)
