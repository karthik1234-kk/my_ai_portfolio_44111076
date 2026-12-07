"""Automated test suite for Call Centre Transcript Quality Scorer (AI-51).

Covers CSV validation, PII masking, quote-backed scoring enforcement,
Pandas analytics, edge cases (short calls, crosstalk, missing speaker labels),
and Groq API error handling.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from groq import APIConnectionError, APIError, AuthenticationError, RateLimitError
from streamlit.testing.v1 import AppTest

from src.ai_analyzer import (
    AIAnalysisError,
    analyze_single_call,
    get_groq_api_key,
    load_prompt_template,
)
from src.data_handler import (
    CSVValidationError,
    compute_agent_analytics,
    compute_kpis,
    filter_calls_dataframe,
    load_and_validate_csv,
    results_dict_to_dataframe,
)
from src.pii_masker import mask_pii
from src.quote_validator import validate_and_normalize_ai_response, validate_quote

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "call_transcripts.csv"


def test_load_sample_csv_meets_min_100_rows():
    df, meta = load_and_validate_csv(SAMPLE_CSV)
    assert len(df) == 100
    assert df["call_id"].nunique() == 100
    assert meta["meets_min_rows"] is True
    assert meta["min_required_rows"] == 100
    assert df["agent_id"].nunique() == 12


def test_all_100_records_end_to_end_pipeline():
    df, _ = load_and_validate_csv(SAMPLE_CSV)
    results_by_id = {}

    def _fake_create(**kwargs):
        user_msg = kwargs["messages"][1]["content"]
        # Pick the first Agent: line from the transcript section to satisfy verbatim quote rule
        transcript_part = user_msg.split("Transcript:\n", 1)[1]
        lines = [ln.strip() for ln in transcript_part.splitlines() if ln.strip()]
        first_line = lines[0] if lines else ""
        payload = json.dumps(
            {
                "summary": {
                    "issue": "Customer contacted support regarding an account issue.",
                    "action": "Agent reviewed the case details.",
                    "outcome": "Outcome recorded on case.",
                },
                "checklist": {
                    "greeting": {"score": "Yes", "quote": first_line},
                    "verification": {"score": "No", "quote": ""},
                    "empathy": {"score": "No", "quote": ""},
                    "resolution": {"score": "No", "quote": ""},
                    "closing": {"score": "No", "quote": ""},
                },
                "coaching_tip": "Verify account details and close politely.",
            }
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = _fake_create

    with patch("src.ai_analyzer.Groq", return_value=mock_client):
        for _, row in df.iterrows():
            cid = str(row["call_id"])
            results_by_id[cid] = analyze_single_call(
                call_id=cid,
                duration_sec=int(row["duration_sec"]),
                resolved=str(row["resolved_norm"]),
                masked_transcript=str(row["masked_transcript"]),
                api_key="test-key-not-hardcoded",
            )

    assert len(results_by_id) == 100
    res_df = results_dict_to_dataframe(results_by_id)
    kpis = compute_kpis(df, res_df)
    agent_df = compute_agent_analytics(df, res_df)
    assert kpis["total_calls"] == 100
    assert kpis["analyzed_count"] == 100
    assert kpis["total_agents"] == 12
    assert len(agent_df) == 12
    assert agent_df["analyzed_calls"].sum() == 100


def test_csv_empty_file_raises_clear_error():
    empty_buf = BytesIO(b"")
    with pytest.raises(CSVValidationError, match="empty"):
        load_and_validate_csv(empty_buf)


def test_csv_missing_required_columns_raises_clear_error():
    bad_csv = BytesIO(b"call_id,agent_id\nCALL01,AG01\n")
    with pytest.raises(CSVValidationError, match="Missing required column"):
        load_and_validate_csv(bad_csv)


def test_csv_below_100_rows_flags_warning_metadata():
    header = "call_id,agent_id,call_date,duration_sec,transcript,resolved\n"
    row = 'CALL01,AG01,2026-01-01,45,"Agent: Hello! How can I help?\nCustomer: Thanks.",Yes\n'
    small_csv = BytesIO((header + row).encode("utf-8"))
    df, meta = load_and_validate_csv(small_csv)
    assert len(df) == 1
    assert meta["meets_min_rows"] is False
    assert meta["min_required_rows"] == 100

    # Boundary check: 99 rows must still flag meets_min_rows == False
    rows_99 = "".join(
        f'CALL{i:03d},AG01,2026-01-01,60,"Agent: Hello\nCustomer: Thanks.",Yes\n'
        for i in range(1, 100)
    )
    df_99, meta_99 = load_and_validate_csv(BytesIO((header + rows_99).encode("utf-8")))
    assert len(df_99) == 99
    assert meta_99["meets_min_rows"] is False


def test_pii_masking_cards_phones_addresses_preserves_refs():
    raw = (
        "Customer: My reference is REF-5017 and case NS-1041. "
        "My card is 4532-1234-5678-9012, phone is +1-555-234-5678, "
        "alternative phone (555) 987-6543, and I live at 742 Evergreen Terrace, Springfield, IL 62704. "
        "Email me at jane.doe@example.com."
    )
    masked, counts = mask_pii(raw)
    assert "4532-1234-5678-9012" not in masked
    assert "+1-555-234-5678" not in masked
    assert "(555) 987-6543" not in masked
    assert "742 Evergreen Terrace" not in masked
    assert "jane.doe@example.com" not in masked
    assert "[MASKED_CARD]" in masked
    assert "[MASKED_PHONE]" in masked
    assert "[MASKED_ADDRESS]" in masked
    assert "[MASKED_EMAIL]" in masked
    assert "REF-5017" in masked
    assert "NS-1041" in masked
    assert counts["cards"] == 1
    assert counts["phones"] == 2
    assert counts["addresses"] >= 1
    assert counts["emails"] == 1


def test_quote_validation_exact_match_passes():
    transcript = "Agent: Welcome to Northstar Support.\nCustomer: Thanks for helping."
    ok, cleaned = validate_quote("Agent: Welcome to Northstar Support.", transcript)
    assert ok is True
    assert cleaned == "Agent: Welcome to Northstar Support."


def test_critical_rule_missing_or_paraphrased_quote_marks_no():
    transcript = (
        "Agent: Welcome to Northstar Support. How may I help?\n"
        "Customer: My bill looks wrong.\n"
        "Agent: I checked the invoice and refunded the duplicate fee.\n"
        "Agent: Have a good day."
    )
    ai_payload = {
        "summary": {
            "issue": "Customer noticed a billing issue.",
            "action": "Agent checked the invoice and refunded the duplicate fee.",
            "outcome": "Duplicate fee refunded.",
        },
        "checklist": {
            "greeting": {
                "score": "Yes",
                "quote": "Agent: Welcome to Northstar Support. How may I help?",
            },
            "verification": {
                "score": "Yes",
                "quote": "",  # Missing quote -> MUST become No
            },
            "empathy": {
                "score": "Yes",
                "quote": "Agent: I am sorry about the billing error.",  # Hallucinated/paraphrased -> MUST become No
            },
            "resolution": {
                "score": "Yes",
                "quote": "Agent: I checked the invoice and refunded the duplicate fee.",
            },
            "closing": {
                "score": "Yes",
                "quote": "Agent: Have a good day.",
            },
        },
        "coaching_tip": "Confirm account verification and explicitly acknowledge frustration.",
    }
    res = validate_and_normalize_ai_response(json.dumps(ai_payload), transcript)
    assert res["checklist"]["greeting"]["score"] == "Yes"
    assert res["checklist"]["verification"]["score"] == "No"
    assert res["checklist"]["verification"]["downgraded"] is True
    assert res["checklist"]["empathy"]["score"] == "No"
    assert res["checklist"]["empathy"]["downgraded"] is True
    assert res["checklist"]["resolution"]["score"] == "Yes"
    assert res["checklist"]["closing"]["score"] == "Yes"
    assert res["yes_count"] == 3
    assert res["quality_score_pct"] == 60.0


def test_edge_case_very_short_call():
    short_transcript = "Agent: Hello, Northstar Support.\nCustomer: Wrong number, sorry."
    ai_payload = {
        "summary": {
            "issue": "Caller dialed the wrong number.",
            "action": "Agent answered with a greeting.",
            "outcome": "Call ended immediately.",
        },
        "checklist": {
            "greeting": {"score": "Yes", "quote": "Agent: Hello, Northstar Support."},
            "verification": {"score": "No", "quote": ""},
            "empathy": {"score": "No", "quote": ""},
            "resolution": {"score": "No", "quote": ""},
            "closing": {"score": "No", "quote": ""},
        },
        "coaching_tip": "Offer a polite closing even when a caller reaches the wrong number.",
    }
    res = validate_and_normalize_ai_response(json.dumps(ai_payload), short_transcript)
    assert res["yes_count"] == 1
    assert res["quality_score_pct"] == 20.0


def test_edge_case_crosstalk_and_missing_speaker_labels():
    transcript = (
        "Agent: Thank you for calling Northstar Support. My name is Avery. How may I help you today?\n"
        "Hi, I am calling because unexpected charge.\n"
        "[Crosstalk] Customer: Sorry, I was speaking at the same time. Agent: Please go ahead.\n"
        "Agent: I understand how frustrating that must be.\n"
        "Agent: I issued a credit to your balance.\n"
        "Agent: Thank you for contacting Northstar Support."
    )
    ai_payload = {
        "summary": {
            "issue": "Customer called about an unexpected charge.",
            "action": "Agent apologized and issued a credit.",
            "outcome": "Charge resolved with credit.",
        },
        "checklist": {
            "greeting": {
                "score": "Yes",
                "quote": "Agent: Thank you for calling Northstar Support. My name is Avery. How may I help you today?",
            },
            "verification": {"score": "No", "quote": ""},
            "empathy": {
                "score": "Yes",
                "quote": "Agent: I understand how frustrating that must be.",
            },
            "resolution": {
                "score": "Yes",
                "quote": "Agent: I issued a credit to your balance.",
            },
            "closing": {
                "score": "Yes",
                "quote": "Agent: Thank you for contacting Northstar Support.",
            },
        },
        "coaching_tip": "Complete account verification before discussing billing credits.",
    }
    res = validate_and_normalize_ai_response(json.dumps(ai_payload), transcript)
    assert res["yes_count"] == 4
    assert res["quality_score_pct"] == 80.0


def test_invalid_ai_json_raises_value_error():
    with pytest.raises(ValueError):
        validate_and_normalize_ai_response("not valid json at all", "Agent: Hi")


def test_pandas_kpis_and_agent_analytics():
    csv_buf = BytesIO(
        b"call_id,agent_id,call_date,duration_sec,transcript,resolved\n"
        b'C1,AG01,2026-01-01,100,"Agent: Hi\nAgent: Bye",Yes\n'
        b'C2,AG01,2026-01-01,200,"Agent: Hi\nAgent: Bye",No\n'
        b'C3,AG02,2026-01-02,300,"Agent: Hi\nAgent: Bye",Yes\n'
    )
    df, _ = load_and_validate_csv(csv_buf)
    results_by_id = {
        "C1": {
            "quality_score_pct": 80.0,
            "yes_count": 4,
            "summary": {"issue": "i", "action": "a", "outcome": "o"},
            "coaching_tip": "tip",
            "downgraded_items": [],
            "checklist": {
                "greeting": {"score": "Yes"},
                "verification": {"score": "Yes"},
                "empathy": {"score": "No"},
                "resolution": {"score": "Yes"},
                "closing": {"score": "Yes"},
            },
        },
        "C3": {
            "quality_score_pct": 40.0,
            "yes_count": 2,
            "summary": {"issue": "i", "action": "a", "outcome": "o"},
            "coaching_tip": "tip",
            "downgraded_items": [],
            "checklist": {
                "greeting": {"score": "Yes"},
                "verification": {"score": "No"},
                "empathy": {"score": "No"},
                "resolution": {"score": "Yes"},
                "closing": {"score": "No"},
            },
        },
    }
    res_df = results_dict_to_dataframe(results_by_id)
    kpis = compute_kpis(df, res_df)
    assert kpis["total_calls"] == 3
    assert kpis["total_agents"] == 2
    assert kpis["avg_duration_sec"] == 200.0
    assert kpis["resolution_rate_pct"] == 66.7
    assert kpis["overall_quality_score_pct"] == 60.0

    agent_df = compute_agent_analytics(df, res_df)
    ag1 = agent_df[agent_df["agent_id"] == "AG01"].iloc[0]
    assert ag1["total_calls"] == 2
    assert ag1["avg_duration_sec"] == 150.0
    assert ag1["resolution_rate_pct"] == 50.0
    assert ag1["avg_quality_score_pct"] == 80.0
    assert ag1["checklist_resolution_rate_pct"] == 100.0

    filtered = filter_calls_dataframe(df, agents=["AG02"], resolved_filter="Yes")
    assert len(filtered) == 1
    assert filtered.iloc[0]["call_id"] == "C3"


def test_no_hardcoded_api_key_and_single_call_prompt_isolation(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert get_groq_api_key() == ""

    mock_payload = json.dumps(
        {
            "summary": {"issue": "Issue", "action": "Action", "outcome": "Outcome"},
            "checklist": {
                "greeting": {"score": "Yes", "quote": "Agent: Hello"},
                "verification": {"score": "No", "quote": ""},
                "empathy": {"score": "No", "quote": ""},
                "resolution": {"score": "No", "quote": ""},
                "closing": {"score": "No", "quote": ""},
            },
            "coaching_tip": "Add a polite closing.",
        }
    )
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=mock_payload))]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = fake_resp

    with patch("src.ai_analyzer.Groq", return_value=mock_client):
        result = analyze_single_call(
            call_id="CALL_TEST",
            duration_sec=90,
            resolved="Yes",
            masked_transcript="Agent: Hello\nCustomer: Hi",
            api_key="test-key-not-hardcoded",
        )

    assert result["yes_count"] == 1
    sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert "CALL_TEST" in sent_messages[1]["content"]
    assert mock_client.chat.completions.create.call_args.kwargs["model"] == "openai/gpt-oss-20b"


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(AIAnalysisError, match="GROQ_API_KEY is not configured"):
        analyze_single_call(
            call_id="C1",
            duration_sec=50,
            resolved="Yes",
            masked_transcript="Agent: Hi",
            api_key="",
        )


def test_api_error_handling_auth_rate_limit_connection_and_fallback():
    import httpx

    dummy_req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_401 = httpx.Response(401, request=dummy_req)
    resp_429 = httpx.Response(429, request=dummy_req)

    # 1. AuthenticationError -> immediate AIAnalysisError
    auth_client = MagicMock()
    auth_client.chat.completions.create.side_effect = AuthenticationError(
        "Invalid API Key", response=resp_401, body=None
    )
    with patch("src.ai_analyzer.Groq", return_value=auth_client):
        with pytest.raises(AIAnalysisError, match="401 Authentication failed"):
            analyze_single_call("C1", 60, "Yes", "Agent: Hi", api_key="bad-key")

    # 2. RateLimitError -> retries then clear 429 error
    rate_client = MagicMock()
    rate_client.chat.completions.create.side_effect = RateLimitError(
        "Too Many Requests", response=resp_429, body=None
    )
    with patch("src.ai_analyzer.Groq", return_value=rate_client), patch("src.ai_analyzer.time.sleep"):
        with pytest.raises(AIAnalysisError, match="rate limit"):
            analyze_single_call("C1", 60, "Yes", "Agent: Hi", api_key="k", max_retries=1)
    assert rate_client.chat.completions.create.call_count == 2

    # 3. APIConnectionError -> retries then clear network error
    conn_client = MagicMock()
    conn_client.chat.completions.create.side_effect = APIConnectionError(request=dummy_req)
    with patch("src.ai_analyzer.Groq", return_value=conn_client), patch("src.ai_analyzer.time.sleep"):
        with pytest.raises(AIAnalysisError, match="Network error"):
            analyze_single_call("C1", 60, "Yes", "Agent: Hi", api_key="k", max_retries=1)

    # 4. response_format rejection -> falls back cleanly without response_format
    valid_payload = json.dumps(
        {
            "summary": {"issue": "i", "action": "a", "outcome": "o"},
            "checklist": {
                "greeting": {"score": "Yes", "quote": "Agent: Hi"},
                "verification": {"score": "No", "quote": ""},
                "empathy": {"score": "No", "quote": ""},
                "resolution": {"score": "No", "quote": ""},
                "closing": {"score": "No", "quote": ""},
            },
            "coaching_tip": "Add closing.",
        }
    )
    fb_client = MagicMock()
    fb_client.chat.completions.create.side_effect = [
        APIError("response_format json_object unsupported", request=dummy_req, body=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid_payload))]),
    ]
    with patch("src.ai_analyzer.Groq", return_value=fb_client):
        res = analyze_single_call("C1", 60, "Yes", "Agent: Hi", api_key="k")
    assert res["yes_count"] == 1
    assert "response_format" not in fb_client.chat.completions.create.call_args_list[1].kwargs


def test_invalid_ai_json_variants_and_markdown_fence_recovery():
    transcript = "Agent: Hello there.\nCustomer: Need help."

    # Markdown-fenced JSON should recover cleanly
    fenced = (
        "```json\n"
        + json.dumps(
            {
                "summary": {"issue": "Issue", "action": "Action", "outcome": "Outcome"},
                "checklist": {
                    "greeting": {"score": "Yes", "quote": "Agent: Hello there."},
                    "verification": {"score": "No", "quote": ""},
                    "empathy": {"score": "No", "quote": ""},
                    "resolution": {"score": "No", "quote": ""},
                    "closing": {"score": "No", "quote": ""},
                },
                "coaching_tip": "Ask a verification question.",
            }
        )
        + "\n```"
    )
    ok = validate_and_normalize_ai_response(fenced, transcript)
    assert ok["yes_count"] == 1

    # Invalid variants must raise ValueError
    for bad_payload in [
        "",
        "[]",
        '{"summary": {"issue": "x"}}',
        json.dumps({"summary": {"issue": "i", "action": "a", "outcome": "o"}, "checklist": {}}),
        json.dumps(
            {
                "summary": {"issue": "i", "action": "a", "outcome": "o"},
                "checklist": {
                    "greeting": {"score": "No", "quote": ""},
                    "verification": {"score": "No", "quote": ""},
                    "empathy": {"score": "No", "quote": ""},
                    "resolution": {"score": "No", "quote": ""},
                    "closing": {"score": "No", "quote": ""},
                },
                "coaching_tip": "",
            }
        ),
    ]:
        with pytest.raises(ValueError):
            validate_and_normalize_ai_response(bad_payload, transcript)


def test_prompt_v2_improvement_and_brace_safety():
    prompt_text = load_prompt_template()
    assert "Please share what you are calling about" in prompt_text
    assert "audio-dropped" in prompt_text or "disconnected" in prompt_text

    # Transcript containing curly braces must not raise KeyError during prompt formatting
    payload = json.dumps(
        {
            "summary": {"issue": "API payload error", "action": "Checked log", "outcome": "Resolved"},
            "checklist": {
                "greeting": {"score": "Yes", "quote": "Agent: Welcome {user}."},
                "verification": {"score": "No", "quote": ""},
                "empathy": {"score": "No", "quote": ""},
                "resolution": {"score": "No", "quote": ""},
                "closing": {"score": "No", "quote": ""},
            },
            "coaching_tip": "Verify account before troubleshooting.",
        }
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
    )
    with patch("src.ai_analyzer.Groq", return_value=mock_client):
        res = analyze_single_call(
            call_id="CALL_BRACE",
            duration_sec=45,
            resolved="Yes",
            masked_transcript="Agent: Welcome {user}.\nCustomer: Thanks.",
            api_key="k",
        )
    assert res["yes_count"] == 1


def test_streamlit_ui_renders_populated_results_and_filters():
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Simulate populated AI analysis result with angle brackets to verify HTML escaping
    at.session_state["analysis_results"] = {
        "CALL001": {
            "call_id": "CALL001",
            "summary": {
                "issue": "Billing <duplicate> charge reported.",
                "action": "Agent reversed duplicate entry.",
                "outcome": "Refund scheduled.",
            },
            "checklist": {
                "greeting": {
                    "score": "Yes",
                    "ai_score": "Yes",
                    "quote": "Agent: Thank you for calling Northstar Customer Support. My name is Avery. How may I assist you today?",
                    "quote_verified": True,
                    "downgraded": False,
                    "note": "Verified exact transcript quote.",
                },
                "verification": {
                    "score": "No",
                    "ai_score": "Yes",
                    "quote": "",
                    "quote_verified": False,
                    "downgraded": True,
                    "note": "Automatically marked No: supporting quote missing.",
                },
                "empathy": {
                    "score": "No",
                    "ai_score": "No",
                    "quote": "",
                    "quote_verified": False,
                    "downgraded": False,
                    "note": "Not observed in transcript.",
                },
                "resolution": {
                    "score": "Yes",
                    "ai_score": "Yes",
                    "quote": "Agent: I reviewed your billing ledger, confirmed the duplicate authorization, and processed a full reversal for the extra charge.",
                    "quote_verified": True,
                    "downgraded": False,
                    "note": "Verified exact transcript quote.",
                },
                "closing": {
                    "score": "Yes",
                    "ai_score": "Yes",
                    "quote": "Agent: Is there anything else I can assist you with today? If not, thanks for calling and take care.",
                    "quote_verified": True,
                    "downgraded": False,
                    "note": "Verified exact transcript quote.",
                },
            },
            "coaching_tip": "Confirm <security> verification step next time.",
            "yes_count": 3,
            "total_items": 5,
            "quality_score_pct": 60.0,
            "downgraded_items": ["verification"],
        }
    }
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    # Verify Overall Quality Score KPI reflects 60.0% and HTML-escaped tip renders
    kpi_text = " ".join(str(m.value) for m in at.markdown)
    assert "60.0%" in kpi_text
    assert "&lt;duplicate&gt;" in kpi_text
    assert "&lt;security&gt;" in kpi_text
