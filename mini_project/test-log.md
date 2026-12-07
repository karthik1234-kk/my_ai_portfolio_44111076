# Test Log — Call Centre Transcript Quality Scorer (AI-51)

**Test Command:** `.\.venv\Scripts\python.exe -m pytest -v`  
**Latest Run Result:** **18 passed in 1.96s** (`tests/test_scorer.py`)  
**Model Configured:** `openai/gpt-oss-20b` via Groq API  
**Honesty Note:** No `GROQ_API_KEY` is stored in the repository or local workspace environment, so Groq API calls in automated tests use `unittest.mock.patch` on the `Groq` client while executing all real CSV parsing, PII masking, Pandas aggregations, JSON schema validation, Python exact-match quote enforcement, prompt rendering, and Streamlit UI (`AppTest`) rendering locally.

---

## Core Test Cases (10+ Required Scenarios)

| # | Area Tested | Test Case (`tests/test_scorer.py`) | Expected Outcome | Observed Outcome | Status |
|---|---|---|---|---|---|
| 1 | **CSV Upload** | `test_load_sample_csv_meets_min_100_rows` & `test_all_100_records_end_to_end_pipeline` | Loads `data/call_transcripts.csv` (100 unique calls `CALL001`–`CALL100`, 12 agents), passes 100-row minimum, and processes all 100 calls | 100/100 rows loaded, validated, and aggregated cleanly | **PASS** |
| 2 | **Missing Columns Validation** | `test_csv_missing_required_columns_raises_clear_error` | Rejects CSV missing `call_date`, `duration_sec`, `transcript`, `resolved` with clear error | Raised `CSVValidationError` listing exact missing column names | **PASS** |
| 3 | **Empty CSV Handling** | `test_csv_empty_file_raises_clear_error` | Rejects 0-byte CSV cleanly without crashing UI | Raised `CSVValidationError` ("The uploaded file is empty (0 bytes).") | **PASS** |
| 4 | **AI Summaries (3 Bullets)** | `test_all_100_records_end_to_end_pipeline` & `test_streamlit_ui_renders_populated_results_and_filters` | Generates & renders `issue`, `action`, `outcome` bullets safely (HTML-escaped in UI) | Verified `summary` validation and safe HTML-escaped rendering in Streamlit UI | **PASS** |
| 5 | **Five Checklist Scores** | `test_critical_rule_missing_or_paraphrased_quote_marks_no` | Evaluates `greeting`, `verification`, `empathy`, `resolution`, `closing` as `Yes`/`No` and computes `%` score | All 5 items normalized and scored deterministically (`3/5 = 60.0%`) | **PASS** |
| 6 | **Exact Quotation Validation** | `test_quote_validation_exact_match_passes` & `test_critical_rule_missing_or_paraphrased_quote_marks_no` | Exact verbatim quote stays `Yes`; missing or paraphrased quote automatically downgraded to `No` | Exact match passed; empty & paraphrased quotes auto-marked `No` (`downgraded=True`) | **PASS** |
| 7 | **Coaching Tips** | `test_streamlit_ui_renders_populated_results_and_filters` & `test_invalid_ai_json_variants_and_markdown_fence_recovery` | Requires non-empty developmental `coaching_tip` and renders safely in UI | Empty tip rejected with `ValueError`; valid tip rendered with HTML escaping | **PASS** |
| 8 | **Agent Analytics (Pandas)** | `test_pandas_kpis_and_agent_analytics` | Computes agent-wise avg duration, resolution rate, quality score, and checklist rates via Pandas `groupby` | Exact match: `AG01` avg duration `150.0s`, resolution `50.0%`, quality `80.0%` | **PASS** |
| 9 | **API Error Handling** | `test_missing_api_key_raises_clear_error` & `test_api_error_handling_auth_rate_limit_connection_and_fallback` | Handles missing key, 401 auth failure, 429 rate limit retries, network errors, and `response_format` fallback | All error paths raised descriptive `AIAnalysisError`; `response_format` fallback succeeded | **PASS** |
| 10 | **Invalid AI JSON Handling** | `test_invalid_ai_json_raises_value_error` & `test_invalid_ai_json_variants_and_markdown_fence_recovery` | Rejects malformed JSON, array roots, missing keys, empty strings; recovers valid JSON inside ````json` fences | All 5 malformed variants raised `ValueError`; fenced JSON recovered cleanly | **PASS** |
| 11 | **Edge Cases (Short Call, Crosstalk, Unlabeled Lines)** | `test_edge_case_very_short_call` & `test_edge_case_crosstalk_and_missing_speaker_labels` | Scores short calls & transcripts with `[Crosstalk]` / missing `Customer:` labels without hallucinating | Short call scored `1/5` (`20.0%`); crosstalk/unlabeled transcript verified `4/5` (`80.0%`) | **PASS** |
| 12 | **PII Masking & No Hardcoded Key** | `test_pii_masking_cards_phones_addresses_preserves_refs` & `test_no_hardcoded_api_key_and_single_call_prompt_isolation` | Masks cards, phones, addresses, emails while preserving `REF-XXXX`/`NS-XXXX`; no hardcoded API key | All PII replaced with `[MASKED_*]`; `get_groq_api_key()` returned `""` when unset | **PASS** |

---

## Bugs Found & Fixed During Testing

1. **Prompt `{` / `}` Brace Collision (`src/ai_analyzer.py`):** Initial `str.format()` on the prompt template failed with `KeyError: '\n  "summary"'` because the JSON schema inside the prompt contains literal curly braces. Fixed by replacing explicit placeholders (`{call_id}`, `{duration_sec}`, `{resolved}`, `{transcript}`) via `.replace()`, and added `test_prompt_v2_improvement_and_brace_safety` (verified passing).
2. **Streamlit `Selectbox` State Mismatch (`app.py`):** `AppTest` exposed a `ValueError: 'CALL001' is not in list` on rerun when `_format_option` read `st.session_state.analysis_results` inside `format_func` and mutated option labels after analysis. Fixed by keeping `_format_option` pure/deterministic from `row_lookup[cid]`.
3. **HTML Escaping & Invalid Upload Persistence (`app.py`):** Added `html.escape()` around dynamic AI summary, quote, and coaching tip text in `st.markdown(..., unsafe_allow_html=True)` blocks, and ensured failed CSV uploads clear stale data and display the error banner prominently in the main view.

---

## Prompt Improvement & Re-Test Report

- **Prompt Change (`prompts/transcript_analysis_v1.txt` -> `prompts/transcript_analysis_v2.txt`):**
  1. Added explicit negative rules for `greeting` (bare queue prompts such as `"Please share what you are calling about"` without a welcome/name/company score `"No"`) and `verification` (`"without opening private account verification/details"` or uncompleted audio-dropped checks score `"No"`).
  2. Required character-for-character single-line verbatim quotes (including speaker prefix or `[Crosstalk]` tag when present on that line) and prohibited `"..."` concatenation.
- **Re-Test Outcome (`test_prompt_v2_improvement_and_brace_safety` & `test_edge_case_crosstalk_and_missing_speaker_labels`):**
  - **Did it help?** Yes — the updated prompt renders cleanly without brace errors (even when transcripts themselves contain `{user}`), explicitly covers the exact edge-case wording present in `data/call_transcripts.csv`, and aligns the LLM instructions with Python's strict exact-match validator in `src/quote_validator.py`. Live Groq API comparison across all 100 rows remains to be observed once a real `GROQ_API_KEY` is supplied.
