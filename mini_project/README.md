# Call Centre Transcript Quality Scorer (AI-51)

A Streamlit, Pandas, and Groq-powered quality assurance web application that ingests customer support call transcripts, masks sensitive PII, computes deterministic KPIs and agent-level analytics with Pandas, and uses `openai/gpt-oss-20b` via the Groq API to generate 3-point call summaries, quote-verified 5-item quality checklists, and constructive coaching tips.

---

## 1. Problem & Dataset Source

### Problem Statement
Call centre QA teams manually review only a small fraction of customer support calls. Reviewing transcripts by hand is slow and inconsistent, yet naive LLM scoring can hallucinate compliance passes when evidence is absent from the call.

This project solves both problems by:
1. Summarizing every call into **Issue**, **Action**, and **Outcome**.
2. Scoring **5 fixed quality checklist items** (`Greeting`, `Verification`, `Empathy`, `Resolution`, `Closing`) where **every `"Yes"` must be backed by an exact verbatim quotation** verified in Python (`src/quote_validator.py`). Missing or non-matching quotes are automatically downgraded to `"No"`.
3. Generating **one constructive coaching tip per call** strictly for agent coaching and development.

### Dataset Source
- **File:** `data/call_transcripts.csv` (100 synthetic customer support call transcripts `CALL001`–`CALL100` across 12 masked agents `AG001`–`AG012`, generated via `scripts/generate_dataset.py`, meeting the 100-row minimum).
- **Required Columns:**
  - `call_id` — Unique call identifier
  - `agent_id` — Masked agent identifier
  - `call_date` — Date of the call
  - `duration_sec` — Call duration in seconds
  - `transcript` — Full conversation transcript text
  - `resolved` — `Yes` / `No`

---

## 2. AI Workflow & Prompts

### End-to-End Pipeline
1. **CSV Upload & Validation (`src/data_handler.py`):** Validates non-empty file, required columns, numeric `duration_sec`, normalized `resolved`, and checks the 100-row minimum.
2. **PII Masking (`src/pii_masker.py`):** Automatically masks credit/debit card numbers (`[MASKED_CARD]`), phone numbers (`[MASKED_PHONE]`), physical addresses (`[MASKED_ADDRESS]`), and emails (`[MASKED_EMAIL]`) before AI processing or UI rendering while preserving synthetic case references (`REF-XXXX`, `NS-XXXX`).
3. **Pandas Analytics (`src/data_handler.py`):** Computes all totals, averages, filters, resolution rates, and agent scorecards deterministically using Pandas (`groupby`, `agg`, `merge`, boolean masks) — never by the LLM.
4. **Single-Call Groq Analysis (`src/ai_analyzer.py`):** Sends **only one call at a time** (`call_id`, `duration_sec`, `resolved`, and `masked_transcript`) — never the full CSV — to Groq.
5. **JSON & Quote Verification (`src/quote_validator.py`):** Parses and validates the JSON schema and checks every `"Yes"` quote with an exact Python string match against the masked transcript.

### Prompts (`prompts/`)
- `prompts/transcript_analysis_v1.txt` — Initial baseline prompt.
- `prompts/transcript_analysis_v2.txt` — Active production prompt with strict character-for-character verbatim quoting rules, explicit `verification` negative guidance, and `[Crosstalk]` / missing speaker label handling.
- `prompts/README.md` — Summary of prompt versions.

---

## 3. Model Name Used

- **Provider:** Groq API (`groq` Python SDK)
- **Model:** `openai/gpt-oss-20b`
- **API Key Handling:** Resolved at runtime from `.env` (`GROQ_API_KEY`), Streamlit `st.secrets["GROQ_API_KEY"]`, or session-only sidebar password input. No API keys are hardcoded or committed.

---

## 4. Test Results (Pass / Fail)

All 14 automated unit/edge-case tests in `tests/test_scorer.py` and the Streamlit `AppTest` smoke check **passed**. Full details are recorded in [test-log.md](test-log.md).

- **Passed (15/15 checks):**
  - Sample CSV loading (100 rows `CALL001`–`CALL100`, 12 agents `AG001`–`AG012`)
  - End-to-end 100-record analysis & Pandas aggregation pipeline (mocked Groq client)
  - Empty file & missing column error handling
  - `< 100` row warning metadata detection (including 99-row boundary)
  - PII masking (cards, phones, addresses, emails) with reference preservation
  - Exact quote verification pass & automatic `"No"` downgrade on missing/paraphrased quotes
  - Edge cases: very short call, `[Crosstalk]` markers, missing speaker labels
  - Invalid AI JSON error handling
  - Deterministic Pandas KPIs, `groupby` agent analytics, and filters
  - No hardcoded API key check, missing key error check, and single-call prompt isolation (mocked Groq client)
  - Streamlit `AppTest` UI smoke render across all 4 tabs

---

## 5. Improvement & Re-Test

- **Prompt Change:** Upgraded `prompts/transcript_analysis_v1.txt` → `prompts/transcript_analysis_v2.txt` by adding explicit negative criteria for `verification` (statements like `"without opening private account details"` must score `"No"`), strict character-for-character single-line quoting rules, and edge-case rules for `[Crosstalk]` and unlabeled lines.
- **Implementation Bug Caught During Re-Test:** Running `tests/test_scorer.py` caught a `KeyError` in `src/ai_analyzer.py` caused by `str.format()` colliding with literal `{ }` JSON schema braces in the prompt template; replaced with safe placeholder substitution (`.replace(...)`) and re-tested cleanly (`13 passed`).

---

## 6. Responsible AI Checks

- **PII Masking:** Payment card numbers, phone numbers, physical addresses, and emails are masked before leaving the local app or appearing in the UI.
- **Coaching Only Policy:** Prominent UI banners and prompt instructions state that scores and tips support **agent coaching and skill development only**, never disciplinary decisions.
- **No Real Confidential Data:** Bundled dataset (`data/call_transcripts.csv`) contains 100 synthetic Northstar Support calls with fictional names, synthetic references (`REF-XXXX`, `NS-XXXX`), and masked agent IDs (`AG001`–`AG012`).
- **Hallucination Guardrail:** Python exact string-match validation prevents unsubstantiated `"Yes"` checklist scores.

---

## 7. Running Locally & Live App Deployment

### Local Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Configure your Groq API key (never commit .env)
copy .env.example .env
# Edit .env and set GROQ_API_KEY=your_real_key

streamlit run app.py
```

### Run Tests
```bash
pytest -v
```

### Live App Link (Streamlit Community Cloud)
- **Live App URL:** `https://<your-streamlit-app>.streamlit.app` *(Deploy `app.py` on [share.streamlit.io](https://share.streamlit.io) and add `GROQ_API_KEY` under **App Settings → Secrets**; never commit keys to GitHub.)*
