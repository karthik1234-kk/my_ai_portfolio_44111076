"""Groq API client and single-transcript analysis orchestrator."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from groq import APIConnectionError, APIError, AuthenticationError, Groq, RateLimitError

from src.quote_validator import validate_and_normalize_ai_response

DEFAULT_MODEL = "openai/gpt-oss-20b"
PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "transcript_analysis_v2.txt"
)


class AIAnalysisError(RuntimeError):
    """Raised when the Groq API call or response validation fails."""


def get_groq_api_key(override_key: Optional[str] = None) -> str:
    """Resolve GROQ_API_KEY from explicit override, environment/.env, or st.secrets.

    Never returns a hardcoded key.
    """
    if override_key and override_key.strip():
        return override_key.strip()

    load_dotenv(override=False)
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key and env_key != "your_groq_api_key_here":
        return env_key

    try:
        import streamlit as st

        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        # st.secrets raises if no secrets.toml exists or outside Streamlit runtime
        pass

    return ""


def get_model_name() -> str:
    """Return configured Groq model name, defaulting to openai/gpt-oss-20b."""
    load_dotenv(override=False)
    env_model = os.getenv("GROQ_MODEL", "").strip()
    if env_model:
        return env_model
    try:
        import streamlit as st

        secret_model = st.secrets.get("GROQ_MODEL", "")
        if isinstance(secret_model, str) and secret_model.strip():
            return secret_model.strip()
    except Exception:
        pass
    return DEFAULT_MODEL


def load_prompt_template(prompt_file: Path = PROMPT_PATH) -> str:
    """Load the transcript analysis prompt template from prompts/."""
    if not prompt_file.exists():
        raise AIAnalysisError(f"Prompt file not found at {prompt_file}")
    return prompt_file.read_text(encoding="utf-8")


def analyze_single_call(
    call_id: str,
    duration_sec: int,
    resolved: str,
    masked_transcript: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    prompt_file: Path = PROMPT_PATH,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Analyze a single masked call transcript via Groq API.

    Sends ONLY the single call's required fields (call_id, duration_sec,
    resolved, masked_transcript) — never the full CSV.
    """
    if not masked_transcript or not str(masked_transcript).strip():
        raise AIAnalysisError(
            f"Call {call_id} has an empty transcript and cannot be analyzed."
        )

    resolved_key = get_groq_api_key(api_key)
    if not resolved_key:
        raise AIAnalysisError(
            "GROQ_API_KEY is not configured. Set it in .env, st.secrets, or the sidebar."
        )

    chosen_model = model or get_model_name()
    template = load_prompt_template(prompt_file)
    prompt = (
        template.replace("{call_id}", str(call_id))
        .replace("{duration_sec}", str(duration_sec))
        .replace("{resolved}", str(resolved))
        .replace("{transcript}", str(masked_transcript))
    )

    client = Groq(api_key=resolved_key, timeout=45.0)
    last_error: Optional[Exception] = None
    use_json_mode = True

    for attempt in range(max_retries + 1):
        try:
            kwargs: Dict[str, Any] = {
                "model": chosen_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a precise Call Centre QA Coach. "
                            "Always return valid JSON matching the requested schema. "
                            "Copy supporting quotes verbatim from the transcript."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 1200,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            if not response.choices or not response.choices[0].message.content:
                raise AIAnalysisError("Groq API returned an empty completion.")

            raw_content = response.choices[0].message.content
            validated = validate_and_normalize_ai_response(
                raw_content, masked_transcript
            )
            validated["call_id"] = call_id
            validated["model"] = chosen_model
            validated["raw_response"] = raw_content
            return validated

        except AuthenticationError as exc:
            raise AIAnalysisError(
                "Invalid GROQ_API_KEY (401 Authentication failed). Please check your key."
            ) from exc
        except RateLimitError as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2.5 * (2 ** attempt))
                continue
            raise AIAnalysisError(
                "Groq API rate limit reached (429). Wait a few seconds and retry."
            ) from exc
        except APIConnectionError as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.5)
                continue
            raise AIAnalysisError(
                "Network error connecting to Groq API. Check internet connectivity."
            ) from exc
        except APIError as exc:
            err_msg = str(exc)
            # Some models/endpoints reject response_format={"type": "json_object"}
            if use_json_mode and "response_format" in err_msg.lower():
                use_json_mode = False
                last_error = exc
                continue
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.5)
                continue
            raise AIAnalysisError(f"Groq API error: {err_msg}") from exc
        except ValueError as exc:
            # Invalid JSON or missing schema keys from AI
            last_error = exc
            if attempt < max_retries:
                time.sleep(0.8)
                continue
            raise AIAnalysisError(f"Invalid AI output for {call_id}: {exc}") from exc

    raise AIAnalysisError(f"Analysis failed for {call_id}: {last_error}")
