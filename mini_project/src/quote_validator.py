"""Quote-backed checklist validation and AI JSON schema validation.

Implements the CRITICAL AI RULE:
Each checklist 'Yes' must be backed by an exact supporting quotation from
the transcript; without an exact match, the item is automatically marked 'No'.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

CHECKLIST_ITEMS: List[str] = [
    "greeting",
    "verification",
    "empathy",
    "resolution",
    "closing",
]

CHECKLIST_LABELS: Dict[str, str] = {
    "greeting": "Greeting",
    "verification": "Verification",
    "empathy": "Empathy",
    "resolution": "Resolution",
    "closing": "Closing",
}


def _strip_outer_quotes(text: str) -> str:
    """Remove matching outer straight or smart quotes from a string."""
    s = text.strip()
    pairs = [('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("\u2018", "\u2019")]
    for left, right in pairs:
        if len(s) >= 2 and s.startswith(left) and s.endswith(right):
            s = s[1:-1].strip()
    return s


def validate_quote(quote: Any, transcript: str) -> Tuple[bool, str]:
    """Validate that quote is a non-empty exact substring of transcript.

    Args:
        quote: Quote returned by the AI model.
        transcript: Masked transcript text sent to the AI model.

    Returns:
        Tuple (is_valid, cleaned_quote).
    """
    if not isinstance(quote, str) or not isinstance(transcript, str):
        return False, ""

    cleaned = _strip_outer_quotes(quote)
    if (
        not cleaned
        or len(cleaned) < 3
        or cleaned.lower() in {"none", "n/a", "null", "missing"}
    ):
        return False, ""

    norm_transcript = transcript.replace("\r\n", "\n").replace("\r", "\n")
    norm_quote = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    if norm_quote in norm_transcript:
        return True, norm_quote

    return False, cleaned


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw model output, stripping code fences if needed.

    Raises:
        ValueError: If no valid JSON object can be parsed.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("AI returned an empty response.")

    text = raw_text.strip()
    # Strip markdown ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: locate outermost {...}
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("AI response did not contain a valid JSON object.")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON returned by AI: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("AI JSON root must be an object.")
    return parsed


def validate_and_normalize_ai_response(
    raw_text: str, transcript: str
) -> Dict[str, Any]:
    """Validate AI JSON schema and enforce quote-backed checklist scoring.

    Args:
        raw_text: Raw text returned by Groq API.
        transcript: Masked transcript text to validate quotes against.

    Returns:
        Normalized analysis dict with verified checklist scores, summary,
        coaching tip, and deterministic numeric quality scores.

    Raises:
        ValueError: If required JSON fields are missing or invalid.
    """
    data = extract_json_object(raw_text)

    summary_raw = data.get("summary")
    if not isinstance(summary_raw, dict):
        raise ValueError("AI JSON missing 'summary' object.")

    summary = {
        "issue": str(summary_raw.get("issue", "")).strip(),
        "action": str(summary_raw.get("action", "")).strip(),
        "outcome": str(summary_raw.get("outcome", "")).strip(),
    }
    if not all(summary.values()):
        raise ValueError(
            "AI summary must include non-empty 'issue', 'action', and 'outcome'."
        )

    checklist_raw = data.get("checklist")
    if not isinstance(checklist_raw, dict):
        raise ValueError("AI JSON missing 'checklist' object.")

    coaching_tip = str(data.get("coaching_tip", "")).strip()
    if not coaching_tip:
        raise ValueError("AI JSON missing non-empty 'coaching_tip'.")

    normalized_checklist: Dict[str, Dict[str, Any]] = {}
    downgraded_items: List[str] = []

    for item in CHECKLIST_ITEMS:
        entry = checklist_raw.get(item)
        if not isinstance(entry, dict):
            raise ValueError(f"AI checklist missing '{item}' entry.")

        raw_score = str(entry.get("score", "No")).strip().lower()
        ai_claimed_yes = raw_score in {"yes", "true", "1", "y"}
        raw_quote = entry.get("quote", "")

        quote_valid, cleaned_quote = validate_quote(raw_quote, transcript)

        if ai_claimed_yes and quote_valid:
            final_score = "Yes"
            note = "Verified exact transcript quote."
            downgraded = False
        elif ai_claimed_yes and not quote_valid:
            final_score = "No"
            downgraded = True
            downgraded_items.append(item)
            if not cleaned_quote:
                note = "Automatically marked No: supporting quote missing."
            else:
                note = "Automatically marked No: quote did not match transcript verbatim."
            cleaned_quote = ""
        else:
            final_score = "No"
            downgraded = False
            cleaned_quote = ""
            note = "Not observed in transcript."

        normalized_checklist[item] = {
            "score": final_score,
            "ai_score": "Yes" if ai_claimed_yes else "No",
            "quote": cleaned_quote,
            "quote_verified": quote_valid if final_score == "Yes" else False,
            "downgraded": downgraded,
            "note": note,
        }

    yes_count = sum(
        1 for item in CHECKLIST_ITEMS if normalized_checklist[item]["score"] == "Yes"
    )
    quality_score_pct = round((yes_count / len(CHECKLIST_ITEMS)) * 100.0, 1)

    return {
        "summary": summary,
        "checklist": normalized_checklist,
        "coaching_tip": coaching_tip,
        "yes_count": yes_count,
        "total_items": len(CHECKLIST_ITEMS),
        "quality_score_pct": quality_score_pct,
        "downgraded_items": downgraded_items,
    }
