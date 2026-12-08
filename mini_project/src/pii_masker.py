"""PII masking utilities for Call Centre Transcript Quality Scorer.

Masks sensitive customer information (card numbers, phone numbers, physical
addresses, and email addresses) before transcripts are sent to the Groq API
or displayed in the UI.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple

# Order matters: more specific patterns (cards, phones, addresses) run first.

# Credit / debit card numbers: 13 to 19 digits separated by spaces or hyphens,
# or contiguous 13-19 digits, not preceded/followed by alphanumerics or REF-/NS-.
_CARD_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9-])"
)

# Phone numbers:
# - International format: +1-555-123-4567, +91 98765 43210, +44 7700 900077
# - US/standard formats: (555) 123-4567, 555-123-4567, 555.123.4567
# - 10-digit local numbers starting with 0 or 6-9 or preceded by phone context
_PHONE_FORMATTED_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:"
    r"\+\d{1,3}[\s.-]?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,5}"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}"
    r"|\d{3}[\s.-]\d{3}[\s.-]\d{4}"
    r"|\b0\d{2,4}[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b"
    r")(?![A-Za-z0-9-])"
)

_PHONE_CONTEXT_PATTERN = re.compile(
    r"(?i)(\b(?:phone|mobile|cell|tel|telephone|contact|call\s+me\s+at|reach\s+me\s+at|number\s+is)\b[^.\n]{0,20}?)"
    r"(\b\d{10,12}\b)"
)

# Street & postal addresses:
# Matches common street numbers + street names + street suffixes, optional unit/apt,
# and optional city/state/postal tail.
_STREET_SUFFIXES = (
    r"Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Drive|Dr\.?|"
    r"Lane|Ln\.?|Way|Court|Ct\.?|Terrace|Place|Pl\.?|Circle|Cir\.?|Parkway|Pkwy\.?|"
    r"Close|Crescent|Gardens|Square|Sq\.?"
)

_ADDRESS_PATTERN = re.compile(
    rf"(?i)\b(?:"
    rf"(?:Flat|Apt|Apartment|Unit|Suite|Ste\.?)\s+[A-Za-z0-9-]+,\s*)?"
    rf"\d{{1,5}}\s+[A-Z0-9][A-Za-z0-9'.-]*(?:\s+[A-Z0-9][A-Za-z0-9'.-]*){{0,3}}\s+"
    rf"(?:{_STREET_SUFFIXES})\b"
    rf"(?:,\s*(?:Apt|Apartment|Unit|Suite|Ste\.?|Floor|Fl\.?)\s+[A-Za-z0-9-]+)?"
    rf"(?:,\s*[A-Za-z\s]{{2,25}}(?:,\s*[A-Z]{{2}})?)?"
    rf"(?:\s+\d{{5}}(?:-\d{{4}})?)?"
)

_PO_BOX_PATTERN = re.compile(
    r"(?i)\bP\.?\s*O\.?\s*Box\s+\d{1,6}(?:,\s*[A-Za-z\s]{2,25})?\b"
)

_ADDRESS_CONTEXT_PATTERN = re.compile(
    r"(?i)(\b(?:address\s+is|shipping\s+address|delivery\s+address|billing\s+address|live\s+at|located\s+at)\s*:?\s*)"
    r"([^\n.;]{8,80})"
)

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


def _luhn_or_card_like(raw: str) -> bool:
    """Return True if raw string has 13-19 digits typical of a payment card."""
    digits = re.sub(r"\D", "", raw)
    return 13 <= len(digits) <= 19


def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Mask card numbers, phone numbers, addresses, and emails in transcript text.

    Args:
        text: Raw transcript string.

    Returns:
        A tuple of (masked_text, counts) where counts tracks replacements by category.
    """
    if not isinstance(text, str) or not text:
        return "" if text is None else str(text), {
            "cards": 0,
            "phones": 0,
            "addresses": 0,
            "emails": 0,
        }

    counts: Dict[str, int] = {
        "cards": 0,
        "phones": 0,
        "addresses": 0,
        "emails": 0,
    }
    masked = text

    def _replace_card(match: re.Match[str]) -> str:
        token = match.group(0)
        if _luhn_or_card_like(token):
            counts["cards"] += 1
            return "[MASKED_CARD]"
        return token

    masked = _CARD_PATTERN.sub(_replace_card, masked)

    def _replace_phone(match: re.Match[str]) -> str:
        counts["phones"] += 1
        return "[MASKED_PHONE]"

    masked = _PHONE_FORMATTED_PATTERN.sub(_replace_phone, masked)

    def _replace_phone_ctx(match: re.Match[str]) -> str:
        counts["phones"] += 1
        return f"{match.group(1)}[MASKED_PHONE]"

    masked = _PHONE_CONTEXT_PATTERN.sub(_replace_phone_ctx, masked)

    def _replace_addr(match: re.Match[str]) -> str:
        counts["addresses"] += 1
        return "[MASKED_ADDRESS]"

    masked = _ADDRESS_PATTERN.sub(_replace_addr, masked)
    masked = _PO_BOX_PATTERN.sub(_replace_addr, masked)

    def _replace_addr_ctx(match: re.Match[str]) -> str:
        value = match.group(2).strip()
        if "[MASKED_ADDRESS]" in value:
            return match.group(0)
        # Only mask contextual phrase if it looks like an actual address (contains a digit or postcode)
        if re.search(r"\d", value):
            counts["addresses"] += 1
            return f"{match.group(1)}[MASKED_ADDRESS]"
        return match.group(0)

    masked = _ADDRESS_CONTEXT_PATTERN.sub(_replace_addr_ctx, masked)

    def _replace_email(match: re.Match[str]) -> str:
        counts["emails"] += 1
        return "[MASKED_EMAIL]"

    masked = _EMAIL_PATTERN.sub(_replace_email, masked)

    return masked, counts
