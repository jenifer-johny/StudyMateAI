"""
Text cleaner — normalises raw PDF text before chunking.
"""
from __future__ import annotations

import re


# Regex patterns for common PDF artefacts
_MULTI_NEWLINE  = re.compile(r"\n{3,}")
_HYPHEN_BREAK   = re.compile(r"(\w)-\n(\w)")       # re-join hyphenated words
_HEADER_FOOTER  = re.compile(r"^\s*\d+\s*$", re.MULTILINE)  # lone page numbers
_WHITESPACE     = re.compile(r"[ \t]{2,}")


def clean_text(text: str) -> str:
    """
    Remove common PDF artefacts and normalise whitespace.
    """
    # Re-join hyphenated line breaks (e.g. "algo-\nrithm" → "algorithm")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)

    # Remove lone page-number lines
    text = _HEADER_FOOTER.sub("", text)

    # Collapse excessive blank lines
    text = _MULTI_NEWLINE.sub("\n\n", text)

    # Collapse multiple spaces/tabs
    text = _WHITESPACE.sub(" ", text)

    return text.strip()
