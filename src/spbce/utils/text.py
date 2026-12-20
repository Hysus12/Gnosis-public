from __future__ import annotations

import re
import unicodedata

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
WHITESPACE_RE = re.compile(r"\s+")


def simple_tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).strip().casefold()
    normalized = WHITESPACE_RE.sub(" ", normalized)
    return normalized


def infer_question_topic(question_text: str) -> str:
    lowered = normalize_text(question_text)
    if any(token in lowered for token in ["government", "democracy", "election", "vote"]):
        return "politics"
    if any(token in lowered for token in ["religion", "church", "god"]):
        return "religion"
    if any(token in lowered for token in ["work", "job", "income", "economy"]):
        return "economy"
    if any(token in lowered for token in ["family", "marriage", "children"]):
        return "family"
    return "general"
