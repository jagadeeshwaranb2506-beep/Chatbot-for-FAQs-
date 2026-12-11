"""NLTK-based text preprocessing pipeline for FAQ matching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

PRESERVED_WORDS: frozenset[str] = frozenset(
    {"no", "not", "nor", "never", "cannot", "can", "cant", "wont"}
)

CONTRACTIONS: tuple[tuple[str, str], ...] = (
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bn't\b", " not"),
    (r"\bi'm\b", "i am"),
    (r"\bwhat's\b", "what is"),
    (r"\bwhere's\b", "where is"),
    (r"\bhow's\b", "how is"),
)


@dataclass(frozen=True)
class PreprocessedText:
    """Normalized text and tokens produced by the NLP pipeline."""

    raw: str
    tokens: list[str]
    cleaned: str


def ensure_nltk_resources(download_if_missing: bool = False) -> None:
    """Verify required NLTK corpora exist, optionally downloading missing ones."""
    resource_paths = (
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    )
    for path, package in resource_paths:
        try:
            nltk.data.find(path)
        except LookupError:
            if download_if_missing:
                nltk.download(package, quiet=True)


def _expand_contractions(text: str) -> str:
    lowered = text.lower()
    for pattern, replacement in CONTRACTIONS:
        lowered = re.sub(pattern, replacement, lowered)
    return lowered


def _safe_tokenize(text: str) -> list[str]:
    try:
        return word_tokenize(text)
    except LookupError:
        return re.findall(r"[a-z0-9]+", text)


@lru_cache(maxsize=1)
def _load_stopwords() -> frozenset[str]:
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        words = {
            "a", "an", "the", "is", "are", "was", "were", "am", "be", "been",
            "do", "does", "did", "i", "me", "my", "you", "your", "we", "our",
            "it", "its", "this", "that", "to", "of", "in", "on", "for", "with",
            "and", "or", "at", "by", "from", "as",
        }
    return frozenset(words - PRESERVED_WORDS)


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def _safe_lemmatize(tokens: list[str]) -> list[str]:
    lemmatizer = _get_lemmatizer()
    try:
        return [lemmatizer.lemmatize(token) for token in tokens]
    except LookupError:
        return tokens


def preprocess_text(text: str) -> PreprocessedText:
    """Clean, tokenize, remove stopwords, and lemmatize user or FAQ text."""
    if not isinstance(text, str):
        return PreprocessedText(raw="", tokens=[], cleaned="")

    expanded = _expand_contractions(text)
    cleaned_chars = re.sub(r"[^a-z0-9\s]", " ", expanded)
    raw_tokens = _safe_tokenize(cleaned_chars)

    stop_words = _load_stopwords()
    filtered = [
        tok
        for tok in raw_tokens
        if tok.isalnum()
        and tok not in stop_words
        and (len(tok) > 1 or tok.isdigit())
    ]
    lemmatized = _safe_lemmatize(filtered)
    return PreprocessedText(
        raw=text,
        tokens=lemmatized,
        cleaned=" ".join(lemmatized),
    )
