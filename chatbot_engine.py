"""FAQ Chatbot engine combining intent detection and TF-IDF cosine similarity."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_pipeline import ensure_nltk_resources, preprocess_text

DEFAULT_FAQ_PATH = Path(__file__).resolve().parent / "data" / "faqs.json"
MIN_SIMILARITY_THRESHOLD = 0.16

INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "greeting",
        re.compile(
            r"^(hi|hello|hey|greetings|good (morning|afternoon|evening)|howdy)"
            r"(?:\s+(?:there|bot|novabot))?[!.? ]*$"
        ),
        "Hello! I'm the NovaShop FAQ Assistant. Ask me anything about orders, shipping, returns, payments, warranty, or account support.",
    ),
    (
        "gratitude",
        re.compile(
            r"^(thanks|thank you|thx|tysm|appreciate it|cheers)"
            r"(?:\s+(?:a lot|so much|very much))?[!.? ]*$"
        ),
        "You're welcome! Let me know if you have any other questions.",
    ),
    (
        "farewell",
        re.compile(r"^(bye|bye bye|goodbye|see you|exit|quit)[!.? ]*$"),
        "Goodbye! Feel free to come back anytime you need help.",
    ),
    (
        "help",
        re.compile(r"^(help|what can you do|what can you help with|options|menu|topics)[!.? ]*$"),
        "I can answer questions about Orders & Tracking, Shipping & Delivery, Returns & Refunds, Payments & Billing, Account & Security, and Warranty & Tech Support. Just type your question or pick a topic from the sidebar!",
    ),
)


@dataclass(frozen=True)
class FAQItem:
    """Single FAQ knowledge base entry."""

    id: str
    category: str
    question: str
    answer: str
    tags: list[str]

    def to_searchable_text(self) -> str:
        """Build weighted searchable text prioritizing question and tags while indexing answers."""
        tag_text = " ".join(self.tags)
        return (
            f"{self.question} {self.question} {self.question} "
            f"{tag_text} {tag_text} {self.category} {self.answer}"
        )


@dataclass(frozen=True)
class ChatSuggestion:
    """Suggested related FAQ returned with chatbot responses."""

    id: str
    question: str
    category: str
    confidence: float


@dataclass(frozen=True)
class ChatResponse:
    """Structured response produced by the FAQ chatbot."""

    reply: str
    intent: str
    confidence: float
    matched_question: str | None
    category: str | None
    tokens: list[str]
    suggestions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FAQChatbot:
    """Matches natural-language questions against an FAQ dataset using cosine similarity."""

    def __init__(
        self,
        faqs: list[dict[str, Any]] | None = None,
        faq_path: Path | str = DEFAULT_FAQ_PATH,
        threshold: float = MIN_SIMILARITY_THRESHOLD,
        download_nltk: bool = False,
    ) -> None:
        ensure_nltk_resources(download_if_missing=download_nltk)
        self.threshold = threshold
        self.faq_path = Path(faq_path)
        raw_faqs = faqs if faqs is not None else self._load_faqs_from_file(self.faq_path)
        self.faqs: list[FAQItem] = [self._coerce_faq(item, idx) for idx, item in enumerate(raw_faqs)]
        self._vectorizer: TfidfVectorizer | None = None
        self._faq_matrix: Any = None
        self._rebuild_index()

    @staticmethod
    def _load_faqs_from_file(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"FAQ dataset not found at: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list) or not data:
            raise ValueError("FAQ dataset must be a non-empty JSON array.")
        return data

    @staticmethod
    def _coerce_faq(raw: dict[str, Any], index: int) -> FAQItem:
        raw_question = raw.get("question")
        raw_answer = raw.get("answer")
        question = raw_question.strip() if isinstance(raw_question, str) else ""
        answer = raw_answer.strip() if isinstance(raw_answer, str) else ""
        if not question or not answer:
            raise ValueError("Each FAQ entry must include non-empty 'question' and 'answer'.")

        raw_category = raw.get("category")
        category = (
            raw_category.strip()
            if isinstance(raw_category, str) and raw_category.strip()
            else "General"
        )
        raw_tags = raw.get("tags")
        tags = (
            [str(tag).strip() for tag in raw_tags if tag is not None and str(tag).strip()]
            if isinstance(raw_tags, list)
            else []
        )
        raw_id = raw.get("id")
        faq_id = (
            raw_id.strip()
            if isinstance(raw_id, str) and raw_id.strip()
            else f"faq-{index + 1:02d}"
        )
        return FAQItem(
            id=faq_id,
            category=category,
            question=question,
            answer=answer,
            tags=tags,
        )

    def _rebuild_index(self) -> None:
        corpus = [
            preprocess_text(faq.to_searchable_text()).cleaned
            for faq in self.faqs
        ]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._faq_matrix = self._vectorizer.fit_transform(corpus)

    def list_faqs(self) -> list[dict[str, Any]]:
        """Return all loaded FAQs as JSON-serializable dictionaries."""
        return [asdict(faq) for faq in self.faqs]

    def list_categories(self) -> list[str]:
        """Return unique FAQ categories in insertion order."""
        return list(dict.fromkeys(faq.category for faq in self.faqs))

    def add_faq(
        self,
        question: str,
        answer: str,
        category: str = "Custom",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Add a new FAQ at runtime and re-index TF-IDF vectors."""
        new_item = self._coerce_faq(
            {
                "id": f"faq-{len(self.faqs) + 1:02d}",
                "category": category,
                "question": question,
                "answer": answer,
                "tags": tags or [],
            },
            len(self.faqs),
        )
        self.faqs.append(new_item)
        self._rebuild_index()
        return asdict(new_item)

    def _match_small_talk(self, cleaned_raw: str) -> tuple[str, str] | None:
        normalized = cleaned_raw.strip().lower()
        for intent_name, pattern, reply in INTENT_PATTERNS:
            if pattern.match(normalized):
                return intent_name, reply
        return None

    def answer_query(self, query: str) -> ChatResponse:
        """Preprocess user query, match intent or best FAQ, and return response."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Please enter a question to ask the chatbot.")

        trimmed = query.strip()
        preprocessed = preprocess_text(trimmed)

        small_talk = self._match_small_talk(trimmed)
        if small_talk is not None:
            intent_name, reply = small_talk
            return ChatResponse(
                reply=reply,
                intent=intent_name,
                confidence=1.0,
                matched_question=None,
                category=None,
                tokens=preprocessed.tokens,
                suggestions=[],
            )

        if not preprocessed.cleaned or self._vectorizer is None or self._faq_matrix is None:
            return ChatResponse(
                reply="Could you rephrase your question using a few descriptive keywords? Here are some popular topics:",
                intent="fallback",
                confidence=0.0,
                matched_question=None,
                category=None,
                tokens=preprocessed.tokens,
                suggestions=self._format_suggestions(range(min(3, len(self.faqs))), None),
            )

        query_vec = self._vectorizer.transform([preprocessed.cleaned])
        similarities = cosine_similarity(query_vec, self._faq_matrix).flatten()
        ranked_indices = similarities.argsort()[::-1]

        best_idx = int(ranked_indices[0])
        best_score = float(similarities[best_idx])

        if best_score >= self.threshold:
            matched_faq = self.faqs[best_idx]
            related_indices = [
                int(idx) for idx in ranked_indices[1:4] if float(similarities[idx]) > 0.05
            ]
            return ChatResponse(
                reply=matched_faq.answer,
                intent="faq_match",
                confidence=round(best_score, 4),
                matched_question=matched_faq.question,
                category=matched_faq.category,
                tokens=preprocessed.tokens,
                suggestions=self._format_suggestions(related_indices, similarities),
            )

        top_fallback = [int(idx) for idx in ranked_indices[:3]]
        return ChatResponse(
            reply=(
                "I couldn't find a confident FAQ match for that question. "
                "Try rephrasing or pick one of the closest topics below:"
            ),
            intent="fallback",
            confidence=round(best_score, 4),
            matched_question=None,
            category=None,
            tokens=preprocessed.tokens,
            suggestions=self._format_suggestions(top_fallback, similarities),
        )

    def _format_suggestions(
        self, indices: Any, similarities: Any
    ) -> list[dict[str, Any]]:
        suggestions: list[dict[str, Any]] = []
        for idx in indices:
            faq = self.faqs[idx]
            score = round(float(similarities[idx]), 4) if similarities is not None else 0.0
            suggestions.append(
                asdict(
                    ChatSuggestion(
                        id=faq.id,
                        question=faq.question,
                        category=faq.category,
                        confidence=score,
                    )
                )
            )
        return suggestions
