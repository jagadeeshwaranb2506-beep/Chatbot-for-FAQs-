"""Flask server for the CodeAlpha Chatbot for FAQs (Task 2)."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

from chatbot_engine import DEFAULT_FAQ_PATH, FAQChatbot
from nlp_pipeline import ensure_nltk_resources


def create_app(
    faq_path: Path | str = DEFAULT_FAQ_PATH,
    download_nltk: bool = False,
) -> Flask:
    """Create and configure the Flask FAQ chatbot application."""
    app = Flask(__name__)
    app.json.ensure_ascii = False
    bot = FAQChatbot(faq_path=faq_path, download_nltk=download_nltk)
    app.config["CHATBOT"] = bot

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/health")
    def health() -> tuple[Response, int]:
        return jsonify({"status": "ok", "faq_count": len(bot.faqs)}), 200

    @app.get("/api/faqs")
    def api_list_faqs() -> tuple[Response, int]:
        return jsonify(
            {
                "faqs": bot.list_faqs(),
                "categories": bot.list_categories(),
            }
        ), 200

    @app.post("/api/faqs")
    def api_add_faq() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        raw_question = payload.get("question")
        raw_answer = payload.get("answer")
        raw_category = payload.get("category")
        question = raw_question.strip() if isinstance(raw_question, str) else ""
        answer = raw_answer.strip() if isinstance(raw_answer, str) else ""
        category = (
            raw_category.strip()
            if isinstance(raw_category, str) and raw_category.strip()
            else "Custom"
        )

        raw_tags = payload.get("tags")
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip() for t in raw_tags if t is not None and str(t).strip()]
        elif raw_tags is None:
            tags = []
        else:
            return jsonify({"error": "Field 'tags' must be a list or comma-separated string."}), 400

        try:
            created = bot.add_faq(
                question=question,
                answer=answer,
                category=category,
                tags=tags,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify({"faq": created, "categories": bot.list_categories()}), 201

    @app.post("/api/chat")
    def api_chat() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        message = payload.get("message", "")
        try:
            response = bot.answer_query(message)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(response.to_dict()), 200

    return app


app = create_app()

if __name__ == "__main__":
    ensure_nltk_resources(download_if_missing=True)
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
