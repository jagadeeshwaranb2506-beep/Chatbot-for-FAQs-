"""Interactive terminal CLI for testing the FAQ Chatbot without a browser."""

from __future__ import annotations

from chatbot_engine import FAQChatbot


def main() -> None:
    bot = FAQChatbot(download_nltk=True)
    print("=" * 60)
    print("NovaShop FAQ Chatbot (NLTK + TF-IDF Cosine Similarity)")
    print(f"Loaded {len(bot.faqs)} FAQs across {len(bot.list_categories())} categories.")
    print("Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        result = bot.answer_query(user_input)
        print(f"Bot: {result.reply}")
        if result.matched_question:
            print(
                f"     [Matched: '{result.matched_question}' | "
                f"Category: {result.category} | Confidence: {result.confidence:.0%}]"
            )
        if result.intent == "farewell":
            break


if __name__ == "__main__":
    main()
