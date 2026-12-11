# NovaBot — Chatbot for FAQs (`CodeAlpha_ChatbotForFAQs`)

Completed implementation for **CodeAlpha Artificial Intelligence Internship — Task 2: Chatbot for FAQs**.

## Features
- **Curated FAQ Knowledge Base:** 24 structured FAQs in `data/faqs.json` covering Orders & Tracking, Shipping & Delivery, Returns & Refunds, Payments & Billing, Account & Security, Warranty & Tech Support, and Customer Support.
- **NLTK Text Preprocessing ([nlp_pipeline.py](nlp_pipeline.py)):** Lowercasing, contraction expansion, punctuation removal, `word_tokenize` tokenization, stopword filtering (preserving negation cues), and `WordNetLemmatizer` lemmatization.
- **Cosine Similarity & Intent Matching ([chatbot_engine.py](chatbot_engine.py)):**
  - Handles conversational intents (`greeting`, `gratitude`, `farewell`, `help`).
  - Vectorizes FAQs and user queries using `scikit-learn` `TfidfVectorizer(ngram_range=(1, 2))` and ranks matches via `cosine_similarity`.
  - Returns the best answer when confidence meets the threshold, or a polite fallback with top 3 suggested FAQs.
- **Interactive Chat UI & Knowledge Base Sidebar ([app.py](app.py)):**
  - Real-time chat bubbles, quick-question chips, clickable related FAQ suggestions, light/dark theme toggle, and an **NLP Details** inspector showing match confidence `%` and extracted NLTK tokens.
  - Searchable/filterable FAQ sidebar plus **+ Add Custom FAQ** form that updates the TF-IDF index live.
- **Terminal CLI ([cli.py](cli.py)):** Optional command-line chat mode.

## Project Structure
```text
CodeAlpha_ChatbotForFAQs/
├── app.py                  # Flask server & REST endpoints (default port 5001)
├── chatbot_engine.py       # Intent matching & TF-IDF cosine similarity engine
├── nlp_pipeline.py         # NLTK preprocessing pipeline
├── cli.py                  # Interactive terminal chat mode
├── data/
│   └── faqs.json           # 24 curated FAQs with categories & tags
├── templates/
│   └── index.html          # Chat UI + FAQ knowledge base sidebar
├── static/
│   ├── styles.css          # Responsive light/dark styling
│   └── app.js              # Chat logic, search/filter & runtime FAQ creation
├── tests/
│   └── test_chatbot.py     # Pytest unit & Flask API tests
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Running Locally

### 1. Create virtual environment, install dependencies & download NLTK data
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('punkt_tab','punkt','stopwords','wordnet','omw-1.4')]"
```

### 2. Run the Chat Web App
```powershell
python app.py
```
Open your browser at `http://127.0.0.1:5001`.

### 3. Optional Terminal CLI Mode
```powershell
python cli.py
```

### 4. Run Tests
```powershell
pytest -v
```
