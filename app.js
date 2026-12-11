(() => {
  const THEME_KEY = "novabot_faq_theme_v1";

  const els = {
    faqCountPill: document.getElementById("faq-count-pill"),
    faqSearch: document.getElementById("faq-search"),
    categoryFilter: document.getElementById("category-filter"),
    faqList: document.getElementById("faq-list"),
    addFaqForm: document.getElementById("add-faq-form"),
    newCategory: document.getElementById("new-category"),
    newQuestion: document.getElementById("new-question"),
    newAnswer: document.getElementById("new-answer"),
    newTags: document.getElementById("new-tags"),
    addFaqStatus: document.getElementById("add-faq-status"),
    chatMessages: document.getElementById("chat-messages"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    sendBtn: document.getElementById("send-btn"),
    resetChatBtn: document.getElementById("reset-chat-btn"),
    nlpDetailsToggle: document.getElementById("nlp-details-toggle"),
    themeToggle: document.getElementById("theme-toggle"),
    themeIcon: document.getElementById("theme-icon"),
    quickChips: document.querySelectorAll(".chip-btn"),
  };

  let allFaqs = [];

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    els.themeIcon.textContent = theme === "dark" ? "☀️" : "🌙";
    localStorage.setItem(THEME_KEY, theme);
  }

  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    applyTheme(saved === "dark" ? "dark" : "light");
  }

  function renderCategories(categories) {
    const previous = els.categoryFilter.value;
    els.categoryFilter.innerHTML = "";

    const allOpt = document.createElement("option");
    allOpt.value = "all";
    allOpt.textContent = "All Categories";
    els.categoryFilter.appendChild(allOpt);

    categories.forEach((cat) => {
      const opt = document.createElement("option");
      opt.value = cat;
      opt.textContent = cat;
      els.categoryFilter.appendChild(opt);
    });

    if (categories.includes(previous)) {
      els.categoryFilter.value = previous;
    }
  }

  function renderFaqList() {
    const query = els.faqSearch.value.trim().toLowerCase();
    const category = els.categoryFilter.value;

    const filtered = allFaqs.filter((faq) => {
      const matchesCategory = category === "all" || faq.category === category;
      const matchesQuery =
        !query ||
        faq.question.toLowerCase().includes(query) ||
        faq.category.toLowerCase().includes(query) ||
        (faq.tags || []).some((t) => t.toLowerCase().includes(query));
      return matchesCategory && matchesQuery;
    });

    els.faqCountPill.textContent = `${allFaqs.length} FAQs`;
    els.faqList.innerHTML = "";

    if (filtered.length === 0) {
      const empty = document.createElement("p");
      empty.className = "bot-subtitle";
      empty.textContent = "No matching FAQs in the sidebar.";
      els.faqList.appendChild(empty);
      return;
    }

    filtered.forEach((faq) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "faq-item-btn";

      const catSpan = document.createElement("span");
      catSpan.className = "faq-item-cat";
      catSpan.textContent = faq.category;

      const qSpan = document.createElement("span");
      qSpan.className = "faq-item-q";
      qSpan.textContent = faq.question;

      btn.appendChild(catSpan);
      btn.appendChild(qSpan);
      btn.addEventListener("click", () => submitUserMessage(faq.question));

      els.faqList.appendChild(btn);
    });
  }

  async function loadFaqs() {
    try {
      const resp = await fetch("/api/faqs");
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to load FAQs");
      allFaqs = data.faqs || [];
      renderCategories(data.categories || []);
      renderFaqList();
    } catch (err) {
      appendBotMessage({
        reply: err.message || "Could not load FAQ knowledge base.",
        intent: "error",
        confidence: 0,
        tokens: [],
        suggestions: [],
      });
    }
  }

  function scrollToBottom() {
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "msg-row user";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;

    row.appendChild(bubble);
    els.chatMessages.appendChild(row);
    scrollToBottom();
  }

  function appendBotMessage(data) {
    const row = document.createElement("div");
    row.className = "msg-row bot";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = data.reply;
    row.appendChild(bubble);

    if (els.nlpDetailsToggle.checked && data.intent && data.intent !== "welcome") {
      const meta = document.createElement("div");
      meta.className = "nlp-meta";

      if (data.matched_question) {
        const matchLine = document.createElement("span");
        const pct = Math.round((data.confidence || 0) * 100);
        matchLine.innerHTML = `<strong>Match (${pct}%):</strong> `;
        matchLine.appendChild(document.createTextNode(`${data.matched_question} [${data.category}]`));
        meta.appendChild(matchLine);
      } else {
        const intentLine = document.createElement("span");
        intentLine.textContent = `Intent: ${data.intent}`;
        meta.appendChild(intentLine);
      }

      if (Array.isArray(data.tokens) && data.tokens.length > 0) {
        const tokLine = document.createElement("span");
        tokLine.textContent = `NLTK Tokens: ${data.tokens.join(", ")}`;
        meta.appendChild(tokLine);
      }
      row.appendChild(meta);
    }

    if (Array.isArray(data.suggestions) && data.suggestions.length > 0) {
      const sugRow = document.createElement("div");
      sugRow.className = "suggestion-row";

      data.suggestions.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "suggestion-btn";
        btn.textContent = item.question;
        btn.addEventListener("click", () => submitUserMessage(item.question));
        sugRow.appendChild(btn);
      });

      row.appendChild(sugRow);
    }

    els.chatMessages.appendChild(row);
    scrollToBottom();
  }

  function showWelcomeMessage() {
    els.chatMessages.innerHTML = "";
    appendBotMessage({
      reply:
        "Hi! I'm NovaBot, your FAQ Assistant powered by NLTK preprocessing and TF-IDF cosine similarity.\nAsk me a question below or click any FAQ topic from the left sidebar.",
      intent: "welcome",
      tokens: [],
      suggestions: [],
    });
  }

  async function submitUserMessage(text) {
    const trimmed = text.trim();
    if (!trimmed) return;

    appendUserMessage(trimmed);
    els.chatInput.value = "";
    els.sendBtn.disabled = true;

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || "Unable to answer right now.");
      }
      appendBotMessage(data);
    } catch (err) {
      appendBotMessage({
        reply: err.message || "Connection error while contacting chatbot server.",
        intent: "error",
        tokens: [],
        suggestions: [],
      });
    } finally {
      els.sendBtn.disabled = false;
      els.chatInput.focus();
    }
  }

  async function handleAddFaq(event) {
    event.preventDefault();
    const question = els.newQuestion.value.trim();
    const answer = els.newAnswer.value.trim();
    const category = els.newCategory.value.trim() || "Custom";
    const tags = els.newTags.value.trim();

    if (!question || !answer) return;

    try {
      const resp = await fetch("/api/faqs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, answer, category, tags }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || "Could not save FAQ.");
      }

      allFaqs.push(data.faq);
      renderCategories(data.categories || []);
      renderFaqList();

      els.newQuestion.value = "";
      els.newAnswer.value = "";
      els.newTags.value = "";
      els.addFaqStatus.textContent = "FAQ added and TF-IDF index updated!";
      els.addFaqStatus.classList.remove("hidden");
      setTimeout(() => els.addFaqStatus.classList.add("hidden"), 2500);
    } catch (err) {
      els.addFaqStatus.textContent = err.message;
      els.addFaqStatus.classList.remove("hidden");
    }
  }

  function bindEvents() {
    els.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitUserMessage(els.chatInput.value);
    });

    els.quickChips.forEach((chip) => {
      chip.addEventListener("click", () => submitUserMessage(chip.dataset.q || ""));
    });

    els.faqSearch.addEventListener("input", renderFaqList);
    els.categoryFilter.addEventListener("change", renderFaqList);
    els.addFaqForm.addEventListener("submit", handleAddFaq);
    els.resetChatBtn.addEventListener("click", showWelcomeMessage);

    els.themeToggle.addEventListener("click", () => {
      const next =
        document.documentElement.getAttribute("data-theme") === "dark"
          ? "light"
          : "dark";
      applyTheme(next);
    });
  }

  initTheme();
  bindEvents();
  showWelcomeMessage();
  loadFaqs();
})();
