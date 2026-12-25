(() => {
  const state = {
    sessionId: null,
    busy: false,
    lastResult: null,
  };

  const els = {
    modeSelect: document.getElementById("mode-select"),
    emailInput: document.getElementById("email-input"),
    newChatBtn: document.getElementById("new-chat-btn"),
    resetDbBtn: document.getElementById("reset-db-btn"),
    messages: document.getElementById("messages"),
    emptyState: document.getElementById("empty-state"),
    hitlBar: document.getElementById("hitl-bar"),
    hitlSummary: document.getElementById("hitl-summary"),
    hitlMeta: document.getElementById("hitl-meta"),
    hitlApproveBtn: document.getElementById("hitl-approve-btn"),
    hitlRejectBtn: document.getElementById("hitl-reject-btn"),
    errorBanner: document.getElementById("error-banner"),
    chatForm: document.getElementById("chat-form"),
    messageInput: document.getElementById("message-input"),
    sendBtn: document.getElementById("send-btn"),
    metricStatus: document.getElementById("metric-status"),
    metricSteps: document.getElementById("metric-steps"),
    metricTokens: document.getElementById("metric-tokens"),
    metricDuration: document.getElementById("metric-duration"),
    tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
    tabPanels: {
      steps: document.getElementById("tab-steps"),
      rag: document.getElementById("tab-rag"),
      security: document.getElementById("tab-security"),
      history: document.getElementById("tab-history"),
    },
  };

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(message) {
    if (!message) {
      els.errorBanner.hidden = true;
      els.errorBanner.textContent = "";
      return;
    }
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  }

  function setBusy(busy) {
    state.busy = busy;
    els.sendBtn.disabled = busy;
    els.messageInput.disabled = busy;
    els.hitlApproveBtn.disabled = busy;
    els.hitlRejectBtn.disabled = busy;
  }

  function hideEmptyState() {
    if (els.emptyState) {
      els.emptyState.hidden = true;
    }
  }

  function appendMessage(role, text, metaText = "") {
    hideEmptyState();
    const wrapper = document.createElement("div");
    wrapper.className = `msg ${role === "user" ? "msg-user" : "msg-agent"}`;
    const head = document.createElement("div");
    head.className = "msg-head";
    head.innerHTML = `<span>${role === "user" ? "Покупатель" : "Агент поддержки"}</span><span class="mono">${escapeHtml(metaText)}</span>`;
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;
    wrapper.appendChild(head);
    wrapper.appendChild(body);
    els.messages.appendChild(wrapper);
    els.messages.scrollTop = els.messages.scrollHeight;
    return wrapper;
  }

  function appendLoadingBubble() {
    hideEmptyState();
    const wrapper = document.createElement("div");
    wrapper.className = "msg msg-agent msg-loading";
    wrapper.innerHTML = `
      <div class="msg-head"><span>Агент поддержки</span><span class="mono">выполняется...</span></div>
      <div class="skeleton-line"></div>
      <div class="skeleton-line short"></div>
    `;
    els.messages.appendChild(wrapper);
    els.messages.scrollTop = els.messages.scrollHeight;
    return wrapper;
  }

  function statusLabel(status) {
    const map = {
      completed: "завершено",
      awaiting_confirmation: "ждёт HITL",
      limit_reached: "лимит",
      error: "ошибка",
    };
    return map[status] || status;
  }

  function renderHitl(pendingAction) {
    if (!pendingAction) {
      els.hitlBar.hidden = true;
      return;
    }
    els.hitlSummary.textContent = pendingAction.summary || pendingAction.tool_name;
    els.hitlMeta.textContent = `инструмент: ${pendingAction.tool_name} | аргументы: ${JSON.stringify(pendingAction.arguments)}`;
    els.hitlBar.hidden = false;
  }

  function renderInspector(data) {
    state.lastResult = data;
    els.metricStatus.textContent = statusLabel(data.status);
    els.metricSteps.textContent = String(data.steps ?? 0);
    els.metricTokens.textContent = String(data.total_tokens ?? 0);
    els.metricDuration.textContent = `${Math.round(data.duration_ms ?? 0)} мс`;

    // Steps / Spans tab
    const spans = data.spans || [];
    if (!spans.length) {
      els.tabPanels.steps.innerHTML = `<p class="inspector-empty">Спаны не записаны.</p>`;
    } else {
      const rows = spans
        .map((span) => {
          const pillClass =
            span.status === "blocked" || span.status === "error" || span.status === "stopped"
              ? "pill-danger"
              : span.status === "awaiting_confirmation" || span.status === "flagged"
                ? "pill-warn"
                : "pill-ok";
          const detailsJson = JSON.stringify(span.attributes || {}, null, 2);
          return `
            <div class="trace-row">
              <div class="trace-row-head">
                <span class="trace-row-title mono">#${span.step} ${escapeHtml(span.kind)} / ${escapeHtml(span.name)}</span>
                <span class="pill ${pillClass}">${escapeHtml(span.status)}</span>
              </div>
              <div class="trace-row-meta mono">длительность: ${Math.round(span.duration_ms)} мс | trace: ${escapeHtml(data.trace_id)}</div>
              <details>
                <summary>Подробности спана</summary>
                <pre>${escapeHtml(detailsJson)}</pre>
              </details>
            </div>
          `;
        })
        .join("");
      els.tabPanels.steps.innerHTML = `<div class="trace-list">${rows}</div>`;
    }

    // RAG tab
    const hits = data.rag_hits || [];
    if (!hits.length) {
      els.tabPanels.rag.innerHTML = `<p class="inspector-empty">Поиск по rules.md и courses.md в этом запросе не вызывался.</p>`;
    } else {
      const rows = hits
        .map(
          (hit) => `
          <div class="trace-row">
            <div class="trace-row-head">
              <span class="trace-row-title">[${escapeHtml(hit.source)}]</span>
              <span class="pill pill-neutral mono">score ${escapeHtml(hit.score)}</span>
            </div>
            <p class="rag-snippet">${escapeHtml(hit.text)}</p>
          </div>
        `
        )
        .join("");
      els.tabPanels.rag.innerHTML = `<div class="trace-list">${rows}</div>`;
    }

    // Security & Feedback tab
    const sec = data.security_events || [];
    const fb = data.feedback_events || [];
    if (!sec.length && !fb.length) {
      els.tabPanels.security.innerHTML = `<p class="inspector-empty">Событий блокировки или коррекции аргументов не было.</p>`;
    } else {
      const secRows = sec.map(
        (ev) => `
          <div class="trace-row">
            <div class="trace-row-head">
              <span class="trace-row-title mono">${escapeHtml(ev.type)}</span>
              <span class="pill pill-danger">security</span>
            </div>
            <pre>${escapeHtml(JSON.stringify(ev, null, 2))}</pre>
          </div>
        `
      );
      const fbRows = fb.map(
        (ev) => `
          <div class="trace-row">
            <div class="trace-row-head">
              <span class="trace-row-title mono">${escapeHtml(ev.type)}</span>
              <span class="pill pill-ok">feedback</span>
            </div>
            <pre>${escapeHtml(JSON.stringify(ev, null, 2))}</pre>
          </div>
        `
      );
      els.tabPanels.security.innerHTML = `<div class="trace-list">${secRows.concat(fbRows).join("")}</div>`;
    }
  }

  async function refreshTraceHistory() {
    try {
      const resp = await fetch("/api/traces?limit=15");
      if (!resp.ok) return;
      const data = await resp.json();
      const items = data.traces || [];
      if (!items.length) {
        els.tabPanels.history.innerHTML = `<p class="inspector-empty">Файл traces/runs.jsonl пока пуст.</p>`;
        return;
      }
      const rows = items
        .map((item) => {
          const tokens = item.usage ? item.usage.total_tokens : 0;
          return `
            <div class="trace-row">
              <div class="trace-row-head">
                <span class="trace-row-title mono">${escapeHtml(item.trace_id)} (${escapeHtml(item.mode)})</span>
                <span class="pill pill-neutral">${escapeHtml(statusLabel(item.status))}</span>
              </div>
              <div class="trace-row-meta mono">${Math.round(item.duration_ms || 0)} мс | токены: ${tokens} | спанов: ${(item.spans || []).length}</div>
              <p class="rag-snippet">${escapeHtml(item.user_message)}</p>
            </div>
          `;
        })
        .join("");
      els.tabPanels.history.innerHTML = `<div class="trace-list">${rows}</div>`;
    } catch {
      // Ignore background refresh errors
    }
  }

  async function sendMessage(text) {
    showError("");
    appendMessage("user", text, els.emailInput.value.trim() || "без email");
    const loader = appendLoadingBubble();
    setBusy(true);

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          message: text,
          mode: els.modeSelect.value,
          customer_email: els.emailInput.value.trim() || null,
        }),
      });
      const data = await resp.json();
      loader.remove();
      if (!resp.ok) {
        showError(data.detail || "Ошибка при обращении к серверу.");
        return;
      }
      state.sessionId = data.session_id;
      if (data.session_email && !els.emailInput.value.trim()) {
        els.emailInput.value = data.session_email;
      }
      const meta = `trace ${data.trace_id} | ${data.total_tokens} tok | ${Math.round(data.duration_ms)} мс`;
      appendMessage("agent", data.answer, meta);
      renderHitl(data.pending_action);
      renderInspector(data);
      refreshTraceHistory();
    } catch (err) {
      loader.remove();
      showError(`Сетевая ошибка: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function submitHitl(approved) {
    if (!state.sessionId) return;
    showError("");
    const loader = appendLoadingBubble();
    setBusy(true);

    try {
      const resp = await fetch("/api/hitl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          approved,
        }),
      });
      const data = await resp.json();
      loader.remove();
      if (!resp.ok) {
        showError(data.detail || "Не удалось обработать подтверждение.");
        return;
      }
      renderHitl(data.pending_action);
      const decisionTag = approved ? "HITL подтверждён" : "HITL отменён";
      appendMessage("agent", data.answer, `${decisionTag} | trace ${data.trace_id}`);
      renderInspector(data);
      refreshTraceHistory();
    } catch (err) {
      loader.remove();
      showError(`Сетевая ошибка: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function resetSession(resetDb) {
    showError("");
    try {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          reset_db: resetDb,
        }),
      });
    } catch {
      // Ignore reset transport errors
    }
    state.sessionId = null;
    renderHitl(null);
    els.messages.innerHTML = "";
    if (els.emptyState) {
      els.emptyState.hidden = false;
      els.messages.appendChild(els.emptyState);
    }
    els.metricStatus.textContent = resetDb ? "БД сброшена" : "новый диалог";
    els.metricSteps.textContent = "0";
    els.metricTokens.textContent = "0";
    els.metricDuration.textContent = "0 мс";
  }

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = els.messageInput.value.trim();
    if (!text || state.busy) return;
    els.messageInput.value = "";
    sendMessage(text);
  });

  els.messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  els.hitlApproveBtn.addEventListener("click", () => submitHitl(true));
  els.hitlRejectBtn.addEventListener("click", () => submitHitl(false));
  els.newChatBtn.addEventListener("click", () => resetSession(false));
  els.resetDbBtn.addEventListener("click", () => resetSession(true));

  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busy) return;
      const email = btn.dataset.email || "";
      const prompt = btn.dataset.prompt || "";
      els.emailInput.value = email;
      state.sessionId = null;
      sendMessage(prompt);
    });
  });

  els.tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      els.tabBtns.forEach((item) => {
        const active = item === btn;
        item.classList.toggle("is-active", active);
        item.setAttribute("aria-selected", String(active));
      });
      Object.entries(els.tabPanels).forEach(([key, panel]) => {
        const active = key === target;
        panel.hidden = !active;
        panel.classList.toggle("is-active", active);
      });
      if (target === "history") {
        refreshTraceHistory();
      }
    });
  });

  refreshTraceHistory();
})();
