const get = (id) => document.getElementById(id);

const API_BASE_URL =
  window.location.protocol.startsWith("http") && window.location.port === "8000"
    ? window.location.origin
    : "http://127.0.0.1:8000";

const ACTIVE_CHAT_KEY = "ai_scholar_active_chat";

const chatList = get("chat-list");
const chat = get("chat");
const report = get("report");
const promptInput = get("prompt");
const messagesEl = get("messages");
const welcome = get("welcome");
const chatScroll = get("chat-scroll");
const sidebar = get("sidebar");
const navToggle = get("nav-toggle");
const sourceToggle = get("sources-toggle");
const sources = get("sources");
const tabs = document.querySelectorAll("[data-view]");
const composer = get("composer");
const sendButton = get("send-btn");

let currentConversationId = null;
let sourceTrigger = sourceToggle;
const activeStreams = new Map();

function saveActiveConversationId(id) {
  currentConversationId = id || null;
  if (currentConversationId) {
    sessionStorage.setItem(ACTIVE_CHAT_KEY, currentConversationId);
    const targetHash = `#chat=${encodeURIComponent(currentConversationId)}`;
    if (window.location.hash !== targetHash) {
      history.replaceState(null, "", targetHash);
    }
  } else {
    sessionStorage.removeItem(ACTIVE_CHAT_KEY);
    if (window.location.hash) {
      history.replaceState(null, "", window.location.pathname + window.location.search);
    }
  }
}

function getSavedConversationId() {
  const hashMatch = window.location.hash.match(/^#chat=([^&]+)/);
  if (hashMatch && hashMatch[1]) {
    return decodeURIComponent(hashMatch[1]);
  }
  return sessionStorage.getItem(ACTIVE_CHAT_KEY);
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInlineMarkdown(text) {
  let formatted = escapeHtml(text);
  // Inline code
  formatted = formatted.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Bold
  formatted = formatted.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Italic
  formatted = formatted.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
  // Links [label](https://...)
  formatted = formatted.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  return formatted;
}

function renderMarkdown(rawText) {
  if (!rawText) return "";

  const codeBlocks = [];
  const textWithPlaceholders = rawText.replace(
    /```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g,
    (_, lang, code) => {
      const idx = codeBlocks.length;
      const langClass = lang ? ` class="language-${escapeHtml(lang)}"` : "";
      codeBlocks.push(`<pre><code${langClass}>${escapeHtml(code.trimEnd())}</code></pre>`);
      return `\n@@CODEBLOCK_${idx}@@\n`;
    }
  );

  const lines = textWithPlaceholders.split(/\r?\n/);
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) {
      html.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      html.push("</ol>");
      inOl = false;
    }
  };

  const parseTableRow = (row) =>
    row
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();

    if (!trimmed) {
      closeLists();
      continue;
    }

    const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (codeMatch) {
      closeLists();
      html.push(codeBlocks[Number(codeMatch[1])]);
      continue;
    }

    // Setext heading (e.g. "Title\n---" or "Title\n===")
    const nextTrimmed = i + 1 < lines.length ? lines[i + 1].trim() : "";
    if (/^={3,}$/.test(nextTrimmed)) {
      closeLists();
      html.push(`<h1>${formatInlineMarkdown(trimmed)}</h1>`);
      i++;
      continue;
    }
    if (/^-{3,}$/.test(nextTrimmed) && !trimmed.startsWith("|")) {
      closeLists();
      html.push(`<h2>${formatInlineMarkdown(trimmed)}</h2>`);
      i++;
      continue;
    }

    // Horizontal rule (---, ***, ___)
    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      closeLists();
      html.push("<hr>");
      continue;
    }

    // Markdown table
    if (
      trimmed.includes("|") &&
      /^\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?$/.test(nextTrimmed)
    ) {
      closeLists();
      const headers = parseTableRow(trimmed);
      let tableHtml = "<table><thead><tr>";
      for (const h of headers) {
        tableHtml += `<th>${formatInlineMarkdown(h)}</th>`;
      }
      tableHtml += "</tr></thead><tbody>";
      i += 2;
      while (i < lines.length && lines[i].trim().includes("|")) {
        const cells = parseTableRow(lines[i].trim());
        tableHtml += "<tr>";
        for (let c = 0; c < headers.length; c++) {
          tableHtml += `<td>${formatInlineMarkdown(cells[c] || "")}</td>`;
        }
        tableHtml += "</tr>";
        i++;
      }
      i--;
      tableHtml += "</tbody></table>";
      html.push(tableHtml);
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      closeLists();
      const level = headingMatch[1].length;
      html.push(`<h${level}>${formatInlineMarkdown(headingMatch[2])}</h${level}>`);
      continue;
    }

    const quoteMatch = trimmed.match(/^>\s?(.*)$/);
    if (quoteMatch) {
      closeLists();
      html.push(`<blockquote>${formatInlineMarkdown(quoteMatch[1])}</blockquote>`);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
    if (ulMatch) {
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        html.push("<ul>");
        inUl = true;
      }
      html.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        html.push("<ol>");
        inOl = true;
      }
      html.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }

    closeLists();
    html.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
  }

  closeLists();
  return html.join("");
}

function autoResizePrompt() {
  promptInput.style.height = "auto";
  promptInput.style.height = `${Math.min(promptInput.scrollHeight, 160)}px`;
}

function setGeneratingState(isGenerating) {
  if (isGenerating) {
    sendButton.type = "button";
    sendButton.textContent = "■";
    sendButton.classList.add("is-stop");
    sendButton.setAttribute("aria-label", "Stop generating");
    sendButton.title = "Stop generating";
  } else {
    sendButton.type = "submit";
    sendButton.textContent = "↑";
    sendButton.classList.remove("is-stop");
    sendButton.setAttribute("aria-label", "Send question");
    sendButton.title = "Send question";
  }
}

function scrollToBottomIfNearEnd() {
  const distanceFromBottom =
    chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight;
  if (distanceFromBottom < 140) {
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }
}

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail = data.detail;
    const message =
      typeof detail === "string"
        ? detail
        : detail?.message || data.message || "API request failed.";
    throw new Error(message);
  }

  return data;
}

function createAssistantMessageElement(initialText = "") {
  const answer = document.createElement("div");
  answer.className = "message assistant";

  const author = document.createElement("b");
  author.textContent = "AI Scholar";

  const content = document.createElement("div");
  content.className = "message-content";
  if (initialText) {
    content.innerHTML = renderMarkdown(initialText);
  }

  answer.append(author, content);
  return { answer, content };
}

function createUserMessageElement(text) {
  const message = document.createElement("p");
  message.className = "message user";
  message.textContent = text;
  return message;
}

function highlightActiveConversation() {
  const items = chatList.querySelectorAll(".chat-item");
  for (const item of items) {
    item.classList.toggle("active", item.dataset.conversationId === currentConversationId);
  }
}

function startRenameConversation(item, titleSpan, conversation) {
  if (item.querySelector(".chat-rename-input")) return;

  const input = document.createElement("input");
  input.type = "text";
  input.className = "chat-rename-input";
  input.value = conversation.title || "New Chat";
  input.maxLength = 150;
  input.setAttribute("aria-label", "Conversation title");

  const mainBtn = item.querySelector(".chat-item-main");
  const actions = item.querySelector(".chat-item-actions");
  mainBtn.hidden = true;
  actions.hidden = true;
  item.append(input);
  input.focus();
  input.select();

  let finished = false;
  const finish = async (save) => {
    if (finished) return;
    finished = true;

    const newTitle = input.value.trim();
    input.remove();
    mainBtn.hidden = false;
    actions.hidden = false;

    if (!save || !newTitle || newTitle === conversation.title) {
      return;
    }

    try {
      const updated = await apiRequest(`/api/chats/${conversation.id}`, {
        method: "PATCH",
        body: JSON.stringify({ title: newTitle }),
      });
      conversation.title = updated.title;
      titleSpan.textContent = updated.title;
    } catch (error) {
      console.error("Could not rename conversation:", error);
      alert(error.message || "Could not rename conversation.");
    }
  };

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      finish(true);
    } else if (event.key === "Escape") {
      event.preventDefault();
      finish(false);
    }
  });
  input.addEventListener("blur", () => finish(true));
}

async function handleDeleteConversation(conversation) {
  const ongoing = activeStreams.get(conversation.id);
  if (ongoing) {
    ongoing.controller.abort();
    activeStreams.delete(conversation.id);
  }

  try {
    await apiRequest(`/api/chats/${conversation.id}`, {
      method: "DELETE",
    });

    if (currentConversationId === conversation.id) {
      resetToNewChat();
    }
    await loadConversations();
  } catch (error) {
    console.error("Could not delete conversation:", error);
    alert(error.message || "Could not delete conversation.");
  }
}

async function loadConversations() {
  try {
    const conversations = await apiRequest("/api/chats");
    chatList.replaceChildren();

    if (!conversations.length) {
      const emptyMessage = document.createElement("p");
      emptyMessage.className = "chat-empty";
      emptyMessage.textContent = "No conversations yet";
      chatList.append(emptyMessage);
      return;
    }

    for (const conversation of conversations) {
      const item = document.createElement("div");
      item.className = "chat-item";
      item.dataset.conversationId = conversation.id;
      if (conversation.id === currentConversationId) {
        item.classList.add("active");
      }

      const mainBtn = document.createElement("button");
      mainBtn.type = "button";
      mainBtn.className = "chat-item-main";
      mainBtn.title = conversation.title || "New Chat";

      const title = document.createElement("span");
      title.className = "chat-item-title";
      title.textContent = conversation.title || "New Chat";
      mainBtn.append(title);

      mainBtn.addEventListener("click", () => {
        openConversation(conversation.id);
      });

      const actions = document.createElement("div");
      actions.className = "chat-item-actions";

      const renameBtn = document.createElement("button");
      renameBtn.type = "button";
      renameBtn.className = "chat-action-btn";
      renameBtn.title = "Rename chat";
      renameBtn.setAttribute("aria-label", `Rename ${conversation.title || "chat"}`);
      renameBtn.textContent = "✎";
      renameBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        startRenameConversation(item, title, conversation);
      });

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "chat-action-btn delete";
      deleteBtn.title = "Delete chat";
      deleteBtn.setAttribute("aria-label", `Delete ${conversation.title || "chat"}`);
      deleteBtn.textContent = "×";
      deleteBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        handleDeleteConversation(conversation);
      });

      actions.append(renameBtn, deleteBtn);
      item.append(mainBtn, actions);
      chatList.append(item);
    }
  } catch (error) {
    console.error("Could not load conversations:", error);
    chatList.replaceChildren();
    const errorMessage = document.createElement("p");
    errorMessage.className = "chat-empty";
    errorMessage.textContent = "Backend offline";
    chatList.append(errorMessage);
  }
}

function setNavigation(open) {
  sidebar.classList.toggle("open", open);
  navToggle.setAttribute("aria-expanded", String(open));
}

function showView(view) {
  const isChat = view === "chat";
  chat.hidden = !isChat;
  report.hidden = isChat;
  get("view-label").textContent = isChat ? "Research chat" : "Evidence brief";
  for (const tab of tabs) {
    tab.setAttribute("aria-pressed", String(tab.dataset.view === view));
  }
  setNavigation(false);
  if (!sources.hidden) closeSources(false);
}

function openSources(trigger, number) {
  sourceTrigger = trigger;
  sources.hidden = false;
  sourceToggle.setAttribute("aria-expanded", "true");
  (number ? get("source-" + number) : sources).focus();
}

function renderSourcesPanel(sourcesList, routeOutcome) {
  if (!Array.isArray(sourcesList) || !sourcesList.length) return;

  const head = sources.querySelector(".sources-head");
  const titleEl = get("sources-title");
  if (titleEl) {
    titleEl.textContent =
      routeOutcome === "web_search" ? "Web fallback sources" : "Retrieved paper sources";
  }

  const fragment = document.createDocumentFragment();
  if (head) fragment.append(head);

  for (const src of sourcesList) {
    const article = document.createElement("article");
    article.id = `source-${src.index}`;
    article.tabIndex = -1;

    const badge = document.createElement("span");
    badge.className = "citation";
    badge.textContent = String(src.index);

    const h3 = document.createElement("h3");
    if (src.url) {
      const link = document.createElement("a");
      link.href = src.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = src.title || "Source";
      h3.append(link);
    } else {
      h3.textContent = src.title || "Untitled Paper";
    }

    const p = document.createElement("p");
    p.textContent = src.snippet || "";

    const meta = document.createElement("small");
    if (src.type === "paper") {
      const pageLabel = src.page != null ? `Page ${src.page}` : "Page N/A";
      meta.textContent = `${src.section_path || "Section"} · ${pageLabel}`;
    } else {
      meta.textContent = src.url || "External web search";
    }

    article.append(badge, h3, p, meta);
    fragment.append(article);
  }

  sources.replaceChildren(fragment);
}

function closeSources(restoreFocus = true) {
  sources.hidden = true;
  sourceToggle.setAttribute("aria-expanded", "false");
  if (restoreFocus && sourceTrigger) sourceTrigger.focus();
}

function resetToNewChat() {
  setGeneratingState(false);
  saveActiveConversationId(null);
  highlightActiveConversation();
  showView("chat");
  messagesEl.replaceChildren();
  welcome.hidden = false;
  promptInput.value = "";
  autoResizePrompt();
  promptInput.focus();
}

async function createConversation() {
  const conversation = await apiRequest("/api/chats", {
    method: "POST",
    body: JSON.stringify({ title: "New Chat" }),
  });

  saveActiveConversationId(conversation.id);
  await loadConversations();
  return conversation;
}

async function openConversation(conversationId) {
  try {
    const conversation = await apiRequest(`/api/chats/${conversationId}`);
    saveActiveConversationId(conversation.id);
    highlightActiveConversation();

    messagesEl.replaceChildren();
    const ongoing = activeStreams.get(conversationId);
    welcome.hidden = conversation.messages.length > 0 || Boolean(ongoing);

    for (const message of conversation.messages) {
      if (message.role === "user") {
        messagesEl.append(createUserMessageElement(message.content));
      } else {
        const { answer } = createAssistantMessageElement(message.content);
        messagesEl.append(answer);
      }
    }

    if (ongoing) {
      if (!ongoing.userSaved) {
        messagesEl.append(createUserMessageElement(ongoing.userQuestion));
      }
      if (ongoing.rawAnswer) {
        ongoing.contentEl.innerHTML = renderMarkdown(ongoing.rawAnswer);
      }
      messagesEl.append(ongoing.answerEl);
      setGeneratingState(true);
    } else {
      setGeneratingState(false);
    }

    showView("chat");
    chatScroll.scrollTop = chatScroll.scrollHeight;
  } catch (error) {
    console.error("Could not open conversation:", error);
    saveActiveConversationId(null);
    highlightActiveConversation();
    setGeneratingState(false);
    welcome.hidden = false;
  }
}

async function ask(question) {
  if (currentConversationId && activeStreams.has(currentConversationId)) return;

  if (!currentConversationId) {
    try {
      await createConversation();
    } catch (error) {
      console.error("Could not create conversation:", error);
      alert("Could not create a conversation: " + error.message);
      return;
    }
  }

  const targetConversationId = currentConversationId;
  welcome.hidden = true;
  const userMessageEl = createUserMessageElement(question);
  const { answer, content: responseContentEl } = createAssistantMessageElement();
  responseContentEl.innerHTML =
    '<span class="typing-indicator"><span></span><span></span><span></span></span>';
  messagesEl.append(userMessageEl, answer);

  promptInput.value = "";
  autoResizePrompt();
  chatScroll.scrollTop = chatScroll.scrollHeight;

  const controller = new AbortController();
  const streamState = {
    controller,
    userQuestion: question,
    userSaved: false,
    rawAnswer: "",
    answerEl: answer,
    contentEl: responseContentEl,
  };
  activeStreams.set(targetConversationId, streamState);
  setGeneratingState(true);

  let streamError = null;

  try {
    const response = await fetch(
      `${API_BASE_URL}/api/chats/${targetConversationId}/messages/stream`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: question }),
        signal: controller.signal,
      }
    );

    if (!response.ok || !response.body) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || "Could not reach the chat service.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let sseBuffer = "";

    const handleSseBlock = (block) => {
      if (!block.trim()) return;
      let eventName = "message";
      const dataLines = [];

      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }

      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));

      if (eventName === "user_message") {
        streamState.userSaved = true;
      } else if (eventName === "token") {
        streamState.rawAnswer += payload.content || "";
        streamState.contentEl.innerHTML = renderMarkdown(streamState.rawAnswer);
        if (currentConversationId === targetConversationId) {
          scrollToBottomIfNearEnd();
        }
      } else if (eventName === "done") {
        if (payload.assistant_message?.content) {
          streamState.rawAnswer = payload.assistant_message.content;
          streamState.contentEl.innerHTML = renderMarkdown(streamState.rawAnswer);
        }
        if (Array.isArray(payload.sources) && payload.sources.length) {
          renderSourcesPanel(payload.sources, payload.route_outcome);
        }
        if (currentConversationId === targetConversationId) {
          scrollToBottomIfNearEnd();
        }
      } else if (eventName === "error") {
        streamError = payload.message || "The AI model is currently unavailable.";
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });

      const parts = sseBuffer.split(/\r?\n\r?\n/);
      sseBuffer = parts.pop() || "";
      for (const part of parts) {
        handleSseBlock(part);
      }
    }

    if (sseBuffer.trim()) {
      handleSseBlock(sseBuffer);
    }

    if (streamError) {
      throw new Error(streamError);
    }

    await loadConversations();
  } catch (error) {
    if (controller.signal.aborted) {
      if (!streamState.rawAnswer) {
        streamState.contentEl.textContent = "Generation stopped.";
      }
    } else {
      console.error("Message stream error:", error);
      streamState.contentEl.textContent =
        error.message || "Could not reach the chat service.";
      if (currentConversationId === targetConversationId && !promptInput.value) {
        promptInput.value = question;
        autoResizePrompt();
      }
    }
  } finally {
    if (activeStreams.get(targetConversationId) === streamState) {
      activeStreams.delete(targetConversationId);
    }
    if (currentConversationId === targetConversationId) {
      setGeneratingState(false);
      if (answer.isConnected) {
        scrollToBottomIfNearEnd();
      }
    }
  }
}

// Event listeners
for (const tab of tabs) {
  tab.addEventListener("click", () => showView(tab.dataset.view));
}

for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    ask(button.dataset.prompt);
    promptInput.focus();
  });
}

document.querySelector(".new-chat").addEventListener("click", resetToNewChat);

get("brand-link").addEventListener("click", (event) => {
  event.preventDefault();
  resetToNewChat();
});

promptInput.addEventListener("input", autoResizePrompt);
promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    composer.requestSubmit();
  }
});

sendButton.addEventListener("click", () => {
  if (currentConversationId && sendButton.classList.contains("is-stop")) {
    activeStreams.get(currentConversationId)?.controller.abort();
  }
});

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = promptInput.value.trim();
  if (question) ask(question);
});

navToggle.addEventListener("click", () => {
  const open = !sidebar.classList.contains("open");
  setNavigation(open);
  if (open) sidebar.querySelector(".new-chat").focus();
});

sourceToggle.addEventListener("click", () => {
  if (sources.hidden) openSources(sourceToggle);
  else closeSources();
});

get("close-sources").addEventListener("click", () => closeSources());

document.addEventListener("click", (event) => {
  const citation = event.target.closest("[data-source]");
  if (citation) openSources(citation, citation.dataset.source);
  if (
    sidebar.classList.contains("open") &&
    !sidebar.contains(event.target) &&
    !navToggle.contains(event.target)
  ) {
    setNavigation(false);
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (!sources.hidden) closeSources();
  else if (sidebar.classList.contains("open")) {
    setNavigation(false);
    navToggle.focus();
  }
});

// Initialize app
(async function init() {
  await loadConversations();
  const savedId = getSavedConversationId();
  if (savedId) {
    await openConversation(savedId);
  }
})();
