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
const mainEl = document.querySelector(".main");

// Accounts
const TOKEN_KEY = "ai_scholar_token";
const USER_KEY = "ai_scholar_user";
const authScreen = get("auth-screen");
const authForm = get("auth-form");
const authUsername = get("auth-username");
const authPassword = get("auth-password");
const authError = get("auth-error");
const authSubmit = get("auth-submit");
const authSwitch = get("auth-switch");

// Chat search (sidebar) and find in chat
const chatSearchInput = get("chat-search");
const chatHistoryTitle = get("chat-history-title");
const findBar = get("find-bar");
const findInput = get("find-input");
const findCount = get("find-count");
const findToggle = get("find-toggle");

let currentConversationId = null;
let sourceTrigger = sourceToggle;
const activeStreams = new Map();

let authToken = localStorage.getItem(TOKEN_KEY);
let currentUser = readStoredUser();
let authMode = "login";
let conversationsCache = [];
let searchQuery = "";
let searchTimer = null;
let searchRequestId = 0;
let findTimer = null;
let findHits = [];
let findIndex = -1;
let lastRenderedDay = null;
const messageSources = new WeakMap();

function readStoredUser() {
  try {
    return JSON.parse(localStorage.getItem(USER_KEY) || "null");
  } catch {
    return null;
  }
}

const timeFormat = new Intl.DateTimeFormat("en", { hour: "numeric", minute: "2-digit" });
const dateFormat = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric" });
const monthFormat = new Intl.DateTimeFormat("en", { month: "long", year: "numeric" });

function toDate(value) {
  const date = value ? new Date(value) : new Date();
  return Number.isNaN(date.getTime()) ? new Date() : date;
}

function daysAgo(date) {
  const today = new Date();
  const startOfToday = new Date(today.getFullYear(), today.getMonth(), today.getDate());
  const startOfDate = new Date(date.getFullYear(), date.getMonth(), date.getDate());
  return Math.round((startOfToday - startOfDate) / 86400000);
}

function dayLabel(date) {
  const diff = daysAgo(date);
  if (diff <= 0) return "Today";
  if (diff === 1) return "Yesterday";
  return dateFormat.format(date);
}

function dateGroupLabel(value) {
  const date = toDate(value);
  const diff = daysAgo(date);
  if (diff < 2) return dayLabel(date);
  if (diff < 7) return "Previous 7 days";
  if (diff < 30) return "Previous 30 days";
  return monthFormat.format(date);
}

function shortWhen(value) {
  const date = toDate(value);
  return daysAgo(date) <= 0 ? timeFormat.format(date) : dayLabel(date);
}

function createTimeElement(value) {
  const time = document.createElement("time");
  time.className = "message-time";
  setTimeText(time, value);
  return time;
}

function setTimeText(time, value) {
  const date = toDate(value);
  time.dateTime = date.toISOString();
  time.title = date.toLocaleString("en");
  time.textContent = timeFormat.format(date);
}

function setMessageTime(messageEl, value) {
  const time = messageEl.querySelector(".message-time");
  if (time) setTimeText(time, value);
}

function maybeAppendDaySeparator(value) {
  const date = toDate(value);
  const key = date.toDateString();
  if (key === lastRenderedDay) return;
  lastRenderedDay = key;
  const separator = document.createElement("div");
  separator.className = "day-separator";
  separator.setAttribute("role", "separator");
  const label = document.createElement("span");
  label.textContent = dayLabel(date);
  separator.append(label);
  messagesEl.append(separator);
}

// Same normalization as the backend search
const ARABIC_DIACRITICS = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]/g;
const ARABIC_LETTER_MAP = {
  "\u0623": "\u0627",
  "\u0625": "\u0627",
  "\u0622": "\u0627",
  "\u0671": "\u0627",
  "\u0629": "\u0647",
  "\u0649": "\u064A",
};

function normalizeChar(char) {
  let out = char.normalize("NFKC").toLowerCase().replace(ARABIC_DIACRITICS, "");
  out = out.replace(/\s/g, " ");
  let mapped = "";
  for (const c of out) mapped += ARABIC_LETTER_MAP[c] || c;
  return mapped;
}

function normalizeWithMap(text) {
  let out = "";
  const map = [];
  for (let i = 0; i < text.length; i++) {
    const normalized = normalizeChar(text[i]);
    for (let j = 0; j < normalized.length; j++) {
      out += normalized[j];
      map.push(i);
    }
  }
  return { out, map };
}

function normalizeQuery(query) {
  return normalizeWithMap(query.trim().replace(/\s+/g, " ")).out;
}

function findRanges(text, normalizedQuery) {
  const ranges = [];
  if (!normalizedQuery) return ranges;
  const { out, map } = normalizeWithMap(text);
  let from = 0;
  let pos;
  while ((pos = out.indexOf(normalizedQuery, from)) !== -1) {
    ranges.push([map[pos], map[pos + normalizedQuery.length - 1] + 1]);
    from = pos + normalizedQuery.length;
  }
  return ranges;
}

function setHighlightedText(element, text, query) {
  element.replaceChildren();
  const ranges = findRanges(text, normalizeQuery(query || ""));
  let last = 0;
  for (const [start, end] of ranges) {
    if (start > last) element.append(text.slice(last, start));
    const mark = document.createElement("mark");
    mark.textContent = text.slice(start, end);
    element.append(mark);
    last = end;
  }
  if (last < text.length) element.append(text.slice(last));
}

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

function authHeaders(extra = {}) {
  const headers = { ...extra };
  if (authToken) headers.Authorization = `Bearer ${authToken}`;
  return headers;
}

async function apiRequest(path, options = {}) {
  const { skipAuthRedirect = false, ...fetchOptions } = options;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...fetchOptions,
    headers: authHeaders({
      "Content-Type": "application/json",
      ...(fetchOptions.headers || {}),
    }),
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail = data.detail;
    const message =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? "Please check the form and try again."
          : detail?.message || data.message || "API request failed.";
    if (response.status === 401 && !skipAuthRedirect) {
      handleUnauthorized(message);
    }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }

  return data;
}

function createAssistantMessageElement(initialText = "", meta = {}) {
  const answer = document.createElement("div");
  answer.className = "message assistant";
  if (meta.id) answer.dataset.messageId = meta.id;

  const author = document.createElement("b");
  author.textContent = "AI Scholar";

  const content = document.createElement("div");
  content.className = "message-content";
  if (initialText) {
    content.innerHTML = renderMarkdown(initialText);
  }

  const footer = document.createElement("div");
  footer.className = "message-meta";
  footer.append(createTimeElement(meta.createdAt));

  answer.append(author, content, footer);
  if (meta.sources?.length) {
    setAssistantSources(answer, meta.sources, meta.routeOutcome);
  }
  return { answer, content };
}

function createUserMessageElement(text, meta = {}) {
  const message = document.createElement("p");
  message.className = "message user";
  if (meta.id) message.dataset.messageId = meta.id;
  const body = document.createElement("span");
  body.className = "message-text";
  body.textContent = text;
  message.append(body, createTimeElement(meta.createdAt));
  return message;
}

function setAssistantSources(answerEl, sourcesList, routeOutcome) {
  if (!Array.isArray(sourcesList) || !sourcesList.length) return;
  messageSources.set(answerEl, { sources: sourcesList, routeOutcome });

  const footer = answerEl.querySelector(".message-meta");
  let button = footer.querySelector(".message-sources-btn");
  if (!button) {
    button = document.createElement("button");
    button.type = "button";
    button.className = "message-sources-btn";
    button.addEventListener("click", () => {
      renderSourcesPanel(sourcesList, routeOutcome);
      openSources(button);
    });
    footer.append(button);
  }
  const label = routeOutcome === "web_search" ? "web source" : "source";
  button.textContent = `▤ ${sourcesList.length} ${label}${sourcesList.length === 1 ? "" : "s"}`;
  linkCitations(answerEl.querySelector(".message-content"), sourcesList.length);
}

function linkCitations(contentEl, count) {
  if (!contentEl || !count) return;
  const walker = document.createTreeWalker(contentEl, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) =>
      node.parentElement.closest("code, pre, a, button")
        ? NodeFilter.FILTER_REJECT
        : NodeFilter.FILTER_ACCEPT,
  });
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);

  for (const node of nodes) {
    const text = node.nodeValue;
    const pattern = /\[(\d{1,2})\]/g;
    if (!pattern.test(text)) continue;
    pattern.lastIndex = 0;
    const fragment = document.createDocumentFragment();
    let last = 0;
    let match;
    while ((match = pattern.exec(text))) {
      const number = Number(match[1]);
      if (number < 1 || number > count) continue;
      if (match.index > last) fragment.append(text.slice(last, match.index));
      const citation = document.createElement("button");
      citation.type = "button";
      citation.className = "citation inline-citation";
      citation.dataset.source = String(number);
      citation.setAttribute("aria-label", `Show source ${number}`);
      citation.textContent = String(number);
      fragment.append(citation);
      last = match.index + match[0].length;
    }
    if (last === 0) continue;
    if (last < text.length) fragment.append(text.slice(last));
    node.replaceWith(fragment);
  }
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

function buildChatItem(conversation, query = "") {
  const item = document.createElement("div");
  item.className = "chat-item";
  item.dataset.conversationId = conversation.id;
  if (conversation.id === currentConversationId) {
    item.classList.add("active");
  }

  const mainBtn = document.createElement("button");
  mainBtn.type = "button";
  mainBtn.className = "chat-item-main";
  const updated = toDate(conversation.updated_at);
  mainBtn.title = conversation.title || "New Chat";

  const title = document.createElement("span");
  title.className = "chat-item-title";
  setHighlightedText(title, conversation.title || "New Chat", query);

  const when = document.createElement("small");
  when.className = "chat-item-date";
  when.textContent = shortWhen(updated);

  mainBtn.append(title, when);
  mainBtn.addEventListener("click", () => {
    openConversation(conversation.id, query ? { query } : {});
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
  return item;
}

function showChatListMessage(text) {
  chatList.replaceChildren();
  const message = document.createElement("p");
  message.className = "chat-empty";
  message.textContent = text;
  chatList.append(message);
}

function renderConversationList(conversations) {
  chatHistoryTitle.textContent = "Your chats";
  if (!conversations.length) {
    showChatListMessage("No conversations yet");
    return;
  }

  const fragment = document.createDocumentFragment();
  let currentGroup = null;
  for (const conversation of conversations) {
    const group = dateGroupLabel(conversation.updated_at);
    if (group !== currentGroup) {
      currentGroup = group;
      const label = document.createElement("h4");
      label.className = "chat-group-label";
      label.textContent = group;
      fragment.append(label);
    }
    fragment.append(buildChatItem(conversation));
  }
  chatList.replaceChildren(fragment);
}

async function loadConversations() {
  if (!authToken) return;
  try {
    conversationsCache = await apiRequest("/api/chats");
    if (searchQuery) {
      await runChatSearch(searchQuery);
    } else {
      renderConversationList(conversationsCache);
    }
  } catch (error) {
    if (error.status === 401) return;
    console.error("Could not load conversations:", error);
    showChatListMessage("Backend offline");
  }
}

function scheduleChatSearch() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    searchQuery = chatSearchInput.value.trim();
    if (!searchQuery) {
      searchRequestId++;
      renderConversationList(conversationsCache);
      return;
    }
    runChatSearch(searchQuery);
  }, 250);
}

async function runChatSearch(query) {
  const requestId = ++searchRequestId;
  chatHistoryTitle.textContent = "Searching…";
  try {
    const data = await apiRequest(
      `/api/chats/search?q=${encodeURIComponent(query)}&limit=50`
    );
    if (requestId !== searchRequestId) return;
    renderSearchResults(data.results || [], query);
  } catch (error) {
    if (requestId !== searchRequestId || error.status === 401) return;
    console.error("Search failed:", error);
    chatHistoryTitle.textContent = "Search";
    showChatListMessage("Search is unavailable right now");
  }
}

function renderSearchResults(results, query) {
  const count = results.length;
  chatHistoryTitle.textContent = count
    ? `${count} chat${count === 1 ? "" : "s"} found`
    : "Search";
  if (!count) {
    showChatListMessage(`No chats match "${query}"`);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const result of results) {
    const wrapper = document.createElement("div");
    wrapper.className = "chat-result";
    wrapper.append(buildChatItem(result, query));

    for (const match of result.matches || []) {
      const snippetBtn = document.createElement("button");
      snippetBtn.type = "button";
      snippetBtn.className = "search-snippet";

      const meta = document.createElement("small");
      meta.textContent = `${match.role === "user" ? "You" : "AI Scholar"} · ${shortWhen(match.created_at)}`;
      const text = document.createElement("span");
      setHighlightedText(text, match.snippet, query);

      snippetBtn.append(meta, text);
      snippetBtn.addEventListener("click", () => {
        openConversation(result.id, { messageId: match.message_id, query });
      });
      wrapper.append(snippetBtn);
    }

    fragment.append(wrapper);
  }
  chatList.replaceChildren(fragment);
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
  lastRenderedDay = null;
  clearFindMarks();
  updateFindCount();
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

async function openConversation(conversationId, options = {}) {
  try {
    const conversation = await apiRequest(`/api/chats/${conversationId}`);
    saveActiveConversationId(conversation.id);
    highlightActiveConversation();

    messagesEl.replaceChildren();
    lastRenderedDay = null;
    findHits = [];
    findIndex = -1;
    const ongoing = activeStreams.get(conversationId);
    welcome.hidden = conversation.messages.length > 0 || Boolean(ongoing);

    for (const message of conversation.messages) {
      maybeAppendDaySeparator(message.created_at);
      const meta = {
        id: message.id,
        createdAt: message.created_at,
        sources: message.sources,
        routeOutcome: message.route_outcome,
      };
      if (message.role === "user") {
        messagesEl.append(createUserMessageElement(message.content, meta));
      } else {
        const { answer } = createAssistantMessageElement(message.content, meta);
        messagesEl.append(answer);
      }
    }

    if (ongoing) {
      if (!ongoing.userSaved) {
        maybeAppendDaySeparator(new Date());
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

    const target = options.messageId
      ? messagesEl.querySelector(`[data-message-id="${CSS.escape(options.messageId)}"]`)
      : null;

    if (options.query) {
      openFind(options.query, { focus: false, preferEl: target });
    } else if (!findBar.hidden && findInput.value.trim()) {
      runFind(findInput.value);
    }

    if (target) {
      target.classList.remove("flash");
      void target.offsetWidth;
      target.classList.add("flash");
      if (!options.query || !findHits.length) {
        target.scrollIntoView({ block: "center" });
      }
    } else if (!options.query || !findHits.length) {
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }
  } catch (error) {
    if (error.status === 401) return;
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
  maybeAppendDaySeparator(new Date());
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
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ content: question }),
        signal: controller.signal,
      }
    );

    if (!response.ok || !response.body) {
      const errData = await response.json().catch(() => ({}));
      const detail =
        typeof errData.detail === "string"
          ? errData.detail
          : "Could not reach the chat service.";
      if (response.status === 401) {
        handleUnauthorized(detail);
      }
      throw new Error(detail);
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
        if (payload.id) userMessageEl.dataset.messageId = payload.id;
        setMessageTime(userMessageEl, payload.created_at);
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
        if (payload.assistant_message?.id) {
          answer.dataset.messageId = payload.assistant_message.id;
          setMessageTime(answer, payload.assistant_message.created_at);
        }
        if (Array.isArray(payload.sources) && payload.sources.length) {
          setAssistantSources(answer, payload.sources, payload.route_outcome);
          renderSourcesPanel(payload.sources, payload.route_outcome);
        }
        if (!findBar.hidden && findInput.value.trim()) {
          runFind(findInput.value, { keepPosition: true });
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

// Find in chat
function clearFindMarks() {
  for (const mark of messagesEl.querySelectorAll("mark.find-hit")) {
    const parent = mark.parentNode;
    if (!parent) continue;
    parent.replaceChild(document.createTextNode(mark.textContent), mark);
    parent.normalize();
  }
  findHits = [];
  findIndex = -1;
}

function updateFindCount() {
  if (!findInput.value.trim()) {
    findCount.textContent = "";
  } else if (!findHits.length) {
    findCount.textContent = "No matches";
  } else {
    findCount.textContent = `${findIndex + 1} of ${findHits.length}`;
  }
}

function searchableTextNodes() {
  const walker = document.createTreeWalker(messagesEl, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => {
      const parent = node.parentElement;
      if (!parent || !parent.closest(".message-text, .message-content")) {
        return NodeFilter.FILTER_REJECT;
      }
      if (parent.closest(".typing-indicator, button")) {
        return NodeFilter.FILTER_REJECT;
      }
      return NodeFilter.FILTER_ACCEPT;
    },
  });
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  return nodes;
}

function runFind(query, { preferEl = null, keepPosition = false } = {}) {
  const previousIndex = findIndex;
  clearFindMarks();
  const normalizedQuery = normalizeQuery(query || "");
  if (!normalizedQuery) {
    updateFindCount();
    return;
  }

  for (const node of searchableTextNodes()) {
    const ranges = findRanges(node.nodeValue, normalizedQuery);
    if (!ranges.length) continue;
    const marks = [];
    let rest = node;
    let offset = 0;
    for (const [start, end] of ranges) {
      const matchNode = rest.splitText(start - offset);
      rest = matchNode.splitText(end - start);
      offset = end;
      const mark = document.createElement("mark");
      mark.className = "find-hit";
      matchNode.replaceWith(mark);
      mark.append(matchNode);
      marks.push(mark);
    }
    findHits.push(...marks);
  }

  if (!findHits.length) {
    updateFindCount();
    return;
  }
  let start = 0;
  if (preferEl) {
    const inside = findHits.findIndex((mark) => preferEl.contains(mark));
    if (inside >= 0) start = inside;
  } else if (keepPosition && previousIndex >= 0) {
    start = Math.min(previousIndex, findHits.length - 1);
  }
  goToFindHit(start, !keepPosition);
}

function goToFindHit(index, scroll = true) {
  if (!findHits.length) {
    updateFindCount();
    return;
  }
  findIndex = (index + findHits.length) % findHits.length;
  findHits.forEach((mark, i) => mark.classList.toggle("current", i === findIndex));
  if (scroll) findHits[findIndex].scrollIntoView({ block: "center" });
  updateFindCount();
}

function openFind(prefill = null, { focus = true, preferEl = null } = {}) {
  findBar.hidden = false;
  findToggle.setAttribute("aria-expanded", "true");
  if (prefill !== null) findInput.value = prefill;
  runFind(findInput.value, { preferEl });
  if (focus) {
    findInput.focus();
    findInput.select();
  }
}

function closeFind(restoreFocus = true) {
  clearTimeout(findTimer);
  findBar.hidden = true;
  findToggle.setAttribute("aria-expanded", "false");
  findInput.value = "";
  clearFindMarks();
  updateFindCount();
  if (restoreFocus) findToggle.focus();
}

// Accounts
function setAuthMode(mode) {
  authMode = mode;
  const isRegister = mode === "register";
  get("auth-title").textContent = isRegister ? "Create your account" : "Welcome back";
  get("auth-subtitle").textContent = isRegister
    ? "Your chats are saved to your account and only you can see them."
    : "Log in to see your research chats.";
  authSubmit.textContent = isRegister ? "Create account" : "Log in";
  get("auth-switch-text").textContent = isRegister
    ? "Already have an account?"
    : "New to AI Scholar?";
  authSwitch.textContent = isRegister ? "Log in" : "Create an account";
  get("auth-hint").hidden = !isRegister;
  authPassword.autocomplete = isRegister ? "new-password" : "current-password";
  showAuthError("");
}

function showAuthError(message) {
  authError.textContent = message || "";
  authError.hidden = !message;
}

function setAppInert(inert) {
  sidebar.inert = inert;
  mainEl.inert = inert;
  sources.inert = inert;
}

function showAuthScreen(message = "") {
  if (!sources.hidden) closeSources(false);
  authScreen.hidden = false;
  setAppInert(true);
  showAuthError(message);
  (authUsername.value ? authPassword : authUsername).focus();
}

function hideAuthScreen() {
  authScreen.hidden = true;
  setAppInert(false);
  showAuthError("");
}

function renderUserBox() {
  const name = currentUser?.username || "";
  get("user-name").textContent = name;
  get("user-name").title = currentUser?.is_admin ? `${name} (admin)` : name;
  get("user-avatar").textContent = name.slice(0, 1).toUpperCase();
}

function setSession(token, user) {
  authToken = token;
  currentUser = user;
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
  renderUserBox();
}

function clearSession() {
  authToken = null;
  currentUser = null;
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

function logout(message = "") {
  for (const stream of activeStreams.values()) stream.controller.abort();
  activeStreams.clear();
  clearSession();
  closeFind(false);
  clearTimeout(searchTimer);
  searchRequestId++;
  chatSearchInput.value = "";
  searchQuery = "";
  conversationsCache = [];
  chatList.replaceChildren();
  resetToNewChat();
  authPassword.value = "";
  showAuthScreen(message);
}

function handleUnauthorized(message) {
  if (!authToken) return;
  logout(message || "Please log in again.");
}

async function handleAuthSubmit(event) {
  event.preventDefault();
  const username = authUsername.value.trim();
  const password = authPassword.value;
  if (!username || !password) {
    showAuthError("Please enter your username and password.");
    return;
  }

  authSubmit.disabled = true;
  showAuthError("");
  try {
    const data = await apiRequest(`/api/auth/${authMode === "register" ? "register" : "login"}`, {
      method: "POST",
      body: JSON.stringify({ username, password }),
      skipAuthRedirect: true,
    });
    setSession(data.access_token, data.user);
    authPassword.value = "";
    hideAuthScreen();
    await startApp();
  } catch (error) {
    showAuthError(
      error.message === "Failed to fetch"
        ? "Cannot reach the server. Make sure the backend is running."
        : error.message
    );
  } finally {
    authSubmit.disabled = false;
  }
}

async function startApp() {
  renderUserBox();
  await loadConversations();
  const savedId = getSavedConversationId();
  if (savedId) {
    await openConversation(savedId);
  } else {
    resetToNewChat();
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
  if (citation) {
    const answerEl = citation.closest(".message.assistant");
    const saved = answerEl ? messageSources.get(answerEl) : null;
    if (saved) renderSourcesPanel(saved.sources, saved.routeOutcome);
    openSources(citation, citation.dataset.source);
  }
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

authForm.addEventListener("submit", handleAuthSubmit);
authSwitch.addEventListener("click", () => {
  setAuthMode(authMode === "login" ? "register" : "login");
  authUsername.focus();
});
get("logout-btn").addEventListener("click", () => logout());

chatSearchInput.addEventListener("input", scheduleChatSearch);
chatSearchInput.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && chatSearchInput.value) {
    event.stopPropagation();
    chatSearchInput.value = "";
    scheduleChatSearch();
  }
});

findToggle.addEventListener("click", () => {
  if (findBar.hidden) openFind();
  else closeFind();
});
findInput.addEventListener("input", () => {
  clearTimeout(findTimer);
  findTimer = setTimeout(() => runFind(findInput.value), 150);
});
findInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    clearTimeout(findTimer);
    if (normalizeQuery(findInput.value) && !findHits.length) {
      runFind(findInput.value);
    } else {
      goToFindHit(findIndex + (event.shiftKey ? -1 : 1));
    }
  } else if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    closeFind();
  }
});
get("find-next").addEventListener("click", () => goToFindHit(findIndex + 1));
get("find-prev").addEventListener("click", () => goToFindHit(findIndex - 1));
get("find-close").addEventListener("click", () => closeFind());

// Initialize app
(async function init() {
  setAuthMode("login");
  if (!authToken) {
    showAuthScreen();
    return;
  }
  renderUserBox();
  try {
    const me = await apiRequest("/api/auth/me");
    setSession(authToken, me);
  } catch (error) {
    if (error.status === 401 || !authToken) return;
  }
  hideAuthScreen();
  await startApp();
})();
