const get = (id) => document.getElementById(id);
const chat = get("chat");
const report = get("report");
const prompt = get("prompt");
const messages = get("messages");
const welcome = get("welcome");
const sidebar = get("sidebar");
const navToggle = get("nav-toggle");
const sourceToggle = get("sources-toggle");
const sources = get("sources");
const tabs = document.querySelectorAll("[data-view]");
let sourceTrigger = sourceToggle;
const sendButton = get("composer").querySelector("[type=submit]");
let pending = null;
let history = [];
let summary = "";
const samples = [...sources.querySelectorAll("article")];
let selected = references("", []);
let showing = selected;

renderSources(selected);

function setNavigation(open) {
  sidebar.classList.toggle("open", open);
  navToggle.setAttribute("aria-expanded", String(open));
}

function showView(view) {
  const isChat = view === "chat";
  renderSources(isChat ? selected : null);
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
  if (trigger === sourceToggle && !chat.hidden && showing !== selected) renderSources(selected);
  if (!number) sources.scrollTop = 0;
  sourceTrigger = trigger;
  sources.hidden = false;
  sourceToggle.setAttribute("aria-expanded", "true");
  (number ? get("source-" + number) : sources).focus();
}

function closeSources(restoreFocus = true) {
  sources.hidden = true;
  sourceToggle.setAttribute("aria-expanded", "false");
  if (restoreFocus) sourceTrigger.focus();
}

async function readAnswer(body, onProgress) {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("Incomplete answer");
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "done" || event.type === "error") return event;
        if (!["status", "delta"].includes(event.type) || typeof event.text !== "string") {
          throw new Error("Unexpected response");
        }
        onProgress(event);
      }
    }
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

// Buffer ambiguous endings only in the preview. The original stream stays intact.
async function ask(question) {
  if (pending) return;

  welcome.hidden = true;
  const message = document.createElement("p");
  message.className = "message user";
  message.textContent = question;

  const answer = document.createElement("div");
  answer.className = "message assistant";
  const author = document.createElement("b");
  author.textContent = "AI Scholar";
  const responseText = document.createElement("div");
  responseText.className = "passage";
  responseText.dir = "auto";
  const status = document.createElement("small");
  status.setAttribute("role", "status");
  status.textContent = "Sending your question…";
  answer.append(author, status, responseText);
  messages.append(message, answer);
  prompt.value = "";

  const scroll = get("chat-scroll");
  scroll.scrollTop = scroll.scrollHeight;
  const request = new AbortController();
  pending = request;
  sendButton.disabled = true;
  let failure = "I couldn’t finish the answer. Please try again.";
  let follow = true;
  function updateFollow() {
    follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 60;
  }
  scroll.addEventListener("scroll", updateFollow);
  let frame = 0;
  let raw = "";
  let papers = [];
  const previous = selected;
  let group = references("", []);
  function updateGroup(next) {
    const replacePanel = showing === group || sourceTrigger === sourceToggle || sources.hidden;
    group = selected = next;
    if (!chat.hidden && replacePanel) renderSources(group);
  }
  updateGroup(group);
  function sourceButton(label, number) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => {
      renderSources(group);
      openSources(button, number);
    });
    return button;
  }
  function paint(text, complete = false) {
    const nextGroup = references(text, papers, complete);
    if (complete || nextGroup.items.length !== group.items.length ||
        nextGroup.items.some((item, i) => item !== group.items[i])) updateGroup(nextGroup);
    const next = document.createElement("div");
    formatPassage(next, text, original => {
      const n = nextGroup.display.get(original);
      if (!n) return null;
      const button = sourceButton(String(n), n);
      button.className = "inline-ref";
      button.setAttribute("aria-label", "Show source " + n);
      button.setAttribute("aria-controls", "sources");
      return button;
    });
    syncPassage(responseText, next);
    if (follow && !chat.hidden) scroll.scrollTop = scroll.scrollHeight;
  }
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, summary }),
      signal: request.signal,
    });
    if (!response.ok) {
      if (response.status === 413) failure = "This conversation is too long. Please start a new chat.";
      else if (response.status === 400) failure = "Please start a new chat and ask again.";
      throw new Error();
    }
    const data = await readAnswer(response.body, event => {
      if (request.signal.aborted) return;
      if (event.type === "status") {
        status.textContent = event.text;
        if (Array.isArray(event.sources)) papers = event.sources;
      } else {
        raw += event.text;
        if (!frame) frame = requestAnimationFrame(() => {
          frame = 0;
          if (!request.signal.aborted) paint(previewText(raw));
        });
      }
    });
    if (request.signal.aborted) return;
    if (data.type === "error") {
      failure = data.text || failure;
      throw new Error();
    }
    if (!data.answer || !Array.isArray(data.sources) || !Array.isArray(data.recent)) throw new Error();
    data.answer = readable(data.answer);
    papers = data.sources;
    paint(data.answer, true);
    summary = data.summary;
    history = [...data.recent, { question, answer: data.answer }];
    if (group.label) {
      const view = sourceButton(group.label);
      view.className = "view-papers";
      answer.append(view);
    }
  } catch {
    if (!request.signal.aborted) {
      updateGroup(previous);
      responseText.textContent = failure;
      if (!prompt.value) prompt.value = question;
    }
  } finally {
    cancelAnimationFrame(frame);
    status.remove();
    scroll.removeEventListener("scroll", updateFollow);
    if (pending === request) {
      pending = null;
      sendButton.disabled = false;
    }
    if (answer.isConnected && follow) scroll.scrollTop = scroll.scrollHeight;
  }
}

for (const tab of tabs) tab.addEventListener("click", () => showView(tab.dataset.view));
for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    ask(button.dataset.prompt);
    prompt.focus();
  });
}

document.querySelector(".new-chat").addEventListener("click", () => {
  pending?.abort();
  selected = references("", []);
  history = [];
  summary = "";
  pending = null;
  sendButton.disabled = false;
  showView("chat");
  messages.replaceChildren();
  welcome.hidden = false;
  prompt.value = "";
  prompt.focus();
});

get("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = prompt.value.trim();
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
  if (sidebar.classList.contains("open") && !sidebar.contains(event.target) && !navToggle.contains(event.target)) {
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
