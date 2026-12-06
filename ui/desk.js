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

function closeSources(restoreFocus = true) {
  sources.hidden = true;
  sourceToggle.setAttribute("aria-expanded", "false");
  if (restoreFocus) sourceTrigger.focus();
}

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
  responseText.style.whiteSpace = "pre-wrap";
  responseText.textContent = "Waiting for Qwen…";
  answer.append(author, responseText);
  messages.append(message, answer);
  prompt.value = "";

  const scroll = get("chat-scroll");
  scroll.scrollTop = scroll.scrollHeight;
  const request = new AbortController();
  pending = request;
  sendButton.disabled = true;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, summary }),
      signal: request.signal,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The chat service is unavailable.");
    if (request.signal.aborted) return;
    summary = data.summary;
    history = [...data.recent, { question, answer: data.answer }];
    responseText.textContent = data.answer;
  } catch (error) {
    if (!request.signal.aborted) {
      responseText.textContent = error.message || "Could not reach the chat service.";
      if (!prompt.value) prompt.value = question;
    }
  } finally {
    if (pending === request) {
      pending = null;
      sendButton.disabled = false;
    }
    if (answer.isConnected) scroll.scrollTop = scroll.scrollHeight;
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
