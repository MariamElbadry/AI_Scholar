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

function ask(question) {
  welcome.hidden = true;
  const message = document.createElement("p");
  message.className = "message user";
  message.textContent = question;

  const answer = document.createElement("div");
  answer.className = "message assistant";
  const author = document.createElement("b");
  author.textContent = "AI Scholar";
  answer.append(author);

  const methods = /\b(methods?|design|measure)\b/i.test(question);
  const gaps = /\b(gaps?|future|limitations?)\b/i.test(question);
  const text = methods
    ? "The sample studies primarily used short-term outcome measures and recruited students from a single institution."
    : gaps
      ? "The main gaps are limited follow-up and single-site recruitment. A study across multiple institutions could test whether the gains persist."
      : "The sample evidence describes short-term learning gains, with limited evidence about longer-term outcomes.";
  const citation = document.createElement("button");
  citation.className = "citation";
  citation.type = "button";
  citation.dataset.source = gaps ? "2" : "1";
  citation.textContent = citation.dataset.source;
  citation.setAttribute("aria-label", "Show source " + citation.dataset.source);
  answer.append(text, " ", citation);
  messages.append(message, answer);
  prompt.value = "";
  const scroll = get("chat-scroll");
  scroll.scrollTop = scroll.scrollHeight;
}

for (const tab of tabs) tab.addEventListener("click", () => showView(tab.dataset.view));
for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    ask(button.dataset.prompt);
    prompt.focus();
  });
}

document.querySelector(".new-chat").addEventListener("click", () => {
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
