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

function references(text, papers, complete = false) {
  const numbers = new Set(Array.from(text.matchAll(/\[(\d+)\]/g), match => Number(match[1])));
  const evidence = new Map(papers.map(paper => [paper.number, paper]));
  const cited = Array.from(numbers, number => evidence.get(number)).filter(Boolean);
  const display = new Map(cited.map((paper, index) => [paper.number, index + 1]));
  const related = complete && !cited.length && papers.length > 0;
  return {
    items: related ? papers : cited,
    display,
    title: related ? "Related research" : "Sources",
    label: related ? "View related research" : cited.length ? "View sources (" + cited.length + ")" : "",
    related,
  };
}

function readable(text) {
  return String(text || "").replace(/\bopenalex:\s*W\d+(?:::c\d+)?|[^\s[\]()]*::c\d+\b/gi, "");
}

// Only construct known elements. Both model output and paper text are untrusted.
function formatPassage(root, text, cite) {
  root.classList.add("passage");
  function add(parent, tag) {
    const node = document.createElement(tag);
    parent.append(node);
    return node;
  }
  function inline(parent, value, emphasis = true) {
    const pattern = emphasis
      ? /(\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|\[\d+\])/g
      : /(\[\d+\])/g;
    for (const part of value.split(pattern)) {
      if (!part) continue;
      if (emphasis && (part.startsWith("**") || part.startsWith("__")) && part.length > 4 &&
          part.endsWith(part.slice(0, 2))) {
        inline(add(parent, "strong"), part.slice(2, -2), false);
      } else if (emphasis && /^\*[^*]+\*$/.test(part)) {
        inline(add(parent, "em"), part.slice(1, -1), false);
      } else {
        const ref = cite && /^\[\d+\]$/.test(part) && cite(Number(part.slice(1, -1)));
        parent.append(ref || part);
      }
    }
  }
  // PDF extraction can collapse the two outer pipes of adjacent rows onto one line.
  const lines = text.split(/\r?\n/).flatMap(line => {
    if (!/\|\s*:?-{3,}:?\s*\|/.test(line) || !/\|\s*\|/.test(line)) return [line];
    const start = line.indexOf("|");
    const end = line.lastIndexOf("|") + 1;
    const rows = line.slice(start, end).replace(/\|[ \t]*\|/g, "|\n|").split("\n");
    if (!cells(rows[1]).every(s => /^:?-{3,}:?$/.test(s))) return [line];
    return [line.slice(0, start), ...rows, line.slice(end)].filter(Boolean);
  }).map(line => line.trim());
  function cells(line) {
    return line?.includes("|") ? line.replace(/^\||\|$/g, "").split("|").map(s => s.trim()) : [];
  }
  let list, paragraph;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const divider = cells(lines[i + 1]);
    const firstPipe = line.indexOf("|");
    const prefix = firstPipe > 0 && line.endsWith("|") &&
      cells(line).length === divider.length + 1 ? line.slice(0, firstPipe).trim() : "";
    const headers = cells(prefix ? line.slice(firstPipe) : line);
    if (headers.length > 1 && headers.length === divider.length &&
        divider.every(s => /^:?-{3,}:?$/.test(s))) {
      for (let j = i + 2; j < lines.length && lines[j].startsWith("|"); j++) {
        const row = lines[j];
        const lastPipe = row.lastIndexOf("|");
        if (row.endsWith("|") || cells(row).length !== headers.length + 1) continue;
        lines.splice(j, 1, row.slice(0, lastPipe + 1), row.slice(lastPipe + 1).trim());
        break;
      }
    }
    if (headers.length > 1 && headers.length === divider.length &&
        divider.every(s => /^:?-{3,}:?$/.test(s)) && cells(lines[i + 2]).length === headers.length) {
      if (prefix) inline(add(root, "p"), prefix);
      const wrap = add(root, "div");
      wrap.className = "paper-table";
      wrap.tabIndex = 0;
      wrap.setAttribute("role", "region");
      wrap.setAttribute("aria-label", "Table from research");
      const table = add(wrap, "table");
      const head = add(add(table, "thead"), "tr");
      for (const label of headers) {
        const th = add(head, "th");
        th.scope = "col";
        inline(th, label);
      }
      const body = add(table, "tbody");
      i++;
      while (cells(lines[i + 1]).length === headers.length) {
        const tr = add(body, "tr");
        cells(lines[++i]).forEach((value, j) => {
          const cell = add(tr, j ? "td" : "th");
          if (!j) cell.scope = "row";
          if (/^[+-]?\d[\d.,]*%?$/.test(value)) cell.className = "measurement";
          inline(cell, value);
        });
      }
      list = paragraph = null;
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)/);
    const bullet = line.match(/^(?:[-*•+] |(\d+)[.)]\s+)(.+)/);
    if (bullet) {
      const tag = bullet[1] ? "ol" : "ul";
      if (list?.localName !== tag) {
        list = add(root, tag);
        if (bullet[1]) list.start = Number(bullet[1]);
      }
      inline(add(list, "li"), bullet[2]);
      paragraph = null;
    } else {
      list = null;
      if (!line || heading) {
        paragraph = null;
        if (heading) inline(add(root, heading[1].length === 1 ? "h3" : "h4"), heading[2]);
      } else {
        if (paragraph) add(paragraph, "br");
        else paragraph = add(root, "p");
        inline(paragraph, line);
      }
    }
  }
}

function renderSources(group) {
  showing = group;
  sources.querySelectorAll("article").forEach(el => el.remove());
  get("sources-title").textContent = group ? group.title : "Sample sources";
  if (!group) return sources.append(...samples);
  const items = group.items;
  if (!items.length) {
    const empty = document.createElement("article");
    empty.textContent = "No sources cited yet.";
    sources.append(empty);
  }
  for (const item of items) {
    const card = document.createElement("article");
    card.tabIndex = -1;
    const number = group.display.get(item.number);
    if (number) card.id = "source-" + number;
    card.style.overflowWrap = "anywhere";
    const title = document.createElement("h3");
    const badge = document.createElement("span");
    badge.className = "paper-number";
    badge.textContent = number || "";
    if (!group.related) title.append(badge);
    title.append(readable(item.title).trim() || "Untitled paper");
    const meta = document.createElement("small");
    const start = item.page_start || item.page;
    const pages = start && ("p. " + start + (item.page_end && item.page_end !== start ? "-" + item.page_end : ""));
    meta.textContent = [item.publication_year, pages, item.section].map(readable).filter(Boolean).join(" · ");
    const quote = document.createElement("div");
    quote.dir = "auto";
    formatPassage(quote, readable(item.text));
    card.append(title, meta, quote);
    const url = item.source_url || (item.doi && "https://doi.org/" + item.doi);
    if (/^https?:\/\//i.test(url)) {
      const link = document.createElement("a");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Open paper";
      link.className = "paper-link";
      card.append(link);
    }
    sources.append(card);
  }
}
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
function previewText(raw) {
  const lines = raw.split(/\r?\n/);
  const tail = lines.pop();
  const previous = lines.at(-1)?.trim() || "";
  if (tail.trimStart().startsWith("|")) {
    const rows = previous.startsWith("|") ? [tail] : tail.split(/(?<=\|)[ \t]*(?=\|)/);
    const last = rows.at(-1).trim();
    const expected = previous.startsWith("|") ? previous : rows[0];
    if (!last.endsWith("|") || last === "|" ||
        last.split("|").length !== expected.split("|").length) rows.pop();
    lines.push(...rows);
  } else if (!tail.includes("|") && (!previous.includes("|") ||
             (previous.startsWith("|") && !/^[\s:|-]+$/.test(previous)))) {
    let line = tail.replace(/\[\d*$/, "").replace(/(?:^|\s)\S*(?:openalex:|::c)\S*$/i, "");
    const markerPrefix = line.match(/^\s*(?:#{1,6}|[-+*•]|\d+[.)])\s+/)?.[0] || "";
    line = line.slice(markerPrefix.length);
    if (line.endsWith("*") && !line.endsWith("**") && line.split("**").length % 2 === 0) line = line.slice(0,-1);
    for (const marker of ["**", "__", "*"]) {
      const count = line.split(marker).length - 1;
      if (count % 2 && !line.endsWith(marker)) line += marker;
      else if (count % 2) line = line.slice(0, -marker.length);
    }
    if (line && !/^\s*(?:#{1,6}|[-+*•]|\d+[.)])\s*$/.test(line)) lines.push(markerPrefix + line);
  }
  // Wait for the first complete row before showing a table.
  while (lines.length && !lines.at(-1).trim()) lines.pop();
  if (/^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines.at(-1)) && lines.at(-2)?.includes("|")) {
    lines.splice(-2);
  } else if (lines.at(-1)?.includes("|") &&
             !lines.at(-2)?.includes("|")) lines.pop();
  return readable(lines.join("\n"));
}

// Retain existing table scrollers, focused citations and unchanged paragraphs.
function syncPassage(target, next) {
  const incoming = Array.from(next.childNodes);
  incoming.forEach((node, index) => {
    const old = target.childNodes[index];
    if (!old) target.append(node);
    else if (old.isEqualNode(node)) return;
    else if (old.nodeType === 3 && node.nodeType === 3) old.data = node.data;
    else if (old.nodeType === 1 && node.nodeType === 1 && old.localName !== "button" &&
             old.cloneNode(false).isEqualNode(node.cloneNode(false))) syncPassage(old, node);
    else old.replaceWith(node);
  });
  while (target.childNodes.length > incoming.length) target.lastChild.remove();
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
