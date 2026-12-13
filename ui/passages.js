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
      link.textContent = item.type === "web" ? "Open website" : "Open paper";
      link.className = "paper-link";
      card.append(link);
    }
    sources.append(card);
  }
}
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
