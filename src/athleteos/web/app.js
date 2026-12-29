"use strict";

const $ = (sel) => document.querySelector(sel);
const messages = $("#messages");
const form = $("#ask");
const input = $("#q");
const send = $("#send");

// ---------------------------------------------------------------- safe rendering

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal markdown: headings, bullets, bold, inline code, paragraphs, citations.
// Input is HTML-escaped first, so model output can never inject markup.
function renderMarkdown(md, refs) {
  const inline = (t) => t
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>") // no single-* italics: cricket uses 400* for not-out
    .replace(/\[((?:cricketer|olympian):[a-z0-9-]+(?:,\s*(?:cricketer|olympian):[a-z0-9-]+)*|sql)\]/g, (_, ids) =>
      ids.split(",").map((id) => {
        id = id.trim();
        const ref = refs[id];
        if (!ref) return "";
        return `<span class="cite" title="${escapeHtml(ref.name)}">${ref.n}</span>`;
      }).join(""));

  const out = [];
  let list = null;
  for (const raw of escapeHtml(md).split(/\r?\n/)) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)$/);
    if (bullet) {
      if (!list) { list = []; }
      list.push(`<li>${inline(bullet[1])}</li>`);
      continue;
    }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (!line.trim()) continue;
    const h = line.match(/^(#{1,4})\s+(.*)$/);
    out.push(h ? `<h4>${inline(h[2])}</h4>` : `<p>${inline(line)}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("");
}

function fmtCost(usd) {
  if (!usd) return "$0";
  return usd < 0.01 ? `$${usd.toFixed(5)}` : `$${usd.toFixed(3)}`;
}

function scrollDown() { messages.scrollTop = messages.scrollHeight; }

// ---------------------------------------------------------------- messages

function addUser(text) {
  $("#empty")?.remove();
  const el = document.createElement("div");
  el.className = "msg user";
  el.textContent = text;
  messages.appendChild(el);
  scrollDown();
}

function addPending() {
  const el = document.createElement("article");
  el.className = "msg assistant typing";
  el.textContent = "Thinking — routing, querying, checking sources…";
  messages.appendChild(el);
  scrollDown();
  return el;
}

function renderAssistant(pending, data) {
  const node = $("#tpl-assistant").content.firstElementChild.cloneNode(true);
  // Number sources in citation order: inline markers [1] map to the source chips below.
  const refs = Object.fromEntries((data.citations || []).map((c, i) => [c.id, { n: i + 1, name: c.name }]));
  node.querySelector(".answer").innerHTML = renderMarkdown(data.answer || "", refs);

  const sources = node.querySelector(".sources");
  for (const [i, c] of (data.citations || []).entries()) {
    const s = document.createElement("span");
    s.className = "source";
    s.innerHTML = `<span class="num">${i + 1}</span><b>${escapeHtml(c.name)}</b> · ${escapeHtml(c.kind)}`;
    s.title = c.id;
    sources.appendChild(s);
  }

  const meta = node.querySelector(".meta");
  const route = data.route || "none";
  meta.innerHTML = [
    `<span class="badge ${escapeHtml(route)}">${escapeHtml(route)}</span>`,
    `<span>${(data.latency_s ?? 0).toFixed(2)} s</span>`,
    `<span>${data.tokens ?? 0} tokens</span>`,
    data.cost_usd > 0 ? `<span>${fmtCost(data.cost_usd)}</span>` : "", // unknown pricing (e.g. free tier) shows nothing
    data.grounded ? "<span>grounded ✓</span>" : "",
    data.cached ? "<span>cached</span>" : "",
  ].join("");

  const steps = node.querySelector(".steps");
  for (const st of data.steps || []) {
    const li = document.createElement("li");
    const extra = Object.entries(st)
      .filter(([k, v]) => !["step", "ms", "sql"].includes(k) && v !== null && v !== "" && v !== undefined)
      .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`).join(" · ");
    li.textContent = `${st.step} (${st.ms} ms)${extra ? " — " + extra : ""}`;
    steps.appendChild(li);
  }
  if (data.sql) {
    const pre = node.querySelector(".sql-block");
    pre.hidden = false;
    pre.textContent = data.sql;
  }
  if (route === "error" || route === "blocked") node.classList.add("error");
  pending.replaceWith(node);
  scrollDown();
}

function renderError(pending, message) {
  pending.classList.remove("typing");
  pending.classList.add("error");
  pending.textContent = message;
}

// ---------------------------------------------------------------- actions

async function ask(question) {
  question = question.trim();
  if (!question) return;
  addUser(question);
  const pending = addPending();
  send.disabled = true;
  input.disabled = true;
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    renderAssistant(pending, data);
    refreshStats();
  } catch (err) {
    renderError(pending, err.message || "Something went wrong.");
  } finally {
    send.disabled = false;
    input.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value;
  input.value = "";
  ask(q);
});

async function loadExamples() {
  try {
    const list = await (await fetch("/api/examples")).json();
    const box = $("#examples");
    for (const q of list) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = q;
      b.addEventListener("click", () => ask(q)); // examples actually run
      box.appendChild(b);
    }
  } catch { /* examples are optional */ }
}

async function refreshStats() {
  try {
    const [h, s] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/stats").then((r) => r.json()),
    ]);
    $("#s-status").textContent = h.status !== "ok" ? h.status : (h.llm_configured ? "online" : "no LLM key");
    if (h.status === "ok" && !h.llm_configured && !$("#notice")) {
      const n = document.createElement("div");
      n.id = "notice";
      n.className = "notice";
      n.textContent = "Search and data are loaded, but the language model is not configured on this server " +
        "(set GEMINI_API_KEY or GROQ_API_KEY), so questions can't be answered yet.";
      messages.prepend(n);
    }
    $("#s-req").textContent = s.requests ?? 0;
    $("#s-p50").textContent = s.latency_p50_s ? `${s.latency_p50_s.toFixed(2)} s` : "–";
    $("#s-cost").textContent = s.avg_cost_usd ? fmtCost(s.avg_cost_usd) : "–";
  } catch {
    $("#s-status").textContent = "offline";
  }
}

loadExamples();
refreshStats();
input.focus();
