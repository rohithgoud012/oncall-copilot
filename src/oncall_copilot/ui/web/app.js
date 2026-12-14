"use strict";
const $ = (id) => document.getElementById(id);
const api = () => window.pywebview && window.pywebview.api;
let timerBase = null; // Date.now() at call start, derived from the pushed timer_s
let lastView = null;

function fmt(s) {
  const m = Math.floor(s / 60);
  return m + ":" + String(s % 60).padStart(2, "0");
}

let lastSay = "";
let lastNext = "";

function fillList(id, groupId, items, onClick) {
  const ul = $(id);
  ul.replaceChildren(...items.map((t) => {
    const li = Object.assign(document.createElement("li"), { textContent: t });
    if (onClick) { li.className = "ask"; li.title = "Click when asked"; li.addEventListener("click", () => onClick(t)); }
    return li;
  }));
  if (groupId) $(groupId).hidden = items.length === 0;
}

// Fade in new text (150 ms) and highlight it for 1 s; only when the text really changed.
function flash(id, changed) {
  const el = $(id);
  el.classList.remove("hl");
  if (!changed) return;
  void el.offsetWidth; // restart the animation
  el.classList.add("hl");
  setTimeout(() => el.classList.remove("hl"), 1000);
}

function renderTranscript(lines, partials) {
  const box = $("tx");
  const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
  $("transcript").replaceChildren(...lines.map((l) => {
    const row = document.createElement("div");
    row.className = "line " + l.speaker + (l.sent ? " sent" : " unsent");
    const who = document.createElement("span");
    who.className = "who";
    who.textContent = l.speaker === "client" ? "Client" : "You";
    const text = document.createElement("span");
    text.textContent = l.text;
    row.append(who, text);
    return row;
  }));
  for (const side of ["client", "engineer"]) {
    const p = $("partial-" + side);
    p.textContent = partials[side] || "";
    p.hidden = !partials[side];
  }
  if (stick) box.scrollTop = box.scrollHeight;
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
let busyBase = null; // Date.now() when the current Claude call started, rebased on every render
let busyModel = "";

function busyLabel(s) { return "Asking Claude \u00b7 " + busyModel + " \u00b7 " + s.toFixed(1) + "s"; }

const GUIDANCE_LABEL = { off: "Guidance off", paused: "Guidance paused" };

function renderClaude(c, guidance) {
  const busyList = c.busy || [];
  const b = busyList[0] || null;
  $("spin-claude").hidden = !b;
  $("claude-pill").classList.toggle("busy", !!b);
  let label = "";
  busyBase = null;
  if (b && b.kind === "connect") label = "Connecting to Claude";
  else if (b) { busyModel = cap(b.model || ""); busyBase = Date.now() - b.elapsed_s * 1000; label = busyLabel(b.elapsed_s); }
  else if (c.last && c.last.ok) label = "Answered in " + c.last.wall_s.toFixed(1) + " s";
  else if (c.last && c.last.ok === false) label = "Claude didn't answer";
  $("strip-claude").textContent = label;
  const lock = busyList.some((x) => x.kind === "answer" || x.kind === "connect");
  const btn = $("answer");
  const off = GUIDANCE_LABEL[guidance]; // no guide, or guidance paused: Answer can't work
  btn.disabled = lock || !!off;
  btn.textContent = lock ? "Asking Claude\u2026" : off || "Answer (Ctrl+Shift+Space)";
  const answering = busyList.some((x) => x.kind === "answer");
  $("say-spin").hidden = !answering;
  $("say-card").classList.toggle("stale", answering);
}

const SAW_NOTE = "+ system prompt (profile, playbooks), cached";

function renderSaw(saw, claude) {
  $("saw-text").textContent = saw ? saw.text : "";
  let meta = "";
  if (saw) {
    // No fake "0 in \u00b7 0 out": "\u2026" while the call runs, "No reply" if it ended without usage.
    const inFlight = ((claude && claude.busy) || []).some((x) => x.kind === saw.kind);
    const noUsage = saw.input_tokens + saw.output_tokens === 0;
    const parts = inFlight ? [cap(saw.model), "\u2026"]
      : noUsage ? [cap(saw.model), "No reply"]
      : [cap(saw.model),saw.input_tokens + " in", saw.cached_tokens + " cached",
         saw.output_tokens + " out", saw.wall_s.toFixed(1) + " s"];
    meta = parts.join(" \u00b7 ") + "\n" + SAW_NOTE;
  }
  $("saw-meta").textContent = meta;
  $("saw").hidden = !saw;
}

function renderStrip(v) {
  $("strip-listen").textContent = v.transcript_only ? "Transcript only" : (v.status.text || "Listening");
  $("meter-client").classList.toggle("on", !!v.speaking.client);
  $("meter-engineer").classList.toggle("on", !!v.speaking.engineer);
  const behind = v.lag_s > 2;
  $("strip-stt").textContent = behind ? "Transcription behind by " + Math.round(v.lag_s) + " s" : "Transcribing live";
  $("strip-stt").classList.toggle("warn", behind);
  renderClaude(v.claude, v.guidance);
}

function renderPost(p) {
  $("summary").textContent = p.report_pending ? "Report couldn't be generated — retry." : p.summary;
  $("steps-block").hidden = p.next_steps.length === 0;
  fillList("post-steps", null, p.next_steps.map((s) => s.text + " (" + s.owner.replace("_", " ") + ")"));
  $("post-spin").hidden = !p.writing;
  $("generate").hidden = !p.report_pending;
  $("copy-email").disabled = !p.email;
  $("copy-note").disabled = !p.ticket_note;
}

async function copyThen(btn, kind) {
  const label = btn.textContent;
  const ok = await api().copy(kind);
  btn.textContent = ok ? "Copied" : "Copy failed";
  setTimeout(() => { btn.textContent = label; }, 1500);
}

window.render = function (v) {
  lastView = v;
  const live = v.mode === "live";
  $("dot").className = "dot " + v.status.level;
  $("dot").hidden = live;
  $("strip").hidden = !live;
  const idleLabel = v.status.level === "green" ? "Ready" : v.status.level === "checking" ? "Checking Claude..." : "";
  $("status-text").textContent = live ? (v.transcript_only ? "Transcript only" : v.status.text) : (v.status.text || idleLabel);
  $("status-text").hidden = live;

  const post = v.mode === "post_call";
  $("idle").hidden = v.mode !== "idle";
  $("post").hidden = !post;
  $("live").hidden = !live;
  $("end").hidden = !live;
  $("timer").hidden = !live;
  $("start").disabled = v.status.level === "checking";
  $("start").textContent = v.status.level === "red" ? "Start call (transcript only)" : "Start call";
  if (post) renderPost(v.post);
  if (!live) {
    timerBase = null;
    busyBase = null;
    if (v.cue) { $("status-text").textContent = v.status.text + " - " + v.cue; }
    return;
  }

  // The ticket belongs to this call only: the next Start call must not resend it.
  $("ticket-text").value = "";
  $("ticket").open = false;

  const nowBase = Date.now() - v.timer_s * 1000;
  if (timerBase === null || Math.abs(nowBase - timerBase) > 1500) timerBase = nowBase;
  tick();

  const sayNew = v.changed.includes("say") && v.say !== lastSay;
  const nextNew = v.changed.includes("next") && v.next.text !== lastNext;
  renderStrip(v);
  renderSaw(v.saw, v.claude);
  $("say").textContent = v.say;
  $("next-block").hidden = !v.next.text;
  $("next").textContent = v.next.text;
  $("tech-block").hidden = !v.tech;
  $("tech").textContent = v.tech || "";
  if (sayNew) flash("say", true);
  if (nextNew) flash("next", true);
  lastSay = v.say;
  lastNext = v.next.text;
  $("kb").hidden = !v.next.kb;
  $("cue").hidden = !v.cue;
  $("cue").textContent = v.cue || "";

  $("drawer").hidden = !v.drawer_open;
  $("more").textContent = v.drawer_open ? "More \u25b4" : "More \u25be";
  $("deeper-hint").textContent = "Claude suggests: Think deeper";
  $("deeper-hint").hidden = !v.deeper_hint;
  fillList("alt", "g-alt", v.drawer.alt, (q) => api().mark_asked(q));
  const ts = v.drawer.troubleshooting;
  $("likely").textContent = ts.likely ? "Likely: " + ts.likely : "";
  fillList("steps", null, ts.steps.map((d) => "Next: " + d));
  fillList("done", null, ts.done.map((d) => "Ruled out: " + d));
  fillList("facts", "g-facts", v.drawer.facts);
  renderTranscript(v.transcript, v.partials);
};

function tick() {
  if (busyBase !== null) $("strip-claude").textContent = busyLabel(Math.max(0, (Date.now() - busyBase) / 1000));
  if (timerBase !== null) $("timer").textContent = fmt(Math.max(0, Math.floor((Date.now() - timerBase) / 1000)));
}
setInterval(tick, 100);

$("start").addEventListener("click", () => {
  $("start").disabled = true;
  api().start_call($("ticket-text").value || "");
});
$("end").addEventListener("click", () => api().end_call());
$("answer").addEventListener("click", () => api().answer());
$("deeper-hint").addEventListener("click", () => api().think_deeper());
$("deeper").addEventListener("click", () => api().think_deeper());
$("more").addEventListener("click", () => api().toggle_drawer());
$("copy-email").addEventListener("click", (e) => copyThen(e.currentTarget, "email"));
$("copy-note").addEventListener("click", (e) => copyThen(e.currentTarget, "ticket_note"));
$("open-report").addEventListener("click", () => api().open_call_folder());
$("generate").addEventListener("click", () => api().generate_report());
$("done").addEventListener("click", () => api().dismiss_post_call());
