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

function renderTranscript(lines) {
  const box = $("transcript");
  const drawer = $("drawer");
  const stick = drawer.scrollTop + drawer.clientHeight >= drawer.scrollHeight - 30;
  if (!lines.length) {
    box.replaceChildren(Object.assign(document.createElement("span"), { className: "muted", textContent: "Listening..." }));
    return;
  }
  box.replaceChildren(...lines.map((l) => {
    const row = document.createElement("div");
    row.className = "line " + l.speaker;
    const who = document.createElement("span");
    who.className = "who";
    who.textContent = l.speaker === "client" ? "Client" : "You";
    const text = document.createElement("span");
    text.textContent = l.text;
    row.append(who, text);
    return row;
  }));
  if (stick) drawer.scrollTop = drawer.scrollHeight;
}

function renderPost(p) {
  $("summary").textContent = p.report_pending ? "Report not ready: Claude was unavailable." : p.summary;
  $("steps-block").hidden = p.next_steps.length === 0;
  fillList("post-steps", null, p.next_steps.map((s) => s.text + " (" + s.owner.replace("_", " ") + ")"));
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
  const idleLabel = v.status.level === "green" ? "Ready" : v.status.level === "checking" ? "Checking Claude..." : "";
  $("status-text").textContent = live ? (v.transcript_only ? "Transcript only" : v.status.text) : (v.status.text || idleLabel);
  $("status-text").hidden = live && !v.status.text && !v.transcript_only;

  const post = v.mode === "post_call";
  $("idle").hidden = v.mode !== "idle";
  $("post").hidden = !post;
  $("live").hidden = !live;
  $("foot").hidden = !live;
  $("end").hidden = !live;
  $("timer").hidden = !live;
  $("start").disabled = v.status.level === "checking";
  $("start").textContent = v.status.level === "red" ? "Start call (transcript only)" : "Start call";
  if (post) renderPost(v.post);
  if (!live) {
    timerBase = null;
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
  $("say").textContent = v.say;
  $("next-block").hidden = !v.next.text;
  $("next").textContent = v.next.text;
  if (sayNew) flash("say", true);
  if (nextNew) flash("next", true);
  lastSay = v.say;
  lastNext = v.next.text;
  $("kb").hidden = !v.next.kb;
  $("cue").hidden = !v.cue;
  $("cue").textContent = v.cue || "";

  $("drawer").hidden = !v.drawer_open;
  $("more").innerHTML = v.drawer_open ? "More &#9652;" : "More &#9662;";
  fillList("alt", "g-alt", v.drawer.alt, (q) => api().mark_asked(q));
  const ts = v.drawer.troubleshooting;
  $("likely").textContent = ts.likely ? "Likely: " + ts.likely : "";
  fillList("steps", null, ts.steps.map((d) => "Next: " + d));
  fillList("done", null, ts.done.map((d) => "Ruled out: " + d));
  fillList("facts", "g-facts", v.drawer.facts);
  renderTranscript(v.drawer.transcript);
};

function tick() {
  if (timerBase !== null) $("timer").textContent = fmt(Math.max(0, Math.floor((Date.now() - timerBase) / 1000)));
}
setInterval(tick, 500);

$("start").addEventListener("click", () => {
  $("start").disabled = true;
  api().start_call($("ticket-text").value || "");
});
$("end").addEventListener("click", () => api().end_call());
$("help").addEventListener("click", () => api().help_now());
$("deeper").addEventListener("click", () => api().think_deeper());
$("more").addEventListener("click", () => api().toggle_drawer());
$("copy-email").addEventListener("click", (e) => copyThen(e.currentTarget, "email"));
$("copy-note").addEventListener("click", (e) => copyThen(e.currentTarget, "ticket_note"));
$("open-report").addEventListener("click", () => api().open_call_folder());
$("generate").addEventListener("click", () => api().generate_report());
$("done").addEventListener("click", () => api().dismiss_post_call());
