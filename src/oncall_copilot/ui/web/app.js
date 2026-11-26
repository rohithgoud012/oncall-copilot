"use strict";
const $ = (id) => document.getElementById(id);
const api = () => window.pywebview && window.pywebview.api;
let timerBase = null; // Date.now() at call start, derived from the pushed timer_s
let lastView = null;

function fmt(s) {
  const m = Math.floor(s / 60);
  return m + ":" + String(s % 60).padStart(2, "0");
}

function fillList(id, groupId, items) {
  const ul = $(id);
  ul.replaceChildren(...items.map((t) => Object.assign(document.createElement("li"), { textContent: t })));
  $(groupId).hidden = items.length === 0;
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

window.render = function (v) {
  lastView = v;
  const live = v.mode === "live";
  $("dot").className = "dot " + v.status.level;
  const idleLabel = v.status.level === "green" ? "Ready" : v.status.level === "checking" ? "Checking Claude..." : "";
  $("status-text").textContent = live ? (v.transcript_only ? "Transcript only" : v.status.text) : (v.status.text || idleLabel);
  $("status-text").hidden = live && !v.status.text && !v.transcript_only;

  $("idle").hidden = live;
  $("live").hidden = !live;
  $("foot").hidden = !live;
  $("end").hidden = !live;
  $("timer").hidden = !live;
  $("start").disabled = v.status.level === "checking";
  $("start").textContent = v.status.level === "red" ? "Start call (transcript only)" : "Start call";
  if (!live) {
    timerBase = null;
    if (v.cue) { $("status-text").textContent = v.status.text + " - " + v.cue; }
    return;
  }

  const nowBase = Date.now() - v.timer_s * 1000;
  if (timerBase === null || Math.abs(nowBase - timerBase) > 1500) timerBase = nowBase;
  tick();

  $("say").textContent = v.say;
  $("next-block").hidden = !v.next.text;
  $("next").textContent = v.next.text;
  $("kb").hidden = !v.next.kb;
  $("cue").hidden = !v.cue;
  $("cue").textContent = v.cue || "";

  $("drawer").hidden = !v.drawer_open;
  $("more").innerHTML = v.drawer_open ? "More &#9652;" : "More &#9662;";
  fillList("alt", "g-alt", v.drawer.alt);
  const ts = v.drawer.troubleshooting;
  $("likely").textContent = ts.likely ? "Likely: " + ts.likely : "";
  fillList("done", "g-ts", ts.done.map((d) => "Done: " + d));
  $("g-ts").hidden = !ts.likely && ts.done.length === 0;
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
$("more").addEventListener("click", () => api().toggle_drawer());
