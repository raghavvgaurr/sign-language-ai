// Claude Gesture front-end: camera -> MediaPipe (worker, on-device) -> features -> server models -> stabiliser -> LLM -> natural voice
import { loadBoard, saveBoard, resetBoard, isGesture, icon } from "./board.js";

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const S = { mode: "phrase", model: "ensemble", hold: 600, top: [], ws: null, inflight: false, sentAt: 0,
  cand: null, candStart: 0, lastSeen: 0, cur: "", tokens: [], tab: "talk", fps: 0, lat: 0, chat: [],
  board: loadBoard(), locked: null, gestureAt: 0, offSince: 0, gender: localStorage.getItem("cg_gender") || "f", lang: localStorage.getItem("cg_lang") || "en" };
const VOICE = { en: { f: "heart", m: "michael" }, hi: { f: "hindi_f", m: "hindi_m" } }; // language x gender -> server voice
Object.defineProperty(S, "voice", { get: () => VOICE[S.lang][S.gender] });

// Built-in MediaPipe Gesture Recognizer (pretrained deep-learning model) -> words
const QUICK = { Thumb_Up: "YES", Thumb_Down: "NO", Open_Palm: "HELLO", Closed_Fist: "STOP", Victory: "THANK YOU", ILoveYou: "I LOVE YOU", Pointing_Up: "WAIT" };
const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

// ---------- features: SAME math as core/features.py ----------
function toFeatures(lm, aspect) {
  const p = lm.map((q) => [q.x * aspect, q.y, q.z]);
  const [w0, w1, w2] = p[0];
  let scale = 0;
  for (const q of p) { q[0] -= w0; q[1] -= w1; q[2] -= w2; scale = Math.max(scale, Math.hypot(q[0], q[1])); }
  if (scale < 1e-6) return null;
  return p.flat().map((v) => v / scale);
}

// ---------- server link ----------
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { $("pServer").classList.add("ok"); S.inflight = false; };
  ws.onclose = () => { $("pServer").classList.remove("ok"); S.ws = null; setTimeout(connect, 1000); };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data); S.inflight = false;
    if (m.error) return;
    S.lat = performance.now() - S.sentAt;
    if (S.mode === "phrase" && S.tab !== "learn") {
      if (performance.now() - S.gestureAt < 300) return; // a built-in gesture is in charge right now
      const top = m.top.filter(([l]) => l in S.board && !isGesture(l));
      return onPrediction(top.length ? top : [["NONE", 1]]);
    }
    onPrediction(m.top);
  };
  S.ws = ws;
}
const taskName = () => (S.tab === "learn" || S.mode === "phrase" ? "alphabet" : S.mode);

// ---------- stabiliser: hold a sign steady to "type" it ----------
function onPrediction(top) {
  S.top = top; renderLive();
  const [label, conf] = top[0] || [null, 0];
  const now = performance.now();
  if (S.tab === "learn") return learnCheck(label, conf);
  const minConf = S.mode === "phrase" ? 0.7 : 0.55;
  // sign changed for 0.4 s: the last phrase may be said again (a 1-frame flicker does not count)
  if (label === S.locked) S.offSince = 0; else if (S.locked && !S.offSince) S.offSince = now; else if (S.locked && now - S.offSince > 400) S.locked = null;
  if (!label || conf < minConf || label === "NONE" || label === S.locked) { S.cand = null; setRing(0); return; }
  if (label !== S.cand) { S.cand = label; S.candStart = now; }
  const prog = (now - S.candStart) / S.hold;
  setRing(Math.max(0, Math.min(1, prog)));
  if (prog >= 1) { commit(label); S.candStart = now + S.hold; } // same sign again needs 2x hold (double letters)
}

function commit(label) {
  flash();
  if (S.mode === "phrase") { // one sign = one whole sentence, spoken at once
    S.locked = label; S.cand = null; setRing(0);
    return sayPhrase(label);
  }
  if (S.mode === "alphabet") {
    if (label === "space") endWord();
    else if (label === "del") backspace();
    else S.cur += label;
  } else { endWord(); S.tokens.push(label); }
  renderTokens();
}
function endWord() { if (S.cur) { S.tokens.push(S.cur); S.cur = ""; } renderTokens(); }
function backspace() { if (S.cur) S.cur = S.cur.slice(0, -1); else S.tokens.pop(); renderTokens(); }
const allText = () => [...S.tokens, S.cur].filter(Boolean).join(" ");

// ---------- camera + MediaPipe (in a Web Worker, so video and UI never wait for the model) ----------
let worker, busy = false, hand = null, lastT = performance.now(), frames = 0, studioVisible = true;
function init() {
  return new Promise((resolve, reject) => {
    $("hint").textContent = "Loading hand tracking…";
    worker = new Worker("vision_worker.js?v=5");
    worker.onerror = (e) => reject(new Error(e.message || "worker failed"));
    worker.onmessage = async (e) => {
      const d = e.data;
      if (d.type === "fatal") return reject(new Error(d.text));
      if (d.type === "ready") {
        console.info("MediaPipe delegate:", d.delegate);
        $("hint").textContent = "Allow camera access…";
        try { video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false }); }
        catch (err) { return reject(err); }
        await video.play();
        canvas.width = video.videoWidth; canvas.height = video.videoHeight;
        document.querySelector(".videoWrap").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`; // phones give portrait video
        $("hint").textContent = "Show your hand ✋";
        requestAnimationFrame(loop); return resolve();
      }
      busy = false; tick(performance.now());
      if (d.type === "gesture") onGesture(d); else console.warn(d.text);
    };
  });
}
// pause the model when the studio is scrolled away or the tab is hidden
new IntersectionObserver(([e]) => (studioVisible = e.isIntersecting)).observe($("studio"));

async function loop() {
  requestAnimationFrame(loop);
  draw(hand); // video redrawn every display frame with the latest landmarks: smooth even at ~20 model fps
  if (busy || !studioVisible || document.hidden || video.readyState < 2) return;
  busy = true;
  const frame = await createImageBitmap(video);
  worker.postMessage({ frame, ts: performance.now() }, [frame]);
}
function tick(now) {
  if (++frames % 10 === 0) { S.fps = 10000 / (now - lastT); lastT = now; $("pFps").textContent = `${S.fps.toFixed(0)} fps`; $("pLat").textContent = `${S.lat.toFixed(0)} ms`; }
}

function onGesture({ lm, g, ts: now }) {
  hand = lm;
  if (lm) {
    S.lastSeen = now;
    if (S.mode === "quick" && S.tab !== "learn") {
      const w = g && QUICK[g.categoryName];
      onPrediction(w ? [[w, g.score]] : [["NONE", 1]]);
      S.lat = 0;
    } else if (S.mode === "phrase" && S.tab !== "learn" && g && g.score > 0.6 && g.categoryName in S.board) {
      S.gestureAt = performance.now(); S.lat = 0; onPrediction([[g.categoryName, g.score]]); // pretrained gesture wins; letters go to server
    } else if (S.ws?.readyState === 1 && !S.inflight) {
      const f = toFeatures(lm, video.videoWidth / video.videoHeight);
      if (f) { S.inflight = true; S.sentAt = performance.now(); S.ws.send(JSON.stringify({ f, task: taskName(), model: S.model })); }
    }
  } else {
    if (now - S.lastSeen > 300) S.locked = null; // hand dropped: same phrase allowed again
    if (now - S.lastSeen > 1200 && (S.cur || S.cand || S.top.length)) { endWord(); S.cand = null; setRing(0); S.top = []; renderLive(); }
  }
  $("hint").classList.toggle("gone", !!lm);
}

function draw(lm) {
  const W = canvas.width, H = canvas.height;
  ctx.save(); ctx.translate(W, 0); ctx.scale(-1, 1); // mirror like a selfie
  ctx.drawImage(video, 0, 0, W, H);
  if (lm) {
    ctx.lineWidth = 3; ctx.strokeStyle = "#ffffffaa";
    for (const [a, b] of HAND) { ctx.beginPath(); ctx.moveTo(lm[a].x * W, lm[a].y * H); ctx.lineTo(lm[b].x * W, lm[b].y * H); ctx.stroke(); }
    for (const [i, q] of lm.entries()) { const tip = [4, 8, 12, 16, 20].includes(i); ctx.beginPath(); ctx.arc(q.x * W, q.y * H, tip ? 7 : 5, 0, 7); ctx.fillStyle = tip ? "#d4ff3f" : "#fff"; ctx.fill(); }
  }
  ctx.restore();
}

// ---------- UI rendering ----------
const label = (l) => (S.mode === "phrase" ? icon(l) : l);
function renderLive() { // top-3 chips on the video + big label in the ring
  const shown = S.top.filter(([l]) => l !== "NONE").slice(0, 3);
  $("live").innerHTML = shown.map(([l, p], i) => `<span class="${i ? "" : "top"}">${esc(label(l))} <b>${(p * 100).toFixed(0)}%</b></span>`).join("");
  const t = S.top[0], big = $("bigText");
  big.textContent = t && t[1] > 0.55 && t[0] !== "NONE" ? label(t[0]) : "";
  big.classList.toggle("long", [...big.textContent].length > 2);
}
function setRing(p) { $("holdRing").style.strokeDashoffset = 327 * (1 - p); }
function flash() { $("bigLabel").animate([{ transform: "scale(1.25)" }, { transform: "scale(1)" }], { duration: 350, easing: "cubic-bezier(.2,.7,.1,1)" }); }
let suggWords = [], suggTimer;
function renderSugg(words) {
  $("sugg").innerHTML = "";
  for (const w of words) { const b = document.createElement("button"); b.textContent = w; b.onclick = () => pickWord(w); $("sugg").append(b); }
}
function pickWord(w) { S.cur = ""; S.tokens.push(w.toUpperCase()); renderTokens(); }
function suggest() { // LLM completes the word being spelled; reuse the last answer while it still fits (Groq: 10 requests/min)
  clearTimeout(suggTimer);
  const p = S.cur.toLowerCase();
  if (S.mode !== "alphabet" || p.length < 2) { suggWords = []; return renderSugg([]); }
  const fit = suggWords.filter((w) => w.startsWith(p));
  if (fit.length) return renderSugg(fit);
  renderSugg([]);
  suggTimer = setTimeout(async () => {
    const r = await post("/api/suggest", { prefix: p, before: S.tokens.join(" ") }).catch(() => ({ words: [] }));
    if (S.cur.toLowerCase() !== p) return; // user kept spelling
    suggWords = r.words || []; renderSugg(suggWords);
  }, 600);
}
function renderTokens() {
  suggest();
  $("tokens").textContent = S.tokens.join(" ") + (S.tokens.length && S.cur ? " " : "");
  $("curWord").textContent = S.cur;
  $("tokensEmpty").hidden = !!allText();
}

// The one place every finished sentence goes: big output card + conversation + voice
const isHindi = () => S.lang === "hi";
const hiCache = new Map();
async function toHindi(texts) { // one LLM call for all missing sentences; falls back to English
  const todo = texts.filter((t) => !hiCache.has(t));
  if (todo.length) {
    const r = await post("/api/translate", { texts: todo }).catch(() => ({}));
    (r.texts || []).forEach((h, i) => { if (!r.error) hiCache.set(todo[i], h); });
  }
  return texts.map((t) => hiCache.get(t) || t);
}
const post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((x) => x.json());

async function showOutput(text, note) {
  if (isHindi()) { const [hi] = await toHindi([text]); if (hi !== text) { note = `${note} · ${text}`; text = hi; } }
  $("outText").innerHTML = text.split(" ").map((w, i) => `<span style="--i:${i}">${esc(w)}</span>`).join(" "); // word-by-word reveal
  $("outNote").textContent = note;
  $("output").classList.remove("pop"); void $("output").offsetWidth; $("output").classList.add("pop");
  addChat("me", text, note);
  speak(text);
}
function addChat(who, text, note) {
  const d = document.createElement("div"); d.className = `msg ${who}`;
  d.innerHTML = `<small>${who === "me" ? "Signer" : "Speaker"}${note ? " · " + esc(note) : ""}</small>`;
  d.append(text); $("chat").append(d); $("chat").scrollTop = $("chat").scrollHeight;
  $("chatEmpty").hidden = true;
  S.chat.push(`${who === "me" ? "Signer" : "Speaker"}: ${text}`);
}

// ---------- voice: natural offline neural TTS (Kokoro on the server), browser voice as fallback ----------
const audioCache = new Map(), player = new Audio();
async function getAudio(text) {
  const key = `${S.voice}|${text}`;
  if (!audioCache.has(key)) {
    audioCache.set(key, fetch(`/api/tts?voice=${S.voice}&text=${encodeURIComponent(text)}`)
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(r.status)))).then((b) => URL.createObjectURL(b))
      .catch((e) => { audioCache.delete(key); throw e; }));
  }
  return audioCache.get(key);
}
function speaking(on) { $("output").classList.toggle("speaking", on); }
async function speak(text) {
  if (!text) return;
  player.pause(); speechSynthesis.cancel(); speaking(true);
  try {
    player.src = await Promise.race([getAudio(text), new Promise((_, no) => setTimeout(() => no(new Error("slow")), 6000))]);
    player.onended = () => speaking(false);
    await player.play();
  } catch { // offline / slow: device voice, best natural one available
    const u = new SpeechSynthesisUtterance(text); u.rate = 0.95; u.lang = "en-US";
    u.voice = speechSynthesis.getVoices().find((v) => /natural|neural|google us/i.test(v.name) && v.lang.startsWith("en")) || null;
    u.onend = () => speaking(false); speechSynthesis.speak(u);
  }
}
async function prewarm() { // make the fixed sentences instant: synthesise them once in the background
  let texts = [...Object.values(S.board), "Correct"];
  if (isHindi()) texts = await toHindi(texts);
  texts.reduce((p, t) => p.then(() => getAudio(t).catch(() => {})), Promise.resolve());
}

async function compose() {
  endWord();
  const tokens = allText(); if (!tokens) return;
  $("outText").innerHTML = `<span class="thinking">Writing a sentence…</span>`; $("outNote").textContent = "";
  const t0 = performance.now();
  const r = await fetch("/api/compose", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tokens, context: S.chat.slice(-6).join("\n") }) }).then((x) => x.json());
  S.tokens = []; S.cur = ""; renderTokens();
  showOutput(r.sentence, `from "${tokens}" · ${r.source.startsWith("Groq") ? "AI" : "offline rules"} · ${(performance.now() - t0).toFixed(0)} ms`);
}

// voice reply from the hearing person (Web Speech API, Chrome/Edge)
function listen() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) return addChat("them", "(voice reply needs Chrome or Edge)");
  const rec = new SR(); rec.lang = "en-IN"; rec.interimResults = false;
  $("bMic").classList.add("rec"); $("bMic").textContent = "Listening…";
  rec.onresult = (e) => heard(e.results[0][0].transcript, "voice");
  rec.onend = () => { $("bMic").classList.remove("rec"); $("bMic").textContent = "Reply by voice"; };
  rec.onerror = (e) => addChat("them", `(mic: ${e.error})`);
  rec.start();
}

async function heard(text, how) {
  addChat("them", text, how); $("replies").innerHTML = `<span class="thinking">Suggesting replies…</span>`;
  const r = await post("/api/replies", { heard: text, context: S.chat.slice(-6).join("\n") }).catch(() => ({ replies: [] }));
  $("replies").innerHTML = "";
  for (const t of r.replies || []) {
    const b = document.createElement("button"); b.textContent = t;
    b.onclick = () => { $("replies").innerHTML = ""; showOutput(t, "AI reply, tapped"); };
    $("replies").append(b);
  }
}

const HELP = {
  phrase: "Hold one sign for half a second — the whole sentence is spoken. Or just tap a tile.",
  alphabet: "Hold each letter until the ring fills. Lower your hand to finish a word, then tap Speak sentence.",
  words: "Our Capstone-I signs: yes, no, hello, bathroom. Hold until the ring fills.",
  quick: "Everyday gestures — 👍 ✋ ✊ ✌️ 🤟 ☝️ — become words.",
};

// ---------- Phrase board: tap a tile or sign it ----------
let editing = false;
function renderBoard() {
  const g = $("boardList"); g.innerHTML = ""; g.classList.toggle("editing", editing);
  for (const [k, v] of Object.entries(S.board)) {
    const tile = document.createElement(editing ? "div" : "button"); tile.className = "tile"; tile.dataset.k = k;
    tile.innerHTML = isGesture(k) ? `<span class="tIcon">${icon(k)}</span>` : `<span class="tIcon img"><img src="ref/${k}.jpg" alt=""><b>${k}</b></span>`;
    if (editing) {
      const inp = document.createElement("input"); inp.value = v; inp.setAttribute("aria-label", `Sentence for ${k}`);
      inp.oninput = () => { S.board[k] = inp.value; saveBoard(S.board); };
      tile.append(inp);
    } else {
      const t = document.createElement("span"); t.className = "tText"; t.textContent = v; tile.append(t);
      tile.onclick = () => sayPhrase(k, "tapped");
    }
    g.append(tile);
  }
  $("bEdit").textContent = editing ? "Done" : "Edit";
  $("bReset").hidden = !editing; $("boardAi").hidden = !editing;
}
function sayPhrase(k, how = "signed") {
  showOutput(S.board[k], `${how} ${icon(k)}`);
  const t = document.querySelector(`.tile[data-k="${k}"]`);
  if (t) { t.classList.remove("said"); void t.offsetWidth; t.classList.add("said"); }
}

// ---------- Learn mode ----------
const L = { target: "A", score: 0, streak: 0, since: 0 };
const LEARN_SET = "ABCDEFGHIKLMNOPQRSTUVWXY".split(""); // J and Z need motion, skipped in practice
function nextTarget() {
  let t; do { t = LEARN_SET[Math.floor(Math.random() * LEARN_SET.length)]; } while (t === L.target);
  L.target = t; $("target").textContent = t; $("refImg").src = `ref/${t}.jpg`; L.since = 0;
}
function learnCheck(lbl, conf) {
  $("seeing").textContent = lbl ? `${lbl} ${(conf * 100).toFixed(0)}%` : "–";
  const now = performance.now();
  if (lbl === L.target && conf > 0.5) {
    if (!L.since) L.since = now;
    setRing((now - L.since) / 600);
    if (now - L.since > 600) {
      L.score++; L.streak++; $("score").textContent = L.score; $("streak").textContent = L.streak;
      $("target").classList.remove("hit"); void $("target").offsetWidth; $("target").classList.add("hit");
      speak("Correct"); nextTarget(); setRing(0);
    }
  } else { L.since = 0; setRing(0); }
}

// ---------- Models section ----------
let METRICS = null;
async function loadLab() {
  METRICS = METRICS || await fetch("/api/metrics").then((r) => r.json());
  const m = METRICS[$("labTask").value]; if (!m) return;
  $("dataInfo").innerHTML = `<div class="kv"><span>Total samples</span><b>${m.n_total.toLocaleString()}</b>
    <span>Classes</span><b>${m.classes.length}</b>
    <span>Sources</span><b>${Object.entries(m.sources).map(([k, v]) => `${k}: ${v.toLocaleString()}`).join(" · ")}</b>
    <span>Train / test</span><b>${m.n_train.toLocaleString()} / ${m.n_test.toLocaleString()}</b>
    <span>After augmentation</span><b>${m.n_train_aug.toLocaleString()} (mirror, rotate ±15°, stretch, jitter)</b></div>`;
  const names = { rf: "Random Forest (ML)", xgb: "XGBoost (ML)", mlp: "Neural Net · PyTorch (DL)" };
  const best = Object.entries(m.models).sort((a, b) => b[1].accuracy - a[1].accuracy)[0][0];
  const srcCols = Object.keys(m.sources);
  $("modelCmp").innerHTML = `<div class="tableWrap"><table><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th>${srcCols.length > 1 ? srcCols.map((s) => `<th>acc · ${s}</th>`).join("") : ""}<th>ms/sample</th><th>train s</th></tr>` +
    Object.entries(m.models).map(([k, v]) => `<tr class="${k === best ? "best" : ""}"><td>${names[k]}</td>
      <td>${(v.accuracy * 100).toFixed(2)}%<div class="b"><i style="width:${v.accuracy * 100}%"></i></div></td>
      <td>${v.macro_f1.toFixed(3)}</td>${srcCols.length > 1 ? srcCols.map((s) => `<td>${((v["accuracy_" + s] || 0) * 100).toFixed(1)}%</td>`).join("") : ""}
      <td>${v.ms_per_sample}</td><td>${v.train_s}</td></tr>`).join("") + "</table></div>";
  drawCM(m.models[best].confusion, m.classes, names[best]);
}
function drawCM(cm, cls, name) {
  $("cmName").textContent = name;
  const c = $("cm"), n = cls.length, cell = Math.max(18, Math.min(40, Math.floor(760 / n))), pad = 70;
  c.width = pad + n * cell; c.height = pad + n * cell;
  const g = c.getContext("2d"); g.fillStyle = "#111114"; g.fillRect(0, 0, c.width, c.height);
  g.font = `${Math.min(12, cell * 0.5)}px "JetBrains Mono", monospace`; g.fillStyle = "#8b8b95"; g.textAlign = "center";
  cm.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    g.fillStyle = "#8b8b95"; g.textAlign = "right"; g.fillText(cls[i], pad - 6, pad + i * cell + cell * 0.65);
    g.save(); g.translate(pad + i * cell + cell * 0.6, pad - 6); g.rotate(-Math.PI / 3); g.textAlign = "left"; g.fillText(cls[i], 0, 0); g.restore();
    row.forEach((v, j) => {
      const p = v / tot;
      g.fillStyle = i === j ? `rgba(212,255,63,${0.12 + p * 0.88})` : p > 0 ? `rgba(255,91,58,${0.3 + p * 2})` : "#18181c";
      g.fillRect(pad + j * cell + 1, pad + i * cell + 1, cell - 2, cell - 2);
    });
  });
}

// ---------- wiring ----------
function setMode(m) {
  S.mode = m; S.cand = null; S.locked = null; S.top = []; renderLive(); setRing(0);
  [...$("modeSeg").children].forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  $("modelSel").disabled = m === "quick";
  document.body.dataset.mode = m; $("modeHelp").textContent = HELP[m];
  S.hold = m === "phrase" ? 600 : 900; $("holdMs").value = S.hold; $("holdVal").textContent = `${(S.hold / 1000).toFixed(1)}s`;
}
document.querySelectorAll(".tab").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tab,.page").forEach((x) => x.classList.remove("active"));
  b.classList.add("active"); $(b.dataset.tab).classList.add("active"); S.tab = b.dataset.tab;
  const wrap = document.querySelector(".videoWrap");
  if (S.tab === "learn") { $("learnVideoSlot").append(wrap); nextTarget(); } else document.querySelector(".stage").prepend(wrap);
});
$("modeSeg").onclick = (e) => { const m = e.target.closest("button")?.dataset.mode; if (m) setMode(m); };
$("bEdit").onclick = () => { editing = !editing; renderBoard(); };
$("bReset").onclick = () => { S.board = resetBoard(); renderBoard(); };
$("bBoardAi").onclick = async () => {
  const situation = $("sitIn").value.trim(); if (!situation) return $("sitIn").focus();
  const b = $("bBoardAi"); b.disabled = true; b.textContent = "Writing…";
  const keys = Object.keys(S.board);
  const r = await post("/api/board", { situation, keys }).catch(() => ({ error: "no connection" }));
  b.disabled = false; b.textContent = "Write with AI";
  if (r.error) return alert(r.error);
  keys.forEach((k, i) => (S.board[k] = r.phrases[i])); saveBoard(S.board);
  editing = false; renderBoard(); prewarm();
};
$("heardForm").onsubmit = (e) => { e.preventDefault(); const t = $("heardIn").value.trim(); if (t) { $("heardIn").value = ""; heard(t, "typed"); } };
$("modelSel").onchange = (e) => (S.model = e.target.value);
function setLang(l) {
  S.lang = l; localStorage.setItem("cg_lang", l);
  document.querySelectorAll("#langSeg button").forEach((b) => b.classList.toggle("on", b.dataset.lang === l));
}
setLang(S.lang);
$("langSeg").onclick = (e) => { const l = e.target.closest("button")?.dataset.lang; if (l && l !== S.lang) { setLang(l); prewarm(); showOutput("Hi, this is my voice.", "voice test"); } };
$("voiceSel").value = S.gender;
$("voiceSel").onchange = (e) => { S.gender = e.target.value; localStorage.setItem("cg_gender", S.gender); prewarm(); showOutput("Hi, this is my voice.", "voice test"); };
$("holdMs").oninput = (e) => { S.hold = +e.target.value; $("holdVal").textContent = `${(S.hold / 1000).toFixed(1)}s`; };
$("bSpace").onclick = endWord; $("bBack").onclick = backspace;
$("bClear").onclick = () => { S.tokens = []; S.cur = ""; renderTokens(); };
$("bCompose").onclick = compose;
$("bReplay").onclick = () => speak([...$("outText").querySelectorAll("span:not(.thinking)")].map((x) => x.textContent).join(" "));
$("bMic").onclick = listen; $("bSkip").onclick = () => { L.streak = 0; $("streak").textContent = 0; nextTarget(); };
$("labTask").onchange = loadLab;
document.addEventListener("keydown", (e) => { if (["INPUT", "SELECT", "BUTTON"].includes(e.target.tagName) || S.mode === "phrase") return;
  if (e.key === " ") { e.preventDefault(); endWord(); } else if (e.key === "Backspace") backspace(); else if (e.key === "Enter") compose(); });

renderBoard(); renderTokens(); setMode(S.mode); loadLab(); connect(); prewarm();
init().catch((e) => { $("hint").textContent = e.name === "NotAllowedError" ? "Camera blocked — allow it in the address bar" : "Camera/model error: " + e.message; console.error(e); });
