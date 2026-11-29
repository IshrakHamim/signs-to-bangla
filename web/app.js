// Signs to Bangla — webcam -> MediaPipe landmarks (in the browser) -> /ws/stream -> words,
// sentence options, finger-count choice -> speech. Everything same-origin (nginx proxy).
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "./vendor/tasks-vision/vision_bundle.mjs";
import { anyThumbsUp, countMostVisible, FingerConfirmer } from "./fingers.js";

const CONFIRM_FRAMES = 20;      // config.yaml choosing.confirm_frames
const REST_LINE_Y = 0.80;       // config.yaml segmenter.rest_line_y (drawn as a guide only)
const DEMO_FPS = 30;
const DEMO_LEAD_FRAMES = 10;    // rest before the first word (a reset needs rest to re-arm)
const DEMO_GAP_FRAMES = 20;     // rest between demo words (< end of sentence)
const THUMBS_FRAMES = 30;       // hold a thumbs-up ~1 s to make sentences
const SENTENCE_END_MS = 4000;   // only used when config.yaml segmenter.sentence_end_ms > 0 (auto mode countdown)
const DEMO_END_FRAMES = 20;     // rest after the last word (ends the sign), then the Demo sends "finish"
const DEMO_PICK_DELAY_MS = 2500;
const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10],
  [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const POSE_LINKS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const STATUS = {
  IDLE: "Ready — raise your hands and sign",
  SIGNING: "Signing…",
  GENERATING: "Thinking…",
  CHOOSING: "Choose 1–4",
  SPEAKING: "Speaking",
};

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");

const app = {
  ws: null,
  state: "IDLE",
  words: [],              // [{word_bn, word_en}] confirmed by the server
  options: [],
  hands: null,            // detectors
  pose: null,
  camera: false,
  demo: null,             // {phase: "playing" | "waiting"} while the Demo runs
  confirmer: new FingerConfirmer(CONFIRM_FRAMES),
  thumbs: new FingerConfirmer(THUMBS_FRAMES),  // thumbs-up hold while SIGNING
  selectSentAt: 0,
  audio: null,
  preloaded: new Map(),   // option audio_url -> Audio, buffered before the choice
  frames: 0,
  handFrames: 0,          // camera frames with at least one hand (browser test)
  log: [],                // recent server event types (browser test)
  fpsT0: performance.now(),
  countdownEnd: 0,        // when the current rest will end the sentence (0 = no countdown)
};
window.signsApp = app;    // for the browser test and debugging

// ------------------------------------------------------------------ UI helpers
function banner(text, kind = "error") {
  const b = $("banner");
  if (!text) { b.hidden = true; return; }
  b.textContent = text;
  b.className = "banner" + (kind === "info" ? " info" : "");
  b.hidden = false;
}

function setStatus(state) {
  const s = $("status");
  s.dataset.state = state;
  let text = STATUS[state] || state;
  if (state === "CHOOSING") text += app.demo ? " (Demo picks 1…)" : " · 5 = new · fist = reset";
  if (state === "SIGNING" && app.words.length && !app.demo) text = "Sign the next word · hold 👍 to make sentences";
  s.textContent = text;
}

function renderWords() {
  const box = $("words");
  box.querySelectorAll(".chip:not(.unclear)").forEach((c) => c.remove());
  for (const w of app.words) {
    const chip = document.createElement("div");
    chip.className = "chip";
    chip.innerHTML = `<span class="bn"></span><span class="en"></span>`;
    chip.firstChild.textContent = w.word_bn;
    chip.lastChild.textContent = w.word_en || "";
    box.insertBefore(chip, box.querySelector(".unclear"));  // null -> append
  }
}

function flashUnclear(guess) {
  const chip = document.createElement("div");
  chip.className = "chip unclear";
  chip.innerHTML = `<span class="bn">?</span><span class="en"></span>`;
  chip.lastChild.textContent = guess ? `unclear (${guess}?)` : "unclear";
  $("words").appendChild(chip);
  setTimeout(() => chip.remove(), 2500);
}

function renderOptions(picked = 0, source = "") {
  const ol = $("options");
  ol.innerHTML = "";
  app.options.forEach((o, i) => {
    const li = document.createElement("li");
    li.className = picked === i + 1 ? "picked" : "";
    li.innerHTML = `<span class="num">${i + 1}</span><span class="text"></span>`;
    li.querySelector(".text").textContent = o.text;
    li.addEventListener("click", () => choose(i + 1));
    ol.appendChild(li);
  });
  if (source && app.options.length) {
    const li = document.createElement("li");
    li.className = "source";
    li.textContent = source === "fallback" ? "LLM unavailable — simple sentences" : `source: ${source}`;
    li.style.cursor = "default";
    ol.appendChild(li);
  }
}

function setRing(count, progress) {
  const ring = $("ring");
  ring.hidden = count === null || (app.state !== "CHOOSING" && app.state !== "SIGNING");
  $("ring-num").textContent = count ?? "";
  $("ring-fg").style.strokeDashoffset = String(264 * (1 - progress));
}

// ------------------------------------------------------------------ WebSocket
function send(msg) {
  if (app.ws && app.ws.readyState === WebSocket.OPEN) app.ws.send(JSON.stringify(msg));
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
  app.ws = ws;
  ws.onopen = () => banner(null);
  ws.onmessage = (e) => onEvent(JSON.parse(e.data));
  ws.onclose = () => {
    banner("Disconnected from the server — reconnecting…");
    setTimeout(connect, 1500);
  };
  ws.onerror = () => {};  // onclose follows and reconnects
}

function onEvent(ev) {
  app.log.push(ev.type === "state" ? `state:${ev.state}` : ev.type);
  if (app.log.length > 500) app.log.shift();
  switch (ev.type) {
    case "state": {
      const prev = app.state;
      app.state = ev.state;
      setStatus(ev.state);
      if (ev.words.length < app.words.length) { app.words = app.words.slice(0, ev.words.length); renderWords(); }
      if (ev.state === "IDLE") {
        if (prev !== "IDLE" && !app.audio) $("spoken").textContent = "";
        app.options = [];
        renderOptions();
        if (app.demo?.phase === "waiting" && prev !== "IDLE") endDemo();
      }
      if (ev.state === "GENERATING") { app.options = []; renderOptions(); }
      if (ev.state !== "CHOOSING") { app.confirmer.reset(); setRing(null, 0); }
      if (ev.state !== "SIGNING") { stopCountdown(); app.thumbs.reset(); }
      break;
    }
    case "sign_start":
      stopCountdown();
      setStatus(app.state);
      $("spoken").textContent = "";
      break;
    case "word":
      app.words.push({ word_bn: ev.word_bn, word_en: ev.word_en });
      renderWords();
      $("badge-word").textContent = `word ${Math.round(ev.latency_ms)} ms`;
      if (typeof ev.sentence_in_ms === "number") startCountdown(ev.sentence_in_ms);
      else setStatus(app.state);  // "Sign the next word · hold 👍 to make sentences"
      break;
    case "unclear":
      flashUnclear(ev.guess_bn);
      break;
    case "sentence_options":
      app.options = ev.options;
      renderOptions(0, ev.source);
      preload(ev.options.map((o) => o.audio_url));
      $("badge-sent").textContent = `sentences ${Math.round(ev.latency_ms)} ms · ${ev.source}`;
      if (app.demo) setTimeout(() => app.demo && app.state === "CHOOSING" && choose(1), DEMO_PICK_DELAY_MS);
      break;
    case "speak":
      renderOptions(ev.index);
      $("spoken").textContent = ev.text;
      play(ev.audio_url);
      break;
    case "error":
      banner(ev.source === "tts" ? "Speech unavailable — showing text only." : ev.message);
      if (ev.source === "tts") setTimeout(() => banner(null), 6000);
      break;
    default:
      break;
  }
}

// Buffer the options' audio while the person chooses, so speech starts immediately.
function preload(urls) {
  app.preloaded = new Map(urls.map((u) => {
    const a = new Audio();
    a.preload = "auto";
    a.src = u;
    return [u, a];
  }));
}

function play(url) {
  if (app.audio) app.audio.pause();
  const audio = app.preloaded.get(url) || new Audio(url);
  app.preloaded = new Map();
  app.audio = audio;
  const done = () => {
    if (app.audio !== audio) return;
    app.audio = null;
    send({ type: "spoken" });
  };
  audio.addEventListener("playing", () => {
    $("badge-speech").textContent = `speech ${Math.round(performance.now() - app.selectSentAt)} ms`;
  }, { once: true });
  audio.addEventListener("ended", done);
  audio.addEventListener("error", () => { banner("Speech unavailable — showing text only."); done(); });
  audio.play().catch(() => {
    // Autoplay can be blocked before any user gesture; keep the text and move on.
    banner("Audio blocked by the browser — click the page once to enable sound.", "info");
    done();
  });
}

// "Sign the next word, or rest": show how long until the sentence ends.
function startCountdown(ms) { app.countdownEnd = performance.now() + ms; tickCountdown(); }
function stopCountdown() { app.countdownEnd = 0; }
function tickCountdown() {
  if (!app.countdownEnd || app.state !== "SIGNING") return;
  const left = Math.max(0, Math.ceil((app.countdownEnd - performance.now()) / 1000));
  $("status").textContent = `Sign the next word, or rest — sentences in ${left} s · Enter = now`;
}
setInterval(tickCountdown, 200);

function finish() { if (app.state === "SIGNING" && app.words.length) send({ type: "finish" }); }

// ------------------------------------------------------------------ actions
function choose(index) {
  if (app.state !== "CHOOSING" || index < 1 || index > app.options.length) return;
  app.selectSentAt = performance.now();
  send({ type: "select", index });
}

function regenerate() { if (app.state === "CHOOSING") send({ type: "regenerate" }); }
function resetSession() { if (app.audio) { app.audio.pause(); app.audio = null; } send({ type: "reset" }); }

document.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement) return;
  if (e.key >= "1" && e.key <= "4") choose(Number(e.key));
  else if (e.key === "5") regenerate();
  else if (e.key === "Escape") resetSession();
  else if (e.key === "Enter") finish();
  else if (e.key === "Backspace") { e.preventDefault(); send({ type: "undo" }); }
});

// Thumbs-up held for ~1 s while signing = "done, make sentences".
function onThumbs(hands, aspect) {
  if (app.state !== "SIGNING" || !app.words.length || app.demo) { app.thumbs.reset(); return; }
  const { count, progress, confirmed } = app.thumbs.push(anyThumbsUp(hands, aspect) ? "👍" : null);
  setRing(count, progress);
  if (confirmed) finish();
}

function onFingers(hands, aspect) {
  if (app.state !== "CHOOSING" || app.demo) return;
  // Only raised hands count: a hand resting at the bottom of the frame is not a "fist".
  const raised = hands.map((h) => (h && h[0].y < REST_LINE_Y ? h : null));
  const { count, progress, confirmed } = app.confirmer.push(countMostVisible(raised, aspect));
  setRing(count, progress);
  if (confirmed === null) return;
  if (confirmed >= 1 && confirmed <= 4) choose(confirmed);
  else if (confirmed === 5) regenerate();
  else if (confirmed === 0) resetSession();
}

// ------------------------------------------------------------------ drawing
function fitCanvas(w, h) {
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

function drawLandmarks(hands, pose) {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(255,255,255,.25)";
  ctx.setLineDash([8, 8]);
  ctx.beginPath(); ctx.moveTo(0, REST_LINE_Y * h); ctx.lineTo(w, REST_LINE_Y * h); ctx.stroke();
  ctx.setLineDash([]);
  const line = (pts, links, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width;
    for (const [a, b] of links) {
      if (!pts[a] || !pts[b] || (pts[a][0] === 0 && pts[a][1] === 0) || (pts[b][0] === 0 && pts[b][1] === 0)) continue;
      ctx.beginPath(); ctx.moveTo(pts[a][0] * w, pts[a][1] * h); ctx.lineTo(pts[b][0] * w, pts[b][1] * h); ctx.stroke();
    }
  };
  if (pose) line(pose, POSE_LINKS, "rgba(96,165,250,.9)", 4);
  const colors = ["#ffd23f", "#4ade80"];
  (hands || []).forEach((hand, i) => {
    if (!hand) return;
    line(hand, HAND_LINKS, colors[i % 2], 3);
    ctx.fillStyle = "#fff";
    for (const p of hand) { ctx.beginPath(); ctx.arc(p[0] * w, p[1] * h, 3, 0, 2 * Math.PI); ctx.fill(); }
  });
}

// ------------------------------------------------------------------ camera + MediaPipe
const r4 = (v) => Math.round(v * 1e4) / 1e4;
const toArr = (lms) => lms.map((p) => [r4(p.x), r4(p.y), r4(p.z)]);

async function createDetectors() {
  const fileset = await FilesetResolver.forVisionTasks("vendor/tasks-vision/wasm");
  const make = async (Task, path, extra, delegate) => Task.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: path, delegate }, runningMode: "VIDEO", ...extra,
  });
  const build = (delegate) => Promise.all([
    make(HandLandmarker, "models/hand_landmarker.task", { numHands: 2 }, delegate),
    make(PoseLandmarker, "models/pose_landmarker_full.task", { numPoses: 1 }, delegate),
  ]);
  try {
    [app.hands, app.pose] = await build("GPU");
  } catch (err) {
    console.warn("GPU delegate unavailable, using CPU:", err);
    [app.hands, app.pose] = await build("CPU");
  }
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
    app.camera = true;
  } catch (err) {
    banner("Camera unavailable (" + (err.name || err) + "). Allow camera access and reload — the Demo button still works.");
  }
}

let lastVideoTime = -1;
function loop() {
  requestAnimationFrame(loop);
  if (!app.camera || !app.hands || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  if (app.demo?.phase === "playing") return;  // the Demo owns the stream; don't spend frames on detection
  lastVideoTime = video.currentTime;
  const t = performance.now();
  const hr = app.hands.detectForVideo(video, t);
  const pr = app.pose.detectForVideo(video, t);
  const hands = [hr.landmarks[0] || null, hr.landmarks[1] || null];
  if (hands[0] || hands[1]) app.handFrames += 1;
  const aspect = video.videoWidth / video.videoHeight;
  const msg = {
    t: Math.round(t), aspect: r4(aspect),
    hands: hands.map((h) => (h ? toArr(h) : null)),
    pose: pr.landmarks[0] ? toArr(pr.landmarks[0]) : null,
  };
  if (app.demo?.phase !== "playing") {
    fitCanvas(video.videoWidth, video.videoHeight);
    drawLandmarks(msg.hands, msg.pose);
    if (app.ws?.bufferedAmount < 1e6) send(msg);
    onFingers(hands, aspect);
    onThumbs(hands, aspect);
    if (app.countdownEnd && hands.some((h) => h && h[0].y < REST_LINE_Y)) startCountdown(SENTENCE_END_MS);
  }
  app.frames += 1;
  if (t - app.fpsT0 > 1000) {
    $("badge-fps").textContent = `${Math.round((app.frames * 1000) / (t - app.fpsT0))} fps`;
    app.frames = 0; app.fpsT0 = t;
  }
}

// ------------------------------------------------------------------ Demo
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function loadDemo() {
  const index = await (await fetch("demo/index.json")).json();
  const pick = ["Father", "Tea"].map((en) => index.find((d) => d.word_en === en)).filter(Boolean);
  const chosen = pick.length === 2 ? pick : index.slice(0, 2);
  return Promise.all(chosen.map(async (d) => (await fetch("demo/" + d.file)).json()));
}

async function runDemo() {
  if (app.demo) return;
  const btn = $("demo-btn");
  btn.disabled = true;
  let clips;
  try {
    clips = await loadDemo();
  } catch (err) {
    banner("Demo sequences missing — run `make demo` (web/demo/).");
    btn.disabled = false;
    return;
  }
  app.demo = { phase: "playing" };
  if (app.audio) { app.audio.pause(); app.audio = null; }
  send({ type: "reset" });
  $("spoken").textContent = "";
  banner("Demo: replaying recorded signs " + clips.map((c) => c.word_bn).join(" + "), "info");
  fitCanvas(1280, Math.round(1280 / (clips[0].aspect || 16 / 9)));
  // Timestamps follow the recording's 30 fps, not the wall clock, so a slow browser
  // cannot stretch the gap between the demo words into an end of sentence.
  const t0 = Math.round(performance.now());
  let i = 0;
  for (let k = 0; k < clips.length; k++) {
    const clip = clips[k];
    const lastPose = clip.frames[clip.frames.length - 1].pose;
    const rest = { hands: [null, null], pose: lastPose };
    const lead = k === 0 ? Array(DEMO_LEAD_FRAMES).fill({ hands: [null, null], pose: clip.frames[0].pose }) : [];
    const frames = lead.concat(clip.frames).concat(Array(k === clips.length - 1 ? DEMO_END_FRAMES : DEMO_GAP_FRAMES).fill(rest));
    for (const f of frames) {
      if (!app.demo) return;
      send({ t: Math.round(t0 + (i++ * 1000) / DEMO_FPS), aspect: clip.aspect, hands: f.hands, pose: f.pose });
      drawLandmarks(f.hands, f.pose);
      await sleep(1000 / DEMO_FPS);
    }
  }
  if (!app.demo) return;
  send({ type: "finish" });    // don't wait out the rest timer
  await sleep(300);
  if (!app.demo) return;
  if (app.state === "IDLE") {  // nothing recognised: never leave the Demo hanging
    endDemo();
    banner("Demo signs were not recognised — check the model and web/demo/.");
    return;
  }
  app.demo.phase = "waiting";  // camera frames resume; the Demo auto-picks option 1
  if (!app.camera) keepAlive();
}

// Without a camera, keep sending rest frames so server-side timeouts still run.
async function keepAlive() {
  while (app.demo && !app.camera) {
    send({ t: Math.round(performance.now()), hands: [null, null], pose: null });
    await sleep(100);
  }
}

function endDemo() {
  app.demo = null;
  $("demo-btn").disabled = false;
  banner(null);
}

$("demo-btn").addEventListener("click", runDemo);

// ------------------------------------------------------------------ start
async function main() {
  setStatus("IDLE");
  connect();
  try {
    await createDetectors();
  } catch (err) {
    banner("Could not load the hand tracker (" + err + "). The Demo button still works.");
    return;
  }
  await startCamera();
  requestAnimationFrame(loop);
}

main();
