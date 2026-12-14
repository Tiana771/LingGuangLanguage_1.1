// 跟练打分：在词条卡片上点"跟我做"，对着摄像头做一次动作，由服务端判定是否达到目标词。
// 采集逻辑与手语识别页保持一致（同样 60 帧、同样 126 维特征），所以两边模型看到的是同一种输入。

import { FRAME_COUNT, frameFeatures, taskHandednessToTrainingLabel } from "./camera_features.mjs";

// 只有实时识别能认的词才谈得上"跟练"。词表从接口读，不在前端写死。
let VOCAB = new Set();
let VOCAB_READY = false;

const STATE = {
  apiBase: "",
  landmarker: null,
  landmarkerPromise: null,
  session: null,
};

const COPY = {
  idle: "跟着示范做一遍，做的时候整个人在画面里。",
  loading: "正在准备摄像头…",
  countdown: "准备好，{n} 秒后开始。",
  recording: "正在录制动作… {n} / " + FRAME_COUNT,
  uploading: "正在判断…",
};

const STYLE_ID = "practice-style";

function ensureStyle() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
.practice-layer{position:fixed;inset:0;z-index:80;display:flex;align-items:center;justify-content:center;
  background:rgba(8,32,28,.72);backdrop-filter:blur(2px);}
.practice-panel{width:min(92vw,720px);max-height:92vh;overflow:auto;border-radius:18px;background:#f5fbf8;
  box-shadow:0 24px 60px rgba(0,0,0,.28);padding:22px 24px 20px;}
.practice-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin-bottom:10px;}
.practice-title{font-size:19px;font-weight:700;color:#123c34;}
.practice-close{border:0;background:transparent;color:#5b7c74;font-size:14px;cursor:pointer;padding:4px 6px;}
.practice-close:hover{color:#123c34;}
.practice-stage{position:relative;border-radius:14px;overflow:hidden;background:#0f2f29;aspect-ratio:4/3;}
.practice-video{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;transform:scaleX(-1);background:#0f2f29;}
.practice-countdown{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  font-size:76px;font-weight:700;color:#eafff7;text-shadow:0 6px 24px rgba(0,0,0,.45);pointer-events:none;}
.practice-progress{position:absolute;left:0;right:0;bottom:0;height:6px;background:rgba(255,255,255,.16);}
.practice-progress span{display:block;height:100%;width:0;background:#5fd3b3;transition:width .12s linear;}
.practice-copy{margin:14px 0 4px;font-size:14px;line-height:1.7;color:#244c44;}
.practice-result{margin-top:12px;border-radius:12px;padding:14px 16px;font-size:14px;line-height:1.75;}
.practice-result.is-pass{background:#e6f7ef;color:#125c43;}
.practice-result.is-fail{background:#fdf0e8;color:#7a3d1c;}
.practice-result strong{font-size:15px;}
.practice-meta{margin-top:6px;color:#5b7c74;font-size:12.5px;}
.practice-actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px;}
.practice-actions .button{padding:9px 16px;border-radius:10px;font-size:14px;}
.practice-hint{margin-top:10px;font-size:12.5px;color:#6b8a83;}
@media (max-width:560px){.practice-panel{padding:16px}.practice-countdown{font-size:56px}}
`;
  document.head.append(style);
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function loadLandmarker() {
  if (STATE.landmarker) return STATE.landmarker;
  if (STATE.landmarkerPromise) return STATE.landmarkerPromise;
  STATE.landmarkerPromise = (async () => {
    const base = STATE.apiBase;
    const { FilesetResolver, HandLandmarker } = await import(`${base}/vendor/mediapipe/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${base}/vendor/mediapipe/wasm`);
    const landmarker = await HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: `${base}/assets/hand_landmarker.task`, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    STATE.landmarker = landmarker;
    return landmarker;
  })();
  try {
    return await STATE.landmarkerPromise;
  } finally {
    STATE.landmarkerPromise = null;
  }
}

function closeSession(session) {
  if (!session) return;
  session.closed = true;
  if (session.raf) cancelAnimationFrame(session.raf);
  if (session.stream) session.stream.getTracks().forEach((track) => track.stop());
  if (session.video) session.video.srcObject = null;
  if (session.layer && session.layer.parentNode) session.layer.remove();
}

function drawCountdown(node, layers) {
  layers.countdown.textContent = String(node);
  layers.countdown.hidden = false;
}

export function closePractice() {
  closeSession(STATE.session);
  STATE.session = null;
}

function buildLayer(entry, layers) {
  const layer = el("div", "practice-layer");
  const panel = el("div", "practice-panel");
  const head = el("div", "practice-head");
  head.append(el("div", "practice-title", `跟我做：${entry.title}`));
  const close = el("button", "practice-close", "关闭");
  close.type = "button";
  close.addEventListener("click", closePractice);
  head.append(close);
  panel.append(head);

  const stage = el("div", "practice-stage");
  const video = document.createElement("video");
  video.className = "practice-video";
  video.playsInline = true;
  video.muted = true;
  video.autoplay = true;
  const countdown = el("div", "practice-countdown", "");
  const progress = el("div", "practice-progress");
  const bar = el("span");
  progress.append(bar);
  stage.append(video, countdown, progress);
  panel.append(stage);

  const copy = el("p", "practice-copy", COPY.loading);
  panel.append(copy);
  const result = el("div", "practice-result hidden");
  panel.append(result);
  const actions = el("div", "practice-actions");
  panel.append(actions);
  const hint = el("p", "practice-hint", "画面只在本机处理，不会上传；只会把 60 帧关键点发给服务器判定。");
  panel.append(hint);

  layer.append(panel);
  document.body.append(layer);
  layers.layer = layer;
  layers.panel = panel;
  layers.video = video;
  layers.countdown = countdown;
  layers.bar = bar;
  layers.copy = copy;
  layers.result = result;
  layers.actions = actions;
  return layers;
}

async function collectFrames(session, landmarker) {
  const { video, canvas, ctx } = session;
  const layers = session.layers;
  return new Promise((resolve, reject) => {
    const frames = [];
    let finished = false;
    const step = () => {
      if (session.closed) { finished = true; reject(new Error("closed")); return; }
      if (frames.length >= FRAME_COUNT) {
        finished = true;
        resolve(frames);
        return;
      }
      if (video.readyState >= 2) {
        const width = 640;
        const height = Math.round((video.videoHeight / video.videoWidth) * width) || 480;
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        ctx.drawImage(video, 0, 0, width, height);
        const result = landmarker.detectForVideo(canvas, performance.now());
        const detections = (result.landmarks || []).map((landmarks, index) => ({
          landmarks,
          handedness: taskHandednessToTrainingLabel(result.handedness?.[index]?.[0]?.categoryName),
          score: result.handedness?.[index]?.[0]?.score ?? 1,
        }));
        const frame = frameFeatures(detections);
        frames.push(frame.features);
        layers.bar.style.width = `${Math.round((frames.length / FRAME_COUNT) * 100)}%`;
        layers.copy.textContent = COPY.recording.replace("{n}", String(frames.length));
      }
      session.raf = requestAnimationFrame(step);
    };
    step();
    session.onClosed = () => { if (!finished) reject(new Error("closed")); };
  });
}

function renderResult(layers, evaluation, entry) {
  const isPass = Boolean(evaluation.passed);
  layers.result.className = `practice-result ${isPass ? "is-pass" : "is-fail"}`;
  layers.result.replaceChildren();
  layers.result.append(el("strong", "", isPass ? "做对了" : "还没达到"));
  layers.result.append(el("p", "", evaluation.hint || ""));
  const meta = [];
  if (evaluation.predicted) meta.push(`识别结果：${evaluation.predicted}`);
  if (Number.isFinite(evaluation.confidence)) meta.push(`置信度 ${(evaluation.confidence * 100).toFixed(0)}%`);
  if (Number.isFinite(evaluation.validFrames)) meta.push(`有效帧 ${evaluation.validFrames} / 60`);
  if (meta.length) layers.result.append(el("div", "practice-meta", meta.join(" · ")));
  layers.result.classList.remove("hidden");

  layers.actions.replaceChildren();
  const again = el("button", "button button-primary", "再试一次");
  again.type = "button";
  again.addEventListener("click", () => { closePractice(); openPractice(entry); });
  layers.actions.append(again);
  if (entry.videoUrl || entry.video_url) {
    const watch = el("button", "button", "看示范视频");
    watch.type = "button";
    watch.addEventListener("click", () => {
      const url = entry.videoUrl || entry.video_url;
      window.open(url, "_blank", "noopener");
    });
    layers.actions.append(watch);
  }
  const done = el("button", "button", "完成");
  done.type = "button";
  done.addEventListener("click", closePractice);
  layers.actions.append(done);
}

async function runPractice(entry, layers) {
  const session = { closed: false, layer: layers.layer, layers, video: layers.video,
    canvas: document.createElement("canvas") };
  session.ctx = session.canvas.getContext("2d");
  STATE.session = session;

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
    });
    if (session.closed) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    session.stream = stream;
    layers.video.srcObject = stream;
    layers.video.muted = true;
    layers.video.playsInline = true;
    await layers.video.play().catch(() => {});
    await new Promise((resolve) => {
      if (layers.video.videoWidth) return resolve();
      const done = () => resolve();
      layers.video.addEventListener("loadedmetadata", done, { once: true });
      setTimeout(done, 1500);
    });
    if (session.closed) return;
    layers.copy.textContent = COPY.idle;

    const landmarker = await loadLandmarker();
    for (const n of [3, 2, 1]) {
      if (session.closed) return;
      drawCountdown(n, layers);
      await sleep(650);
    }
    layers.countdown.hidden = true;
    if (session.closed) return;
    layers.copy.textContent = COPY.recording.replace("{n}", "0");

    const frames = await collectFrames(session, landmarker);
    if (session.closed) return;
    layers.copy.textContent = COPY.uploading;

    const eventId = globalThis.crypto?.randomUUID?.()
      || `${Date.now()}_${Math.random().toString(36).slice(2, 12)}`;
    const response = await window.linguangRequest("/api/learning/practice", {
      method: "POST",
      body: JSON.stringify({
        entryId: entry.id,
        target: matchLabel(entry.title) || baseWord(entry.title),
        eventId,
        sequence: frames,
      }),
    });
    if (session.closed) return;
    layers.copy.textContent = "这次练习的判定结果：";
    renderResult(layers, response.evaluation || {}, entry);
  } catch (error) {
    if (session.closed) return;
    const message = error?.name === "NotAllowedError"
      ? "浏览器没有拿到摄像头权限。允许后再试一次，或先看动作说明。"
      : error?.message || "这次练习没有完成，请重试。";
    layers.result.className = "practice-result is-fail";
    layers.result.replaceChildren(el("strong", "", "没有开始"), el("p", "", message));
    layers.result.classList.remove("hidden");
    layers.copy.textContent = "";
  } finally {
    if (session.stream) session.stream.getTracks().forEach((track) => track.stop());
  }
}

export function openPractice(entry) {
  if (!entry || !entry.title) return;
  ensureStyle();
  closePractice();
  const layers = {};
  buildLayer(entry, layers);
  runPractice(entry, layers);
}

function baseWord(title) {
  return String(title || "")
    .split(" ")[0]
    .replace(/[（(].*$/, "")
    .trim();
}

// 词条名可能是"感谢（谢谢、致谢①） gǎnxiè"这种规范名，模型认的反倒是括注里的常用说法。
// 所以先在整串里找词表里的词，找不到再退回主词比较。
function matchLabel(title) {
  if (!VOCAB_READY) return "";
  const text = String(title || "");
  const base = baseWord(text);
  if (VOCAB.has(base)) return base;
  for (const label of VOCAB) {
    if (label && text.includes(label)) return label;
  }
  return "";
}

export function supportsPractice(title) {
  return Boolean(matchLabel(title));
}

async function loadVocabulary(apiBase) {
  try {
    const response = await fetch(`${apiBase}/api/health`, { credentials: "same-origin" });
    if (!response.ok) return;
    const payload = await response.json();
    const labels = Array.isArray(payload?.labels) ? payload.labels : [];
    VOCAB = new Set(labels.map((label) => String(label).trim()).filter(Boolean));
    VOCAB_READY = VOCAB.size > 0;
  } catch (error) {
    VOCAB_READY = false;
  }
}

export function initializePractice({ apiBase }) {
  STATE.apiBase = apiBase || "";
  window.linguangPractice = {
    open: openPractice,
    close: closePractice,
    supports: supportsPractice,
  };
  loadVocabulary(STATE.apiBase);
}
