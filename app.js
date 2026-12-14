import { FRAME_COUNT, frameFeatures, taskHandednessToTrainingLabel, validFrameCount } from "./camera_features.mjs";
import { PredictionSmoother } from "./prediction_smoother.mjs";
import { RecognitionSession } from "./recognition_session.mjs";
import { initializeCommunication, stopCommunicationListening } from "./communication_assistant.mjs";
import { initializeSpeechOutput } from "./speech_output.mjs";
import { initializeAuth, logout, updateAccountProfile } from "./auth_client.mjs";
import { closePractice, initializePractice } from "./practice_client.mjs";

const appRoot = document.querySelector("#app-root");
try {
  const { mountApp } = await import("./frontend_dist/index.js");
  await mountApp(appRoot);
} catch (error) {
  appRoot.textContent = "页面加载失败，请刷新页面重试。";
  throw error;
}

const modes = {
  recognize: { title: "手语识别", description: "在画面中比划，查看系统识别到的手语词汇。" },
  video: { title: "查手语视频", description: "输入词语查找对应的手语示范；尚未收录的表达会明确提示。" },
  knowledge: { title: "问手语知识", description: "检索国家通用手语词典的已审核内容，展示原文、书中图片和出处。" },
  communication: { title: "沟通助手", description: "实时查看口语转写，保存沟通记录，并按需整理重点或生成回复建议。" },
  learning: { title: "手语学习", description: "按自己的节奏学习已审核词条，并用复习反馈安排下一次复习。" },
  profile: { title: "个人中心", description: "管理个人资料、偏好设置和账号安全。" },
};

const navItems = [...document.querySelectorAll(".nav-item")];
const mobileWorkspace = document.querySelector("#mobile-workspace");
const recognizePanel = document.querySelector("#recognize-panel");
const lookupPanel = document.querySelector("#lookup-panel");
const communicationPanel = document.querySelector("#communication-panel");
const profilePanel = document.querySelector("#profile-panel");
const learningPanel = document.querySelector("#learning-panel");
const API_BASE = window.SIGN_API_BASE || ( ["8000", "8080"].includes(location.port)
  ? `${location.protocol}//${location.hostname}:5001`
  : location.origin);
let appToastTimer = null;
let currentMode = "recognize";
let cameraStream;
let cameraStarting = false;
let handLandmarker;
let handConnections = [];
let inferenceCanvas;
let inferenceContext;
let overlayContext;
let animationFrame = 0;
let lastFrameAt = 0;
let lastPredictionAt = 0;
let predictionInFlight = false;
let cameraSession = 0;
let predictionGeneration = 0;
let frameBuffer = [];
let stableLabel = null;
let noHandWindowCleared = false;
let activePredictionController = null;

function showAppToast(message) {
  const toast = document.querySelector("#app-toast");
  if (!toast || !message) return;
  clearTimeout(appToastTimer);
  toast.textContent = message;
  toast.classList.add("is-visible");
  appToastTimer = setTimeout(() => toast.classList.remove("is-visible"), 2800);
}

window.linguangToast = showAppToast;
let lastRecognitionRenderAt = 0;
const predictionSmoother = new PredictionSmoother({ windowSize: 3, majority: 2, lockMs: 1500 });
const recognitionSession = new RecognitionSession({ noHandResetMs: 500, maxHistory: 30 });
const CAMERA_FRAME_INTERVAL_MS = 40;
const PREDICTION_INTERVAL_MS = 500;
let MIN_VALID_HAND_FRAMES = null;

function setMode(mode) {
  if (mode !== "recognize" && (cameraStream || cameraStarting)) stopCamera();
  if (mode !== "communication") stopCommunicationListening();
  if (mode !== "learning") closePractice();
  currentMode = mode;
  mobileWorkspace.value = mode;
  document.querySelector(".app-shell").classList.toggle("recognize-mode", mode === "recognize");
  navItems.forEach((item) => {
    const active = item.dataset.mode === mode;
    item.classList.toggle("active", active);
    if (active) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  });
  const isRecognize = mode === "recognize";
  const isLookup = mode === "video" || mode === "knowledge";
  recognizePanel.classList.toggle("hidden", !isRecognize);
  lookupPanel.classList.toggle("hidden", !isLookup);
  communicationPanel.classList.toggle("hidden", mode !== "communication");
  profilePanel.classList.toggle("hidden", mode !== "profile");
  learningPanel.classList.toggle("hidden", mode !== "learning");
  if (mode === "communication" || document.querySelector("#agent-drawer")) {
    import("./frontend_dist/index.js")
      .then(({ setAgentPanelVisible }) => setAgentPanelVisible(currentMode === "communication", API_BASE))
      .catch(() => {
        if (currentMode === "communication") showAppToast("AI 助手加载失败，请刷新页面重试。");
      });
  }
  document.querySelector("#page-title").textContent = modes[mode].title;
  document.querySelector("#page-description").textContent = modes[mode].description;
  document.querySelector("#breadcrumb-current").textContent = modes[mode].title;
  document.querySelector("#page-eyebrow-detail").textContent = mode === "communication" ? "实时字幕与记录" : mode === "profile" ? "账号与偏好" : mode === "learning" ? "个人学习计划" : "限定词表";
  if (isLookup || document.querySelector("#query-form")) {
    import("./frontend_dist/index.js")
      .then(({ mountDictionary }) => mountDictionary(() => currentMode, API_BASE))
      .catch(() => { if (currentMode === "video" || currentMode === "knowledge") showAppToast("手语词典加载失败，请刷新页面重试。"); });
  }
  const user = window.linguangAuth?.currentUser();
  if (user && (mode === "profile" || document.querySelector("#profile-form"))) {
    import("./frontend_dist/index.js")
      .then(({ mountProfile }) => mountProfile(() => currentMode === "profile", user, updateAccountProfile, logout))
      .catch(() => { if (currentMode === "profile") showAppToast("个人中心加载失败，请刷新页面重试。"); });
  }
  if (mode === "learning") {
    import("./frontend_dist/index.js")
      .then(({ mountLearning }) => { if (currentMode === "learning") return mountLearning(); })
      .catch(() => { if (currentMode === "learning") showAppToast("手语学习加载失败，请刷新页面重试。"); });
  }
}

navItems.forEach((item) => item.addEventListener("click", () => {
  if (!window.linguangAuth?.requireLogin(item.dataset.mode)) return;
  setMode(item.dataset.mode);
}));
mobileWorkspace.addEventListener("change", () => {
  if (window.linguangAuth?.requireLogin(mobileWorkspace.value)) setMode(mobileWorkspace.value);
  else mobileWorkspace.value = currentMode;
});
const FONT_SIZE_STORAGE_KEY = "linguang-app-font-size";
function applyAppFontSize(value) {
  const fontSize = Number(value);
  if (!Number.isInteger(fontSize) || fontSize < 12 || fontSize > 24 || fontSize % 2 !== 0) return false;
  document.body.style.setProperty("--app-font-scale", String(fontSize / 14));
  return true;
}

let storedFontSize = "14";
try {
  const savedPreference = localStorage.getItem(FONT_SIZE_STORAGE_KEY);
  storedFontSize = ({ small: "12", medium: "14", large: "16" })[savedPreference] || savedPreference || "14";
} catch {
  // Use the default size when browser storage is unavailable.
}
if (!applyAppFontSize(storedFontSize)) storedFontSize = "14";
applyAppFontSize(storedFontSize);
try {
  localStorage.setItem(FONT_SIZE_STORAGE_KEY, storedFontSize);
} catch {
  // Keep the selected size for this page session.
}
async function checkModel() {
  const title = document.querySelector("#model-status-title");
  const status = document.querySelector(".model-status");
  try {
    const response = await fetch(`${API_BASE}/api/health`);
    const payload = await response.json();
    if (!response.ok || !payload.model_loaded) throw new Error(payload.error || "模型尚未加载");
    if (!payload.camera_features_ready) throw new Error("本地 MediaPipe 运行库或 hand_landmarker.task 未就绪");
    MIN_VALID_HAND_FRAMES = Number(payload.min_selected_frames);
    if (!Number.isInteger(MIN_VALID_HAND_FRAMES) || MIN_VALID_HAND_FRAMES < 1) throw new Error("服务端有效帧门槛配置无效");
    title.textContent = "识别功能已就绪";
    status.classList.add("is-ready");
    status.classList.remove("is-error");
  } catch (error) {
    title.textContent = "识别功能暂不可用";
    status.classList.add("is-error");
    status.classList.remove("is-ready");
  }
}

function setRecognition(note, pipelineState = "") {
  const now = performance.now();
  const transient = /收集动作窗口|未检测到手|动作不清晰|有效手部帧不足/.test(note);
  if (transient && now - lastRecognitionRenderAt < 600) return;
  lastRecognitionRenderAt = now;
  document.querySelector("#recognition-note").textContent = note;
  if (pipelineState) setPipelineState("pipeline-result", pipelineState);
}

function setPipelineState(id, state) {
  const status = document.querySelector(`#${id}`);
  status.textContent = state;
  const row = status.closest(".pipeline-row");
  row.dataset.state = /运行中|完成|已识别/.test(state) ? "done"
    : /加载中|缓冲中/.test(state) ? "active" : "pending";
}

function setRecognitionResult(label) {
  const resultElement = document.querySelector("#recognition-result");
  const panel = document.querySelector(".result-empty");
  resultElement.textContent = label;
  panel.classList.toggle("is-recognized", Boolean(label) && label !== "暂未识别，请重试");
}

function renderRecognitionHistory() {
  const list = document.querySelector("#recognition-history-list");
  const items = recognitionSession.history;
  list.replaceChildren();
  if (items.length === 0) {
    const empty = document.createElement("li");
    empty.className = "history-empty";
    empty.textContent = "本轮还没有识别结果";
    list.append(empty);
  } else {
    items.forEach(({ label }, index) => {
      const item = document.createElement("li");
      item.className = "history-item";
      const number = document.createElement("span");
      number.className = "history-index";
      number.textContent = String(index + 1).padStart(2, "0");
      const word = document.createElement("strong");
      word.textContent = label;
      item.append(number, word);
      list.append(item);
    });
    list.scrollTop = list.scrollHeight;
  }
  document.querySelector("#history-undo").disabled = items.length === 0;
  document.querySelector("#history-clear").disabled = items.length === 0;
}

async function createHandLandmarker() {
  const { FilesetResolver, HandLandmarker } = await import(`${API_BASE}/vendor/mediapipe/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${API_BASE}/vendor/mediapipe/wasm`);
  handConnections = HandLandmarker.HAND_CONNECTIONS;
  return HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: `${API_BASE}/assets/hand_landmarker.task`, delegate: "CPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

function prepareInferenceCanvas(video) {
  inferenceCanvas = document.createElement("canvas");
  inferenceCanvas.width = video.videoWidth;
  inferenceCanvas.height = video.videoHeight;
  inferenceContext = inferenceCanvas.getContext("2d", { alpha: false });
  overlayContext = document.querySelector("#hand-overlay").getContext("2d");
  const overlay = document.querySelector("#hand-overlay");
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
}

function drawMirroredInput(video) {
  const { width, height } = inferenceCanvas;
  inferenceContext.save();
  inferenceContext.translate(width, 0);
  inferenceContext.scale(-1, 1);
  inferenceContext.drawImage(video, 0, 0, width, height);
  inferenceContext.restore();
}

function drawHands(result) {
  const overlay = document.querySelector("#hand-overlay");
  const { width, height } = overlay;
  overlayContext.clearRect(0, 0, width, height);
  overlayContext.strokeStyle = "#59d6a7";
  overlayContext.fillStyle = "#f4fff9";
  overlayContext.lineWidth = Math.max(2, width / 500);
  for (const landmarks of result.landmarks || []) {
    for (const connection of handConnections) {
      const from = landmarks[connection.start];
      const to = landmarks[connection.end];
      overlayContext.beginPath();
      overlayContext.moveTo(from.x * width, from.y * height);
      overlayContext.lineTo(to.x * width, to.y * height);
      overlayContext.stroke();
    }
    for (const point of landmarks) {
      overlayContext.beginPath();
      overlayContext.arc(point.x * width, point.y * height, Math.max(2, width / 320), 0, Math.PI * 2);
      overlayContext.fill();
    }
  }
}

function votePrediction(payload) {
  const outcome = predictionSmoother.push(payload);
  if (outcome.label) {
    stableLabel = outcome.label;
    setRecognitionResult(outcome.label);
    if (outcome.changed && recognitionSession.recordAccepted({ accepted: true, label: outcome.label }, Date.now())) renderRecognitionHistory();
    const note = outcome.changed
      ? `已确认 · 置信度 ${(payload.confidence * 100).toFixed(1)}%`
      : outcome.locked ? "识别结果已保留" : "稳定识别";
    setRecognition(note, outcome.locked ? "结果锁定 1.5 秒" : "稳定");
  } else if (payload.accepted) {
    setRecognition("动作已检测，正在确认结果", "确认中");
  } else {
    const lowFrames = Number(payload.valid_frame_count) < MIN_VALID_HAND_FRAMES;
    setRecognition(lowFrames ? "请将当前动作需要的手完整放入画面" : "动作不清晰，没看清请重试", lowFrames ? "质量不足" : "拒识");
  }
}

async function requestWindowPrediction(sequence, session, generation) {
  const controller = new AbortController();
  activePredictionController = controller;
  predictionInFlight = true;
  const requestStartedAt = performance.now();
  let timedOut = false;
  const timeoutId = window.setTimeout(() => { timedOut = true; controller.abort(); }, 3000);
  try {
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sequence }),
      signal: controller.signal,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || payload.message || "推理服务暂不可用");
    console.info("[sign-predict]", {
      accepted: payload.accepted,
      label: payload.label,
      candidate_label: payload.candidate_label,
      confidence: payload.confidence,
      valid_frame_count: payload.valid_frame_count,
      message: payload.message,
    });
    if (session === cameraSession && generation === predictionGeneration && performance.now() - requestStartedAt <= 1500) {
      votePrediction(payload);
    }
  } catch (error) {
    if (session === cameraSession && generation === predictionGeneration && (error.name !== "AbortError" || timedOut)) {
      predictionSmoother.reset();
      setRecognition(timedOut ? "预测请求超时，请检查本地服务" : `识别服务暂不可用：${error.message}`, "连接错误");
    }
  } finally {
    window.clearTimeout(timeoutId);
    if (activePredictionController === controller) {
      activePredictionController = null;
      predictionInFlight = false;
    }
  }
}

function processCameraFrame(now) {
  animationFrame = requestAnimationFrame(processCameraFrame);
  if (!handLandmarker || !cameraStream || now - lastFrameAt < CAMERA_FRAME_INTERVAL_MS) return;
  const video = document.querySelector("#camera-video");
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) return;
  lastFrameAt = now;
  const session = cameraSession;
  try {
    drawMirroredInput(video);
    const result = handLandmarker.detectForVideo(inferenceCanvas, now);
    drawHands(result);
    const detections = (result.landmarks || []).map((landmarks, index) => ({
      landmarks,
      handedness: taskHandednessToTrainingLabel(result.handedness?.[index]?.[0]?.categoryName),
      score: result.handedness?.[index]?.[0]?.score,
    }));
    const frame = frameFeatures(detections);

    if (frame.handCount === 0) {
      predictionGeneration += 1;
      activePredictionController?.abort();
      const segmentEnded = recognitionSession.observeNoHands(now);
      if (segmentEnded) {
        frameBuffer = [];
        stableLabel = null;
        predictionSmoother.reset();
        noHandWindowCleared = true;
      } else if (!noHandWindowCleared) {
        frameBuffer.push(frame.features);
        if (frameBuffer.length > FRAME_COUNT) frameBuffer.shift();
      }
      setRecognition(segmentEnded ? "手已放下，结果已保留；可以开始下一个动作" : "未检测到手，已保留最近结果", "等待下一动作");
      document.querySelector("#camera-state").textContent = segmentEnded ? "等待下一动作" : "未检测到手";
      return;
    }
    recognitionSession.observeHands();
    noHandWindowCleared = false;
    frameBuffer.push(frame.features);
    if (frameBuffer.length > FRAME_COUNT) frameBuffer.shift();
    const validFrames = validFrameCount(frameBuffer);
    document.querySelector("#camera-state").textContent = `已检测到${frame.handCount}只手`;
    setPipelineState("pipeline-hands", "运行中");
    if (frameBuffer.length < FRAME_COUNT) {
      setRecognition(`正在收集动作窗口 ${frameBuffer.length}/${FRAME_COUNT} 帧`, "缓冲中");
      setPipelineState("pipeline-inference", "缓冲中");
      return;
    }
    if (validFrames < MIN_VALID_HAND_FRAMES) {
      predictionGeneration += 1;
      activePredictionController?.abort();
      if (stableLabel && predictionSmoother.isLocked()) {
        setRecognition("识别结果已保留", "结果锁定 1.5 秒");
      } else {
        setRecognition("请将当前动作需要的手完整放入画面", "质量不足");
      }
      return;
    }
    setPipelineState("pipeline-inference", "运行中");
    if (!predictionInFlight && now - lastPredictionAt >= PREDICTION_INTERVAL_MS) {
      lastPredictionAt = now;
      requestWindowPrediction(frameBuffer.slice(), session, predictionGeneration);
    }
  } catch (error) {
    setRecognition(`手部特征提取失败：${error.message}`, "特征错误");
  }
}

document.querySelector("#camera-start").addEventListener("click", async () => {
  const title = document.querySelector("#camera-title");
  const startButton = document.querySelector("#camera-start");
  startButton.disabled = true;
  cameraStarting = true;
  const session = ++cameraSession;
  recognitionSession.resetRound();
  renderRecognitionHistory();
  setRecognitionResult("暂未识别，请重试");
  stableLabel = null;
  frameBuffer = [];
  noHandWindowCleared = false;
  predictionSmoother.reset();
  setRecognition("正在启动识别组件", "初始化中");
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("unsupported");
    const healthResponse = await fetch(`${API_BASE}/api/health`);
    const health = await healthResponse.json();
    if (session !== cameraSession) return;
    if (!healthResponse.ok || !health.model_loaded) throw new Error("识别模型或 API 未就绪");
    if (!health.camera_features_ready) throw new Error("本地 MediaPipe 运行库或手部模型文件未就绪");
    MIN_VALID_HAND_FRAMES = Number(health.min_selected_frames);
    if (!Number.isInteger(MIN_VALID_HAND_FRAMES) || MIN_VALID_HAND_FRAMES < 1) throw new Error("服务端有效帧门槛配置无效");
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    if (session !== cameraSession) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    cameraStream = stream;
    const video = document.querySelector("#camera-video");
    video.srcObject = cameraStream;
    await video.play();
    if (session !== cameraSession) return;
    frameBuffer = [];
    predictionSmoother.reset();
    stableLabel = null;
    lastFrameAt = 0;
    lastPredictionAt = 0;
    document.querySelector("#camera-frame").classList.add("is-live");
    document.querySelector("#camera-stop").disabled = false;
    document.querySelector("#camera-state").textContent = "正在加载本地识别模型";
    setRecognition("正在加载本地手部识别模型", "初始化中");
    setPipelineState("pipeline-hands", "加载中");
    const landmarker = await createHandLandmarker();
    if (session !== cameraSession || !cameraStream) {
      landmarker.close();
      return;
    }
    handLandmarker = landmarker;
    prepareInferenceCanvas(video);
    document.querySelector("#camera-state").textContent = "正在检测双手";
    title.textContent = "摄像头识别已启动";
    setPipelineState("pipeline-hands", "运行中");
    animationFrame = requestAnimationFrame(processCameraFrame);
    cameraStream.getVideoTracks()[0]?.addEventListener("ended", () => {
      if (session !== cameraSession) return;
      stopCamera();
      title.textContent = "摄像头连接中断";
      document.querySelector("#camera-state").textContent = "设备不可用";
    }, { once: true });
  } catch (error) {
    if (session !== cameraSession) return;
    if (cameraStream) stopCamera();
    title.textContent = error.name === "NotAllowedError" ? "摄像头权限未获允许"
      : error.name === "NotFoundError" ? "未找到可用摄像头"
        : error.message === "unsupported" ? "当前环境不支持摄像头"
          : "识别模块启动失败";
    document.querySelector("#camera-state").textContent = error.name === "NotAllowedError" ? "权限未允许" : "启动失败";
    setRecognition(error.name === "NotAllowedError" ? "请允许浏览器使用摄像头" : `启动失败：${error.message}`, "启动失败");
  } finally {
    if (session === cameraSession) {
      cameraStarting = false;
      startButton.disabled = false;
    }
  }
});

document.querySelector("#camera-stop").addEventListener("click", stopCamera);
document.querySelector("#history-undo").addEventListener("click", () => {
  recognitionSession.undo();
  renderRecognitionHistory();
});
document.querySelector("#history-clear").addEventListener("click", () => {
  recognitionSession.clear();
  renderRecognitionHistory();
});
function stopCamera() {
  cameraSession += 1;
  cameraStarting = false;
  predictionGeneration += 1;
  activePredictionController?.abort();
  activePredictionController = null;
  cancelAnimationFrame(animationFrame);
  handLandmarker?.close();
  handLandmarker = undefined;
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = undefined;
  document.querySelector("#camera-video").srcObject = null;
  document.querySelector("#hand-overlay").getContext("2d")?.clearRect(0, 0, document.querySelector("#hand-overlay").width, document.querySelector("#hand-overlay").height);
  document.querySelector("#camera-frame").classList.remove("is-live");
  document.querySelector("#camera-state").textContent = "预览未启动";
  document.querySelector("#camera-stop").disabled = true;
  document.querySelector("#camera-start").disabled = false;
  document.querySelector("#camera-title").textContent = "摄像头尚未开启";
  document.querySelector("#camera-copy").textContent = "允许摄像头访问后，在本地提取双手关键点并识别。";
  frameBuffer = [];
  noHandWindowCleared = false;
  predictionSmoother.reset();
  stableLabel = null;
  recognitionSession.resetRound();
  renderRecognitionHistory();
  predictionInFlight = false;
  setRecognitionResult("暂未识别，请重试");
  setRecognition("摄像头已关闭；再次开启将开始新一轮", "已关闭");
  setPipelineState("pipeline-hands", "等待开启");
  setPipelineState("pipeline-inference", "等待开启");
}

window.addEventListener("pagehide", stopCamera);
window.addEventListener("pagehide", closePractice);
window.addEventListener("pagehide", stopCommunicationListening);
checkModel();
initializeSpeechOutput();
initializePractice({ apiBase: API_BASE });
let communicationInitialized = false;
window.linguangNavigate = setMode;
initializeAuth({
  apiBase: API_BASE,
  requireLoginAtStart: true,
  onAuthenticated: (_user, newlyAuthenticated, destination) => {
    if (!communicationInitialized) {
      communicationInitialized = true;
      initializeCommunication({ apiBase: API_BASE });
    }
    if (newlyAuthenticated) setMode(destination || "communication");
  },
});
