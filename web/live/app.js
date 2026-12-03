const VISION_ROOT = "/assets/mediapipe";
const MODEL_URL = "/assets/pose_landmarker_full.task";
const MAX_BATCH_SIZE = 16;
const SEND_INTERVAL_MS = 100;
const MIN_FRAME_INTERVAL_MS = 28;
const VIDEO_FRAME_TIMEOUT_MS = 200;
const REQUEST_TIMEOUT_MS = 4_000;

const video = document.querySelector("#video");
const canvas = document.querySelector("#skeleton");
const context = canvas.getContext("2d");
const viewfinder = document.querySelector("#viewfinder");
const cameraButton = document.querySelector("#camera-button");
const buttonLabel = document.querySelector("#button-label");
const cameraPlaceholder = document.querySelector("#camera-placeholder");
const cameraTitle = document.querySelector("#camera-title");
const cameraDetail = document.querySelector("#camera-detail");
const cameraStatus = document.querySelector("#camera-status");
const statusLabel = document.querySelector("#status-label");
const captureHelp = document.querySelector("#capture-help");
const counter = document.querySelector("#counter");
const feedback = document.querySelector("#feedback");
const feedbackLabel = document.querySelector("#feedback-label");
const feedbackTitle = document.querySelector("#feedback-title");
const feedbackDetail = document.querySelector("#feedback-detail");
const history = document.querySelector("#history");
const historyEmpty = document.querySelector("#history-empty");

const phases = {
  loading: ["Подключаем оценку", "Убедитесь, что в кадре видны всё тело и стопы."],
  calibrating: ["Настраиваем стойку", "Встаньте прямо и ненадолго замрите."],
  ready: ["Можно начинать", "Сделайте приседание в обычном темпе."],
  in_progress: ["Идёт повтор", "Завершите движение и вернитесь в стойку."],
  tracking_lost: ["Потеря позы", "Вернитесь в кадр целиком и встаньте прямо."],
};

const categories = {
  correct: ["correct", "По двум критериям всё выглядит нормально", "Оба критерия выглядят нормально"],
  knees_inward: ["cue", "Возможно, колени уходят внутрь", "Возможное сведение коленей"],
  shallow_squat: ["cue", "Возможно, присед неглубокий", "Возможная малая глубина"],
};

const unavailableReasons = {
  pose_gap_too_long: "Поза пропала из кадра во время движения.",
  incomplete_repetition: "Возврат в стойку не был подтверждён.",
  too_long: "Движение заняло слишком много времени.",
  too_short: "Движение было слишком коротким.",
  small_motion: "Не удалось выделить полный присед.",
  insufficient_pose_coverage: "В записи повтора не хватило кадров с видимой позой.",
  invalid_repetition_geometry: "Координаты позы оказались непригодны для оценки.",
};

let activeRun = null;

function showIdle(
  title = "Камера выключена",
  detail = "Расположитесь так, чтобы в кадре были видны всё тело и стопы.",
) {
  cameraTitle.textContent = title;
  cameraDetail.textContent = detail;
  cameraPlaceholder.hidden = false;
  cameraStatus.hidden = true;
  buttonLabel.textContent = "Включить камеру";
  cameraButton.toggleAttribute("data-running", false);
  cameraButton.disabled = false;
  captureHelp.textContent = "Видео остаётся на устройстве.";
}

function showPhase(phase) {
  const [label, help] = phases[phase] ?? phases.calibrating;
  if (cameraStatus.dataset.status !== phase || cameraStatus.hidden) {
    statusLabel.textContent = label;
    captureHelp.textContent = help;
  }
  cameraStatus.dataset.status = phase;
  cameraStatus.hidden = false;
}

function clearResults() {
  counter.textContent = "0";
  history.replaceChildren();
  history.hidden = true;
  historyEmpty.hidden = false;
  feedback.dataset.outcome = "empty";
  feedbackLabel.hidden = true;
  feedbackTitle.textContent = "Ещё нет результатов";
  feedbackDetail.textContent = "Сделайте полный присед и вернитесь в стойку.";
  feedbackDetail.hidden = false;
}

function showResponse(run, response) {
  if (activeRun !== run) return;
  if (!run.stopping) showPhase(response.status);
  for (const event of response.events ?? []) {
    if (!Number.isInteger(event.number) || event.number <= run.lastEventNumber) continue;
    run.lastEventNumber = event.number;
    const category = event.status === "evaluated" ? categories[event.category] : undefined;
    const [outcome, title, summary] = category ?? ["unavailable", "Оценка недоступна", "Оценка недоступна"];
    const detail = category ? "" : unavailableReasons[event.reason] ?? "Попробуйте ещё один полный повтор.";
    if (category) {
      run.evaluated += 1;
      counter.textContent = String(run.evaluated);
    }

    const attemptLabel = (category ? "Повтор " : "Попытка ") + event.number;
    feedback.dataset.outcome = outcome;
    feedbackLabel.textContent = attemptLabel;
    feedbackLabel.hidden = false;
    feedbackTitle.textContent = title;
    feedbackDetail.textContent = detail;
    feedbackDetail.hidden = !detail;

    const row = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = attemptLabel;
    const text = document.createElement("span");
    text.textContent = summary;
    row.append(label, text);
    if (detail) row.title = detail;
    if (Number.isFinite(event.return_timestamp_ms)) {
      row.dataset.feedbackDelayMs = String(Math.round(performance.now() - event.return_timestamp_ms));
    }
    history.prepend(row);
    if (history.children.length > 40) history.lastElementChild.remove();
    history.hidden = false;
    historyEmpty.hidden = true;
  }
}

async function postJson(path, data, keepalive = false) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
      signal: controller.signal,
      keepalive,
    });
    if (!response.ok) throw new Error("Сервер ответил с кодом " + response.status);
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}

async function loadPoseLandmarker() {
  const { FilesetResolver, PoseLandmarker } = await import(VISION_ROOT + "/vision_bundle.mjs");
  const vision = await FilesetResolver.forVisionTasks(VISION_ROOT + "/wasm");
  const options = { runningMode: "VIDEO", numPoses: 1 };
  let landmarker;
  try {
    landmarker = await PoseLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    });
  } catch {
    landmarker = await PoseLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    });
  }
  return { landmarker, connections: PoseLandmarker.POSE_CONNECTIONS };
}

function drawPose(landmarks, connections) {
  if (!context) return;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!landmarks || !video.videoWidth || !video.videoHeight) return;
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  const imageWidth = video.videoWidth * scale;
  const imageHeight = video.videoHeight * scale;
  const left = (width - imageWidth) / 2;
  const top = (height - imageHeight) / 2;
  const points = landmarks.map(({ x, y, visibility }) => ({
    x: left + x * imageWidth,
    y: top + y * imageHeight,
    visible: Number.isFinite(x) && Number.isFinite(y) && (visibility ?? 1) >= 0.35,
  }));
  context.lineWidth = 2.5;
  context.lineCap = "round";
  context.strokeStyle = "#d5f86c";
  context.fillStyle = "#eefaa6";
  context.shadowColor = "#162517";
  context.shadowBlur = 4;
  context.beginPath();
  for (const { start, end } of connections) {
    const a = points[start];
    const b = points[end];
    if (!a?.visible || !b?.visible) continue;
    context.moveTo(a.x, a.y);
    context.lineTo(b.x, b.y);
  }
  context.stroke();
  for (const point of points) {
    if (!point.visible) continue;
    context.beginPath();
    context.arc(point.x, point.y, 2.8, 0, Math.PI * 2);
    context.fill();
  }
}

function worldPose(landmarks) {
  if (landmarks?.length !== 33) return null;
  const world = landmarks.map(({ x, y, z, visibility }) => [x, y, z, visibility]);
  return world.every((point) => point.every(Number.isFinite)) ? world : null;
}

function scheduleFrame(run) {
  if (activeRun !== run || run.stopping) return;
  if (!run.videoCallback) {
    run.frameRequest = requestAnimationFrame((now) => {
      processFrame(run, now);
      scheduleFrame(run);
    });
    return;
  }

  // Вызов обработчика сообщает о новом кадре. Метка mediaTime может повторяться.
  const request = video.requestVideoFrameCallback((now) => {
    if (run.frameRequest !== request) return;
    clearTimeout(run.frameTimeout);
    processFrame(run, now);
    scheduleFrame(run);
  });
  run.frameRequest = request;
  run.frameTimeout = setTimeout(() => {
    if (run.frameRequest !== request) return;
    video.cancelVideoFrameCallback(request);
    run.frameRequest = null;
    run.videoCallback = false;
    scheduleFrame(run);
  }, VIDEO_FRAME_TIMEOUT_MS);
}

function processFrame(run, now) {
  if (activeRun !== run || run.stopping) return;
  const timestamp = Math.round(now);
  if (timestamp - run.lastTimestamp < MIN_FRAME_INTERVAL_MS) return;
  run.lastTimestamp = timestamp;
  try {
    let world = null;
    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        !video.paused && !run.track.muted) {
      const { landmarks, worldLandmarks } = run.landmarker.detectForVideo(video, timestamp);
      drawPose(landmarks?.[0], run.connections);
      world = worldPose(worldLandmarks?.[0]);
    } else {
      drawPose();
    }
    if (run.frames.length === MAX_BATCH_SIZE) run.frames.shift();
    run.frames.push({ timestamp_ms: timestamp, world });
  } catch (error) {
    console.warn("MediaPipe frame", error);
    failRun(run, "Оценка прервалась", "Обработка камеры остановилась. Включите её снова.");
  }
}

async function sendFrames(run) {
  if (!run.frames.length) return;
  const frames = run.frames.splice(0, MAX_BATCH_SIZE);
  const response = await postJson("/api/frames", { session_id: run.id, frames });
  showResponse(run, response);
}

function flushFrames(run) {
  if (activeRun !== run || run.stopping || run.request || !run.frames.length) return;
  run.request = sendFrames(run);
  run.request.then(
    () => { run.request = null; },
    (error) => {
      if (!run.stopping) {
        console.warn("Поток поз", error);
        failRun(run, "Связь с сервером потеряна", "Проверьте, что сервер запущен, и попробуйте снова.");
      }
    },
  );
}

function releaseCapture(run) {
  clearInterval(run.sendTimer);
  clearTimeout(run.frameTimeout);
  if (run.frameRequest != null) {
    if (run.videoCallback) video.cancelVideoFrameCallback(run.frameRequest);
    else cancelAnimationFrame(run.frameRequest);
    run.frameRequest = null;
  }
  const { stream, landmarker } = run;
  run.stream = null;
  run.landmarker = null;
  stream?.getTracks().forEach((track) => track.stop());
  if (stream && video.srcObject === stream) {
    video.pause();
    video.srcObject = null;
    document.body.removeAttribute("data-capturing");
    viewfinder.removeAttribute("data-on");
    viewfinder.removeAttribute("data-mirrored");
    drawPose();
  }
  try {
    landmarker?.close();
  } catch (error) {
    console.warn("Остановка MediaPipe", error);
  }
}

function releaseServer(run) {
  if (run.id) void postJson("/api/session/stop", { session_id: run.id }, true).catch(() => {});
}

function failRun(run, title, detail) {
  if (activeRun !== run) return;
  activeRun = null;
  releaseCapture(run);
  releaseServer(run);
  showIdle(title, detail);
}

function describeCameraError(error) {
  if (error.name === "NotAllowedError" || error.name === "SecurityError") {
    return "Разрешите доступ к камере в настройках браузера и попробуйте снова.";
  }
  if (error.name === "NotFoundError") return "Браузер не нашёл камеру на этом устройстве.";
  if (error.name === "NotReadableError") return "Проверьте, не занята ли камера другим приложением.";
  return "Проверьте, что камера доступна, и попробуйте снова.";
}

async function startRun() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    showIdle("Камера недоступна", "На телефоне откройте HTTPS-адрес демо и разрешите доступ к камере.");
    return;
  }
  const run = {
    frames: [],
    lastTimestamp: -Infinity,
    lastEventNumber: 0,
    evaluated: 0,
    videoCallback: typeof video.requestVideoFrameCallback === "function" &&
      typeof video.cancelVideoFrameCallback === "function",
    stopping: false,
  };
  activeRun = run;
  buttonLabel.textContent = "Отмена";
  cameraButton.toggleAttribute("data-running", true);
  cameraTitle.textContent = "Подключаем камеру";
  cameraDetail.textContent = "Разрешите доступ, если браузер его запросит.";
  let stage = "camera";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: "user" },
        width: { ideal: 640 },
        resizeMode: { ideal: "none" },
        frameRate: { ideal: 30, max: 30 },
      },
    });
    if (activeRun !== run) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    run.stream = stream;
    const track = stream.getVideoTracks()[0];
    run.track = track;
    track.addEventListener("ended", () => failRun(run, "Камера отключилась", "Включите камеру снова."), { once: true });
    video.srcObject = stream;
    await video.play();
    if (activeRun !== run) return;
    document.body.toggleAttribute("data-capturing", true);
    viewfinder.toggleAttribute("data-on", true);
    viewfinder.toggleAttribute("data-mirrored", track.getSettings().facingMode !== "environment");
    cameraPlaceholder.hidden = true;
    showPhase("loading");

    stage = "model";
    const { landmarker, connections } = await loadPoseLandmarker();
    if (activeRun !== run) {
      landmarker.close();
      return;
    }
    run.landmarker = landmarker;
    run.connections = connections ?? [];

    stage = "server";
    const session = await postJson("/api/session", {});
    run.id = session.session_id;
    if (activeRun !== run) {
      releaseServer(run);
      return;
    }
    if (!run.id) throw new Error("Сервер не создал сессию");
    clearResults();
    buttonLabel.textContent = "Выключить камеру";
    showPhase(session.status);
    run.sendTimer = setInterval(() => flushFrames(run), SEND_INTERVAL_MS);
    scheduleFrame(run);
  } catch (error) {
    if (activeRun !== run) return;
    console.warn("Запуск камеры", error);
    if (stage === "camera") failRun(run, "Камера недоступна", describeCameraError(error));
    if (stage === "model") failRun(run, "MediaPipe не загрузился", "Проверьте, что загружены файлы MediaPipe и модель Full.");
    if (stage === "server") failRun(run, "Сервер недоступен", "Проверьте, что Python-сервер запущен, и попробуйте снова.");
  }
}

async function stopRun(run) {
  if (run.stopping) return;
  run.stopping = true;
  releaseCapture(run);
  showIdle();
  if (!run.id) {
    activeRun = null;
    return;
  }
  buttonLabel.textContent = "Завершаем…";
  cameraButton.disabled = true;
  try {
    await run.request;
    if (activeRun !== run) return;
    await sendFrames(run);
    if (activeRun !== run) return;
    const response = await postJson("/api/session/stop", { session_id: run.id });
    showResponse(run, response);
  } catch (error) {
    console.warn("Завершение сессии", error);
    failRun(run, "Камера выключена", "Некоторые результаты могли не успеть загрузиться.");
    return;
  } finally {
    if (activeRun === run) {
      activeRun = null;
      showIdle();
    }
  }
}

cameraButton.addEventListener("click", () => {
  if (activeRun) void stopRun(activeRun);
  else void startRun();
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden && activeRun?.id) void stopRun(activeRun);
});

window.addEventListener("pagehide", () => {
  if (!activeRun) return;
  const run = activeRun;
  activeRun = null;
  if (!run.stopping) releaseCapture(run);
  releaseServer(run);
  showIdle();
});
