import { connectPcmSources, requestAudioInputs, stopAudioInputs } from "./audio_capture.js";
import { createTranscriptView } from "./transcript_view.js";

const source = document.querySelector("#source");
const language = document.querySelector("#language");
const consent = document.querySelector("#consent");
const record = document.querySelector("#record");
const stop = document.querySelector("#stop");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const lines = document.querySelector("#lines");
const transcriptView = createTranscriptView(lines, document.querySelector("#download-transcript"));
let audioInputs = [];
let liveSocket;
let liveContext;
let disconnectAudio;
let sessionActive = false;
let liveStopRequested = false;
let liveEpoch = 0;
let starting = false;

function updateControls() {
  const transcriptBusy = Boolean(liveSocket && liveSocket.readyState !== WebSocket.CLOSED);
  const sessionBusy = starting || sessionActive || transcriptBusy;
  record.disabled = !consent.checked || Boolean(sessionBusy);
  stop.disabled = !sessionBusy || starting;
  source.disabled = Boolean(sessionBusy);
  language.disabled = Boolean(sessionBusy);
  consent.disabled = Boolean(sessionBusy);
}

consent.addEventListener("change", updateControls);
source.addEventListener("change", () => {
  const help = {
    "tab-mic": "Share the meeting tab with tab audio enabled, then allow microphone access. Your microphone is labeled ME.",
    tab: "Share the meeting tab and enable tab audio in the browser prompt.",
    microphone: "Allow microphone access. All speech from this input is labeled ME.",
  };
  document.querySelector("#source-help").textContent = help[source.value];
});

record.addEventListener("click", async () => {
  if (starting || sessionActive) return;
  starting = true;
  sessionActive = true;
  updateControls();
  error.hidden = true;
  status.textContent = source.value === "tab-mic" || source.value === "tab"
    ? "Choose the meeting tab and enable Share tab audio in the browser prompt…"
    : "Requesting microphone access…";
  transcriptView.reset();
  try {
    audioInputs = await requestAudioInputs(source.value);
    for (const { stream } of audioInputs) {
      stream.getTracks().forEach((track) => track.addEventListener("ended", () => stopSession("Audio sharing ended.")));
    }
    startLiveTranscript(audioInputs);
    status.textContent = "Starting live transcript. Meeting audio is not being recorded.";
    starting = false;
    updateControls();
  } catch (reason) {
    stopAudioInputs(audioInputs);
    audioInputs = [];
    sessionActive = false;
    error.textContent = reason instanceof Error ? reason.message : "Could not start live transcription.";
    error.hidden = false;
    status.textContent = "Live transcription did not start.";
    starting = false;
    updateControls();
  }
});

stop.addEventListener("click", () => stopSession("Finishing transcript…"));

function stopSession(message = "Finishing transcript…") {
  sessionActive = false;
  status.textContent = message;
  stopAudioInputs(audioInputs);
  stopLiveTranscript();
  updateControls();
}

function startLiveTranscript(inputs) {
  const epoch = ++liveEpoch;
  liveStopRequested = false;
  void waitForModel(inputs, epoch);
}

async function waitForModel(inputs, epoch) {
  while (epoch === liveEpoch && sessionActive) {
    let modelStatus;
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`Status request failed (${response.status}).`);
      modelStatus = await response.json();
    } catch {
      status.textContent = "Waiting for the local model service…";
      await new Promise((resolve) => setTimeout(resolve, 1500));
      continue;
    }
    if (epoch !== liveEpoch) return;
    if (modelStatus.status === "error") {
      status.textContent = modelStatus.message || "The local model could not load.";
      stopSession("Transcription unavailable.");
      return;
    }
    if (modelStatus.status === "ready") break;
    status.textContent = "Audio is ready. Waiting for the local models to finish loading…";
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  if (epoch !== liveEpoch || !sessionActive) return;
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  liveSocket = new WebSocket(`${scheme}//${location.host}/live?consent=yes&language=${encodeURIComponent(language.value)}`);
  liveSocket.onopen = () => {
    if (epoch === liveEpoch && sessionActive) status.textContent = "Connected to the local app. Starting audio capture…";
  };
  liveSocket.onmessage = async ({ data }) => {
    let update;
    try { update = JSON.parse(data); } catch { return; }
    if (update.type === "state") {
      const labels = {
        CONNECTING: "Connecting to local transcription…",
        CAPTURING: "Monitoring meeting audio for speech.",
        TRANSCRIBING: "Transcribing speech locally…",
        FINALIZING: "Finishing the current transcript line…",
        STOPPED: "Transcription stopped.",
        ERROR: update.detail || "Transcription error.",
      };
      status.textContent = labels[update.state] || update.detail || update.state;
      if (update.state === "STOPPED") {
        sessionActive = false;
        cleanupLiveTranscript();
        status.textContent = "Live transcript stopped.";
      }
      return;
    }
    if (update.type === "unavailable") {
      document.querySelector(".model-state").textContent = "GPU model unavailable";
      error.textContent = update.message || "Local transcription is unavailable.";
      error.hidden = false;
      stopSession("Transcription unavailable.");
      return;
    }
    if (update.type === "ready") {
      try {
        liveContext = new AudioContext({ sampleRate: update.sample_rate });
        await liveContext.resume();
        if (liveContext.sampleRate !== update.sample_rate) throw new Error("Browser could not open the local transcription audio format.");
        disconnectAudio = await connectPcmSources(
          liveContext,
          inputs,
          update.frame_samples,
          (inputId, pcm) => {
            if (liveSocket?.readyState !== WebSocket.OPEN) return;
            const packet = new Uint8Array(pcm.byteLength + 1);
            packet[0] = inputId;
            packet.set(new Uint8Array(pcm), 1);
            liveSocket.send(packet);
          },
        );
        document.querySelector(".model-state").textContent = "Local model active";
        status.textContent = "Transcribing live. Meeting audio is not being recorded.";
      } catch (reason) {
        error.textContent = reason instanceof Error ? reason.message : "Could not start local transcript audio.";
        error.hidden = false;
        stopSession("Live transcription failed.");
      }
    }
    if (update.type === "partial" || update.type === "final") transcriptView.update(update);
    if (update.type === "unsupported") {
      error.textContent = update.source_language === "unknown"
        ? "Could not confidently detect the spoken language. Try a longer, clearer speech segment."
        : `Could not transcribe detected language '${update.source_language || "unknown"}'.`;
      error.hidden = false;
    }
    if (update.type === "warning") {
      error.textContent = update.message || "Audio processing is behind.";
      error.hidden = false;
    }
    if (update.type === "error") {
      error.textContent = update.message || "Local transcription failed.";
      error.hidden = false;
    }
  };
  liveSocket.onerror = () => {
    error.textContent = "Could not connect to the local transcription server. Check that it is running at 127.0.0.1:8765.";
    error.hidden = false;
    status.textContent = "Live transcription did not start.";
  };
  liveSocket.onclose = () => {
    sessionActive = false;
    cleanupLiveTranscript();
  };
}

function stopLiveTranscript() {
  if (liveStopRequested) return;
  liveStopRequested = true;
  liveEpoch++;
  if (liveSocket?.readyState === WebSocket.OPEN) liveSocket.send("stop");
  else cleanupLiveTranscript();
}

function cleanupLiveTranscript() {
  if (liveSocket && liveSocket.readyState < WebSocket.CLOSING) liveSocket.close();
  disconnectAudio?.();
  disconnectAudio = undefined;
  if (liveContext && liveContext.state !== "closed") void liveContext.close();
  stopAudioInputs(audioInputs);
  audioInputs = [];
  liveContext = undefined;
  updateControls();
}

async function showModelStatus() {
  const badge = document.querySelector(".model-state");
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const model = await response.json();
    badge.textContent = model.status === "ready"
      ? `GPU ready · ${model.device} · ${model.vram_total_gb} GB`
      : model.status === "loading" ? "Loading local models…" : "Local model unavailable";
    badge.title = model.message || `IndicConformer ASR`;
    if (model.status !== "ready") setTimeout(showModelStatus, 1500);
  } catch (reason) {
    badge.textContent = "Waiting for local app…";
    badge.title = reason instanceof Error ? reason.message : "Status endpoint unavailable";
    setTimeout(showModelStatus, 1500);
  }
}

updateControls();
showModelStatus();
