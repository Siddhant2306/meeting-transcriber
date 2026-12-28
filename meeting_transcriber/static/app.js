import { connectPcmSources, requestAudioInputs, stopAudioInputs } from "./audio_capture.js?v=5";
import { createTranscriptView } from "./transcript_view.js";

const language = document.querySelector("#language");
const record = document.querySelector("#record");
const stop = document.querySelector("#stop");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const modelBadge = document.querySelector(".model-state");
const transcriptView = createTranscriptView(
  document.querySelector("#lines"),
  document.querySelector("#download-transcript"),
  document.querySelector("#raw-lines"),
);
let audioInputs = [];
let liveSocket;
let liveContext;
let disconnectAudio;
let sessionActive = false;
let liveStopRequested = false;
let liveEpoch = 0;
let starting = false;
let sentFrames = 0;

function updateControls() {
  const socketBusy = Boolean(liveSocket && liveSocket.readyState !== WebSocket.CLOSED);
  const busy = starting || sessionActive || socketBusy;
  record.disabled = Boolean(busy);
  stop.disabled = !busy || starting;
  language.disabled = Boolean(busy);
}

record.addEventListener("click", async () => {
  if (starting || sessionActive) return;
  starting = true;
  sessionActive = true;
  updateControls();
  error.hidden = true;
  status.textContent = "Requesting microphone access…";
  transcriptView.reset();
  try {
    audioInputs = await requestAudioInputs();
    for (const { stream } of audioInputs) {
      stream.getTracks().forEach((track) => track.addEventListener("ended", () => stopSession("Microphone was disconnected.")));
    }
    startLiveTranscript(audioInputs);
    status.textContent = "Starting live microphone transcription. Audio is not saved.";
  } catch (reason) {
    stopAudioInputs(audioInputs);
    audioInputs = [];
    sessionActive = false;
    error.textContent = reason instanceof Error ? reason.message : "Could not start microphone transcription.";
    error.hidden = false;
    status.textContent = "Live transcription did not start.";
  } finally {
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
  sentFrames = 0;
  void waitForModel(inputs, epoch);
}

async function waitForModel(inputs, epoch) {
  while (epoch === liveEpoch && sessionActive) {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`Status request failed (${response.status}).`);
      const model = await response.json();
      if (epoch !== liveEpoch) return;
      if (model.status === "error") throw new Error(model.message || "The ASR model failed to load.");
      if (model.status === "ready") {
        modelBadge.textContent = `GPU ready · ${model.device} · ${model.vram_total_gb} GB`;
        modelBadge.title = model.message || "Local Srota Hinglish ASR status";
        break;
      }
      status.textContent = "Waiting for the local speech model to load…";
    } catch (reason) {
      error.textContent = reason instanceof Error ? reason.message : "Local model status unavailable.";
      error.hidden = false;
      status.textContent = "Transcription unavailable.";
      stopSession();
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  if (epoch !== liveEpoch || !sessionActive) return;
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  liveSocket = new WebSocket(`${scheme}//${location.host}/live?consent=yes&language=${encodeURIComponent(language.value)}`);
  liveSocket.onopen = () => console.info(`[ws] connected; source language=${language.value}`);
  liveSocket.onmessage = async ({ data }) => {
    let update;
    try { update = JSON.parse(data); } catch { return; }
    if (update.type === "state") {
      const labels = {
        CONNECTING: "Connecting to local transcription…",
        CAPTURING: "Listening to microphone…",
        TRANSCRIBING: "Transcribing locally…",
        FINALIZING: "Finishing the current transcript line…",
        STOPPED: "Live transcript stopped.",
        ERROR: update.detail || "Transcription error.",
      };
      status.textContent = labels[update.state] || update.detail || update.state;
      if (update.state === "STOPPED") {
        sessionActive = false;
        cleanupLiveTranscript();
      }
      return;
    }
    if (update.type === "ready") {
      try {
        liveContext = new AudioContext({ sampleRate: update.sample_rate });
        await liveContext.resume();
        if (liveContext.sampleRate !== update.sample_rate) throw new Error("Browser could not open the local transcription audio format.");
        disconnectAudio = await connectPcmSources(liveContext, inputs, update.frame_samples, (inputId, pcm, rms) => {
          if (liveSocket?.readyState !== WebSocket.OPEN) return;
          const packet = new Uint8Array(pcm.byteLength + 1);
          packet[0] = inputId;
          packet.set(new Uint8Array(pcm), 1);
          liveSocket.send(packet);
          sentFrames += 1;
          if (sentFrames === 1 || sentFrames % 100 === 0) {
            console.info(`[audio] sent=${sentFrames} PCM frames rms=${rms.toFixed(4)}`);
            status.textContent = `Microphone active · input level ${(rms * 100).toFixed(1)}%`;
          }
        });
      } catch (reason) {
        error.textContent = reason instanceof Error ? reason.message : "Could not start local microphone capture.";
        error.hidden = false;
        stopSession("Microphone capture failed.");
      }
      return;
    }
    if (update.type === "partial" || update.type === "final" || update.type === "discard") {
      console.info(`[transcript] ${update.type} chars=${update.text?.length || 0}`);
      transcriptView.update(update);
    } else if (update.type === "warning" || update.type === "error" || update.type === "unavailable") {
      error.textContent = update.message || "Local transcription failed.";
      error.hidden = false;
    }
  };
  liveSocket.onerror = () => {
    error.textContent = "Could not connect to the local transcription server at 127.0.0.1:8765.";
    error.hidden = false;
  };
  liveSocket.onclose = () => {
    sessionActive = false;
    cleanupLiveTranscript();
  };
}

function stopLiveTranscript() {
  if (liveStopRequested) return;
  liveStopRequested = true;
  liveEpoch += 1;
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
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const model = await response.json();
    modelBadge.textContent = model.status === "ready"
      ? `GPU ready · ${model.device} · ${model.vram_total_gb} GB`
      : model.status === "loading" ? "Loading local models…" : "Local ASR unavailable";
    modelBadge.title = model.message || "Local Srota Hinglish ASR";
    if (model.status !== "ready") setTimeout(showModelStatus, 1500);
  } catch (reason) {
    modelBadge.textContent = "Waiting for local app…";
    modelBadge.title = reason instanceof Error ? reason.message : "Status endpoint unavailable";
    setTimeout(showModelStatus, 1500);
  }
}

updateControls();
showModelStatus();
