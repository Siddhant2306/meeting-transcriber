const source = document.querySelector("#source");
const language = document.querySelector("#language");
const consent = document.querySelector("#consent");
const record = document.querySelector("#record");
const stop = document.querySelector("#stop");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const lines = document.querySelector("#lines");
const downloadTranscript = document.querySelector("#download-transcript");
let recorder;
let stream;
let chunks = [];
let liveSocket;
let liveContext;
let liveSource;
let liveCapture;
let liveStream;
let liveStopRequested = false;
let liveEpoch = 0;
let starting = false;
const transcriptRows = [];

function updateControls() {
  const transcriptBusy = Boolean(liveSocket && liveSocket.readyState !== WebSocket.CLOSED);
  const sessionBusy = starting || recorder?.state === "recording" || transcriptBusy;
  record.disabled = !consent.checked || Boolean(sessionBusy);
  stop.disabled = recorder?.state !== "recording";
  source.disabled = Boolean(sessionBusy);
  language.disabled = Boolean(sessionBusy);
  consent.disabled = Boolean(sessionBusy);
}

consent.addEventListener("change", updateControls);
source.addEventListener("change", () => {
  document.querySelector("#source-help").textContent = source.value === "tab"
    ? "Share the meeting tab and enable tab audio in the browser prompt."
    : "Allow microphone access when the browser asks.";
});

record.addEventListener("click", async () => {
  if (starting || recorder?.state === "recording") return;
  starting = true;
  updateControls();
  error.hidden = true;
  chunks = [];
  transcriptRows.length = 0;
  downloadTranscript.disabled = true;
  lines.replaceChildren(Object.assign(document.createElement("p"), { className: "empty", textContent: "Transcript lines will appear here." }));
  try {
    stream = source.value === "tab"
      ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true })
      : await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    if (!stream.getAudioTracks().length) throw new Error("No audio was shared. Start again and enable tab audio.");
    // Display capture includes a video track by requirement; record its audio track only.
    const recordingStream = new MediaStream(stream.getAudioTracks());
    const mimeType = ["audio/webm;codecs=opus", "audio/webm"].find((type) => MediaRecorder.isTypeSupported(type));
    recorder = new MediaRecorder(recordingStream, mimeType ? { mimeType } : undefined);
    recorder.ondataavailable = ({ data }) => { if (data.size) chunks.push(data); };
    recorder.onstop = saveRecording;
    recorder.start(1000);
    startLiveTranscript(stream);
    stream.getTracks().forEach((track) => track.addEventListener("ended", () => {
      if (recorder?.state === "recording") recorder.stop();
    }));
    status.textContent = "Recording meeting audio locally in this browser.";
    starting = false;
    updateControls();
  } catch (reason) {
    stream?.getTracks().forEach((track) => track.stop());
    stream = undefined;
    error.textContent = reason instanceof Error ? reason.message : "Could not start recording.";
    error.hidden = false;
    status.textContent = "Recording did not start.";
    starting = false;
    updateControls();
  }
});

stop.addEventListener("click", () => {
  stopLiveTranscript();
  if (recorder?.state === "recording") recorder.stop();
  stream?.getTracks().forEach((track) => track.stop());
  updateControls();
});

downloadTranscript.addEventListener("click", () => {
  if (!transcriptRows.length) return;
  const content = transcriptRows.map((line) => `[${line.time}] ${line.speaker}: ${line.text}`).join("\n");
  const url = URL.createObjectURL(new Blob([content], { type: "text/plain;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "meeting-transcript.txt";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function saveRecording() {
  stopLiveTranscript();
  const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
  if (blob.size) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    const extension = recorder.mimeType.includes("ogg") ? "ogg" : recorder.mimeType.includes("mp4") ? "mp4" : "webm";
    link.download = `meeting-recording-${new Date().toISOString().replaceAll(":", "-")}.${extension}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = "Recording saved to your device.";
  } else status.textContent = "Recording ended without audio data.";
  stream?.getTracks().forEach((track) => track.stop());
  updateControls();
}

function startLiveTranscript(mediaStream) {
  const epoch = ++liveEpoch;
  liveStopRequested = false;
  void waitForModel(mediaStream, epoch);
}

async function waitForModel(mediaStream, epoch) {
  while (epoch === liveEpoch && recorder?.state === "recording") {
    let modelStatus;
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      modelStatus = await response.json();
    } catch {
      status.textContent = "Waiting for the local model service…";
      await new Promise((resolve) => setTimeout(resolve, 1500));
      continue;
    }
    if (epoch !== liveEpoch) return;
    if (modelStatus.status === "error") {
      status.textContent = `${modelStatus.message || "The local model could not load."} Recording continues on this device.`;
      return;
    }
    if (modelStatus.status === "ready") break;
    status.textContent = "Recording locally. Waiting for the GPU model to finish loading…";
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  if (epoch !== liveEpoch || recorder?.state !== "recording") return;
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  liveSocket = new WebSocket(`${scheme}//${location.host}/live?consent=yes&lang=${encodeURIComponent(language.value)}`);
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
      if (update.state === "STOPPED") cleanupLiveTranscript();
      return;
    }
    if (update.type === "unavailable") {
      document.querySelector(".model-state").textContent = "GPU model unavailable";
      status.textContent = `${update.message} Recording continues on this device.`;
      return;
    }
    if (update.type === "ready") {
      try {
        liveContext = new AudioContext({ sampleRate: update.sample_rate });
        await liveContext.resume();
        if (liveContext.sampleRate !== update.sample_rate) throw new Error("Browser could not open the local transcription audio format.");
        await liveContext.audioWorklet.addModule("/static/pcm-capture.js");
        liveCapture = new AudioWorkletNode(liveContext, "pcm-capture");
        liveCapture.port.postMessage({ frameSamples: update.frame_samples });
        liveCapture.port.postMessage({ enabled: true });
        liveStream = mediaStream.clone();
        liveSource = liveContext.createMediaStreamSource(liveStream);
        liveSource.connect(liveCapture);
        liveCapture.connect(liveContext.destination);
        liveCapture.port.onmessage = ({ data: frame }) => {
          if (frame.type === "pcm" && liveSocket?.readyState === WebSocket.OPEN) liveSocket.send(frame.buffer);
        };
        document.querySelector(".model-state").textContent = "Local model active";
        status.textContent = "Recording locally and transcribing live.";
      } catch (reason) {
        error.textContent = reason instanceof Error ? reason.message : "Could not start local transcript audio.";
        error.hidden = false;
      stopLiveTranscript();
      }
    }
    if (update.type === "partial" || update.type === "final") window.meetingTranscript.update(update);
    if (update.type === "error") {
      error.textContent = update.message || "Local transcription failed.";
      error.hidden = false;
    }
  };
  liveSocket.onerror = () => {
    if (liveSocket?.readyState !== WebSocket.CLOSED) status.textContent = "Local transcript connection failed; recording continues.";
  };
  liveSocket.onclose = cleanupLiveTranscript;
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
  liveCapture?.disconnect();
  liveSource?.disconnect();
  liveStream?.getTracks().forEach((track) => track.stop());
  if (liveContext && liveContext.state !== "closed") void liveContext.close();
  liveCapture = undefined;
  liveSource = undefined;
  liveStream = undefined;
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
      : model.status === "loading" ? "Loading model onto GPU…" : "GPU model unavailable";
    badge.title = model.message || "IndicConformer 600M";
    if (model.status === "loading") setTimeout(showModelStatus, 1500);
  } catch {
    badge.textContent = "Waiting for local app…";
    setTimeout(showModelStatus, 1500);
  }
}

// Local model adapters can use these helpers to paint streaming updates.
window.meetingTranscript = {
  update(update) {
    if (lines.querySelector(".empty")) lines.replaceChildren();
    const kind = update.kind || update.type;
    let row = lines.querySelector(".line.pending");
    if (!row) {
      row = document.createElement("article");
      row.className = `line${kind === "partial" ? " pending" : ""}`;
      lines.append(row);
    }
    const speaker = row.querySelector("strong") || document.createElement("strong");
    speaker.textContent = Number.isInteger(update.speaker_id) ? `Speaker ${update.speaker_id + 1}` : "Speaker";
    const text = row.querySelector("p") || document.createElement("p");
    text.textContent = update.text || "";
    if (!speaker.parentElement) row.append(speaker);
    if (!text.parentElement) row.append(text);
    if (kind === "final") row.classList.remove("pending");
    if (kind === "final" && update.text?.trim()) {
      transcriptRows.push({
        time: new Date().toLocaleTimeString(),
        speaker: speaker.textContent,
        text: update.text.trim(),
      });
      downloadTranscript.disabled = false;
    }
  },
};

updateControls();
showModelStatus();
