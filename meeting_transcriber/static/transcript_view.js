export function createTranscriptView(lines, downloadButton) {
  const rows = [];

  function reset() {
    rows.length = 0;
    downloadButton.disabled = true;
    lines.replaceChildren(Object.assign(document.createElement("p"), {
      className: "empty",
      textContent: "Transcript lines will appear here.",
    }));
  }

  function update(update) {
    if (lines.querySelector(".empty")) lines.replaceChildren();
    const kind = update.kind || update.type;
    const streamId = String(update.stream_id ?? "default");
    let row = [...lines.querySelectorAll(".line.pending")]
      .find((item) => item.dataset.streamId === streamId);
    if (!row) {
      row = document.createElement("article");
      row.className = `line${kind === "partial" ? " pending" : ""}`;
      row.dataset.streamId = streamId;
      lines.append(row);
    }
    let speaker = row.querySelector("strong");
    if (!speaker) {
      speaker = document.createElement("strong");
      row.append(speaker);
    }
    speaker.textContent = update.speaker || (Number.isInteger(update.speaker_id)
      ? `Speaker ${update.speaker_id + 1}`
      : "Speaker");
    let text = row.querySelector("p");
    if (!text) {
      text = document.createElement("p");
      row.append(text);
    }
    text.textContent = update.text || "";
    if (kind === "final") row.classList.remove("pending");
    if (kind === "final" && update.text?.trim()) {
      rows.push({
        time: new Date().toLocaleTimeString(),
        speaker: speaker.textContent,
        text: update.text.trim(),
      });
      downloadButton.disabled = false;
    }
  }

  function download() {
    if (!rows.length) return;
    const content = rows.map((line) => `[${line.time}] ${line.speaker}: ${line.text}`).join("\n");
    const url = URL.createObjectURL(new Blob([content], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "meeting-transcript.txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  downloadButton.addEventListener("click", download);
  reset();
  return { reset, update };
}
