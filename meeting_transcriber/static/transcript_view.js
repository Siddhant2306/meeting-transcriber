export function createTranscriptView(lines, downloadButton) {
  const rows = [];
  const pendingRows = new Map();
  let activeRow = null;

  function reset() {
    rows.length = 0;
    pendingRows.clear();
    activeRow = null;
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
    const label = update.speaker || (Number.isInteger(update.speaker_id)
      ? `Speaker ${update.speaker_id + 1}`
      : "Speaker");
    const textValue = update.text?.trim();
    if (!textValue) return;

    if (kind === "partial") {
      let row = pendingRows.get(streamId);
      if (!row) {
        row = makeRow(streamId, label, textValue, true);
        pendingRows.set(streamId, row);
      } else {
        row.speaker.textContent = label;
        row.text.textContent = textValue;
      }
      return;
    }
    if (kind !== "final") return;

    const pending = pendingRows.get(streamId);
    pendingRows.delete(streamId);
    if (activeRow?.speakerLabel === label) {
      activeRow.textValue += ` ${textValue}`;
      activeRow.text.textContent = activeRow.textValue;
      pending?.element.remove();
      rows[activeRow.rowIndex].text = activeRow.textValue;
    } else {
      const row = pending || makeRow(streamId, label, textValue, false);
      row.element.classList.remove("pending");
      row.speaker.textContent = label;
      row.text.textContent = textValue;
      const transcriptRow = {
        time: new Date().toLocaleTimeString(),
        speaker: label,
        text: textValue,
      };
      rows.push(transcriptRow);
      activeRow = {
        speakerLabel: label,
        textValue,
        text: row.text,
        rowIndex: rows.length - 1,
      };
    }
    if (rows.length) {
      downloadButton.disabled = false;
    }
  }

  function makeRow(streamId, label, textValue, pending) {
    const element = document.createElement("article");
    element.className = `line${pending ? " pending" : ""}`;
    element.dataset.streamId = streamId;
    const speaker = document.createElement("strong");
    speaker.textContent = label;
    const text = document.createElement("p");
    text.textContent = textValue;
    element.append(speaker, text);
    lines.append(element);
    return { element, speaker, text };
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
