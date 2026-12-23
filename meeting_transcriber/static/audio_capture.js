export async function requestAudioInputs(mode) {
  const inputs = [];
  try {
    if (mode === "tab-mic" || mode === "tab") {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
      inputs.push({ id: 0, stream });
      if (!stream.getAudioTracks().length) {
        throw new Error("No meeting audio was shared. Start again and enable Share tab audio.");
      }
    }
    if (mode === "tab-mic" || mode === "microphone") {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      inputs.push({ id: 1, stream });
    }
    return inputs;
  } catch (error) {
    stopAudioInputs(inputs);
    throw error;
  }
}

export function stopAudioInputs(inputs) {
  for (const { stream } of inputs) {
    stream.getTracks().forEach((track) => track.stop());
  }
}

export async function connectPcmSources(context, inputs, frameSamples, onFrame) {
  await context.audioWorklet.addModule("/static/pcm-capture.js");
  const sources = [];
  const captures = [];
  for (const input of inputs) {
    const capture = new AudioWorkletNode(context, "pcm-capture");
    capture.port.postMessage({ frameSamples });
    capture.port.postMessage({ enabled: true });
    const source = context.createMediaStreamSource(input.stream);
    source.connect(capture);
    capture.connect(context.destination);
    capture.port.onmessage = ({ data }) => {
      if (data.type === "pcm") onFrame(input.id, data.buffer);
    };
    sources.push(source);
    captures.push(capture);
  }
  return () => {
    captures.forEach((capture) => capture.disconnect());
    sources.forEach((source) => source.disconnect());
  };
}
