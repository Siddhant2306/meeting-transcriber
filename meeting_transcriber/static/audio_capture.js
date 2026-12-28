export async function requestAudioInputs() {
  const microphoneBase = { channelCount: { ideal: 1 } };
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        ...microphoneBase,
        noiseSuppression: { exact: true },
        echoCancellation: { exact: true },
        autoGainControl: { exact: false },
      },
      video: false,
    });
    console.info("[audio] required noise suppression and echo cancellation enabled; automatic gain disabled");
  } catch (reason) {
    if (!["OverconstrainedError", "NotSupportedError", "TypeError"].includes(reason?.name)) {
      throw reason;
    }
    console.warn("[audio] required microphone processing was unavailable; retrying with browser preferences", reason);
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        ...microphoneBase,
        noiseSuppression: { ideal: true },
        echoCancellation: { ideal: true },
        autoGainControl: { ideal: false },
      },
      video: false,
    });
  }
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach((track) => track.stop());
    throw new Error("No microphone audio track is available. Check the Windows microphone input.");
  }
  const tracks = stream.getAudioTracks();
  console.info("[audio] microphone permission granted", tracks.map((track) => ({
    label: track.label,
    settings: track.getSettings(),
  })));
  return [{ id: 1, stream }];
}

export function stopAudioInputs(inputs) {
  for (const { stream } of inputs) stream.getTracks().forEach((track) => track.stop());
}

export async function connectPcmSources(context, inputs, frameSamples, onFrame) {
  const sources = [];
  const processors = [];
  const muteNodes = [];
  for (const input of inputs) {
    const source = context.createMediaStreamSource(input.stream);
    const processor = context.createScriptProcessor(frameSamples, 1, 1);
    const mute = context.createGain();
    mute.gain.value = 0;
    processor.onaudioprocess = (event) => {
      const samples = event.inputBuffer.getChannelData(0);
      const pcm = new Int16Array(samples.length);
      let energy = 0;
      for (let i = 0; i < samples.length; i++) {
        const value = Math.max(-1, Math.min(1, samples[i]));
        energy += value * value;
        pcm[i] = value < 0 ? value * 32768 : value * 32767;
      }
      onFrame(input.id, pcm.buffer, Math.sqrt(energy / samples.length));
      for (let channel = 0; channel < event.outputBuffer.numberOfChannels; channel++) {
        event.outputBuffer.getChannelData(channel).fill(0);
      }
    };
    source.connect(processor);
    processor.connect(mute);
    mute.connect(context.destination);
    sources.push(source);
    processors.push(processor);
    muteNodes.push(mute);
  }
  console.info(`[audio] microphone PCM capture connected at ${context.sampleRate} Hz`);
  return () => {
    for (const processor of processors) {
      processor.onaudioprocess = null;
      processor.disconnect();
    }
    sources.forEach((source) => source.disconnect());
    muteNodes.forEach((mute) => mute.disconnect());
  };
}

