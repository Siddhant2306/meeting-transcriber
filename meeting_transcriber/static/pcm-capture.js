class PCMCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.enabled = false;
    this.frameSamples = 512;
    this.frame = new Int16Array(this.frameSamples);
    this.offset = 0;
    this.port.onmessage = ({ data }) => {
      if (Number.isInteger(data.frameSamples) && data.frameSamples >= 128 && data.frameSamples <= 2048) {
        this.frameSamples = data.frameSamples;
        this.frame = new Int16Array(this.frameSamples);
        this.offset = 0;
      } else this.enabled = data.enabled === true;
    };
  }
  process(inputs, outputs) {
    const channels = inputs[0];
    if (this.enabled && channels?.length) {
      const samples = channels[0];
      for (let i = 0; i < samples.length; i++) {
        let value = 0;
        for (const channel of channels) value += channel[i] / channels.length;
        value = Math.max(-1, Math.min(1, value));
        this.frame[this.offset++] = value < 0 ? value * 32768 : value * 32767;
        if (this.offset === this.frameSamples) {
          const frame = this.frame;
          this.frame = new Int16Array(this.frameSamples);
          this.offset = 0;
          this.port.postMessage({ type: "pcm", buffer: frame.buffer }, [frame.buffer]);
        }
      }
    }
    for (const channel of outputs[0] || []) channel.fill(0);
    return true;
  }
}
registerProcessor("pcm-capture", PCMCapture);
