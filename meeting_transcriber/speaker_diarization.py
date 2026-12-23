"""Local speaker embeddings and per-session speaker matching."""

import threading

from .config import SAMPLE_RATE

MIN_SPEAKER_SECONDS = 0.9
SPEAKER_MATCH_THRESHOLD = 0.46


class LocalSpeakerDiarizer:
    """Compute voice embeddings locally with the CPU-resident ECAPA model."""

    def __init__(self):
        from speechbrain.inference.speaker import EncoderClassifier

        self.torch = __import__("torch")
        self.np = __import__("numpy")
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
        )
        self.lock = threading.Lock()

    def embedding(self, pcm: bytes):
        if len(pcm) < SAMPLE_RATE * MIN_SPEAKER_SECONDS * 2:
            return None
        audio = self.np.frombuffer(pcm, dtype=self.np.int16).astype(self.np.float32) / 32768.0
        waveform = self.torch.from_numpy(audio).unsqueeze(0)
        with self.lock, self.torch.inference_mode():
            vector = self.encoder.encode_batch(waveform).squeeze().cpu().numpy().astype(self.np.float32)
        norm = float(self.np.linalg.norm(vector))
        return vector / norm if norm else None


class SpeakerClusterer:
    """Keep voice exemplars for stable speaker IDs within one audio stream."""

    def __init__(self, diarizer: LocalSpeakerDiarizer):
        self.diarizer = diarizer
        self.prototypes = []

    def identify(self, pcm: bytes) -> int | None:
        vector = self.diarizer.embedding(pcm)
        if vector is None:
            return None
        np = self.diarizer.np
        if not self.prototypes:
            self.prototypes.append([vector])
            return 0
        similarities = [
            max(float(np.dot(vector, sample)) for sample in speaker_samples)
            for speaker_samples in self.prototypes
        ]
        best = int(np.argmax(similarities))
        if similarities[best] < SPEAKER_MATCH_THRESHOLD:
            self.prototypes.append([vector])
            return len(self.prototypes) - 1
        if len(self.prototypes[best]) < 8:
            self.prototypes[best].append(vector)
        return best
