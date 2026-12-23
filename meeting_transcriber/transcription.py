"""Resident GPU-backed IndicConformer streaming transcription adapter."""

import asyncio
import re
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"
SUPPORTED_LANGUAGES = {
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
}
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
MAX_WINDOW_SECONDS = 15.0
PARTIAL_INTERVAL_SECONDS = 4.0
END_SILENCE_SECONDS = 0.75
VAD_RMS_THRESHOLD = 0.012
MIN_SPEAKER_SECONDS = 0.9
SPEAKER_MATCH_THRESHOLD = 0.46


@dataclass(frozen=True)
class TranscriptUpdate:
    kind: str
    text: str = ""
    speaker_id: int | None = None
    speaker: str | None = None


class LocalSpeakerDiarizer:
    """Assigns stable, session-local IDs using locally computed ECAPA embeddings."""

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
    """Keeps a small set of voice exemplars per speaker for one audio source."""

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
        # Retain a few real turns so a changing centroid does not cause a
        # returning speaker to be split into a new ID after many turns.
        if len(self.prototypes[best]) < 8:
            self.prototypes[best].append(vector)
        return best


class IndicConformerTranscriber:
    """Loads the model once and runs CTC decoding on the CUDA execution provider."""

    def __init__(self):
        import onnxruntime as ort
        import torch
        from transformers import AutoModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install the GPU dependencies and NVIDIA driver.")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CUDA provider; refusing to load the model on CPU.")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            token=None,
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        # The repository's TorchScript preprocessor uses complex tensor ops.
        # On some Windows CUDA/PyTorch builds these fail during JIT kernel
        # compilation, so keep this small audio frontend on CPU. The large
        # encoder and decoder remain ONNX sessions using CUDAExecutionProvider.
        self.model.d = torch.device("cpu")
        preprocessor_path = Path(self.model.config.ts_folder) / "assets" / "preprocessor.ts"
        self.model.models["preprocessor"] = torch.jit.load(
            str(preprocessor_path), map_location=self.model.d
        )
        for name, session in self.model.models.items():
            if name != "preprocessor" and session is not None:
                if "CUDAExecutionProvider" not in session.get_providers():
                    raise RuntimeError(f"IndicConformer component {name} did not load on CUDA.")
        # Speaker embeddings stay in CPU RAM, leaving GPU memory for transcription.
        self.speaker_diarizer = LocalSpeakerDiarizer()
        self.inference_lock = threading.Lock()

        # Warm both the CUDA context and CTC path before marking the model ready.
        with torch.inference_mode(), self.inference_lock:
            self.model(torch.zeros((1, SAMPLE_RATE), device=self.device), "hi", "ctc")
            torch.cuda.synchronize(self.device)

        properties = torch.cuda.get_device_properties(self.device)
        self.device_name = properties.name
        self.vram_total_gb = round(properties.total_memory / (1024**3), 1)

    def _decode(self, pcm: bytes, language: str) -> str:
        import numpy as np

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        waveform = self.torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with self.inference_lock, self.torch.inference_mode():
            output = self.model(waveform, language, "ctc")
            self.torch.cuda.synchronize(self.device)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if isinstance(output, str):
            return output.strip()
        return str(output).strip()

    async def events(
        self, audio_frames: AsyncIterator[bytes], language: str
    ) -> AsyncIterator[TranscriptUpdate]:
        import numpy as np

        if language not in SUPPORTED_LANGUAGES:
            raise ValueError("Select one of the supported Indic languages.")

        buffer = bytearray()
        speaking = False
        silence_samples = 0
        last_partial_at = time.monotonic()
        max_bytes = int(SAMPLE_RATE * MAX_WINDOW_SECONDS) * 2
        overlap_bytes = int(SAMPLE_RATE * 0.75) * 2
        end_silence_samples = int(SAMPLE_RATE * END_SILENCE_SECONDS)
        has_overlap = False
        final_context: list[str] = []
        speakers = SpeakerClusterer(self.speaker_diarizer)

        def remove_overlap(text: str, update_context: bool = False) -> str:
            nonlocal final_context
            words = text.split()
            skip = 0
            if has_overlap and final_context:
                normalize = lambda value: re.sub(r"\W+", "", value, flags=re.UNICODE).casefold()
                previous = [normalize(word) for word in final_context[-12:]]
                current = [normalize(word) for word in words[:12]]
                for size in range(min(len(previous), len(current)), 0, -1):
                    if previous[-size:] == current[:size]:
                        skip = size
                        break
            output = " ".join(words[skip:])
            if update_context:
                final_context = (final_context + words[skip:])[-12:]
            return output

        async for frame in audio_frames:
            samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
            voiced = float(np.sqrt(np.mean(samples * samples))) >= VAD_RMS_THRESHOLD
            if voiced and not speaking:
                speaking = True
                silence_samples = 0
                buffer.clear()
                has_overlap = False
                last_partial_at = time.monotonic()
            if speaking:
                buffer.extend(frame)
                silence_samples = 0 if voiced else silence_samples + len(samples)

                if len(buffer) >= max_bytes:
                    text = await asyncio.to_thread(self._decode, bytes(buffer[:max_bytes]), language)
                    if text:
                        text = remove_overlap(text, update_context=True)
                        if text:
                            speaker_id = await asyncio.to_thread(speakers.identify, bytes(buffer[:max_bytes]))
                            yield TranscriptUpdate("final", text, speaker_id)
                    remainder = buffer[max_bytes - overlap_bytes:]
                    buffer = bytearray(remainder)
                    has_overlap = True
                    last_partial_at = time.monotonic()

                now = time.monotonic()
                if buffer and now - last_partial_at >= PARTIAL_INTERVAL_SECONDS:
                    text = await asyncio.to_thread(self._decode, bytes(buffer[-max_bytes:]), language)
                    if text:
                        partial = remove_overlap(text)
                        if partial:
                            yield TranscriptUpdate("partial", partial)
                    last_partial_at = now

                if silence_samples >= end_silence_samples:
                    if buffer:
                        text = await asyncio.to_thread(self._decode, bytes(buffer[-max_bytes:]), language)
                        if text:
                            text = remove_overlap(text, update_context=True)
                            if text:
                                speaker_id = await asyncio.to_thread(speakers.identify, bytes(buffer[-max_bytes:]))
                                yield TranscriptUpdate("final", text, speaker_id)
                    buffer.clear()
                    speaking = False
                    silence_samples = 0
                    has_overlap = False

        if speaking and buffer:
            text = await asyncio.to_thread(self._decode, bytes(buffer[-max_bytes:]), language)
            if text:
                text = remove_overlap(text, update_context=True)
                if text:
                    speaker_id = await asyncio.to_thread(speakers.identify, bytes(buffer[-max_bytes:]))
                    yield TranscriptUpdate("final", text, speaker_id)

    async def close(self) -> None:
        # Deliberately retain the loaded model for the lifetime of the application.
        return None


def create_transcriber() -> IndicConformerTranscriber:
    return IndicConformerTranscriber()
