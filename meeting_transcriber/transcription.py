"""Streaming audio segmentation and transcript event orchestration."""

import asyncio
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .config import (
    END_SILENCE_SECONDS,
    MAX_WINDOW_SECONDS,
    PARTIAL_INTERVAL_SECONDS,
    SAMPLE_RATE,
    SUPPORTED_LANGUAGES,
    VAD_RMS_THRESHOLD,
)
from .speaker_diarization import LocalSpeakerDiarizer, SpeakerClusterer
from .speech_model import IndicConformerASR


@dataclass(frozen=True)
class TranscriptUpdate:
    kind: str
    text: str = ""
    speaker_id: int | None = None
    speaker: str | None = None


class StreamingTranscriber:
    """Segment PCM audio and combine ASR with per-session speaker labels."""

    def __init__(self, asr: IndicConformerASR, diarizer: LocalSpeakerDiarizer):
        self.asr = asr
        self.speaker_diarizer = diarizer
        self.device_name = asr.device_name
        self.vram_total_gb = asr.vram_total_gb

    def _decode(self, pcm: bytes, language: str) -> str:
        return self.asr.decode(pcm, language)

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


def create_transcriber() -> StreamingTranscriber:
    return StreamingTranscriber(IndicConformerASR(), LocalSpeakerDiarizer())
