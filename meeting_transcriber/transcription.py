"""Streaming audio segmentation and rolling IndicConformer transcription."""

import asyncio
import logging
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .config import (
    END_SILENCE_SECONDS,
    FRAME_SAMPLES,
    MAX_WINDOW_SECONDS,
    SAMPLE_RATE,
    SUPPORTED_LANGUAGES,
    VAD_RMS_THRESHOLD,
)
from .speech_model import IndicConformerASR

logger = logging.getLogger(__name__)
PARTIAL_INTERVAL_SECONDS = 4.0
MIN_PARTIAL_SECONDS = 1.2
PARTIAL_WINDOW_SECONDS = 6.0


@dataclass(frozen=True)
class TranscriptUpdate:
    kind: str
    text: str = ""
    speaker_id: int | None = None
    speaker: str | None = None
    source_language: str | None = None


class StreamingTranscriber:
    """Emit rolling partial and finalized ASR text from microphone audio."""

    def __init__(self, asr: IndicConformerASR):
        self.asr = asr
        self.device_name = asr.device_name
        self.vram_total_gb = asr.vram_total_gb

    def _recognize(self, pcm: bytes, language: str) -> tuple[str, str]:
        return language, self.asr.decode(pcm, language, "ctc")

    def _recognize_final(self, pcm: bytes, language: str) -> tuple[str, str]:
        return language, self.asr.decode(pcm, language, "rnnt")

    @staticmethod
    def _limit_repeated_words(text: str, limit: int = 3) -> str:
        """Trim obvious decoder loops while keeping short intentional repeats."""
        words = text.split()
        kept: list[str] = []
        previous = ""
        run = 0
        for word in words:
            normalized = re.sub(r"[^\w]", "", word, flags=re.UNICODE).casefold()
            if normalized and normalized == previous:
                run += 1
            else:
                previous = normalized
                run = 1
            if not normalized or run <= limit:
                kept.append(word)
        return " ".join(kept)

    async def events(
        self, audio_frames: AsyncIterator[bytes], language: str
    ) -> AsyncIterator[TranscriptUpdate]:
        import numpy as np

        if language not in SUPPORTED_LANGUAGES:
            raise ValueError("Select a supported Indic language before starting.")

        buffer = bytearray()
        # Keep a short lead-in so the first consonant isn't lost while VAD
        # waits for the RMS level to cross its speech threshold.
        pre_roll = deque(maxlen=max(1, round(0.32 * SAMPLE_RATE / FRAME_SAMPLES)))
        speaking = False
        silence_samples = 0
        max_bytes = int(SAMPLE_RATE * MAX_WINDOW_SECONDS) * 2
        overlap_bytes = int(SAMPLE_RATE * 0.75) * 2
        end_silence_samples = int(SAMPLE_RATE * END_SILENCE_SECONDS)
        has_overlap = False
        final_context: list[str] = []
        last_partial_at = 0.0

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
            rms = float(np.sqrt(np.mean(samples * samples)))
            voiced = rms >= VAD_RMS_THRESHOLD
            if not speaking:
                pre_roll.append(frame)
            if voiced and not speaking:
                speaking = True
                silence_samples = 0
                buffer = bytearray(b"".join(pre_roll))
                pre_roll.clear()
                has_overlap = False
                last_partial_at = time.monotonic()
                logger.info("speech started language=%s rms=%.4f", language, rms)
            elif not speaking:
                continue
            else:
                buffer.extend(frame)
            silence_samples = 0 if voiced else silence_samples + len(samples)
            elapsed_audio = len(buffer) / (SAMPLE_RATE * 2)
            now = time.monotonic()

            if elapsed_audio >= MIN_PARTIAL_SECONDS and now - last_partial_at >= PARTIAL_INTERVAL_SECONDS:
                partial_bytes = int(SAMPLE_RATE * PARTIAL_WINDOW_SECONDS) * 2
                segment = bytes(buffer[-min(max_bytes, partial_bytes):])
                started = time.perf_counter()
                source_language, text = await asyncio.to_thread(self._recognize, segment, language)
                elapsed = time.perf_counter() - started
                partial = self._limit_repeated_words(remove_overlap(text))
                logger.info(
                    "ASR partial language=%s audio_seconds=%.2f latency_seconds=%.2f chars=%d",
                    source_language, len(segment) / (SAMPLE_RATE * 2), elapsed, len(partial),
                )
                if partial:
                    yield TranscriptUpdate("partial", partial, None, "ME · draft", source_language)
                else:
                    logger.warning("ASR partial was empty language=%s", language)
                last_partial_at = time.monotonic()

            if len(buffer) >= max_bytes:
                segment = bytes(buffer[:max_bytes])
                started = time.perf_counter()
                source_language, text = await asyncio.to_thread(self._recognize_final, segment, language)
                elapsed = time.perf_counter() - started
                final_text = self._limit_repeated_words(remove_overlap(text, update_context=True))
                logger.info(
                    "ASR final window language=%s audio_seconds=%.2f latency_seconds=%.2f chars=%d",
                    source_language, len(segment) / (SAMPLE_RATE * 2), elapsed, len(final_text),
                )
                if final_text:
                    yield TranscriptUpdate("final", final_text, None, "ME", source_language)
                buffer = bytearray(buffer[max_bytes - overlap_bytes:])
                has_overlap = True
                last_partial_at = time.monotonic()

            if silence_samples >= end_silence_samples:
                if buffer:
                    segment = bytes(buffer[-max_bytes:])
                    started = time.perf_counter()
                    source_language, text = await asyncio.to_thread(self._recognize_final, segment, language)
                    elapsed = time.perf_counter() - started
                    final_text = self._limit_repeated_words(remove_overlap(text, update_context=True))
                    logger.info(
                        "ASR final utterance language=%s audio_seconds=%.2f latency_seconds=%.2f chars=%d",
                        source_language, len(segment) / (SAMPLE_RATE * 2), elapsed, len(final_text),
                    )
                    if final_text:
                        yield TranscriptUpdate("final", final_text, None, "ME", source_language)
                logger.info("speech ended language=%s", language)
                buffer.clear()
                speaking = False
                silence_samples = 0
                has_overlap = False
                pre_roll.clear()

        if speaking and buffer:
            segment = bytes(buffer[-max_bytes:])
            started = time.perf_counter()
            source_language, text = await asyncio.to_thread(self._recognize_final, segment, language)
            elapsed = time.perf_counter() - started
            final_text = self._limit_repeated_words(remove_overlap(text, update_context=True))
            logger.info(
                "ASR final on stop language=%s audio_seconds=%.2f latency_seconds=%.2f chars=%d",
                source_language, len(segment) / (SAMPLE_RATE * 2), elapsed, len(final_text),
            )
            if final_text:
                yield TranscriptUpdate("final", final_text, None, "ME", source_language)

    async def close(self) -> None:
        return None


def create_transcriber() -> StreamingTranscriber:
    return StreamingTranscriber(IndicConformerASR())

