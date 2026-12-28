"""Local Srota Hinglish ASR with IndicXlit Hindi-to-Latin romanization."""

import logging
import argparse
import re
import threading
import time
import unicodedata

from .config import ASR_MODEL_ID, SAMPLE_RATE

logger = logging.getLogger(__name__)

_XLIT_LANGUAGE_CODES = {"hi": "hi"}

_COMMON_HINDI_ROMANIZATION = {
    "अच्छा": "accha", "ठीक": "theek", "के": "ke", "की": "ki",
    "को": "ko", "तो": "to", "ये": "ye", "यह": "yeh", "है": "hai",
    "हैं": "hain", "नहीं": "nahi", "कोई": "koi", "शायद": "shayad",
    "देता": "deta", "देती": "deti", "देते": "dete", "में": "mein",
    "और": "aur", "हूं": "hoon", "हूँ": "hoon", "आपकी": "aapki",
    "समझता": "samajhta",
}


def _unicode_tokens(text: str) -> list[str]:
    """Split text without separating Indic letters from their vowel marks."""
    tokens: list[str] = []
    current: list[str] = []
    current_kind: str | None = None
    for char in text:
        category = unicodedata.category(char)
        kind = "word" if category.startswith(("L", "M")) else "space" if char.isspace() else "other"
        if current and kind != current_kind:
            tokens.append("".join(current))
            current.clear()
        current.append(char)
        current_kind = kind
    if current:
        tokens.append("".join(current))
    return tokens


class IndicConformerASR:
    """Keep the transcription adapter interface while using local Srota."""

    def __init__(self):
        import torch
        from ai4bharat.transliteration import XlitEngine
        from qwen_asr import Qwen3ASRModel

        self.torch = torch
        use_cuda = torch.cuda.is_available()
        self.device = "cuda:0" if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
            torch.float16 if use_cuda else torch.float32
        )
        model_started = time.perf_counter()
        logger.info("loading Srota ASR model=%s device=%s dtype=%s", ASR_MODEL_ID, self.device, dtype)
        try:
            # Srota's trusted checkpoint stores argparse.Namespace metadata.
            # PyTorch 2.6+ blocks that class under weights_only by default, so
            # allow only this metadata type for the duration of model loading.
            with torch.serialization.safe_globals([argparse.Namespace]):
                self.model = Qwen3ASRModel.from_pretrained(
                    ASR_MODEL_ID,
                    dtype=dtype,
                    device_map=self.device,
                )
        except (RuntimeError, MemoryError):
            if not use_cuda:
                raise
            logger.exception("Srota GPU load failed; retrying on CPU")
            torch.cuda.empty_cache()
            self.device = "cpu"
            with torch.serialization.safe_globals([argparse.Namespace]):
                self.model = Qwen3ASRModel.from_pretrained(
                    ASR_MODEL_ID,
                    dtype=torch.float32,
                    device_map="cpu",
                )

        self.inference_lock = threading.Lock()
        xlit_started = time.perf_counter()
        logger.info("loading IndicXlit romanizer")
        # IndicXlit loads a trusted Fairseq checkpoint through torch.load too.
        with torch.serialization.safe_globals([argparse.Namespace]):
            self.xlit = XlitEngine(src_script_type="indic", beam_width=4, rescore=False)
        self._romanize_cache: dict[tuple[str, str], str] = {}

        if self.device.startswith("cuda"):
            properties = torch.cuda.get_device_properties(0)
            self.device_name = properties.name
            self.vram_total_gb = round(properties.total_memory / (1024**3), 1)
        else:
            self.device_name = "CPU"
            self.vram_total_gb = None
        logger.info(
            "speech models ready ASR=Srota device=%s load_seconds=%.2f xlit_load_seconds=%.2f",
            self.device_name,
            time.perf_counter() - model_started,
            time.perf_counter() - xlit_started,
        )

    def _romanize(self, text: str, language: str) -> str:
        xlit_language = _XLIT_LANGUAGE_CODES.get(language)
        if not xlit_language:
            return text
        tokens = _unicode_tokens(text)
        result = list(tokens)
        pending: dict[str, list[int]] = {}
        for index, token in enumerate(tokens):
            if not token or not any(ord(char) > 127 and char.isalpha() for char in token):
                continue
            cached = self._romanize_cache.get((xlit_language, token))
            if cached is not None:
                result[index] = cached
                continue
            pending.setdefault(token, []).append(index)

        if not pending:
            return "".join(result)

        source_words = list(pending)
        try:
            batch = self.xlit.batch_transliterate_words(
                source_words, src_lang=xlit_language, tgt_lang="en", topk=1
            )
            candidates = batch[0] if batch and isinstance(batch[0], list) else batch
            if len(candidates) != len(source_words):
                raise ValueError(
                    f"IndicXlit batch size mismatch: {len(source_words)} inputs, {len(candidates)} outputs"
                )
        except Exception:
            logger.exception("IndicXlit batch failed language=%s words=%d; retrying word by word", language, len(source_words))
            candidates = []
            try:
                for token in source_words:
                    word_candidates = self.xlit.translit_word(token, lang_code=xlit_language, topk=1)
                    if isinstance(word_candidates, dict):
                        word_candidates = word_candidates.get(xlit_language, [])
                    candidates.append(word_candidates[0] if word_candidates else token)
            except Exception:
                logger.exception("IndicXlit word fallback failed language=%s", language)
                candidates = source_words

        for token, candidate in zip(source_words, candidates):
            model_output = unicodedata.normalize("NFKC", str(candidate)).replace("\ufffd", "")
            logger.info(
                "IndicXlit word handoff source_language=%s model_language=%s input=%r output=%r",
                language, xlit_language, token, model_output,
            )
            converted = _COMMON_HINDI_ROMANIZATION.get(token, model_output)
            if converted != model_output:
                logger.info(
                    "Hinglish spelling normalization input=%r xlit=%r output=%r",
                    token, model_output, converted,
                )
            self._romanize_cache[(xlit_language, token)] = converted
            for index in pending[token]:
                result[index] = converted
        return "".join(result)

    def decode_with_raw(self, pcm: bytes, language: str, strategy: str = "final") -> tuple[str, str]:
        import numpy as np

        input_audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        input_rms = float(np.sqrt(np.mean(input_audio * input_audio))) if input_audio.size else 0.0
        input_peak = float(np.max(np.abs(input_audio))) if input_audio.size else 0.0
        silence_ratio = float(np.mean(np.abs(input_audio) < 0.001)) if input_audio.size else 1.0
        logger.info(
            "Srota PCM input samples=%d seconds=%.2f rms=%.5f peak=%.5f near_silence=%.1f%%",
            input_audio.size, len(pcm) / (SAMPLE_RATE * 2), input_rms, input_peak, silence_ratio * 100,
        )
        if input_peak >= 0.995:
            logger.warning("Srota input reaches digital full scale peak=%.5f; lower Windows microphone gain if repeated", input_peak)

        decode_started = time.perf_counter()
        with self.inference_lock, self.torch.inference_mode():
            # Srota is trained with a language-agnostic prefix for Hindi-English
            # Hinglish. Keep Hindi in Devanagari and English in Latin at this stage.
            results = self.model.transcribe(audio=(input_audio, SAMPLE_RATE), language=None)
        decode_seconds = time.perf_counter() - decode_started
        result = results[0] if results else None
        raw_output = str(getattr(result, "text", "") or "").strip()
        detected_language = getattr(result, "language", None)
        logger.info(
            "Srota transcript path=%s detected_language=%s text=%r",
            strategy, detected_language, raw_output[:240],
        )
        logger.info("Srota text sent to IndicXlit language=hi text=%r", raw_output[:240])
        romanize_started = time.perf_counter()
        romanized = self._romanize(raw_output, language)
        romanize_seconds = time.perf_counter() - romanize_started
        logger.info(
            "IndicXlit transcript language=%s text=%r",
            language, romanized[:240],
        )
        logger.info(
            "speech pipeline timings ASR=Srota path=%s device=%s audio_seconds=%.2f decode_seconds=%.2f romanize_seconds=%.2f source_chars=%d output_chars=%d",
            strategy, self.device, len(pcm) / (SAMPLE_RATE * 2), decode_seconds,
            romanize_seconds, len(raw_output), len(romanized),
        )
        return raw_output, romanized

    def decode(self, pcm: bytes, language: str, strategy: str = "final") -> str:
        """Return the romanized transcript for compatibility with older callers."""
        _, romanized = self.decode_with_raw(pcm, language, strategy)
        return romanized
