"""Local Whisper Small speech recognition with IndicXlit romanization."""

import logging
import threading
import time
import unicodedata

logger = logging.getLogger(__name__)

_XLIT_LANGUAGE_CODES = {
    "as": "as", "bn": "bn", "brx": "brx", "gu": "gu", "hi": "hi",
    "kn": "kn", "ks": "ks", "kok": "gom", "mai": "mai", "ml": "ml",
    "mni": "mni", "mr": "mr", "ne": "ne", "or": "or", "pa": "pa",
    "sa": "sa", "sd": "sd", "ta": "ta", "te": "te", "ur": "ur",
}

_COMMON_HINDI_ROMANIZATION_FIXES = {
    "achchha": "accha",
    "thheek": "theek",
    "haye": "hai",
    "aapaki": "aapki",
    "samajhata": "samajhta",
    "huun": "hoon",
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
    """Keep the existing decode interface while using local Whisper and Xlit."""

    def __init__(self):
        import argparse
        import torch
        import whisper
        from ai4bharat.transliteration import XlitEngine

        # IndicXlit v1 checkpoints store argparse.Namespace metadata. PyTorch
        # 2.6+ defaults to weights_only=True; allow this metadata class before
        # loading the trusted, locally downloaded IndicXlit checkpoint.
        torch.serialization.add_safe_globals([argparse.Namespace])

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_started = time.perf_counter()
        logger.info("loading Whisper Small device=%s", self.device)
        try:
            self.model = whisper.load_model("small", device=self.device)
        except (RuntimeError, MemoryError):
            if self.device != "cuda":
                raise
            torch.cuda.empty_cache()
            self.device = "cpu"
            self.model = whisper.load_model("small", device=self.device)
        self.model.eval()
        self.inference_lock = threading.Lock()
        xlit_started = time.perf_counter()
        logger.info("loading IndicXlit romanizer")
        self.xlit = XlitEngine(src_script_type="indic", beam_width=4, rescore=False)
        self._romanize_cache: dict[tuple[str, str], str] = {}

        if self.device == "cuda":
            properties = torch.cuda.get_device_properties(0)
            self.device_name = properties.name
            self.vram_total_gb = round(properties.total_memory / (1024**3), 1)
        else:
            self.device_name = "CPU"
            self.vram_total_gb = None
        logger.info(
            "speech models ready device=%s load_seconds=%.2f xlit_load_seconds=%.2f",
            self.device_name,
            time.perf_counter() - model_started,
            time.perf_counter() - xlit_started,
        )

    def _romanize(self, text: str, language: str) -> str:
        xlit_language = _XLIT_LANGUAGE_CODES.get(language)
        if not xlit_language:
            return text
        result = []
        for token in _unicode_tokens(text):
            if not token or not any(ord(char) > 127 and char.isalpha() for char in token):
                result.append(token)
                continue
            try:
                key = (xlit_language, token)
                cached = self._romanize_cache.get(key)
                if cached is not None:
                    result.append(cached)
                    continue
                candidates = self.xlit.translit_word(token, lang_code=xlit_language, topk=1)
                if isinstance(candidates, dict):
                    candidates = candidates.get(xlit_language, [])
                converted = candidates[0] if candidates else token
                converted = unicodedata.normalize("NFKC", str(converted)).replace("\ufffd", "")
                if language == "hi":
                    converted = _COMMON_HINDI_ROMANIZATION_FIXES.get(converted.casefold(), converted)
                logger.info(
                    "IndicXlit word handoff source_language=%s model_language=%s input=%r output=%r",
                    language, xlit_language, token, converted,
                )
                self._romanize_cache[key] = converted
                result.append(converted)
            except (KeyError, TypeError, ValueError):
                result.append(token)
        return "".join(result)

    def decode(self, pcm: bytes, language: str, strategy: str = "ctc") -> str:
        import numpy as np
        import whisper

        input_audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        input_rms = float(np.sqrt(np.mean(input_audio * input_audio))) if input_audio.size else 0.0
        input_peak = float(np.max(np.abs(input_audio))) if input_audio.size else 0.0
        silence_ratio = float(np.mean(np.abs(input_audio) < 0.001)) if input_audio.size else 1.0
        logger.info(
            "Whisper PCM input language=%s samples=%d seconds=%.2f rms=%.5f peak=%.5f near_silence=%.1f%%",
            language, input_audio.size, len(pcm) / 32000, input_rms, input_peak, silence_ratio * 100,
        )
        if input_rms < 0.003 or silence_ratio > 0.85:
            logger.warning(
                "Whisper input is very quiet language=%s rms=%.5f near_silence=%.1f%%; check selected Windows microphone and input gain",
                language, input_rms, silence_ratio * 100,
            )
        audio = whisper.pad_or_trim(input_audio)
        mel = whisper.log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels).to(self.device)
        options = whisper.DecodingOptions(
            language=language if language in whisper.tokenizer.LANGUAGES else None,
            task="transcribe",
            temperature=0.0,
            # Keep draft updates fast; use a modest beam only for finalized speech.
            beam_size=3 if strategy == "rnnt" else None,
            fp16=self.device == "cuda",
        )
        decode_started = time.perf_counter()
        with self.inference_lock, self.torch.inference_mode():
            output = whisper.decode(self.model, mel, options).text.strip()
        decode_seconds = time.perf_counter() - decode_started
        logger.info(
            "Whisper transcript language=%s text=%r",
            language, output[:240],
        )
        romanize_started = time.perf_counter()
        romanized = self._romanize(output, language)
        logger.info(
            "IndicXlit transcript language=%s text=%r",
            language, romanized[:240],
        )
        logger.info(
            "speech pipeline timings strategy=%s language=%s device=%s audio_seconds=%.2f decode_seconds=%.2f romanize_seconds=%.2f source_chars=%d output_chars=%d",
            strategy, language, self.device, len(pcm) / 32000, decode_seconds,
            time.perf_counter() - romanize_started, len(output), len(romanized),
        )
        return romanized
