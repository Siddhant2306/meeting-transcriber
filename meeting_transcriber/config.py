"""Shared model and audio settings."""

ASR_MODEL_ID = "moorlee/qwen3-asr-0.6b-hinglish"
# Srota is a Hindi-English Hinglish ASR, not a multilingual Indic recognizer.
SUPPORTED_LANGUAGES = {"hi"}
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
MAX_WINDOW_SECONDS = 20.0
MAX_AUDIO_QUEUE_SECONDS = 30.0
END_SILENCE_SECONDS = 0.9
VAD_RMS_THRESHOLD = 0.008
