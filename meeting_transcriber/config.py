"""Shared model and audio settings."""

ASR_MODEL_ID = "openai/whisper-small + AI4Bharat IndicXlit"
SUPPORTED_LANGUAGES = {
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
}
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
MAX_WINDOW_SECONDS = 20.0
END_SILENCE_SECONDS = 0.9
VAD_RMS_THRESHOLD = 0.008
