# Meeting Transcript

Standalone live meeting transcription app. Only microphone audio is processed locally; no screen or meeting-tab audio is captured, and audio is not saved.

## What it does

- Captures microphone audio only and labels it `ME`.
- Does not record or save meeting audio.
- Downloads finalized transcript lines as a text file.
- Streams audio to the localhost app for live transcription in the detected source language.
- Loads Whisper Small once at app startup and keeps it resident; it uses CUDA when available and falls back to CPU if the GPU is out of memory.
- Uses local Whisper Small for speech recognition and AI4Bharat IndicXlit to romanize supported Indic scripts.

## Run on Windows

```powershell
cd C:\Users\Siddhant\meeting-transcipt
py -3.10 -m venv .venv310
.venv310\Scripts\Activate.ps1
python -m pip install "pip<24.1"
python -m pip install --no-cache-dir -r requirements.txt
python -m uvicorn meeting_transcriber.app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. First startup downloads Whisper Small weights and IndicXlit resources; later starts use the local cache. Choose the spoken Indic language before starting. Whisper Small transcribes locally; IndicXlit romanizes supported Indic-language output. The audio capture and live transcript flow remain unchanged.

## Transcript states

The live session state machine is `IDLE → CONNECTING → CAPTURING ↔ TRANSCRIBING → FINALIZING → STOPPED`. `ERROR` is terminal for that connection; retrying creates a new connection from `IDLE`. Transitions are validated in `meeting_transcriber/state_machine.py`.

## Project layout

- `meeting_transcriber/app.py` creates the FastAPI app and manages model startup and shutdown.
- `meeting_transcriber/http_routes.py` serves the page and model status.
- `meeting_transcriber/live.py` handles one live WebSocket session and handles microphone PCM and transcript updates.
- `meeting_transcriber/transcription.py` segments audio and emits partial and final transcript updates.

- `meeting_transcriber/speech_model.py` loads Whisper Small and IndicXlit and adapts them to the existing streaming transcription interface.
- `meeting_transcriber/config.py` contains shared model and audio settings.
- `meeting_transcriber/state_machine.py` validates session state transitions.
- `meeting_transcriber/static/app.js` coordinates page controls and the live connection; `audio_capture.js` handles browser audio, and `transcript_view.js` renders and downloads transcript lines.

## GPU setup

Install the full dependency set with `python -m pip install -r requirements.txt`. IndicXlit currently depends on Fairseq and TensorFlow Addons, so use Python 3.10 and pip below 24.1; the project's earlier Python 3.13 environment cannot install that dependency chain reliably. `requirements-gpu.txt` remains as an alias to `requirements.txt`. Whisper uses CUDA when available and falls back to CPU if GPU loading runs out of memory. If a model fails to load, check `/api/status` in the local app for the startup error.
