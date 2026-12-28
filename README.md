# Meeting Transcript

Standalone live meeting transcription app. Only microphone audio is processed locally; no screen or meeting-tab audio is captured, and audio is not saved.

## What it does

- Captures microphone audio only and labels it `ME`.
- Does not record or save meeting audio.
- Downloads finalized transcript lines as a text file.
- Streams audio to the localhost app for live transcription in the detected source language.
- Loads Srota once at app startup and keeps it resident; it uses CUDA when available and falls back to CPU if the GPU is out of memory.
- Uses local Srota for Hindi-English Hinglish speech recognition and AI4Bharat IndicXlit to romanize Hindi words.

## Run on Windows

```powershell
cd C:\Users\Siddhant\meeting-transcipt
py -3.10 -m venv .venv310
.venv310\Scripts\Activate.ps1
python -m pip install "pip<24.1"
python -m pip install --no-cache-dir -r requirements.txt
python -m uvicorn meeting_transcriber.app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. First startup downloads Srota weights and IndicXlit resources; later starts use the local cache. Select Hindi + English (Hinglish) before starting. Srota transcribes Hindi-English speech locally; IndicXlit romanizes Hindi-script words. Srota is not the Gujarati or Marathi recognizer.

## Transcript states

The live session state machine is `IDLE → CONNECTING → CAPTURING ↔ TRANSCRIBING → FINALIZING → STOPPED`. `ERROR` is terminal for that connection; retrying creates a new connection from `IDLE`. Transitions are validated in `meeting_transcriber/state_machine.py`.

## Project layout

- `meeting_transcriber/app.py` creates the FastAPI app and manages model startup and shutdown.
- `meeting_transcriber/http_routes.py` serves the page and model status.
- `meeting_transcriber/live.py` handles one live WebSocket session and handles microphone PCM and transcript updates.
- `meeting_transcriber/transcription.py` segments audio and emits finalized transcript updates with both raw Srota text and romanized Hinglish.

- `meeting_transcriber/speech_model.py` loads Srota and IndicXlit and adapts them to the existing streaming transcription interface.
- `meeting_transcriber/config.py` contains shared model and audio settings.
- `meeting_transcriber/state_machine.py` validates session state transitions.
- `meeting_transcriber/static/app.js` coordinates page controls and the live connection; `audio_capture.js` handles browser audio, and `transcript_view.js` renders and downloads transcript lines.

The app avoids repeated draft inference so Srota can spend its available GPU time on full transcript segments. It buffers up to 30 seconds of microphone PCM during inference; transcript updates can arrive after a segment is finalized rather than as a continuously changing draft. The page shows the raw Srota output separately from the IndicXlit Hinglish output.

## GPU setup

Install the full dependency set with `python -m pip install -r requirements.txt`. IndicXlit currently depends on Fairseq and TensorFlow Addons, so use Python 3.10 and pip below 24.1; the project's earlier Python 3.13 environment cannot install that dependency chain reliably. `requirements-gpu.txt` remains as an alias to `requirements.txt`. Srota uses CUDA when available and falls back to CPU if GPU loading runs out of memory. If a model fails to load, check `/api/status` in the local app for the startup error.
