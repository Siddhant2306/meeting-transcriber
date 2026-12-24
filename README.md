# Meeting Transcript

Standalone live meeting transcription app. Audio is processed by locally loaded models and is not recorded or saved; there is no Gnani or cloud speech provider integration.

## What it does

- Captures microphone audio only and labels the transcript `ME`.
- Does not record or save meeting audio.
- Downloads finalized transcript lines as a text file.
- Streams audio to the localhost app for live transcription in the detected source language.
- Loads the model once at app startup, warms it up on CUDA, and keeps it resident.
- Transcribes the selected Indic language directly with AI4Bharat IndicConformer on the GPU. No translation or text rewriting is applied.
- Requires NVIDIA CUDA and refuses to fall back to CPU.

## Run on Windows

```powershell
cd C:\Users\Siddhant\meeting-transcipt
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install -r requirements-gpu.txt
python -m uvicorn meeting_transcriber.app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. First startup downloads local IndicConformer ASR model files into the Hugging Face cache. Later starts load the local models from cache. Choose the spoken Indic language before starting. Transcription runs directly through AI4Bharat IndicConformer.

## Transcript states

The live session state machine is `IDLE → CONNECTING → CAPTURING ↔ TRANSCRIBING → FINALIZING → STOPPED`. `ERROR` is terminal for that connection; retrying creates a new connection from `IDLE`. Transitions are validated in `meeting_transcriber/state_machine.py`.

## Project layout

- `meeting_transcriber/app.py` creates the FastAPI app and manages model startup and shutdown.
- `meeting_transcriber/http_routes.py` serves the page and model status.
- `meeting_transcriber/live.py` handles one live microphone WebSocket session.
- `meeting_transcriber/transcription.py` segments audio and emits partial and final transcript updates.
- `meeting_transcriber/speech_model.py` loads and runs AI4Bharat IndicConformer on the GPU.
- `meeting_transcriber/config.py` contains shared model and audio settings.
- `meeting_transcriber/state_machine.py` validates session state transitions.
- `meeting_transcriber/static/app.js` coordinates page controls and the live connection; `audio_capture.js` handles browser audio, and `transcript_view.js` renders and downloads transcript lines.

## GPU setup

`requirements-gpu.txt` installs CUDA 12.8 builds of PyTorch and ONNX Runtime, plus Transformers for ASR. IndicConformer runs on CUDA. If a model fails to load, check `/api/status` in the local app for the startup error.

