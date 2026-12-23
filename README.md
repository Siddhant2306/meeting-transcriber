# Meeting Transcript

Standalone local meeting audio recording and live transcription app. Audio is processed by the locally loaded AI4Bharat IndicConformer model; there is no Gnani or cloud speech provider integration.

## What it does

- Captures microphone audio or shared meeting tab audio in the browser.
- Saves an audio-only local WebM recording when you stop.
- Downloads finalized transcript lines as a text file.
- Streams audio to the localhost app for live IndicConformer CTC transcription.
- Loads the model once at app startup, warms it up on CUDA, and keeps it resident.
- Detects recurring voices locally and labels transcript lines Speaker 1, Speaker 2, and so on. Speaker IDs reset for each live meeting.
- Runs the speaker embedding model on CPU and keeps it in memory, so it does not compete with IndicConformer for GPU memory.
- Requires NVIDIA CUDA and refuses to fall back to CPU.

To monitor a browser meeting, choose **Shared meeting tab or window**, share the meeting tab, and enable **Share tab audio** in the browser prompt. Keep this local app open during the meeting. Browser capture requires you to start sharing; it cannot listen silently in the background.

## Run on Windows

```powershell
cd C:\Users\Siddhant\meeting-transcipt
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install -r requirements-gpu.txt
python -m uvicorn meeting_transcriber.app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. First model startup downloads model files to the Hugging Face cache; later starts load from cache. Select the meeting language.

## Transcript states

The live session state machine is `IDLE → CONNECTING → CAPTURING ↔ TRANSCRIBING → FINALIZING → STOPPED`. `ERROR` is terminal for that connection; retrying creates a new connection from `IDLE`. Transitions are validated in `meeting_transcriber/state_machine.py`.

## Speaker labels

Speaker recognition uses SpeechBrain ECAPA embeddings to compare each finalized speech segment with voice centroids from the current session. Similar segments reuse a speaker number; a new voice gets the next number. The system does not know real names, and short utterances, background noise, or people speaking over one another can cause uncertain labels. First startup downloads the speaker model to the local model cache.

## GPU setup

`requirements-gpu.txt` installs CUDA 12.8 builds of PyTorch and ONNX Runtime, plus Transformers. The PyTorch wheel is large. If the model fails to load, check `/api/status` in the local app for the startup error.

