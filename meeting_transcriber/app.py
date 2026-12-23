"""Small localhost web app for meeting recording and local transcription."""

import asyncio
import contextlib
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .transcription import FRAME_SAMPLES, SAMPLE_RATE, SUPPORTED_LANGUAGES, IndicConformerTranscriber, create_transcriber
from .state_machine import TranscriptState, TranscriptStateMachine

ROOT = Path(__file__).resolve().parent
@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.model_status = "loading"
    application.state.transcriber = None
    application.state.model_error = None
    async def load_model():
        try:
            application.state.transcriber = await asyncio.to_thread(create_transcriber)
            application.state.model_status = "ready"
        except Exception as exc:
            application.state.model_status = "error"
            application.state.model_error = str(exc)

    loading = asyncio.create_task(load_model())
    yield
    loading.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await loading
    model = application.state.transcriber
    if model:
        await model.close()


app = FastAPI(title="Meeting Transcriber", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def model_status():
    model: IndicConformerTranscriber | None = app.state.transcriber
    return {
        "status": app.state.model_status,
        "message": app.state.model_error,
        "model": "ai4bharat/indic-conformer-600m-multilingual",
        "device": model.device_name if model else None,
        "vram_total_gb": model.vram_total_gb if model else None,
    }


@app.websocket("/live")
async def live_transcript(socket: WebSocket):
    language = socket.query_params.get("lang", "hi")
    origin = socket.headers.get("origin", "")
    host = socket.headers.get("host", "")
    if socket.query_params.get("consent") != "yes" or (
        origin and origin not in {f"http://{host}", f"https://{host}"}
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    machine = TranscriptStateMachine()

    async def transition(target: TranscriptState, detail: str = "") -> None:
        machine.transition(target)
        await socket.send_json({"type": "state", "state": machine.state.value, "detail": detail})

    await transition(TranscriptState.CONNECTING, "Opening local transcript stream")
    transcriber: IndicConformerTranscriber | None = app.state.transcriber
    if app.state.model_status != "ready" or transcriber is None:
        await transition(TranscriptState.ERROR, "Local model is unavailable")
        await socket.send_json({
            "type": "unavailable",
            "message": app.state.model_error or "The local model is still loading.",
        })
        await socket.close(code=1013)
        return
    if language not in SUPPORTED_LANGUAGES:
        await transition(TranscriptState.ERROR, "Unsupported language")
        await socket.send_json({"type": "unavailable", "message": "Choose a supported Indic language."})
        await socket.close(code=1008)
        return

    # Stream 0 is meeting-tab audio; stream 1 is the local user's microphone.
    audio_queues: dict[int, asyncio.Queue[bytes | None]] = {
        0: asyncio.Queue(maxsize=600),
        1: asyncio.Queue(maxsize=600),
    }
    event_lock = asyncio.Lock()

    async def audio_frames(queue: asyncio.Queue[bytes | None]):
        while True:
            frame = await queue.get()
            if frame is None:
                return
            yield frame

    async def recognize(stream_id: int):
        async for update in transcriber.events(audio_frames(audio_queues[stream_id]), language):
            async with event_lock:
                if machine.state == TranscriptState.CAPTURING:
                    await transition(TranscriptState.TRANSCRIBING, update.kind)
                await socket.send_json({
                    "type": update.kind,
                    "text": update.text,
                    "speaker_id": update.speaker_id if stream_id == 0 else None,
                    "speaker": "ME" if stream_id == 1 else None,
                    "stream_id": stream_id,
                })
                if machine.state == TranscriptState.TRANSCRIBING:
                    await transition(TranscriptState.CAPTURING, "Waiting for more speech")

    tasks = [asyncio.create_task(recognize(stream_id)) for stream_id in (0, 1)]

    async def finish_streams():
        await asyncio.gather(*(queue.put(None) for queue in audio_queues.values()))
        await asyncio.gather(*tasks)

    try:
        await socket.send_json({"type": "ready", "sample_rate": SAMPLE_RATE, "frame_samples": FRAME_SAMPLES})
        await transition(TranscriptState.CAPTURING, "Live audio is being transcribed")
        while True:
            if all(task.done() for task in tasks):
                await asyncio.gather(*tasks)
                return
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                machine.transition(TranscriptState.FINALIZING)
                await finish_streams()
                machine.transition(TranscriptState.STOPPED)
                return
            data = message.get("bytes")
            if data is not None:
                if len(data) != 1025 or data[0] not in audio_queues:
                    await transition(TranscriptState.ERROR, "Invalid audio frame size")
                    await socket.send_json({"type": "error", "message": "Invalid tagged audio frame."})
                    return
                stream_id = data[0]
                try:
                    audio_queues[stream_id].put_nowait(data[1:])
                except asyncio.QueueFull:
                    await transition(TranscriptState.ERROR, "Audio processing fell behind")
                    await socket.send_json({"type": "error", "message": "Local transcription fell behind. Stop and restart."})
                    return
            elif message.get("text") == "stop":
                await transition(TranscriptState.FINALIZING, "Finishing the current utterance")
                await finish_streams()
                await transition(TranscriptState.STOPPED, "Transcript stopped")
                return
    except WebSocketDisconnect:
        if machine.state not in {TranscriptState.STOPPED, TranscriptState.ERROR}:
            if machine.state in {TranscriptState.CAPTURING, TranscriptState.TRANSCRIBING}:
                machine.transition(TranscriptState.FINALIZING)
            machine.transition(TranscriptState.STOPPED)
    except Exception as exc:
        if machine.state not in {TranscriptState.ERROR, TranscriptState.STOPPED}:
            await transition(TranscriptState.ERROR, "Transcription failed")
        try:
            await socket.send_json({"type": "error", "message": str(exc) or "Live transcription failed."})
        except Exception:
            pass
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(RuntimeError):
            await socket.close()
