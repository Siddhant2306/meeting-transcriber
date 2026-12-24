"""WebSocket lifecycle for a single live microphone transcription stream."""

import asyncio
import contextlib
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .config import FRAME_SAMPLES, SAMPLE_RATE, SUPPORTED_LANGUAGES
from .state_machine import TranscriptState, TranscriptStateMachine

router = APIRouter()
logger = logging.getLogger(__name__)


@router.websocket("/live")
async def live_transcript(socket: WebSocket):
    language = socket.query_params.get("language", "hi")
    origin = socket.headers.get("origin", "")
    host = socket.headers.get("host", "")
    if socket.query_params.get("consent") != "yes" or (
        origin and origin not in {f"http://{host}", f"https://{host}"}
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    logger.info("microphone session opened language=%s", language)
    machine = TranscriptStateMachine()

    async def transition(target: TranscriptState, detail: str = "") -> None:
        machine.transition(target)
        await socket.send_json({"type": "state", "state": machine.state.value, "detail": detail})

    await transition(TranscriptState.CONNECTING, "Opening local transcript stream")
    application = socket.app
    transcriber = application.state.transcriber
    if language not in SUPPORTED_LANGUAGES:
        await transition(TranscriptState.ERROR, "Unsupported IndicConformer language")
        await socket.send_json({"type": "unavailable", "message": "Select one of the supported Indic languages."})
        await socket.close(code=1008)
        return
    if application.state.model_status != "ready" or transcriber is None:
        await transition(TranscriptState.ERROR, "Local model is unavailable")
        await socket.send_json({
            "type": "unavailable",
            "message": application.state.model_error or "The local model is still loading.",
        })
        await socket.close(code=1013)
        return

    audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1800)
    event_lock = asyncio.Lock()
    overrun_warned = False
    received_frames = 0

    async def audio_frames():
        while True:
            frame = await audio_queue.get()
            if frame is None:
                return
            yield frame

    async def recognize():
        async for update in transcriber.events(audio_frames(), language):
            logger.info("sending transcript update kind=%s chars=%d", update.kind, len(update.text))
            async with event_lock:
                if machine.state == TranscriptState.CAPTURING:
                    await transition(TranscriptState.TRANSCRIBING, update.kind)
                await socket.send_json({
                    "type": update.kind,
                    "text": update.text,
                    "speaker": "ME",
                    "stream_id": 1,
                    "source_language": update.source_language,
                })
                if machine.state == TranscriptState.TRANSCRIBING:
                    await transition(TranscriptState.CAPTURING, "Waiting for more speech")

    task = asyncio.create_task(recognize())

    async def finish_stream():
        await audio_queue.put(None)
        await task

    try:
        await socket.send_json({"type": "ready", "sample_rate": SAMPLE_RATE, "frame_samples": FRAME_SAMPLES})
        await transition(TranscriptState.CAPTURING, "Live microphone audio is being transcribed")
        while True:
            if task.done():
                await task
                return
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                machine.transition(TranscriptState.FINALIZING)
                await finish_stream()
                machine.transition(TranscriptState.STOPPED)
                return
            data = message.get("bytes")
            if data is not None:
                if len(data) != 1025 or data[0] != 1:
                    await transition(TranscriptState.ERROR, "Invalid microphone frame size")
                    await socket.send_json({"type": "error", "message": "Invalid microphone audio frame."})
                    return
                received_frames += 1
                if received_frames == 1 or received_frames % 100 == 0:
                    logger.info(
                        "microphone PCM received frames=%d queue=%d language=%s",
                        received_frames, audio_queue.qsize(), language,
                    )
                try:
                    audio_queue.put_nowait(data[1:])
                except asyncio.QueueFull:
                    with contextlib.suppress(asyncio.QueueEmpty):
                        audio_queue.get_nowait()
                    audio_queue.put_nowait(data[1:])
                    logger.warning("microphone PCM queue overflow frames=%d", received_frames)
                    if not overrun_warned:
                        overrun_warned = True
                        async with event_lock:
                            await socket.send_json({
                                "type": "warning",
                                "message": "Audio processing is behind; a small amount of audio may be skipped."
                            })
            elif message.get("text") == "stop":
                await transition(TranscriptState.FINALIZING, "Finishing the current transcript line")
                await finish_stream()
                await transition(TranscriptState.STOPPED, "Transcript stopped")
                return
    except WebSocketDisconnect:
        if machine.state not in {TranscriptState.STOPPED, TranscriptState.ERROR}:
            if machine.state in {TranscriptState.CAPTURING, TranscriptState.TRANSCRIBING}:
                machine.transition(TranscriptState.FINALIZING)
            machine.transition(TranscriptState.STOPPED)
    except Exception as exc:
        logger.exception("microphone transcription session failed")
        if machine.state not in {TranscriptState.ERROR, TranscriptState.STOPPED}:
            await transition(TranscriptState.ERROR, "Transcription failed")
        with contextlib.suppress(Exception):
            await socket.send_json({"type": "error", "message": str(exc) or "Live transcription failed."})
    finally:
        logger.info("microphone session closed frames=%d", received_frames)
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):
            await socket.close()