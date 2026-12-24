"""WebSocket lifecycle and audio stream routing for live transcription."""

import asyncio
import contextlib

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .config import FRAME_SAMPLES, SAMPLE_RATE, SUPPORTED_LANGUAGES
from .state_machine import TranscriptState, TranscriptStateMachine

router = APIRouter()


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
    # Each queue holds about 58 seconds of 32 ms frames, absorbing short
    # inference bursts without stopping the live session.
    audio_queues: dict[int, asyncio.Queue[bytes | None]] = {
        0: asyncio.Queue(maxsize=1800),
        1: asyncio.Queue(maxsize=1800),
    }
    overrun_warned: set[int] = set()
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
                    "source_language": update.source_language,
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
                    # Drop one oldest 32 ms frame and keep the connection alive.
                    with contextlib.suppress(asyncio.QueueEmpty):
                        audio_queues[stream_id].get_nowait()
                    audio_queues[stream_id].put_nowait(data[1:])
                    if stream_id not in overrun_warned:
                        overrun_warned.add(stream_id)
                        async with event_lock:
                            await socket.send_json({
                                "type": "warning",
                                "message": "Audio processing is behind; a small amount of audio may be skipped."
                            })
            elif message.get("text") == "stop":
                await transition(TranscriptState.FINALIZING, "Finishing the current transcript line")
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
        with contextlib.suppress(Exception):
            await socket.send_json({"type": "error", "message": str(exc) or "Live transcription failed."})
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(RuntimeError):
            await socket.close()
