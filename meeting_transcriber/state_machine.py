"""Explicit lifecycle state machine for one live transcription session."""

from enum import StrEnum


class TranscriptState(StrEnum):
    IDLE = "IDLE"
    CONNECTING = "CONNECTING"
    CAPTURING = "CAPTURING"
    TRANSCRIBING = "TRANSCRIBING"
    FINALIZING = "FINALIZING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


ALLOWED_TRANSITIONS: dict[TranscriptState, set[TranscriptState]] = {
    TranscriptState.IDLE: {TranscriptState.CONNECTING},
    TranscriptState.CONNECTING: {
        TranscriptState.CAPTURING,
        TranscriptState.STOPPED,
        TranscriptState.ERROR,
    },
    TranscriptState.CAPTURING: {
        TranscriptState.TRANSCRIBING,
        TranscriptState.FINALIZING,
        TranscriptState.ERROR,
    },
    TranscriptState.TRANSCRIBING: {
        TranscriptState.CAPTURING,
        TranscriptState.FINALIZING,
        TranscriptState.ERROR,
    },
    TranscriptState.FINALIZING: {TranscriptState.STOPPED, TranscriptState.ERROR},
    TranscriptState.STOPPED: set(),
    TranscriptState.ERROR: set(),
}


class TranscriptStateMachine:
    def __init__(self) -> None:
        self.state = TranscriptState.IDLE

    def transition(self, target: TranscriptState) -> TranscriptState:
        if target == self.state:
            return self.state
        if target not in ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(
                f"Invalid transcript state transition: {self.state.value} -> {target.value}"
            )
        self.state = target
        return self.state
