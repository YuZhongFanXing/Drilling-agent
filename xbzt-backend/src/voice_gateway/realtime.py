"""Control, recording, and wake audio for a WebRTC conversation."""

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from anyio import CancelScope, move_on_after
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from agent_gateway.client import AgentClient, AgentUpstreamError
from agent_gateway.store import SessionLinkStore
from agent_gateway.timeouts import (
    DEFAULT_TIMEOUTS,
    VOICE_COMMIT_ACK_TIMEOUT,
    VOICE_COMMIT_TIMEOUT,
    WAKE_RELAY_TIMEOUT,
    WEBSOCKET_CLOSE_TIMEOUT,
    WEBSOCKET_SEND_TIMEOUT,
    turn_cancel_work_budget,
)
from agent_gateway.tool_bridge import (
    FALLBACK_HISTORY_SECONDS,
    FallbackQuestion,
    current_voice_well,
    prepare_answer,
    prompt_prepared_answer,
    record_local_answer,
)
from agent_gateway.turn_context import ANSWER_NOTICES, AnswerGuard, contains_cjk, fallback_prompt
from voice_gateway.audio_pacing import (
    DEFAULT_AUDIO_PACING,
    AudioPacingState,
    claim_pacing,
    reset_pacing,
    schedule_delay,
)
from voice_gateway.client import (
    VoiceClient,
    VoiceEventBackpressureError,
    VoiceSession,
    VoiceUpstreamError,
    WebRTCOutputUnavailable,
)
from voice_gateway.farewell import fixed_prompt_text
from voice_gateway.logging_config import log_event
from voice_gateway.protocol import (
    CONVERSATION_TITLE_UPDATED,
    OUTPUT_FRAME_BYTES,
    OUTPUT_SAMPLE_RATE,
    PCM_BYTES_PER_FRAME,
    PROTOCOL_VERSION,
    TTS_SPEED_CAPABILITY,
    WEBRTC_OUTPUT_ANSWER,
    WEBRTC_OUTPUT_CAPABILITY,
    WEBRTC_OUTPUT_CLOSE,
    WEBRTC_OUTPUT_CLOSED,
    WEBRTC_OUTPUT_OFFER,
    WEBRTC_OUTPUT_READY,
    AudioCommitData,
    AudioStartData,
    CancelTurnData,
    Control,
    EmptyData,
    InvalidAudioPayload,
    SessionStartData,
    TextInputData,
    WebRTCOutputOffer,
    input_frames_for_seconds,
    pack_audio,
    parse_control,
    unpack_audio,
)
from voice_gateway.resident_runtime import (
    ResidentRuntimeUnavailable,
    ResidentVoiceRuntime,
)
from voice_gateway.resource_monitor import ResourceMonitor
from voice_gateway.turn_diagnostics import PLAYBACK_STATES, TurnDiagnostics, merge_playback
from voice_gateway.turn_protocol import TURN_OUTPUT_PROGRESS, TURN_OUTPUT_STARTED

logger = logging.getLogger("realtime")

OUTPUT_FRAME_DURATION_MS = OUTPUT_FRAME_BYTES * 1000 // (OUTPUT_SAMPLE_RATE * 2)
VOICE_PROCESS_QUEUE_MAX = 512
SUPPLY_WAIT_WARN_MS = 50.0

VOICE_PUBLIC_EVENTS = {
    "user-transcription",
    "bot-llm-started",
    "bot-llm-text",
    "bot-llm-stopped",
    "bot-output",
    "bot-tts-started",
    "bot-tts-stopped",
    "bot-started-speaking",
    "bot-stopped-speaking",
    TURN_OUTPUT_STARTED,
    TURN_OUTPUT_PROGRESS,
    "turn-output-drained",
}


class AudioOutputBackpressure(RuntimeError):
    """The bounded App audio egress queue cannot accept another PCM frame."""


@dataclass(frozen=True)
class AudioEgressFrame:
    """One paced downlink frame; turn and wake streams share one worker."""

    stream: str
    pcm: bytes
    sample_rate: int
    generation: int
    request_id: str | None
    enqueued_at: float = 0.0


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def attach_error_code(state: str) -> str:
    """Map a resident runtime state to the session.ready voice error code."""
    if state == "busy":
        return "VOICE_BUSY"
    if state == "starting":
        return "VOICE_STARTING"
    return "VOICE_UNAVAILABLE"


class RealtimeConnection:
    """Own one product WebSocket and at most one voice/Agent turn at a time."""

    def __init__(
        self,
        websocket: WebSocket,
        conversation_id: str,
        idle_timeout: float,
        upstream_timeout: float,
        audio_capture_timeout: float,
        transcription_timeout: float,
        meaningful_idle_timeout: float,
        audio_egress_max_bytes: int,
        agent: AgentClient,
        voice: VoiceClient,
        store: SessionLinkStore,
        active_sessions: set[tuple[str, str]],
        *,
        voice_runtime: ResidentVoiceRuntime,
        turn_first_answer_timeout: float = DEFAULT_TIMEOUTS.turn_first_answer_timeout,
        cleanup_timeout: float = DEFAULT_TIMEOUTS.graceful_shutdown_timeout,
        cancel_work_timeout: float = turn_cancel_work_budget(DEFAULT_TIMEOUTS),
        diagnostics: TurnDiagnostics | None = None,
        resources: ResourceMonitor | None = None,
    ):
        self.cleanup_timeout = cleanup_timeout
        self.cancel_work_timeout = cancel_work_timeout
        self.diagnostics = diagnostics
        self.resources = resources
        self._run_task: asyncio.Task[None] | None = None
        self._receive_task: asyncio.Task[dict[str, Any]] | None = None
        self._output_failed = False
        self._socket_close_started = False
        self.websocket = websocket
        self.conversation_id = conversation_id
        self.idle_timeout = idle_timeout
        self.upstream_timeout = upstream_timeout
        self.turn_first_answer_timeout = turn_first_answer_timeout
        self.audio_capture_timeout = audio_capture_timeout
        self.transcription_timeout = transcription_timeout
        self.meaningful_idle_timeout = meaningful_idle_timeout
        self.audio_egress_max_bytes = audio_egress_max_bytes
        self.agent = agent
        self.voice = voice
        self.store = store
        self.active_sessions = active_sessions
        self.voice_runtime = voice_runtime
        self.operation_lock = asyncio.Lock()
        self._operation_scope: CancelScope | None = None
        self.cleanup_lock = asyncio.Lock()

        self.turn_cancellations = 0
        self.pending_new_conversation = None
        self.conversation_transition = False
        self.discard_recording_id: str | None = None
        self.discard_frames_remaining = 0
        self.session_started = False
        self.agent_session_id: str | None = None
        self.title_task: asyncio.Task[None] | None = None
        self.hardware_code: str | None = None
        self.client_type = "app"
        self.registered_key: tuple[str, str] | None = None
        self.expected_client_seq = 1
        self.server_seq = 0
        self.generation = 0

        self.voice_available = False
        self.voice_shutdown_expected = False
        self.voice_error_code: str | None = None
        self.voice_error_message: str | None = None
        self.voice_session: VoiceSession | None = None
        self.voice_reader: asyncio.Task[None] | None = None
        self.voice_processor: asyncio.Task[None] | None = None
        self.voice_commit_task: asyncio.Task[None] | None = None
        self.voice_process_queue: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue(
            maxsize=VOICE_PROCESS_QUEUE_MAX
        )

        self.current_turn_id: str | None = None
        self.fallback_question: FallbackQuestion | None = None
        self.current_request_id: str | None = None
        self.turn_input: str | None = None
        self.audio_response_required = False
        self.requested_tts_speed: int | None = None
        self.effective_tts_speed: int | None = None
        self.turn_via_voice = False
        self.audio_started = False
        self.audio_committed = False
        self.audio_output_started = False
        self.voice_activity_detected = False
        self.final_transcript_seen = False
        self.upstream_response_started = False
        self.upstream_stop_seen = False
        self.tts_started = False
        self.turn_finishing = False
        self.last_recording_commit: tuple[str, AudioCommitData] | None = None
        self.audio_input_chunks = 0
        self.audio_input_bytes = 0
        self.output_timing: dict[str, float] = {}
        self.playback_diagnostics: dict[str, Any] | None = None
        self.rtp_valid_samples = 0
        self.rtp_sent_packets = 0
        self.rtp_tail_timestamp: int | None = None
        self.assistant_text_events = 0
        self.assistant_text_characters = 0
        self._spoken_bot_output_segments: set[int] = set()
        self._text_delta_source: str | None = None
        self.generation_finished_at: float | None = None
        self.stale_output_events = 0
        self.stale_output_audio_chunks = 0
        self.stale_output_audio_bytes = 0
        self.audio_egress_high_water_bytes = 0
        self.pending_voice_events: list[tuple[int, dict[str, Any]]] = []
        self.audio_pacing = AudioPacingState()
        self._last_audio_send_at: float | None = None
        self._last_audio_write_started_at: float | None = None
        self.audio_egress_queue: asyncio.Queue[AudioEgressFrame] | None = None
        self.audio_egress_task: asyncio.Task[None] | None = None
        self.audio_egress_pending_bytes = 0
        self.audio_egress_epoch = 0
        self.audio_egress_progress = asyncio.Event()
        self.turn_started_at: float | None = None
        self.commit_received_at: float | None = None
        self.first_transcript_at: float | None = None
        self.final_transcript_at: float | None = None
        self.first_text_delta_at: float | None = None
        self.tts_started_at: float | None = None
        self.first_audio_at: float | None = None
        self.audio_suppressed = False
        self.audio_output_ended = False

        self.wake_active = False
        self.wake_id: str | None = None
        self.wake_request_id: str | None = None
        self.wake_started_at: float | None = None
        self.wake_first_audio_at: float | None = None
        self.wake_audio_chunks = 0
        self.wake_audio_bytes = 0
        self.wake_relay_drained = asyncio.Event()
        self.wake_task: asyncio.Task[None] | None = None

        self.text_task: asyncio.Task[None] | None = None
        self.capture_timeout_task: asyncio.Task[None] | None = None
        self.transcription_timeout_task: asyncio.Task[None] | None = None
        self.turn_timeout_task: asyncio.Task[None] | None = None
        self._first_answer_task: asyncio.Task[None] | None = None
        self._first_answer_deadline = 0.0
        self.meaningful_idle_task: asyncio.Task[None] | None = None

        self.send_lock = asyncio.Lock()
        self.voice_event_lock = asyncio.Lock()
        self.last_meaningful_activity = time.monotonic()
        self.closing = False
        self.cleaned_up = False

    def _record_output_timing(self, name: str, seconds: float) -> None:
        """Keep per-turn maxima for output scheduling diagnostics in milliseconds."""
        timings = self.__dict__.setdefault("output_timing", {})
        timings[name] = max(timings.get(name, 0.0), seconds * 1000)

    @asynccontextmanager
    async def _send_slot(self) -> AsyncIterator[None]:
        """Bound lock acquisition and socket output, including control frames."""
        started = time.monotonic()
        timings = self.__dict__.setdefault("output_timing", {})
        try:
            async with asyncio.timeout(WEBSOCKET_SEND_TIMEOUT), self.send_lock:
                acquired = time.monotonic()
                if timings is self.output_timing:
                    self._record_output_timing("send_lock_wait_max_ms", acquired - started)
                try:
                    yield
                finally:
                    if timings is self.output_timing:
                        self._record_output_timing(
                            "send_lock_hold_max_ms", time.monotonic() - acquired
                        )
        except TimeoutError as exc:
            self.closing = True
            self._output_failed = True
            log_event(
                logger,
                logging.WARNING,
                "realtime.output_timeout",
                conversation_id=self.conversation_id,
            )
            if self._run_task and self._run_task is not asyncio.current_task():
                self._run_task.cancel()
            raise WebSocketDisconnect(code=1011) from exc

    def _record_disconnect(self, message: dict[str, Any]) -> None:
        """Record how the client closed so a protocol close is distinguishable."""
        reason = str(message.get("reason") or "").strip()
        log_event(
            logger,
            logging.INFO,
            "realtime.disconnect_received",
            conversation_id=self.conversation_id,
            code=message.get("code"),
            reason=reason[:120] or None,
        )

    async def _abort_output(self, reason: str) -> None:
        """Close the socket instead of letting a consumed sequence number leak.

        Every server message reserves the next sequence number before it is sent
        and the client rejects any gap. Once a send fails the connection cannot
        continue safely, so fail closed rather than mirroring one bad frame as a
        client-side protocol error.
        """
        if self._output_failed:
            return
        self.closing = True
        self._output_failed = True
        log_event(
            logger,
            logging.ERROR,
            "realtime.output_failed",
            conversation_id=self.conversation_id,
            reason=reason,
        )
        await self._close_websocket(1011)

    async def send_control(
        self,
        message_type: str,
        data: dict[str, Any],
        *,
        turn_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        await self._send_controls(((message_type, data),), turn_id, request_id)

    async def _send_controls(
        self,
        messages: tuple[tuple[str, dict[str, Any]], ...],
        turn_id: str | None,
        request_id: str | None,
        *,
        answer_generation: int | None = None,
    ) -> bool:
        if (self.closing or self.cleaned_up) and messages[0][0] != "session.closed":
            return False
        # All controls that complete one cancellation share the socket write deadline.
        async with self._send_slot():
            if answer_generation is not None and (
                answer_generation != self.generation
                or turn_id != self.current_turn_id
                or not self._accept_first_answer()
            ):
                return False
            for message_type, data in messages:
                if (self.closing or self.cleaned_up) and message_type != "session.closed":
                    return False
                seq = self.server_seq + 1
                try:
                    await self.websocket.send_json(
                        {
                            "protocol_version": PROTOCOL_VERSION,
                            "type": message_type,
                            "seq": seq,
                            "session_id": self.conversation_id,
                            "turn_id": turn_id,
                            "request_id": request_id,
                            "timestamp": utc_timestamp(),
                            "data": data,
                        }
                    )
                except RuntimeError:
                    await self._abort_output("control send failed")
                    return False
                self.server_seq = seq
        return True

    def _valid_frame_payload(
        self,
        pcm: bytes,
        sample_rate: int,
        *,
        turn_id: str | None,
    ) -> bool:
        """Reject a downlink frame the client would have to reject as malformed."""
        expected = None
        if type(sample_rate) is int and sample_rate > 0:
            samples, remainder = divmod(sample_rate * OUTPUT_FRAME_DURATION_MS, 1000)
            if remainder == 0:
                expected = samples * 2
        if isinstance(pcm, bytes) and len(pcm) == expected:
            return True
        log_event(
            logger,
            logging.WARNING,
            "voice.frame_invalid",
            conversation_id=self.conversation_id,
            turn_id=turn_id,
            sample_rate=sample_rate,
            frame_bytes=len(pcm) if isinstance(pcm, bytes) else None,
            expected_bytes=expected,
        )
        return False

    async def _send_wake_frame(
        self,
        pcm: bytes,
        *,
        sample_rate: int,
        wake_id: str,
        request_id: str | None,
    ) -> bool:
        if not self.wake_active or wake_id != self.wake_id:
            return False
        async with self._send_slot():
            if not self.wake_active or wake_id != self.wake_id:
                return False
            if not self._valid_frame_payload(pcm, sample_rate, turn_id=None):
                return False
            seq = self.server_seq + 1
            frame = pack_audio(
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "type": "wake.audio.chunk",
                    "seq": seq,
                    "session_id": self.conversation_id,
                    "turn_id": None,
                    "request_id": request_id,
                    "wake_id": wake_id,
                    "timestamp": utc_timestamp(),
                    "sample_rate": sample_rate,
                    "channels": 1,
                    "format": "s16le",
                    "frame_duration": OUTPUT_FRAME_DURATION_MS,
                },
                pcm,
            )
            write_started = time.monotonic()
            try:
                await self.websocket.send_bytes(frame)
            except RuntimeError:
                await self._abort_output("wake audio send failed")
                raise WebSocketDisconnect(code=1011) from None
            written_at = time.monotonic()
            self.server_seq = seq
            if not self.wake_active or wake_id != self.wake_id:
                return False
            self._record_audio_send(write_started, written_at)
            self.wake_audio_chunks += 1
            self.wake_audio_bytes += len(pcm)
            self.wake_first_audio_at = self.wake_first_audio_at or written_at
        return True

    def _record_audio_send(self, write_started: float, written_at: float) -> None:
        previous = getattr(self, "_last_audio_send_at", None)
        if previous is not None:
            self._record_output_timing("audio_send_interval_max_ms", written_at - previous)
        self._last_audio_send_at = written_at
        self._last_audio_write_started_at = write_started

    def send_wake_audio(
        self,
        pcm: bytes,
        *,
        sample_rate: int,
        wake_id: str,
        request_id: str | None,
    ) -> None:
        """Queue one wake frame on the connection's paced egress worker."""
        if not self.wake_active or wake_id != self.wake_id:
            return
        self._start_audio_egress()
        try:
            self._enqueue_audio_egress(
                AudioEgressFrame(
                    stream=wake_id,
                    pcm=pcm,
                    sample_rate=sample_rate,
                    generation=self.generation,
                    request_id=request_id,
                )
            )
        except AudioOutputBackpressure:
            self.stale_output_audio_chunks += 1
            self.stale_output_audio_bytes += len(pcm)
            log_event(
                logger,
                logging.WARNING,
                "voice.wake_audio_backpressure",
                conversation_id=self.conversation_id,
                wake_id=wake_id,
            )

    def _start_audio_egress(self) -> None:
        """Ensure the connection's single paced egress worker is running."""
        if self.audio_egress_task and not self.audio_egress_task.done():
            return
        self.audio_egress_queue = asyncio.Queue()
        self.audio_egress_pending_bytes = 0
        self.audio_egress_task = asyncio.create_task(self._run_audio_egress())

    def _enqueue_audio_egress(self, frame: AudioEgressFrame) -> None:
        queue = self.audio_egress_queue
        if queue is None or self.audio_egress_task is None:
            raise AudioOutputBackpressure("audio egress is not active")
        next_size = self.audio_egress_pending_bytes + len(frame.pcm)
        if next_size > self.audio_egress_max_bytes:
            raise AudioOutputBackpressure("audio egress exceeded its memory limit")
        queue.put_nowait(replace(frame, enqueued_at=time.monotonic()))
        self.audio_egress_pending_bytes = next_size
        self.audio_egress_high_water_bytes = max(
            self.audio_egress_high_water_bytes,
            next_size,
        )

    async def _wait_pcm_admission(self, generation: int) -> bool:
        """Limit upstream lead to the playback prefill budget and wake on retirement."""
        epoch = self.audio_egress_epoch
        lead = min(
            self.audio_egress_max_bytes,
            max(1, DEFAULT_AUDIO_PACING.prefill_frames) * OUTPUT_FRAME_BYTES,
        )
        while generation == self.generation and epoch == self.audio_egress_epoch:
            if self.audio_egress_pending_bytes + OUTPUT_FRAME_BYTES <= lead:
                return True
            if self.audio_egress_pending_bytes == 0:
                raise AudioOutputBackpressure("audio egress cannot hold one PCM frame")
            self.audio_egress_progress.clear()
            await self.audio_egress_progress.wait()
        return False

    async def _run_audio_egress(self) -> None:
        """The connection's only downlink writer; it owns the media clock."""
        queue = self.audio_egress_queue
        assert queue is not None
        claim_pacing(self.audio_pacing, self)
        while True:
            frame = await queue.get()
            epoch = self.audio_egress_epoch
            self._audio_queue_depth_max = max(
                getattr(self, "_audio_queue_depth_max", 0), queue.qsize() + 1
            )
            sent = False
            try:
                if frame.generation == self.generation:
                    self._record_output_timing(
                        "audio_queue_wait_max_ms", time.monotonic() - frame.enqueued_at
                    )
                    sent = await self._deliver_audio_frame(frame, available_at=frame.enqueued_at)
            except WebSocketDisconnect:
                return
            finally:
                if epoch == self.audio_egress_epoch:
                    self.audio_egress_pending_bytes -= len(frame.pcm)
                    self.audio_egress_progress.set()
                    if not sent and frame.generation == self.generation:
                        self.stale_output_audio_chunks += 1
                        self.stale_output_audio_bytes += len(frame.pcm)
                queue.task_done()

    async def _deliver_audio_frame(
        self,
        frame: AudioEgressFrame,
        *,
        available_at: float | None = None,
    ) -> bool:
        """Wait for this frame's media slot, then send it exactly once."""
        epoch = getattr(self, "audio_egress_epoch", 0)
        previous_starvation_ms = self.audio_pacing.starvation_ms
        if self.audio_pacing.stream != frame.stream:
            self._last_audio_send_at = None
            self._last_audio_write_started_at = None
            previous_starvation_ms = 0.0
        frame_seconds = len(frame.pcm) / (frame.sample_rate * 2)
        now = time.monotonic()
        delay = schedule_delay(
            self.audio_pacing,
            frame.stream,
            now,
            frame_seconds,
            available_at=available_at,
            last_sent_at=self._last_audio_send_at,
            last_write_started_at=self._last_audio_write_started_at,
        )
        timing = self.output_timing
        timing["audio_starvation_events"] = self.audio_pacing.starvation_events
        timing["audio_starvation_ms"] = round(self.audio_pacing.starvation_ms, 2)
        starvation_ms = self.audio_pacing.starvation_ms - previous_starvation_ms
        if starvation_ms >= SUPPLY_WAIT_WARN_MS:
            timing["audio_supply_wait_events"] = timing.get("audio_supply_wait_events", 0) + 1
            timing["audio_supply_wait_ms"] = timing.get("audio_supply_wait_ms", 0.0) + starvation_ms
            self._record_output_timing("audio_supply_wait_max_ms", starvation_ms / 1000)
        if delay > 0:
            await asyncio.sleep(delay)
            if (
                epoch != getattr(self, "audio_egress_epoch", 0)
                or frame.generation != self.generation
            ):
                return False
            self._record_output_timing("audio_pacing_wake_max_ms", time.monotonic() - now - delay)
        return await self._send_wake_frame(
            frame.pcm,
            sample_rate=frame.sample_rate,
            wake_id=frame.stream,
            request_id=frame.request_id,
        )

    async def _wait_audio_egress(self, generation: int) -> None:
        queue = self.audio_egress_queue
        if queue is None or generation != self.generation:
            return
        await queue.join()

    async def _stop_audio_egress(self, *, discard: bool) -> None:
        """End the current stream without stopping the connection's worker."""
        queue = self.audio_egress_queue
        if discard:
            # An old in-flight frame may finish after the next stream starts.
            self.audio_egress_epoch += 1
            self.audio_egress_pending_bytes = 0
            self.audio_egress_progress.set()
        if discard and queue is not None:
            while True:
                try:
                    frame = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                self.stale_output_audio_chunks += 1
                self.stale_output_audio_bytes += len(frame.pcm)
                queue.task_done()
        reset_pacing(self.audio_pacing)

    async def _close_audio_egress(self) -> None:
        task = self.audio_egress_task
        queue = self.audio_egress_queue
        self.audio_egress_task = None
        self.audio_egress_queue = None
        await self._cancel_task(task)
        if queue is not None:
            while True:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                queue.task_done()
        self.audio_egress_pending_bytes = 0
        reset_pacing(self.audio_pacing)

    async def send_error(
        self,
        code: str,
        message: str,
        *,
        fatal: bool,
        turn_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        data = self._error_control(code, message, fatal, turn_id, request_id)
        await self.send_control("error", data, turn_id=turn_id, request_id=request_id)

    def _error_control(
        self, code: str, message: str, fatal: bool, turn_id: str | None, request_id: str | None
    ) -> dict[str, Any]:
        log_event(
            logger,
            logging.ERROR if fatal else logging.WARNING,
            "realtime.protocol_error",
            conversation_id=self.conversation_id,
            turn_id=turn_id,
            request_id=request_id,
            error_code=code,
            fatal=fatal,
        )
        return {"code": code, "message": message, "fatal": fatal}

    async def fail(self, code: str, message: str, close_code: int = 1008) -> None:
        with suppress(RuntimeError):
            await self.send_error(
                code,
                message,
                fatal=True,
                turn_id=self.current_turn_id,
                request_id=self.current_request_id,
            )
            self.closing = True
            await self.websocket.close(code=close_code)

    def check_sequence(self, seq: int) -> None:
        if seq != self.expected_client_seq:
            raise ValueError(f"expected client seq {self.expected_client_seq}")

    @staticmethod
    def validate_empty(data: dict[str, Any]) -> None:
        EmptyData.model_validate(data)

    @staticmethod
    def validate_playback_diagnostics(data: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "event",
            "state",
            "output_frames",
            "output_bytes",
            "audio_underruns",
            "audio_missing_ms",
            "audio_arrival_max_gap_ms",
            "server_audio_chunks",
            "server_audio_bytes",
            "stale_frames",
        }
        if set(data) - allowed or data.get("event") != "voice.playback.diagnostics":
            raise ValueError("invalid playback diagnostics")
        if "state" in data and (
            not isinstance(data["state"], str) or data["state"] not in PLAYBACK_STATES
        ):
            raise ValueError("invalid playback state")
        for name in allowed - {"event", "state"}:
            value = data.get(name)
            if value is not None and (
                type(value) not in {int, float}
                or value < 0
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                raise ValueError(f"invalid playback diagnostic field: {name}")
        # The envelope already carries the event name and turn/request identifiers.
        # Returning only the counters keeps the structured log free of duplicate keys.
        return {name: value for name, value in data.items() if name != "event"}

    def touch_meaningful_activity(self) -> None:
        self.last_meaningful_activity = time.monotonic()

    def _supports_tts_speed(self) -> bool:
        return (
            self.voice_available
            and self.voice_session is not None
            and self.voice_session.supports_tts_speed
        )

    def _supports_webrtc_output(self) -> bool:
        return (
            self.voice_available
            and self.voice_session is not None
            and getattr(self.voice_session, "supports_output_webrtc", False)
        )

    async def _reject_unready_output(self, request_id: str | None) -> bool:
        self.expected_client_seq += 1
        await self.send_error(
            "WEBRTC_OUTPUT_UNAVAILABLE",
            "connect the WebRTC answer audio before starting a voiced turn",
            fatal=False,
            request_id=request_id,
        )
        return True

    async def _negotiate_webrtc_output(self, control: Control) -> bool:
        self.expected_client_seq += 1
        voice = self.voice_session
        if not self._supports_webrtc_output() or voice is None:
            await self.send_error(
                "WEBRTC_OUTPUT_UNAVAILABLE",
                "WebRTC playback is unavailable",
                fatal=False,
                request_id=control.request_id,
            )
            return True
        if self.current_turn_id or self.wake_active or control.turn_id or not control.request_id:
            await self.send_error(
                "INVALID_STATE",
                "WebRTC playback negotiation requires an idle connection",
                fatal=False,
                request_id=control.request_id,
            )
            return True
        try:
            if control.type == WEBRTC_OUTPUT_OFFER:
                offer = WebRTCOutputOffer.model_validate(control.data)
                data = await voice.offer_webrtc_output(offer.model_dump())
                reply = WEBRTC_OUTPUT_ANSWER
            else:
                EmptyData.model_validate(control.data)
                if control.type == WEBRTC_OUTPUT_READY:
                    await voice.ready_webrtc_output()
                    reply, data = WEBRTC_OUTPUT_READY, {"ready": True}
                else:
                    await voice.close_webrtc_output()
                    reply, data = WEBRTC_OUTPUT_CLOSED, {"closed": True}
        except ValidationError:
            await self.send_error(
                "INVALID_COMMAND",
                "Invalid WebRTC playback negotiation",
                fatal=False,
                request_id=control.request_id,
            )
        except VoiceUpstreamError:
            await self.send_error(
                "WEBRTC_OUTPUT_UNAVAILABLE",
                "WebRTC playback negotiation failed",
                fatal=False,
                request_id=control.request_id,
            )
        else:
            await self.send_control(reply, data, request_id=control.request_id)
        return True

    async def handle_control(self, text: str) -> bool:
        try:
            control = parse_control(text)
            self.check_sequence(control.seq)
        except ValueError as exc:
            code = "INVALID_SEQUENCE" if "seq" in str(exc) else "INVALID_COMMAND"
            await self.fail(code, str(exc))
            return False
        log_event(
            logger,
            logging.INFO,
            "realtime.control_received",
            conversation_id=self.conversation_id,
            turn_id=control.turn_id,
            request_id=control.request_id,
            command_type=control.type,
            client_seq=control.seq,
        )
        if control.session_id != self.conversation_id:
            await self.fail("STALE_SESSION", "session_id does not match the URL conversation")
            return False
        if not self.session_started:
            return await self.start_session(control)
        if control.type in {WEBRTC_OUTPUT_OFFER, WEBRTC_OUTPUT_READY, WEBRTC_OUTPUT_CLOSE}:
            return await self._negotiate_webrtc_output(control)
        try:
            if control.type in {"audio.start", "text.input"}:
                model = AudioStartData if control.type == "audio.start" else TextInputData
                payload = model.model_validate(control.data)
                if payload.requested_tts_speed is not None and not self._supports_tts_speed():
                    self.expected_client_seq += 1
                    await self.send_error(
                        "TTS_SPEED_UNAVAILABLE",
                        "voice does not support tts_speed on this connection",
                        fatal=False,
                        request_id=control.request_id,
                    )
                    return True
                if isinstance(payload, AudioStartData):
                    return await self.start_audio(payload, control.request_id)
                return await self.submit_text(payload, control.request_id)
            if control.type in {"input_audio.commit", "audio.end"}:
                return await self.commit_audio(control.data, control.turn_id)
            if control.type == "turn.cancel":
                return await self.cancel_turn(control.data, control.turn_id, control.request_id)
            if control.type == "wake.trigger":
                return await self.trigger_wake(control.data, control.request_id)
            if control.type == "voice.playback.diagnostics":
                try:
                    diagnostic_fields = self.validate_playback_diagnostics(control.data)
                except ValueError:
                    # Diagnostics are optional telemetry. Reject malformed data
                    # without tearing down a healthy connection or desynchronizing
                    # the client's next sequence number.
                    self.expected_client_seq += 1
                    await self.send_error(
                        "INVALID_COMMAND",
                        "invalid playback diagnostics",
                        fatal=False,
                        turn_id=control.turn_id,
                        request_id=control.request_id,
                    )
                    return True
                self.expected_client_seq += 1
                if (
                    control.turn_id
                    and control.turn_id == self.current_turn_id
                    and (
                        control.request_id is None or control.request_id == self.current_request_id
                    )
                ):
                    self.playback_diagnostics = merge_playback(
                        self.playback_diagnostics, diagnostic_fields
                    )
                diagnostics = getattr(self, "diagnostics", None)
                if diagnostics is not None and control.turn_id:
                    diagnostics.record_playback(
                        control.turn_id, diagnostic_fields, self.conversation_id, control.request_id
                    )
                log_event(
                    logger,
                    logging.INFO,
                    "voice.playback.diagnostics",
                    conversation_id=self.conversation_id,
                    turn_id=control.turn_id,
                    request_id=control.request_id,
                    **diagnostic_fields,
                )
                return True
            if control.type == "ping":
                self.validate_empty(control.data)
                self.expected_client_seq += 1
                await self.send_control("pong", {})
                return True
            if control.type == "session.close":
                self.validate_empty(control.data)
                self.expected_client_seq += 1
                await self._stop_session("client_request")
                return False
            # An unknown command means this client is ahead of or behind the
            # server contract; it must not tear down a healthy turn. Accept its
            # sequence number so later commands stay in sync.
            self.expected_client_seq += 1
            await self.send_error(
                "INVALID_COMMAND",
                f"unsupported command: {control.type}",
                fatal=False,
                turn_id=self.current_turn_id,
                request_id=self.current_request_id,
            )
            self.touch_meaningful_activity()
            return True
        except ValidationError as exc:
            if control.type in {"audio.start", "text.input"} and all(
                error["loc"] == ("tts_speed",) for error in exc.errors()
            ):
                self.expected_client_seq += 1
                await self.send_error(
                    "INVALID_TTS_SPEED",
                    "tts_speed must be the integer 1, 2, or 3",
                    fatal=False,
                    request_id=control.request_id,
                )
                return True
            await self.fail("INVALID_COMMAND", f"invalid data for {control.type}")
            return False
        except (AgentUpstreamError, VoiceUpstreamError) as exc:
            await self.send_error(
                "DEPENDENCY_UNAVAILABLE",
                str(exc),
                fatal=False,
                turn_id=self.current_turn_id,
                request_id=self.current_request_id or control.request_id,
            )
            return True

    async def start_session(self, control) -> bool:
        if control.type != "session.start" or control.turn_id or control.request_id:
            await self.fail("INVALID_STATE", "first message must be session.start")
            return False
        try:
            data = SessionStartData.model_validate(control.data)
        except ValidationError:
            await self.fail("INVALID_COMMAND", "session.start requires a valid hardware_code")
            return False
        if data.client_type == "web-harness" and not data.hardware_code.startswith(
            "browser-harness-"
        ):
            await self.fail(
                "CLIENT_IDENTITY_MISMATCH",
                "web-harness must use a browser-harness hardware_code",
            )
            return False
        link = self.store.get(self.conversation_id, data.hardware_code)
        if link is None:
            await self.fail("SESSION_NOT_FOUND", "conversation does not belong to this device")
            return False
        key = (data.hardware_code, self.conversation_id)
        if self.voice_runtime.is_deleting_conversation(self.conversation_id):
            await self.fail("SESSION_BUSY", "conversation is being deleted")
            return False
        if key in self.active_sessions:
            await self.fail("SESSION_BUSY", "conversation already has a realtime connection")
            return False
        self.active_sessions.add(key)
        self.registered_key = key
        self.hardware_code = data.hardware_code
        self.client_type = data.client_type
        self.agent_session_id = link.agent_session_id
        self.session_started = True
        self.expected_client_seq += 1
        runtime_attached = False
        resumed = False
        log_event(
            logger,
            logging.INFO,
            "voice.pipeline_starting",
            conversation_id=self.conversation_id,
        )
        try:
            lease = await self.voice_runtime.attach(
                self.conversation_id,
                data.hardware_code,
                agent_session_id=self.agent_session_id,
            )
            resumed = lease.resumed
            self.agent_session_id = lease.agent_session_id
            self.voice_session = lease.session
            if self.closing:
                return False
            self.voice_available = True
            self.voice_shutdown_expected = False
            runtime_attached = True
            self.voice_reader = asyncio.create_task(self.relay_voice_events())
            log_event(
                logger,
                logging.INFO,
                "voice.pipeline_attached",
                conversation_id=self.conversation_id,
                runtime_attached=True,
            )
        except ResidentRuntimeUnavailable as exc:
            self.voice_available = False
            self.voice_error_code = attach_error_code(exc.state)
            self.voice_error_message = str(exc)
            log_event(
                logger,
                logging.WARNING,
                "voice.pipeline_not_ready",
                conversation_id=self.conversation_id,
                runtime_state=exc.state,
            )
        except (AgentUpstreamError, VoiceUpstreamError) as exc:
            marker = getattr(self.voice, "mark_pipeline_error", None)
            if marker:
                marker(str(exc))
            await self._close_voice()
            self.voice_available = False
            self.voice_error_code = "DEPENDENCY_UNAVAILABLE"
            self.voice_error_message = "Voice Service could not be started"
            log_event(
                logger,
                logging.ERROR,
                "voice.pipeline_failed",
                conversation_id=self.conversation_id,
                dependency="voice_service",
                error_type=type(exc).__name__,
                error_reason=str(exc),
            )
        self.store.touch(self.conversation_id, data.hardware_code)
        await self.send_control(
            "session.ready",
            {
                "conversation_id": self.conversation_id,
                "client_type": self.client_type,
                "mode": "upstream",
                "agent_ready": self.agent_session_id is not None,
                "voice_available": self.voice_available,
                "voice_resume": bool(getattr(self.voice, "supports_session_resume", False)),
                "resumed": resumed,
                "voice_error_code": self.voice_error_code,
                "soft_cancel": self.voice_available,
                "strict_half_duplex": True,
                "runtime_attached": runtime_attached,
                "capabilities": [
                    "input_commit",
                    "turn_cancel",
                    "playback_receipts",
                    *([WEBRTC_OUTPUT_CAPABILITY] if self._supports_webrtc_output() else []),
                    *(
                        [TTS_SPEED_CAPABILITY]
                        if runtime_attached and self._supports_tts_speed()
                        else []
                    ),
                    *(
                        [
                            "wake_ack",
                            "wake_cache",
                            "audio_only_stop",
                            "resident_runtime",
                            "voice_resume",
                        ]
                        if runtime_attached
                        else []
                    ),
                ],
                "input": {
                    "sample_rate": 16_000,
                    "channels": 1,
                    "format": "s16le",
                    "frame_duration_ms": 20,
                    "pcm_bytes_per_frame": PCM_BYTES_PER_FRAME,
                },
                "output": {
                    "sample_rate": OUTPUT_SAMPLE_RATE,
                    "channels": 1,
                    "format": "s16le",
                    "frame_duration_ms": 20,
                    "pcm_bytes_per_frame": OUTPUT_FRAME_BYTES,
                },
            },
        )
        if self.closing:
            return False
        self._start_title_watch()
        self.touch_meaningful_activity()
        self.meaningful_idle_task = asyncio.create_task(self._watch_meaningful_idle())
        log_event(
            logger,
            logging.INFO,
            "realtime.session_ready",
            conversation_id=self.conversation_id,
            agent_ready=self.agent_session_id is not None,
            voice_available=self.voice_available,
            error_code=self.voice_error_code,
        )
        return True

    def _start_title_watch(self) -> None:
        if not self.closing and self.agent_session_id is not None and self.title_task is None:
            self.title_task = asyncio.create_task(self._relay_titles(self.agent_session_id))

    async def _relay_titles(self, session_id: str) -> None:
        async with aclosing(self.agent.watch_session_titles(session_id)) as titles:
            async for title, revision in titles:
                if self.closing or self.cleaned_up or self.agent_session_id != session_id:
                    break
                try:
                    await self.send_control(
                        CONVERSATION_TITLE_UPDATED,
                        {"title": title, "title_revision": revision},
                    )
                except WebSocketDisconnect:
                    return

    async def trigger_wake(self, data: dict[str, Any], request_id: str | None) -> bool:
        self.validate_empty(data)
        if not self.voice_available or self.voice_session is None:
            await self.send_error(
                "WAKE_NOT_READY",
                self.voice_error_message or "voice wake cache is not ready",
                fatal=False,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        if self.current_turn_id is not None or self.turn_cancellations:
            await self.send_error(
                "INVALID_STATE",
                "wake acknowledgement requires an idle conversation",
                fatal=False,
                turn_id=self.current_turn_id,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        if self.wake_active:
            await self.send_error(
                "WAKE_ALREADY_ACTIVE",
                "wake acknowledgement is already playing",
                fatal=False,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        self.expected_client_seq += 1
        self.wake_active = True
        self.wake_id = f"wake_{uuid4().hex}"
        self.wake_request_id = request_id
        self.wake_started_at = time.monotonic()
        self.wake_first_audio_at = None
        self.wake_audio_chunks = 0
        self.wake_audio_bytes = 0
        self.wake_relay_drained.clear()
        await self.send_control(
            "wake.started",
            {
                "wake_id": self.wake_id,
                "sample_rate": OUTPUT_SAMPLE_RATE,
                "channels": 1,
                "format": "s16le",
            },
            request_id=request_id,
        )
        self.wake_task = asyncio.create_task(
            self._run_wake(self.wake_id, request_id),
            name=f"wake-{self.wake_id}",
        )
        return True

    async def _run_wake(self, wake_id: str, request_id: str | None) -> None:
        session = self.voice_session
        if session is None:
            return
        try:
            result = await session.play_wake(wake_id)
            if not self.wake_active or self.wake_id != wake_id:
                return
            expected_chunks = result["audio_chunks"]
            try:
                async with asyncio.timeout(WAKE_RELAY_TIMEOUT):
                    await self.wake_relay_drained.wait()
                    # The relay only queues frames; wait for the paced worker to
                    # finish sending them before reporting the ack as complete.
                    await self._wait_audio_egress(self.generation)
            except TimeoutError as exc:
                raise VoiceUpstreamError("wake audio relay did not drain") from exc
            if self.wake_audio_chunks != expected_chunks:
                raise VoiceUpstreamError("wake audio relay count does not match upstream")
            completed_at = time.monotonic()
            await self.send_control(
                "wake.completed",
                {
                    "wake_id": wake_id,
                    "audio_chunks": self.wake_audio_chunks,
                    "audio_bytes": self.wake_audio_bytes,
                    "audio_duration_ms": self.wake_audio_chunks * OUTPUT_FRAME_DURATION_MS,
                    "upstream_audio_chunks": result["audio_chunks"],
                    "trigger_to_first_audio_ms": self._duration_ms(
                        self.wake_started_at,
                        self.wake_first_audio_at,
                    ),
                    "trigger_to_completed_ms": self._duration_ms(
                        self.wake_started_at,
                        completed_at,
                    ),
                },
                request_id=request_id,
            )
            log_event(
                logger,
                logging.INFO,
                "wake.completed",
                conversation_id=self.conversation_id,
                wake_id=wake_id,
                audio_chunks=self.wake_audio_chunks,
                audio_bytes=self.wake_audio_bytes,
                trigger_to_first_audio_ms=self._duration_ms(
                    self.wake_started_at,
                    self.wake_first_audio_at,
                ),
                trigger_to_completed_ms=self._duration_ms(
                    self.wake_started_at,
                    completed_at,
                ),
            )
            self.touch_meaningful_activity()
        except VoiceUpstreamError as exc:
            if self.wake_active and self.wake_id == wake_id:
                await self.send_error(
                    "WAKE_NOT_READY",
                    str(exc),
                    fatal=False,
                    request_id=request_id,
                )
        finally:
            if self.wake_id == wake_id:
                self.wake_active = False
                self.wake_id = None
                self.wake_request_id = None
                self.wake_started_at = None
                self.wake_first_audio_at = None
            if self.wake_task is asyncio.current_task():
                self.wake_task = None

    def _begin_turn(
        self,
        input_mode: str,
        request_id: str | None,
        *,
        via_voice: bool,
        audio_response_required: bool = False,
    ) -> int:
        """Reset per-turn state shared by audio and text submissions."""
        self.generation += 1
        self.http_model_timings = []
        self.turn_created_ms = time.time_ns() // 1_000_000
        self.voice_well = ""
        self.current_turn_id = f"turn_{uuid4().hex}"
        self.current_request_id = request_id
        self.turn_input = input_mode
        self.turn_via_voice = via_voice
        self.audio_response_required = audio_response_required
        self.audio_output_started = False
        self.upstream_response_started = False
        self.upstream_stop_seen = False
        self.tts_started = False
        self.turn_finishing = False
        self.output_timing: dict[str, float] = {}
        self.rtp_valid_samples = 0
        self.rtp_sent_packets = 0
        self.rtp_tail_timestamp = None
        self._audio_queue_depth_max = 0
        self.assistant_text_events = 0
        self.assistant_text_characters = 0
        self._spoken_bot_output_segments.clear()
        self._text_delta_source = None
        self.generation_finished_at: float | None = None
        self.stale_output_events = 0
        self.stale_output_audio_chunks = 0
        self.stale_output_audio_bytes = 0
        self.audio_egress_high_water_bytes = 0
        self.turn_started_at = time.monotonic()
        self.commit_received_at = None
        self.first_transcript_at = None
        self.final_transcript_at = None
        self.first_text_delta_at = None
        self.tts_started_at = None
        self.first_audio_at = None
        self.playback_diagnostics = None
        self.audio_suppressed = False
        self.audio_output_ended = False
        self.expected_client_seq += 1
        return self.generation

    async def start_audio(self, payload: AudioStartData, request_id: str | None) -> bool:
        if self.wake_active:
            await self.send_error(
                "INVALID_STATE",
                "wait for wake.completed before starting audio",
                fatal=False,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        if (
            self.current_turn_id is not None
            or self.turn_cancellations
            or self.conversation_transition
        ):
            await self.send_error("INVALID_STATE", "the previous turn is still active", fatal=False)
            self.expected_client_seq += 1
            return True
        if not self.voice_available or self.voice_session is None:
            await self.send_error(
                self.voice_error_code or "VOICE_UNAVAILABLE",
                self.voice_error_message or "voice is unavailable for this conversation",
                fatal=False,
            )
            self.expected_client_seq += 1
            return True
        if not self.voice_session.output_webrtc_ready:
            return await self._reject_unready_output(request_id)
        self._begin_turn("audio", request_id, via_voice=True)
        self.discard_recording_id = None
        self.audio_started = True
        self.audio_committed = False
        self.voice_activity_detected = False
        self.final_transcript_seen = False
        self.audio_input_chunks = 0
        self.audio_input_bytes = 0
        self.pending_voice_events.clear()
        reset_pacing(self.audio_pacing)
        assert self.voice_session is not None
        try:
            self.requested_tts_speed = payload.requested_tts_speed
            self.voice_well = current_voice_well(self.websocket.app.state)
            self.effective_tts_speed = await self.voice_session.begin_turn(
                self.current_turn_id,
                "audio",
                tts_speed=self.requested_tts_speed,
                current_well=self.voice_well,
            )
        except WebRTCOutputUnavailable:
            self._clear_turn()
            return await self._reject_unready_output(request_id)
        except VoiceUpstreamError:
            self._clear_turn()
            raise
        self.capture_timeout_task = asyncio.create_task(self._capture_timeout(self.generation))
        self.touch_meaningful_activity()
        await self.send_control(
            "turn.ready",
            {"input": "audio"},
            turn_id=self.current_turn_id,
            request_id=request_id,
        )
        log_event(
            logger,
            logging.INFO,
            "turn.capture_started",
            conversation_id=self.conversation_id,
            turn_id=self.current_turn_id,
            request_id=request_id,
            timeout_seconds=self.audio_capture_timeout,
        )
        return True

    async def commit_audio(self, data: dict[str, Any], turn_id: str | None) -> bool:
        if self.discard_recording_id and turn_id in {None, self.discard_recording_id}:
            self.expected_client_seq += 1
            self.discard_recording_id = None
            return True
        try:
            boundary = AudioCommitData.model_validate(data)
        except ValidationError:
            boundary = None
        previous = self.last_recording_commit
        if previous and turn_id == previous[0] == self.current_turn_id and not self.audio_started:
            self.expected_client_seq += 1
            if boundary == previous[1]:
                await self.send_control(
                    "input_audio.committed", {}, turn_id=turn_id, request_id=self.current_request_id
                )
            else:
                await self.send_error(
                    "INVALID_AUDIO", "conflicting recording boundary", fatal=False, turn_id=turn_id
                )
            return True
        if not self.audio_started or self.current_turn_id is None:
            await self.send_error(
                "INVALID_STATE",
                "audio.start and turn.ready are required first",
                fatal=False,
            )
            self.expected_client_seq += 1
            return True
        if turn_id is not None and turn_id != self.current_turn_id:
            await self.send_error(
                "STALE_TURN",
                "turn_id is not active",
                fatal=False,
                turn_id=turn_id,
            )
            self.expected_client_seq += 1
            return True
        if (
            boundary is None
            or boundary.last_frame != self.audio_input_chunks
            or boundary.samples != self.audio_input_bytes // 2
        ):
            self.expected_client_seq += 1
            await self._cancel_active_turn(
                reason="invalid_audio",
                error_code="INVALID_AUDIO",
                error_message="recording boundary does not match received PCM",
            )
            return True
        generation = self.generation
        active_turn = self.current_turn_id
        request_id = self.current_request_id
        buffered_events = len(self.pending_voice_events)
        self.commit_received_at = time.monotonic()
        received_at_ms = time.time_ns() // 1_000_000
        self.last_recording_commit = (active_turn, boundary)
        self.voice_activity_detected |= boundary.speech_detected
        self.audio_started = False
        self.expected_client_seq += 1
        await self._cancel_task(self.capture_timeout_task)
        self.capture_timeout_task = None
        self.touch_meaningful_activity()
        await self.send_control(
            "input_audio.committed",
            {},
            turn_id=active_turn,
            request_id=request_id,
        )
        log_event(
            logger,
            logging.INFO,
            "turn.commit_received",
            conversation_id=self.conversation_id,
            turn_id=active_turn,
            request_id=request_id,
            received_at_ms=received_at_ms,
            audio_chunks=self.audio_input_chunks,
            audio_bytes=self.audio_input_bytes,
            buffered_events=buffered_events,
            capture_duration_ms=self._duration_ms(self.turn_started_at, self.commit_received_at),
        )
        assert self.voice_session is not None
        await self._arm_transcription_timeout(generation)
        await self._open_commit_gate(generation)
        self.voice_commit_task = asyncio.create_task(
            self._commit_voice_turn(generation, active_turn)
        )
        return True

    async def _commit_voice_turn(self, generation: int, turn_id: str) -> None:
        session = self.voice_session
        if session is None:
            return
        try:
            async with asyncio.timeout(VOICE_COMMIT_ACK_TIMEOUT):
                await session.commit()
            if self.commit_received_at is not None and generation == self.generation:
                log_event(
                    logger,
                    logging.INFO,
                    "turn.recording_ack",
                    turn_id=turn_id,
                    elapsed_ms=round((time.monotonic() - self.commit_received_at) * 1000, 2),
                )
        except asyncio.CancelledError:
            raise
        except (TimeoutError, VoiceUpstreamError):
            if generation == self.generation and turn_id == self.current_turn_id:
                await self._handle_voice_failure(
                    "VOICE_FAILED",
                    "voice input commit was not acknowledged",
                )

    async def _open_commit_gate(self, generation: int) -> None:
        async with self.voice_event_lock:
            if generation != self.generation or self.current_turn_id is None:
                return
            self.audio_committed = True
            pending = self.pending_voice_events
            self.pending_voice_events = []
            log_event(
                logger,
                logging.INFO,
                "voice.commit_gate_opened",
                conversation_id=self.conversation_id,
                turn_id=self.current_turn_id,
                buffered_events=len(pending),
            )
        for event_generation, event in pending:
            if not self._enqueue_voice_process_event(event_generation, event):
                await self._cancel_active_turn(
                    reason="output_backpressure",
                    error_code="OUTPUT_BACKPRESSURE",
                    error_message="voice event processor exceeded its bounded queue",
                )
                return

    def schedule_new_conversation(self) -> str:
        """Reserve a conversation for a successful ordinary assistant turn."""
        if (
            self.current_turn_id is None
            or self.turn_cancellations
            or self.turn_finishing
            or self.cleaned_up
            or self.conversation_transition
            or self.hardware_code is None
            or self.agent_session_id is None
        ):
            raise ValueError("当前轮次不能创建新会话。")
        if self.pending_new_conversation is None:
            self.pending_new_conversation = self.store.add(self.hardware_code)
        return self.pending_new_conversation.conversation_id

    def _discard_new_conversation(self) -> None:
        if self.pending_new_conversation is not None and self.hardware_code is not None:
            self.store.delete(self.pending_new_conversation.conversation_id, self.hardware_code)
            self.pending_new_conversation = None

    async def submit_text(
        self,
        payload: TextInputData,
        request_id: str | None,
    ) -> bool:
        if (
            self.current_turn_id is not None
            or self.turn_cancellations
            or self.conversation_transition
        ):
            await self.send_error("INVALID_STATE", "the previous turn is still active", fatal=False)
            self.expected_client_seq += 1
            return True
        if not payload.text_only and (
            not self.voice_available
            or self.voice_session is None
            or not self.voice_session.output_webrtc_ready
        ):
            return await self._reject_unready_output(request_id)
        normalized_text = payload.text
        generation = self._begin_turn(
            "text",
            request_id,
            via_voice=not payload.text_only,
            audio_response_required=not payload.text_only,
        )
        self._arm_first_answer_timeout(generation)
        if self.turn_via_voice:
            assert self.voice_session is not None
            try:
                self.requested_tts_speed = payload.requested_tts_speed
                self.effective_tts_speed = await self.voice_session.begin_turn(
                    self.current_turn_id, "text", tts_speed=self.requested_tts_speed
                )
            except WebRTCOutputUnavailable:
                await self._cancel_turn_watchdogs()
                self._clear_turn()
                return await self._reject_unready_output(request_id)
            except (AgentUpstreamError, VoiceUpstreamError):
                if generation != self.generation:
                    return True
                self._clear_turn()
                raise
            if generation != self.generation:
                return True
        self.touch_meaning_activity_for_turn()
        await self.send_control(
            "turn.started",
            {"input": "text"},
            turn_id=self.current_turn_id,
            request_id=request_id,
        )
        if generation != self.generation:
            return True
        if self.turn_via_voice:
            assert self.voice_session is not None
            await self.voice_session.send_text(normalized_text, audio_response=True)
            await self._arm_turn_timeout(generation)
        else:
            self.text_task = asyncio.create_task(self._run_text(normalized_text, generation))
        log_event(
            logger,
            logging.INFO,
            "turn.started",
            conversation_id=self.conversation_id,
            turn_id=self.current_turn_id,
            request_id=request_id,
            input_mode="text",
            agent_transport="realtime_agent" if self.turn_via_voice else "agent_http",
            input_characters=len(payload.text),
            text_only=payload.text_only,
        )
        return True

    def touch_meaning_activity_for_turn(self) -> None:
        self.touch_meaningful_activity()

    async def _create_bound_agent_session(self) -> str:
        """Create, journal, and bind an Agent session with rollback on failure."""
        assert self.hardware_code is not None
        started = time.monotonic()
        session_id = await self.agent.create_session()
        self.store.add_pending_voice_session(session_id)
        try:
            self.store.bind_agent_session(self.conversation_id, self.hardware_code, session_id)
        except BaseException:
            self.store.remove_pending_voice_session(session_id)
            with suppress(AgentUpstreamError):
                await self.agent.delete_session(session_id)
            raise
        self.store.remove_pending_voice_session(session_id)
        logger.info(
            "voice.agent_session_created elapsed_ms=%d session_id=%s",
            round((time.monotonic() - started) * 1000),
            session_id,
        )
        return session_id

    async def _run_text(self, text: str, generation: int) -> None:
        async def on_text(delta: str) -> None:
            if generation == self.generation and self.current_turn_id:
                self.touch_meaningful_activity()
                await self._record_assistant_text(
                    "agent-http", delta, self.current_turn_id, self.current_request_id
                )

        guard = AnswerGuard(contains_cjk(text))

        async def notice(reason: str) -> None:
            for chunk in guard.flush():
                await on_text(chunk)
            if key := fallback_prompt(reason, bool(self.assistant_text_characters)):
                await on_text(fixed_prompt_text(key, ANSWER_NOTICES[key]))

        async def bind_session() -> None:
            if self.agent_session_id is None:
                self.agent_session_id = await self._create_bound_agent_session()
                if generation == self.generation:
                    self._start_title_watch()

        try:
            turn_id = self.current_turn_id
            turn = await prepare_answer(
                text, self.websocket.app.state, self, turn_id, record_direct=False
            )
            model_steps = ()
            if turn.answer:
                await on_text(turn.answer)
                try:
                    async with asyncio.timeout(FALLBACK_HISTORY_SECONDS):
                        await bind_session()
                        if generation == self.generation:
                            await record_local_answer(
                                self.agent,
                                self.agent_session_id,
                                turn_id,
                                self.turn_created_ms,
                                text,
                                turn.answer,
                            )
                except (AgentUpstreamError, TimeoutError):
                    logger.warning("agent.direct_history_unavailable")
            else:
                await bind_session()
                if generation != self.generation:
                    return

                async def visible(delta: str) -> None:
                    for chunk in guard.feed(delta):
                        await on_text(chunk)

                reply = await prompt_prepared_answer(
                    self.websocket.app.state, self, turn_id, turn.prompt, on_text=visible
                )
                model_steps = reply.model_steps if reply else ()
                await notice("empty")
            if self.diagnostics is not None:
                self.diagnostics.record_voice(
                    turn_id,
                    {
                        "kb_ms": turn.kb_ms,
                        "kb_chars": turn.kb_chars,
                        "route_ms": turn.route_ms,
                        "verdict_ms": turn.verdict_ms,
                        "model_steps": list(model_steps),
                        "model_http": list(self.http_model_timings),
                        "output_chars": self.assistant_text_characters,
                    },
                )
            if generation != self.generation:
                return
            self.generation_finished_at = time.monotonic()
            await self._finish_turn(generation)
        except asyncio.CancelledError:
            raise
        except HTTPException as exc:
            if exc.status_code != 409:
                raise
        except (AgentUpstreamError, TimeoutError) as exc:
            if generation != self.generation or not self.current_turn_id:
                return
            status = exc.status_code if isinstance(exc, AgentUpstreamError) else None
            log_event(
                logger,
                logging.ERROR,
                "agent.turn_failed",
                turn_id=self.current_turn_id,
                error_type=type(exc).__name__,
                status=status,
            )
            if status == 503:
                reason = "model_unavailable"
            elif status == 504 or isinstance(exc, TimeoutError):
                reason = "timeout"
            else:
                reason = "failure"
            await notice(reason)
            self.generation_finished_at = time.monotonic()
            await self._finish_turn(generation)

    async def handle_binary(self, frame: bytes) -> bool:
        discarding = getattr(self, "discard_recording_id", None) is not None
        if not self.session_started or (not self.audio_started and not discarding):
            await self.fail("INVALID_STATE", "binary audio requires audio.start")
            return False
        try:
            try:
                header, pcm = unpack_audio(frame)
            except InvalidAudioPayload as exc:
                header, pcm = exc.header, None
            self.check_sequence(header.seq)
        except ValueError as exc:
            code = "INVALID_SEQUENCE" if "seq" in str(exc) else "INVALID_AUDIO"
            await self.fail(code, str(exc))
            return False
        if header.session_id != self.conversation_id:
            await self.fail("STALE_SESSION", "audio session_id does not match")
            return False
        self.expected_client_seq += 1
        if discarding:
            if pcm is None or self.discard_frames_remaining <= 0:
                await self.fail("INVALID_AUDIO", "invalid or excess audio after recording ended")
                return False
            self.discard_frames_remaining -= 1
            return True
        if pcm is None:
            await self._cancel_active_turn(
                reason="invalid_audio",
                error_code="INVALID_AUDIO",
                error_message="recording contains a damaged PCM frame",
            )
            return True
        if self.audio_input_chunks >= input_frames_for_seconds(self.audio_capture_timeout):
            await self._cancel_active_turn(
                reason="invalid_audio",
                error_code="INVALID_AUDIO",
                error_message="recording exceeds its sample budget",
            )
            return True
        self.audio_input_chunks += 1
        self.audio_input_bytes += len(pcm)
        self.touch_meaningful_activity()
        assert self.voice_session is not None
        try:
            async with asyncio.timeout(VOICE_COMMIT_TIMEOUT):
                await self.voice_session.send_audio(pcm)
        except (TimeoutError, VoiceUpstreamError):
            await self._handle_voice_failure(
                "VOICE_FAILED",
                "voice recording could not receive the audio",
            )
            return False
        return True

    async def relay_voice_events(self) -> None:
        assert self.voice_session is not None
        try:
            while True:
                event = await self.voice_session.receive()
                await self._route_voice_event(event)
                if self.closing:
                    return
        except asyncio.CancelledError:
            raise
        except VoiceEventBackpressureError:
            if self.voice_shutdown_expected:
                return
            await self._handle_voice_failure(
                "OUTPUT_BACKPRESSURE",
                "voice control event delivery could not be guaranteed",
            )
        except VoiceUpstreamError:
            if self.voice_shutdown_expected:
                return
            await self._handle_voice_failure(
                "VOICE_FAILED",
                "voice event reader failed",
            )

    async def _route_voice_event(self, event: dict[str, Any]) -> None:
        deferred = False
        try:
            deferred = await self._route_voice_event_impl(event)
        finally:
            if not deferred:
                self._ack_pcm(event)

    @staticmethod
    def _ack_pcm(event: dict[str, Any]) -> None:
        admitted = event.get("_pcm_admitted")
        if isinstance(admitted, asyncio.Future) and not admitted.done():
            admitted.set_result(None)

    async def _route_voice_event_impl(self, event: dict[str, Any]) -> bool | None:
        event_type = str(event.get("type") or "")
        if event_type == "error":
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            error = str(data.get("error") or "")
            fatal = bool(data.get("fatal"))
            if not fatal and "TTS context" in error and "completed with no audio" in error:
                await self._cancel_active_turn(
                    reason="tts_no_audio",
                    error_code="TTS_NO_AUDIO",
                    error_message="the speech provider completed without producing audio",
                )
            elif fatal:
                await self._handle_voice_failure("VOICE_FAILED", "voice pipeline failed")
            else:
                # A turn-scoped pipeline failure only voids this turn: the voice
                # service keeps the pipeline alive, so the realtime connection and
                # its text path remain usable.
                log_event(
                    logger,
                    logging.WARNING,
                    "voice.turn_error",
                    conversation_id=self.conversation_id,
                    turn_id=self.current_turn_id,
                    error_message=error[:200],
                )
                await self._cancel_active_turn(
                    reason="voice_error",
                    error_code="VOICE_TURN_FAILED",
                    error_message="the voice pipeline failed this turn",
                    cancel_voice=False,
                )
            return
        if event_type == "connection.closed":
            await self._handle_voice_failure(
                "VOICE_DISCONNECTED",
                "voice pipeline disconnected",
            )
            return
        if event_type == "wake-audio":
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            pcm = data.get("pcm")
            wake_id = data.get("wake_id")
            sample_rate = data.get("sample_rate", OUTPUT_SAMPLE_RATE)
            if isinstance(wake_id, str) and self._valid_frame_payload(
                pcm, sample_rate, turn_id=None
            ):
                if (
                    "_pcm_admitted" in event
                    and self.audio_egress_max_bytes >= OUTPUT_FRAME_BYTES
                    and not await self._wait_pcm_admission(self.generation)
                ):
                    return None
                self.send_wake_audio(
                    pcm,
                    sample_rate=sample_rate,
                    wake_id=wake_id,
                    request_id=self.wake_request_id,
                )
            return
        if event_type == "wake-media-drained":
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            if data.get("wake_id") == self.wake_id:
                self.wake_relay_drained.set()
            return
        overflow = False
        process_now = False
        async with self.voice_event_lock:
            generation = self.generation
            if self.current_turn_id is None:
                return
            should_gate = (
                self.turn_input == "audio"
                and not self.audio_committed
                and event_type in VOICE_PUBLIC_EVENTS
            )
            if should_gate:
                if event.get("_turn_token") not in {None, self.current_turn_id}:
                    self.stale_output_events += 1
                    return
                overflow = len(self.pending_voice_events) >= VOICE_PROCESS_QUEUE_MAX
                if not overflow:
                    self.pending_voice_events.append((generation, event))
            else:
                process_now = True
        if overflow:
            await self._cancel_active_turn(
                reason="output_backpressure",
                error_code="OUTPUT_BACKPRESSURE",
                error_message="pre-commit voice output exceeded the in-memory limit",
            )
            return
        if not process_now:
            return
        if not self._enqueue_voice_process_event(generation, event):
            self._ack_pcm(event)
            await self._cancel_active_turn(
                reason="output_backpressure",
                error_code="OUTPUT_BACKPRESSURE",
                error_message="voice event processor exceeded its bounded queue",
            )
            return None
        return True

    def _enqueue_voice_process_event(
        self,
        generation: int,
        event: dict[str, Any],
    ) -> bool:
        try:
            self.voice_process_queue.put_nowait((generation, event))
        except asyncio.QueueFull:
            return False
        return True

    async def _run_voice_event_processor(self) -> None:
        while True:
            generation, event = await self.voice_process_queue.get()
            try:
                await self._process_voice_event(event, generation)
            except WebSocketDisconnect:
                return
            except AudioOutputBackpressure:
                self._ack_pcm(event)
                await self._cancel_active_turn(
                    reason="output_backpressure",
                    error_code="OUTPUT_BACKPRESSURE",
                    error_message="voice output exceeded the bounded App egress queue",
                )
            finally:
                self._ack_pcm(event)
                self.voice_process_queue.task_done()

    def _discard_voice_process_queue(self) -> None:
        while True:
            try:
                _, event = self.voice_process_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._ack_pcm(event)
            self.voice_process_queue.task_done()

    async def _process_voice_event(self, event: dict[str, Any], generation: int) -> None:
        event_type = str(event.get("type") or "")
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        event_token = event.get("_turn_token")
        if (
            generation != self.generation
            or self.current_turn_id is None
            or (event_token is not None and event_token != self.current_turn_id)
        ):
            self.stale_output_events += 1
            return
        turn_id = self.current_turn_id
        request_id = self.current_request_id

        if event_type == "user-transcription":
            is_final = bool(data.get("final"))
            now = time.monotonic()
            self.first_transcript_at = self.first_transcript_at or now
            if is_final:
                self.final_transcript_at = self.final_transcript_at or now
                self._arm_first_answer_timeout(generation)
            self.final_transcript_seen = self.final_transcript_seen or is_final
            self.voice_activity_detected = True
            self.touch_meaningful_activity()
            if is_final:
                await self._cancel_task(self.transcription_timeout_task)
                self.transcription_timeout_task = None
                await self._arm_turn_timeout(generation)
                log_event(
                    logger,
                    logging.INFO,
                    "voice.transcript_final_observed",
                    conversation_id=self.conversation_id,
                    turn_id=turn_id,
                )
            message_type = "user.transcript.final" if is_final else "user.transcript.delta"
            key = "text" if is_final else "delta"
            await self.send_control(
                message_type,
                {key: str(data.get("text") or "")},
                turn_id=turn_id,
                request_id=request_id,
            )
            return

        if event_type == "bot-output":
            # A segment can produce several lifecycle events (new, in-progress,
            # completed). Forward the first event for each segment; filtering by
            # status alone drops later segments when their first event is marked
            # completed by push-text TTS.
            will_be_spoken = bool(data.get("will_be_spoken"))
            spoken_status = str(data.get("spoken_status") or "")
            segment_id = data.get("segment_id")
            is_new_segment = (
                isinstance(segment_id, int) and segment_id not in self._spoken_bot_output_segments
            )
            if is_new_segment:
                self._spoken_bot_output_segments.add(segment_id)
            allowed_status = {"new", "in-progress", "completed"}
            if segment_id is None:
                allowed_status.remove("completed")
            if (
                will_be_spoken
                and (is_new_segment or segment_id is None)
                and spoken_status in allowed_status
            ):
                await self._record_assistant_text(
                    "bot-output", str(data.get("text") or ""), turn_id, request_id
                )
            return

        if event_type in {"bot-llm-started", "bot-llm-text"}:
            self._arm_first_answer_timeout(generation)
            self.upstream_stop_seen = False
            first_response = not self.upstream_response_started
            self.upstream_response_started = True
            self.touch_meaningful_activity()
            await self._cancel_task(self.transcription_timeout_task)
            self.transcription_timeout_task = None
            await self._arm_turn_timeout(generation)
            if first_response:
                log_event(
                    logger,
                    logging.INFO,
                    "agent.response_started",
                    conversation_id=self.conversation_id,
                    turn_id=turn_id,
                )
            if event_type == "bot-llm-text":
                await self._record_assistant_text(
                    "bot-llm-text", str(data.get("text") or ""), turn_id, request_id
                )
            return

        if event_type in {"bot-tts-started", "bot-started-speaking"}:
            self._arm_first_answer_timeout(generation)
            self.upstream_stop_seen = False
            self.upstream_response_started = True
            self.tts_started = True
            self.tts_started_at = self.tts_started_at or time.monotonic()
            self.touch_meaningful_activity()
            await self._cancel_task(self.transcription_timeout_task)
            self.transcription_timeout_task = None
            await self._arm_turn_timeout(generation)
            return

        if event_type in {TURN_OUTPUT_STARTED, TURN_OUTPUT_PROGRESS}:
            if self.audio_suppressed or data.get("transport") != "webrtc":
                return
            samples = data.get("valid_samples")
            if type(samples) is not int or samples <= self.rtp_valid_samples:
                return
            if not self._accept_first_answer():
                return
            self.rtp_valid_samples = samples
            packets = data.get("sent_packets")
            if type(packets) is int and packets >= self.rtp_sent_packets:
                self.rtp_sent_packets = packets
            self.first_audio_at = self.first_audio_at or time.monotonic()
            self.upstream_response_started = True
            self.touch_meaningful_activity()
            await self._cancel_task(self.transcription_timeout_task)
            self.transcription_timeout_task = None
            await self._arm_turn_timeout(generation)
            await self._start_audio_output(
                generation=generation,
                webrtc=self.voice_session.webrtc_output_start or {},
            )
            return

        if event_type == "turn-output-drained":
            if data.get("turn_token") != turn_id:
                self.stale_output_events += 1
                return
            self.upstream_stop_seen = True
            await self._finish_turn(generation, webrtc_end=data.get("webrtc_end"))
            return

        if event_type == "bot-llm-stopped":
            self.generation_finished_at = time.monotonic()
        if event_type in {
            "bot-llm-stopped",
            "bot-stopped-speaking",
            "bot-tts-stopped",
        }:
            self.upstream_stop_seen = True
            return

    async def _record_assistant_text(
        self, source: str, delta: str, turn_id: str, request_id: str | None
    ) -> None:
        """Publish assistant text from one source per turn, ignoring empty deltas."""
        if not delta or (self._text_delta_source not in (None, source)):
            return
        if self.first_text_delta_at is None and not delta.strip():
            return
        generation = self.generation
        sent = await self._send_controls(
            (("assistant.text.delta", {"delta": delta}),),
            turn_id,
            request_id,
            answer_generation=generation,
        )
        if sent and generation == self.generation:
            self._text_delta_source = source
            self.first_text_delta_at = self.first_text_delta_at or time.monotonic()
            self.assistant_text_events += 1
            self.assistant_text_characters += len(delta)

    async def _start_audio_output(
        self,
        *,
        generation: int,
        webrtc: dict[str, int],
    ) -> None:
        if (
            self.audio_output_started
            or self.current_turn_id is None
            or generation != self.generation
        ):
            return
        self.audio_output_started = True
        data = {
            "sample_rate": OUTPUT_SAMPLE_RATE,
            "channels": 1,
            "format": "s16le",
            "frame_duration": OUTPUT_FRAME_DURATION_MS,
            "transport": "webrtc",
            **webrtc,
        }
        await self.send_control(
            "assistant.audio.start",
            data,
            turn_id=self.current_turn_id,
            request_id=self.current_request_id,
        )
        log_event(
            logger,
            logging.INFO,
            "audio.output_started",
            conversation_id=self.conversation_id,
            turn_id=self.current_turn_id,
            transport="webrtc",
        )

    async def _finish_turn(
        self, generation: int, *, webrtc_end: dict[str, int | str] | None = None
    ) -> None:
        if generation != self.generation or self.current_turn_id is None:
            return
        if self._first_answer_expired():
            return
        self.turn_finishing = True
        # Generation is complete; the bounded sender owns progress while queued audio drains.
        await self._cancel_task(self.turn_timeout_task)
        self.turn_timeout_task = None
        if generation != self.generation or self.current_turn_id is None:
            return
        if self._first_answer_expired():
            return
        if (
            (self.turn_input == "audio" or self.audio_response_required)
            and self.upstream_response_started
            and not webrtc_end
            and not self.audio_suppressed
        ):
            self.turn_finishing = False
            await self._cancel_active_turn(
                reason="tts_no_audio",
                error_code="TTS_NO_AUDIO",
                error_message="the speech provider completed without producing audio",
                cancel_voice=False,
            )
            return
        turn_id = self.current_turn_id
        request_id = self.current_request_id
        input_mode = self.turn_input
        if webrtc_end and not self.audio_suppressed:
            self.rtp_valid_samples = int(webrtc_end["valid_samples"])
            self.rtp_sent_packets = int(webrtc_end.get("sent_packets", self.rtp_sent_packets))
            self.rtp_tail_timestamp = int(webrtc_end["rtp_timestamp"])
            timestamp = webrtc_end.get("rtp_start_timestamp")
            await self._start_audio_output(
                generation=generation,
                webrtc=(
                    {"rtp_start_timestamp": timestamp, "rtp_clock_rate": 48_000}
                    if isinstance(timestamp, int)
                    else {}
                ),
            )
        else:
            webrtc_end = None
        had_audio = webrtc_end is not None
        output_mode = "audio" if had_audio else "text_only"
        await self._cancel_turn_watchdogs()
        if had_audio and not self.audio_output_ended:
            await self.send_control(
                "assistant.audio.end",
                webrtc_end or {},
                turn_id=turn_id,
                request_id=request_id,
            )
            self.audio_output_ended = True
        submitted_at = self.commit_received_at or self.turn_started_at
        timings = {
            "input_to_first_text_ms": self._duration_ms(submitted_at, self.first_text_delta_at),
            "input_to_first_audio_ms": self._duration_ms(submitted_at, self.first_audio_at),
            "first_text_to_first_audio_ms": self._duration_ms(
                self.first_text_delta_at, self.first_audio_at
            )
            if self.first_text_delta_at is not None
            and self.first_audio_at is not None
            and self.first_audio_at >= self.first_text_delta_at
            else None,
        }
        if self.pending_new_conversation is not None:
            self.conversation_transition = True
            await self.send_control(
                "conversation.created",
                {
                    "conversation_id": self.pending_new_conversation.conversation_id,
                },
                turn_id=turn_id,
                request_id=request_id,
            )
            self.pending_new_conversation = None
        await self.send_control(
            "turn.completed",
            {
                "output_mode": output_mode,
                **({"audio_transport": "webrtc"} if webrtc_end else {}),
                "text_events": self.assistant_text_events,
                "audio_chunks": 0,
                "audio_bytes": 0,
                "timings": timings,
            },
            turn_id=turn_id,
            request_id=request_id,
        )
        log_event(
            logger,
            logging.INFO,
            "turn.completed",
            conversation_id=self.conversation_id,
            turn_id=turn_id,
            request_id=request_id,
            input_mode=input_mode,
            audio_input_chunks=self.audio_input_chunks,
            audio_input_bytes=self.audio_input_bytes,
            audio_transport="webrtc" if self.turn_via_voice else None,
            rtp_valid_samples=self.rtp_valid_samples,
            rtp_sent_packets=self.rtp_sent_packets,
            rtp_tail_timestamp=self.rtp_tail_timestamp,
            assistant_text_events=self.assistant_text_events,
            assistant_text_characters=self.assistant_text_characters,
            stale_output_events=self.stale_output_events,
            stale_output_audio_chunks=self.stale_output_audio_chunks,
            stale_output_audio_bytes=self.stale_output_audio_bytes,
            audio_egress_high_water_bytes=self.audio_egress_high_water_bytes,
            output_timing=self.output_timing,
            capture_duration_ms=self._duration_ms(
                self.turn_started_at,
                self.commit_received_at,
            ),
            commit_to_final_transcript_ms=self._duration_ms(
                self.commit_received_at,
                self.final_transcript_at,
            ),
            commit_to_first_text_ms=self._duration_ms(
                self.commit_received_at,
                self.first_text_delta_at,
            ),
            commit_to_first_audio_ms=self._duration_ms(
                self.commit_received_at,
                self.first_audio_at,
            ),
            output_mode=output_mode,
            timings=timings,
            server_seq=self.server_seq,
            resources=self._resource_window(),
        )
        self._record_turn_diagnostics(
            status="completed",
            turn_id=turn_id,
            request_id=request_id,
            input_mode=input_mode,
            output_mode=output_mode,
        )
        self._clear_turn()
        self.touch_meaningful_activity()

    def _record_turn_diagnostics(
        self,
        *,
        status: str,
        turn_id: str,
        request_id: str | None,
        input_mode: str | None,
        output_mode: str | None,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> None:
        """Store one compact latency record for the diagnostics API."""
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is None or not turn_id:
            return
        first_text_to_audio = (
            self._duration_ms(self.first_text_delta_at, self.first_audio_at)
            if self.first_text_delta_at is not None
            and self.first_audio_at is not None
            and self.first_audio_at >= self.first_text_delta_at
            else None
        )
        submitted_at = self.commit_received_at or self.turn_started_at
        diagnostics.record_turn(
            {
                "turn_id": turn_id,
                "conversation_id": self.conversation_id,
                "timestamp": utc_timestamp(),
                "status": status,
                "request_id": request_id,
                "agent_session_id": self.agent_session_id,
                "input_mode": input_mode,
                "output_mode": output_mode,
                "reason": reason,
                "error_code": error_code,
                "stages_ms": {
                    "capture": self._duration_ms(self.turn_started_at, self.commit_received_at),
                    "submit_to_transcript": self._duration_ms(
                        submitted_at, self.final_transcript_at
                    ),
                    "submit_to_first_text": self._duration_ms(
                        submitted_at, self.first_text_delta_at
                    ),
                    "submit_to_first_audio": self._duration_ms(submitted_at, self.first_audio_at),
                    "first_text_to_first_audio": first_text_to_audio,
                    "submit_to_generation_end": self._duration_ms(
                        submitted_at, self.generation_finished_at
                    ),
                },
                "audio": {
                    "transport": "webrtc" if self.turn_via_voice else None,
                    "requested_tts_speed": self.requested_tts_speed,
                    "effective_tts_speed": self.effective_tts_speed,
                    "valid_samples": self.rtp_valid_samples,
                    "media_sample_rate": OUTPUT_SAMPLE_RATE if self.turn_via_voice else None,
                    "sent_packets": self.rtp_sent_packets,
                    "rtp_tail_timestamp": self.rtp_tail_timestamp,
                    "text_chars": self.assistant_text_characters,
                    "delivery": (
                        "interrupted"
                        if self.audio_suppressed or status == "cancelled"
                        else "sender_drained"
                        if self.rtp_tail_timestamp is not None
                        else "none"
                    ),
                },
                "output_timing": dict(self.output_timing),
                "playback": self.playback_diagnostics,
                "resources": self._resource_window(),
            }
        )

    def _resource_window(self) -> dict[str, Any] | None:
        resources = getattr(self, "resources", None)
        started_at = getattr(self, "turn_started_at", None)
        if resources is None or started_at is None:
            return None
        return resources.window(started_at, time.monotonic())

    async def _capture_timeout(self, generation: int) -> None:
        await asyncio.sleep(self.audio_capture_timeout)
        if generation != self.generation or not self.audio_started:
            return
        await self._cancel_active_turn(
            reason="capture_timeout",
            error_code="CAPTURE_TIMEOUT",
            error_message="audio input was not committed before the capture deadline",
        )

    async def _arm_transcription_timeout(self, generation: int) -> None:
        await self._cancel_task(self.transcription_timeout_task)
        self.transcription_timeout_task = asyncio.create_task(
            self._transcription_timeout(generation)
        )

    async def _transcription_timeout(self, generation: int) -> None:
        await asyncio.sleep(self.transcription_timeout)
        if generation != self.generation or self.current_turn_id is None:
            return
        if self.final_transcript_seen or self.upstream_response_started:
            return
        if self.voice_activity_detected:
            await self._cancel_active_turn(
                reason="stt_timeout",
                error_code="STT_TIMEOUT",
                error_message="speech was detected but no final transcription was produced",
            )
        else:
            await self._cancel_active_turn(
                reason="no_speech",
                error_code="NO_SPEECH",
                error_message="no valid speech was detected in the committed audio",
            )

    async def _arm_turn_timeout(self, generation: int) -> None:
        self._turn_progress_deadline = time.monotonic() + self.upstream_timeout
        if self.turn_timeout_task is None or self.turn_timeout_task.done():
            self.turn_timeout_task = asyncio.create_task(self._timeout_turn(generation))

    def _arm_first_answer_timeout(self, generation: int) -> None:
        if self._first_answer_task is not None or self.first_text_delta_at is not None:
            return
        deadline = time.monotonic() + self.turn_first_answer_timeout
        self._first_answer_deadline = deadline
        self._first_answer_task = asyncio.create_task(
            self._wait_for_first_answer(generation, deadline)
        )

    def _accept_first_answer(self) -> bool:
        if self._first_answer_expired():
            return False
        if self._first_answer_deadline:
            self._stop_first_answer_timeout()
        return True

    def _first_answer_expired(self) -> bool:
        return 0 < self._first_answer_deadline <= time.monotonic()

    def _stop_first_answer_timeout(self) -> None:
        self._first_answer_deadline = 0.0
        task = self._first_answer_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _wait_for_first_answer(self, generation: int, deadline: float) -> None:
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
        await self._cancel_active_turn(
            reason="first_answer_timeout",
            error_code="TURN_TIMEOUT",
            error_message=fixed_prompt_text("timeout", ANSWER_NOTICES["timeout"]),
            unanswered_generation=generation,
        )

    async def _timeout_turn(self, generation: int) -> None:
        while generation == self.generation and self.current_turn_id is not None:
            remaining = self._turn_progress_deadline - time.monotonic()
            if remaining <= 0:
                await self._cancel_timed_out_turn()
                return
            await asyncio.sleep(remaining)

    async def _cancel_timed_out_turn(self) -> None:
        if self.audio_output_started:
            await self._cancel_active_turn(
                reason="tts_timeout",
                error_code="TTS_TIMEOUT",
                error_message=fixed_prompt_text("timeout", ANSWER_NOTICES["timeout"]),
            )
            return
        await self._cancel_active_turn(
            reason="timeout",
            error_code="TURN_TIMEOUT",
            error_message=fixed_prompt_text("timeout", ANSWER_NOTICES["timeout"]),
        )

    async def cancel_turn(
        self,
        data: dict[str, Any],
        turn_id: str | None,
        request_id: str | None,
    ) -> bool:
        payload = CancelTurnData.model_validate(data)
        if payload.audio_only:
            return await self.stop_assistant_audio(turn_id, request_id)
        if self.current_turn_id is None:
            await self.send_error(
                "TURN_NOT_ACTIVE" if turn_id else "INVALID_STATE",
                "there is no active turn",
                fatal=False,
                turn_id=turn_id,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        if turn_id and turn_id != self.current_turn_id:
            await self.send_error(
                "STALE_TURN",
                "turn_id is not active",
                fatal=False,
                turn_id=turn_id,
            )
            self.expected_client_seq += 1
            return True
        self.expected_client_seq += 1
        await self._cancel_active_turn(reason="client_request")
        return not self.closing

    async def stop_assistant_audio(
        self,
        turn_id: str | None,
        request_id: str | None,
    ) -> bool:
        if self.current_turn_id is None or turn_id != self.current_turn_id:
            await self.send_error(
                "TURN_NOT_ACTIVE",
                "turn_id is not the active turn",
                fatal=False,
                turn_id=turn_id,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        active_turn = self.current_turn_id
        if self.audio_suppressed:
            self.expected_client_seq += 1
            await self.send_control(
                "assistant.audio.stopped",
                {"reason": "client_requested", "already_stopped": True},
                turn_id=active_turn,
                request_id=request_id,
            )
            return True
        if not self.turn_via_voice or self.voice_session is None:
            await self.send_error(
                "VOICE_UNAVAILABLE",
                "the active turn has no stoppable voice pipeline",
                fatal=False,
                turn_id=active_turn,
                request_id=request_id,
            )
            self.expected_client_seq += 1
            return True
        self.expected_client_seq += 1
        self.audio_suppressed = True
        await self._stop_audio_egress(discard=True)
        if self.audio_output_started and not self.audio_output_ended:
            await self.send_control(
                "assistant.audio.end",
                {"transport": "webrtc", "interrupted": True},
                turn_id=active_turn,
                request_id=self.current_request_id,
            )
            self.audio_output_ended = True
        await self.voice_session.stop_audio(active_turn)
        await self.send_control(
            "assistant.audio.stopped",
            {"reason": "client_requested", "already_stopped": False},
            turn_id=active_turn,
            request_id=request_id,
        )
        log_event(
            logger,
            logging.INFO,
            "assistant.audio_stopped",
            conversation_id=self.conversation_id,
            turn_id=active_turn,
            request_id=request_id,
        )
        return True

    async def _cancel_active_turn(self, **kwargs: Any) -> None:
        self.turn_cancellations += 1
        try:
            await self._cancel_active_turn_impl(**kwargs)
        finally:
            self.turn_cancellations -= 1

    async def _cancel_active_turn_impl(
        self,
        *,
        reason: str,
        error_code: str | None = None,
        error_message: str | None = None,
        cancel_voice: bool = True,
        unanswered_generation: int | None = None,
    ) -> None:
        async with self.voice_event_lock:
            if self.current_turn_id is None:
                return
            if unanswered_generation is not None and (
                unanswered_generation != self.generation or not self._first_answer_deadline
            ):
                return
            turn_id = self.current_turn_id
            request_id = self.current_request_id
            input_mode = self.turn_input
            via_voice = self.turn_via_voice
            had_audio = self.audio_output_started
            self.generation += 1
            self.pending_voice_events.clear()
            self._discard_voice_process_queue()
            self._record_turn_diagnostics(
                status="cancelled",
                turn_id=turn_id,
                request_id=request_id,
                input_mode=input_mode,
                output_mode="audio" if self.rtp_valid_samples else "text_only",
                reason=reason,
                error_code=error_code,
            )
            if self.audio_started:
                # Input PCM has no turn ID. Ordered frames up to the old commit or
                # next audio.start can still belong to the cancelled recording.
                self.discard_recording_id = turn_id
                self.discard_frames_remaining = input_frames_for_seconds(self.audio_capture_timeout)
            self._clear_turn()
        if unanswered_generation is not None:
            assert error_code is not None and error_message is not None
            with suppress(WebSocketDisconnect):
                await self.send_error(
                    error_code, error_message, fatal=False, turn_id=turn_id, request_id=request_id
                )
        work_deadline = asyncio.timeout(self.cancel_work_timeout)
        try:
            async with work_deadline:
                outcome = await self._stop_cancelled_turn(turn_id, via_voice, cancel_voice, reason)
        except TimeoutError:
            if not work_deadline.expired():
                raise
            outcome = "unconfirmed"
            log_event(
                logger,
                logging.WARNING,
                "turn.cancel_work_timeout",
                conversation_id=self.conversation_id,
                turn_id=turn_id,
            )

        messages: list[tuple[str, dict[str, Any]]] = []
        if outcome == "unconfirmed" and via_voice:
            message = "voice cancellation was not acknowledged"
            self._fence_cancelled_voice(message)
            reason = "voice_cancel_timeout"
            error_code = "VOICE_CANCEL_TIMEOUT"
            error_message = f"{message}; text mode remains available"
        elif outcome == "unconfirmed":
            error_code = "TURN_TIMEOUT"
            error_message = "agent cancellation was not acknowledged"
        if had_audio and outcome != "recovered":
            messages.append(("assistant.audio.end", {"transport": "webrtc", "interrupted": True}))
        if (
            error_code
            and error_message
            and (unanswered_generation is None or error_code != "TURN_TIMEOUT")
        ):
            data = self._error_control(error_code, error_message, False, turn_id, request_id)
            messages.append(("error", data))
        if had_audio and outcome == "recovered":
            messages.append(("assistant.audio.end", {"transport": "webrtc", "interrupted": True}))
        detail = {"reason": reason} if reason != "client_request" or outcome == "recovered" else {}
        messages.append(("turn.cancelled", detail))
        await self._send_controls(tuple(messages), turn_id, request_id)
        log_event(
            logger,
            logging.INFO if error_code is None else logging.WARNING,
            "turn.cancelled",
            conversation_id=self.conversation_id,
            turn_id=turn_id,
            request_id=request_id,
            input_mode=input_mode,
            reason=reason,
            assistant_text_events=self.assistant_text_events,
            assistant_text_characters=self.assistant_text_characters,
            audio_transport="webrtc" if self.turn_via_voice else None,
            rtp_valid_samples=self.rtp_valid_samples,
            rtp_sent_packets=self.rtp_sent_packets,
            rtp_tail_timestamp=self.rtp_tail_timestamp,
            stale_output_events=self.stale_output_events,
            stale_output_audio_chunks=self.stale_output_audio_chunks,
            stale_output_audio_bytes=self.stale_output_audio_bytes,
            audio_egress_high_water_bytes=self.audio_egress_high_water_bytes,
            output_timing=self.output_timing,
            resources=self._resource_window(),
        )
        self.touch_meaningful_activity()

    async def _stop_cancelled_turn(
        self, turn_id: str, via_voice: bool, cancel_voice: bool, reason: str
    ) -> Literal["cancelled", "recovered", "unconfirmed"]:
        await self._cancel_turn_watchdogs()
        await self._cancel_task(self.voice_commit_task)
        self.voice_commit_task = None
        await self._stop_audio_egress(discard=True)
        await self._cancel_task(self.text_task)
        self.text_task = None
        self._discard_new_conversation()

        session = self.voice_session if cancel_voice and via_voice else None
        if session and reason not in {"client_request", "invalid_audio", "capture_timeout"}:
            self.voice_shutdown_expected = True
        if session is None:
            return "cancelled" if await self._abort_cancelled_agent() else "unconfirmed"

        try:
            await session.cancel(turn_id)
        except VoiceUpstreamError as exc:
            log_event(
                logger,
                logging.ERROR,
                "turn.cancel_ack_timeout",
                conversation_id=self.conversation_id,
                turn_id=turn_id,
                error_type=type(exc).__name__,
            )
        else:
            log_event(
                logger,
                logging.INFO,
                "turn.cancel_acknowledged",
                conversation_id=self.conversation_id,
                turn_id=turn_id,
            )
            return "cancelled"

        # Both Voice acknowledgements cover Agent cancellation. Try the
        # session-level control within the remaining turn cancellation budget.
        try:
            await session.stop()
        except VoiceUpstreamError as exc:
            log_event(
                logger,
                logging.ERROR,
                "turn.cancel_recovery_failed",
                conversation_id=self.conversation_id,
                turn_id=turn_id,
                error_type=type(exc).__name__,
            )
            await self._abort_cancelled_agent()
            return "unconfirmed"
        log_event(
            logger,
            logging.WARNING,
            "turn.cancel_recovered",
            conversation_id=self.conversation_id,
            turn_id=turn_id,
        )
        return "recovered"

    async def _abort_cancelled_agent(self) -> bool:
        if self.agent_session_id is None:
            return True
        try:
            return await self.agent.abort(self.agent_session_id)
        except AgentUpstreamError:
            return False

    def _fence_cancelled_voice(self, message: str) -> None:
        self.voice_shutdown_expected = True
        self.voice_available = False
        self.voice_error_code = "VOICE_CANCEL_TIMEOUT"
        self.voice_error_message = message
        marker = getattr(self.voice, "mark_pipeline_error", None)
        if marker:
            marker(message)
        if self.voice_reader:
            self.voice_reader.cancel()
            self.voice_reader = None
        if self.voice_session:
            self.voice_runtime.quarantine(self.conversation_id, self.voice_session)
            self.voice_session = None

    async def _handle_voice_failure(self, code: str, message: str) -> None:
        if self.voice_shutdown_expected:
            return
        marker = getattr(self.voice, "mark_pipeline_error", None)
        if marker:
            marker(message)
        turn_id = self.current_turn_id
        request_id = self.current_request_id
        had_audio = self.audio_output_started
        try:
            if turn_id is not None:
                async with self.voice_event_lock:
                    self.generation += 1
                    self.pending_voice_events.clear()
                    self._discard_voice_process_queue()
                    self._record_turn_diagnostics(
                        status="cancelled",
                        turn_id=turn_id,
                        request_id=request_id,
                        input_mode=self.turn_input,
                        output_mode="audio" if self.rtp_valid_samples else "text_only",
                        reason="voice_disconnected",
                        error_code=code,
                    )
                    self._clear_turn()
                await self._cancel_turn_watchdogs()
                await self._cancel_task(self.voice_commit_task)
                self.voice_commit_task = None
                await self._stop_audio_egress(discard=True)
                await self._cancel_task(self.text_task)
                self.text_task = None
                if had_audio:
                    await self.send_control(
                        "assistant.audio.end",
                        {"transport": "webrtc", "interrupted": True},
                        turn_id=turn_id,
                        request_id=request_id,
                    )
            # Release the failed upstream before exposing the fatal terminal event.
            # This guarantees that an App reacting immediately to VOICE_FAILED does
            # not race a still-live WebRTC session.
            await self._degrade_voice_lease(code, message)
            await self.send_error(
                code,
                message,
                fatal=True,
                turn_id=turn_id,
                request_id=request_id,
            )
            if turn_id is not None:
                await self.send_control(
                    "turn.cancelled",
                    {"reason": "voice_disconnected"},
                    turn_id=turn_id,
                    request_id=request_id,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the terminal state must still be recorded.
            # Cleanup can fail when the client socket or the upstream is already
            # gone. Record it and continue to the terminal log instead of leaving
            # the runtime marked as failed with no evidence.
            log_event(
                logger,
                logging.ERROR,
                "voice.failure_handling_failed",
                conversation_id=self.conversation_id,
                turn_id=turn_id,
                error_type=type(exc).__name__,
            )
        finally:
            log_event(
                logger,
                logging.ERROR,
                "voice.pipeline_disconnected",
                conversation_id=self.conversation_id,
                turn_id=turn_id,
                error_code=code,
                error_message=message[:200],
                audio_started=had_audio,
            )
            self.closing = True
            with suppress(RuntimeError):
                await self.websocket.close(code=1011)

    async def _degrade_voice_lease(self, code: str, message: str) -> None:
        """Release a failed voice pipeline while keeping this connection's text path."""
        self.voice_shutdown_expected = True
        self.voice_available = False
        self.voice_error_code = code
        self.voice_error_message = message
        await self._close_voice(discard=True, reason=message)

    def _clear_turn(self) -> None:
        self._stop_first_answer_timeout()
        self._first_answer_task = None
        self.current_turn_id = None
        self.fallback_question = None
        self.turn_retrievals = None
        self.current_request_id = None
        self.turn_input = None
        self.audio_response_required = False
        self.requested_tts_speed = None
        self.effective_tts_speed = None
        self.turn_via_voice = False
        self.audio_started = False
        self.audio_committed = False
        self.audio_output_started = False
        self.audio_suppressed = False
        self.audio_output_ended = False
        self.voice_activity_detected = False
        self.final_transcript_seen = False
        self.upstream_response_started = False
        self.upstream_stop_seen = False
        self.tts_started = False
        self.turn_finishing = False
        self.pending_voice_events.clear()
        reset_pacing(self.audio_pacing)
        self.turn_started_at = None
        self.commit_received_at = None
        self.first_transcript_at = None
        self.final_transcript_at = None
        self.first_text_delta_at = None
        self.tts_started_at = None
        self.first_audio_at = None

    async def _cancel_turn_watchdogs(self) -> None:
        await self._cancel_task(self.capture_timeout_task)
        await self._cancel_task(self.transcription_timeout_task)
        await self._cancel_task(self.turn_timeout_task)
        await self._cancel_task(self._first_answer_task)
        self.capture_timeout_task = None
        self.transcription_timeout_task = None
        self.turn_timeout_task = None
        self._first_answer_task = None
        self._first_answer_deadline = 0.0

    async def _watch_meaningful_idle(self) -> None:
        while not self.closing:
            remaining = (
                self.last_meaningful_activity + self.meaningful_idle_timeout - time.monotonic()
            )
            if remaining > 0:
                await asyncio.sleep(remaining)
                continue
            if self.current_turn_id is not None:
                await asyncio.sleep(0.25)
                continue
            log_event(
                logger,
                logging.INFO,
                "realtime.meaningful_idle_timeout",
                conversation_id=self.conversation_id,
                timeout_seconds=self.meaningful_idle_timeout,
            )
            await self._stop_from_outside("idle_lease", 1001)
            return

    async def _close_voice(
        self,
        *,
        discard: bool = False,
        reason: str | None = None,
    ) -> None:
        reader = self.voice_reader
        self.voice_reader = None
        if reader is not asyncio.current_task():
            # A reader that already failed must not prevent the lease from being
            # released, or the runtime stays attached to a dead connection.
            with suppress(Exception):
                await self._cancel_task(reader)
        session = self.voice_session
        if session:
            try:
                await self.voice_runtime.detach(
                    self.conversation_id,
                    session,
                    discard=discard,
                    reason=reason,
                )
            except Exception:
                # An unconfirmed detach must fence the runtime; leaving it attached
                # keeps the conversation busy for the life of the process.
                self.voice_runtime.quarantine(self.conversation_id, session)
                raise
        self.voice_session = None
        log_event(
            logger,
            logging.INFO,
            "voice.session_released",
            conversation_id=self.conversation_id,
        )

    @staticmethod
    async def _cancel_task(task: asyncio.Task[Any] | None) -> None:
        if task is None or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        # Keep the caller's cleanup deadline independent of the child's cancellation.
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            raise
        if not task.cancelled():
            task.result()

    @staticmethod
    def _duration_ms(start: float | None, end: float | None) -> float | None:
        if start is None or end is None:
            return None
        return round(max(0.0, end - start) * 1000, 2)

    def _release_client_key(self) -> None:
        """Release the conversation key this connection registered, if any."""
        if self.registered_key:
            self.active_sessions.discard(self.registered_key)
            self.registered_key = None

    async def cleanup(self) -> None:
        # Only the lock holder may fence this connection's ownership.
        async with self.cleanup_lock:
            if self.cleaned_up:
                return
            self.closing = True
            try:
                with move_on_after(self.cleanup_timeout, shield=True) as deadline:
                    await self._cleanup()
            finally:
                self._finish_cleanup()
            if deadline.cancel_called:
                log_event(
                    logger,
                    logging.ERROR,
                    "realtime.cleanup_timeout",
                    conversation_id=self.conversation_id,
                )
                raise TimeoutError("realtime cleanup exceeded its deadline")

    def _finish_cleanup(self) -> None:
        for task in (
            self.voice_commit_task,
            self.voice_processor,
            self.audio_egress_task,
            self.text_task,
            self.title_task,
            self.meaningful_idle_task,
            self.wake_task,
            self.voice_reader,
            self.capture_timeout_task,
            self.transcription_timeout_task,
            self.turn_timeout_task,
            self._first_answer_task,
        ):
            if task and not task.done() and task is not asyncio.current_task():
                task.cancel()
        if self.voice_session is not None:
            self.voice_runtime.quarantine(self.conversation_id, self.voice_session)
            self.voice_session = None
        self._release_client_key()
        self._discard_new_conversation()
        self.cleaned_up = True

    async def _cleanup(self) -> None:
        self.generation += 1
        active_turn = self.current_turn_id if self.turn_via_voice else None
        if self.current_turn_id and self.diagnostics is not None:
            self._record_turn_diagnostics(
                status="cancelled",
                turn_id=self.current_turn_id,
                request_id=self.current_request_id,
                input_mode=self.turn_input,
                output_mode="audio" if self.rtp_valid_samples else "text_only",
                reason="connection_closed",
            )
        voice_session = self.voice_session
        discard_voice = False
        await self._cancel_turn_watchdogs()
        await self._stop_audio_egress(discard=True)
        await self._close_audio_egress()
        await self._cancel_task(self.voice_commit_task)
        await self._cancel_task(self.voice_processor)
        await self._cancel_task(self.text_task)
        await self._cancel_task(self.title_task)
        self.title_task = None
        abort_agent = self.current_turn_id is not None and not self.turn_via_voice
        await self._cancel_task(self.meaningful_idle_task)
        await self._cancel_task(self.wake_task)
        self.text_task = None
        self.voice_commit_task = None
        self.voice_processor = None
        self.meaningful_idle_task = None
        self.wake_task = None
        reader = self.voice_reader
        self.voice_reader = None
        await self._cancel_task(reader)
        if voice_session is not None:
            try:
                await voice_session.stop()
            except Exception as exc:  # noqa: BLE001 - cleanup must release the connection on any failure
                discard_voice = True
                log_event(
                    logger,
                    logging.WARNING,
                    "voice.turn_cancel_failed_during_cleanup",
                    conversation_id=self.conversation_id,
                    turn_id=active_turn,
                    error_type=type(exc).__name__,
                )
        try:
            await self._close_voice(
                discard=discard_voice,
                reason="connection_closed_with_active_voice_state" if discard_voice else None,
            )
            # If the voice acknowledgement failed, also release the remote Agent via
            # its control API; closing the media pipeline alone is not confirmation.
            if abort_agent or discard_voice:
                abort_session = self.agent_session_id
                if abort_session:
                    await self.agent.abort(abort_session)
        except Exception as exc:  # noqa: BLE001 - cleanup() still releases the connection key
            log_event(
                logger,
                logging.WARNING,
                "voice.cleanup_failed",
                conversation_id=self.conversation_id,
                turn_id=active_turn,
                error_type=type(exc).__name__,
            )

    async def stop(self) -> None:
        """Fence new input and acknowledge only after Agent and media are released."""
        await self._stop_from_outside("user_stop", 1000)

    async def shutdown(self) -> None:
        await self._stop_from_outside("server_shutdown", 1012)

    async def _stop_from_outside(self, reason: str, code: int) -> None:
        if not self.closing and self._operation_scope is not None:
            self._operation_scope.cancel()
        self.closing = True
        # Let the cancelled command finish handing back any resources it acquired.
        async with self.operation_lock:
            await self._stop_session(reason, code)

    async def _stop_session(self, reason: str, code: int = 1000) -> None:
        self.closing = True
        try:
            await self.cleanup()
        finally:
            try:
                if self.cleaned_up and not self._socket_close_started:
                    with suppress(RuntimeError, OSError, WebSocketDisconnect):
                        await self.send_control("session.closed", {"reason": reason})
            finally:
                await self._close_websocket(code)

    async def _close_websocket(self, code: int) -> None:
        if self._socket_close_started:
            return
        self._socket_close_started = True
        try:
            async with asyncio.timeout(WEBSOCKET_CLOSE_TIMEOUT):
                await self.websocket.close(code=code)
        except (TimeoutError, RuntimeError, OSError, WebSocketDisconnect):
            # Return from the ASGI handler if the close handshake cannot be sent.
            if self._receive_task is not None:
                self._receive_task.cancel()

    async def run(self) -> None:
        self._run_task = asyncio.current_task()
        self.voice_processor = asyncio.create_task(self._run_voice_event_processor())
        try:
            while not self.closing:
                self._receive_task = asyncio.create_task(self.websocket.receive())
                try:
                    message = await asyncio.wait_for(self._receive_task, timeout=self.idle_timeout)
                except asyncio.CancelledError:
                    if self._socket_close_started and self.closing:
                        break
                    raise
                except TimeoutError:
                    log_event(
                        logger,
                        logging.WARNING,
                        "realtime.idle_timeout",
                        conversation_id=self.conversation_id,
                    )
                    await self.fail("SESSION_TIMEOUT", "realtime connection was idle", 1001)
                    break
                finally:
                    self._receive_task = None
                if message.get("type") == "websocket.disconnect":
                    self._record_disconnect(message)
                    break
                text = message.get("text")
                frame = message.get("bytes")
                async with self.operation_lock:
                    if self.closing:
                        break
                    with CancelScope() as scope:
                        self._operation_scope = scope
                        try:
                            if text is not None:
                                if not await self.handle_control(text):
                                    break
                            elif frame is not None:
                                if not await self.handle_binary(frame):
                                    break
                            else:
                                await self.fail("INVALID_COMMAND", "empty WebSocket message")
                                break
                        finally:
                            self._operation_scope = None
        except asyncio.CancelledError:
            if not self._output_failed:
                raise
        finally:
            try:
                async with self.operation_lock:
                    await self.cleanup()
            finally:
                if self._output_failed:
                    await self._close_websocket(1011)
