"""Ordered, cancellable transcription post-processing for product audio turns."""

import asyncio
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame

Correction = str | tuple[str, tuple[tuple[str, str], ...]]


def _correct_with_timing(
    correct: Callable[[str], Correction], text: str
) -> tuple[Correction, float, float]:
    started_at = time.monotonic()
    result = correct(text)
    return result, started_at, time.monotonic()


class TranscriptionCorrectionProcessor(FrameProcessor):
    """Run a synchronous text transform outside the frame processing loop."""

    def __init__(
        self,
        correct: Callable[[str], Correction],
        *,
        turn_token: Callable[[], str | None],
        accept_input: Callable[[], bool] | None = None,
        max_pending: int = 32,
        max_chars: int = 4096,
        timeout: float = 2.0,
        **kwargs,
    ) -> None:
        """Configure bounded correction work for one pipeline.

        Args:
            correct: Final text transform with optional well candidates, called on a dedicated thread.
            turn_token: Current eligible audio turn, or None outside audio input.
            accept_input: Whether the input collector still accepts new segments.
            max_pending: Maximum transcription frames awaiting correction or delivery.
            max_chars: Maximum characters per transcription frame.
            timeout: Maximum seconds to await one correction.
            **kwargs: Frame processor options.
        """
        super().__init__(**kwargs)
        if max_pending < 1 or max_chars < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Correction queue size and timeout must be positive")
        self._correct = correct
        self._turn_token = turn_token
        self._accept_input = accept_input
        self._queue: asyncio.Queue[
            tuple[TranscriptionFrame | InterimTranscriptionFrame, str, int, float]
        ] = asyncio.Queue(max_pending)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech-correction")
        self._task: asyncio.Task[None] | None = None
        self._generation = 0
        self._pending = 0
        self._awaiting_delivery: set[int] = set()
        self._blocked_token: str | None = None
        self._closed = False
        self._failed = False
        self._timeout = timeout
        self._max_chars = max_chars
        self._max_pending = max_pending

    def pending(self, token: str | None) -> bool:
        """Keep input commit waiting while this turn has unfinished correction work."""
        return (
            token is not None
            and token == self._turn_token()
            and (self._pending > 0 or self._failed or self._closed or token == self._blocked_token)
        )

    def accepts(self, frame: Frame) -> bool:
        """Check whether an observed output still belongs to the current audio turn."""
        return self._valid(
            frame.metadata.get("speech_correction_token"),
            frame.metadata.get("speech_correction_generation"),
        )

    def consume(self, frame: Frame) -> bool:
        """Acknowledge arrival at the input collector and reject retired output."""
        if not self.accepts(frame) or frame.id not in self._awaiting_delivery:
            return False
        self._awaiting_delivery.remove(frame.id)
        self._pending -= 1
        return True

    def _valid(self, token: str | None, generation: int | None) -> bool:
        return (
            not self._closed
            and not self._failed
            and token is not None
            and token != self._blocked_token
            and token == self._turn_token()
            and generation == self._generation
        )

    def _invalidate(self) -> None:
        self._generation += 1
        self._pending = 0
        self._awaiting_delivery.clear()
        while not self._queue.empty():
            self._queue.get_nowait()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Pass audio and controls promptly while serializing transcription work."""
        await super().process_frame(frame, direction)
        if isinstance(frame, (EndFrame, CancelFrame)):
            await self._close()
        elif isinstance(frame, InterruptionFrame):
            self._invalidate()
        elif direction == FrameDirection.DOWNSTREAM and isinstance(frame, RTVIClientMessageFrame):
            data = frame.data if isinstance(frame.data, dict) else {}
            if frame.type == "session.stop" or (
                frame.type == "turn.cancel" and data.get("turn_token") == self._turn_token()
            ):
                self._blocked_token = self._turn_token()
                self._invalidate()
            elif frame.type == "turn.open" and self._turn_token() is None:
                self._blocked_token = None
                self._invalidate()
        elif direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, (TranscriptionFrame, InterimTranscriptionFrame)
        ):
            token = self._turn_token()
            if self._accept_input is not None and not self._accept_input():
                return
            if token is None or not self._valid(token, self._generation):
                return
            if len(frame.text) > self._max_chars:
                await self._fail("text_too_long")
                return
            if self._pending >= self._max_pending:
                await self._fail("queue_full")
                return
            try:
                self._queue.put_nowait((frame, token, self._generation, time.monotonic()))
            except asyncio.QueueFull:
                await self._fail("queue_full")
                return
            self._pending += 1
            if self._task is None:
                self._task = self.create_task(self._work(), name="transcription_correction")
            return
        await self.push_frame(frame, direction)

    async def _work(self) -> None:
        while True:
            frame, token, generation, queued_at = await self._queue.get()
            awaiting_delivery = False
            try:
                if not self._valid(token, generation):
                    continue
                text = frame.text
                well_candidates: tuple[tuple[str, str], ...] = ()
                if isinstance(frame, TranscriptionFrame) and frame.finalized and text.strip():
                    submitted_at = time.monotonic()
                    future = asyncio.get_running_loop().run_in_executor(
                        self._executor, _correct_with_timing, self._correct, text
                    )
                    result, started_at, finished_at = await asyncio.wait_for(
                        future, timeout=self._timeout
                    )
                    if isinstance(result, str):
                        text = result
                    else:
                        text, well_candidates = result
                    if not self._valid(token, generation):
                        continue
                    logger.info(
                        "speech.correction capture_id={} queue_ms={:.2f} "
                        "executor_wait_ms={:.2f} correct_ms={:.2f} return_ms={:.2f} changed={}",
                        token,
                        (submitted_at - queued_at) * 1000,
                        (started_at - submitted_at) * 1000,
                        (finished_at - started_at) * 1000,
                        (time.monotonic() - finished_at) * 1000,
                        text != frame.text,
                    )
                output = replace(frame, text=text)
                output.pts = frame.pts
                output.broadcast_sibling_id = frame.broadcast_sibling_id
                output.transport_source = frame.transport_source
                output.transport_destination = frame.transport_destination
                output.metadata = {
                    **frame.metadata,
                    "speech_correction_token": token,
                    "speech_correction_generation": generation,
                }
                if well_candidates:
                    output.metadata["well_candidates"] = well_candidates
                if isinstance(output, TranscriptionFrame):
                    self._awaiting_delivery.add(output.id)
                    awaiting_delivery = True
                await self.push_frame(output)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._fail(type(exc).__name__)
                return
            finally:
                if generation == self._generation and not awaiting_delivery:
                    self._pending -= 1

    async def _fail(self, category: str) -> None:
        if self._failed:
            return
        self._failed = True
        logger.warning("speech.correction_failed category={}", category)
        await self.push_error("Speech correction failed", force_treat_as_permanent=True)

    async def _close(self) -> None:
        self._closed = True
        self._invalidate()
        if self._task is not None:
            await self.cancel_task(self._task)
            self._task = None
        # A running Python call cannot be killed. It has no pipeline references and its
        # result is discarded; no more jobs can be submitted to this executor.
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def cleanup(self) -> None:
        """Discard queued work and prevent late results from reaching a retired pipeline."""
        await self._close()
        await super().cleanup()
