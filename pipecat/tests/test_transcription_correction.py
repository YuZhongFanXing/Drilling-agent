"""Term correction ordering, publication, cancellation, and optional configuration."""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMMessagesAppendFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

sys.path.insert(0, str(Path(__file__).parents[1] / "deployments/snowwolf"))
from speech.speech_correction import create_correction  # noqa: E402
from speech.speech_models import (  # noqa: E402
    correction_assets,
    correction_dependency_extras,
    correction_package_sources,
    correction_settings,
)
from speech.transcription_correction import TranscriptionCorrectionProcessor  # noqa: E402
from speech.transcription_observer import TranscriptionObserver  # noqa: E402
from turns.voice_turns import InputCommitProcessor, TurnLifecycleProcessor  # noqa: E402

DOWN = FrameDirection.DOWNSTREAM


def transcript(text="丝钻", **kwargs):
    return TranscriptionFrame(text, "user", "2026-10-16", finalized=True, **kwargs)


def message(kind, token="a", **data):
    return RTVIClientMessageFrame(msg_id=kind, type=kind, data={"turn_token": token, **data})


async def eventually(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


async def processor(correct, state=None, **kwargs):
    state = state or SimpleNamespace(token="a")
    proc = TranscriptionCorrectionProcessor(correct, turn_token=lambda: state.token, **kwargs)
    proc.push_frame = AsyncMock()

    async def acknowledge(frame, direction=DOWN):
        if isinstance(frame, TranscriptionFrame):
            proc.consume(frame)

    proc.push_frame.side_effect = acknowledge
    proc.push_error = AsyncMock()
    await proc.setup(frame_processor_setup(TaskManager()))
    await proc.process_frame(StartFrame(), DOWN)
    proc.push_frame.reset_mock()
    return proc


def emitted(proc):
    return [call.args[0] for call in proc.push_frame.await_args_list]


def test_disabled_needs_neither_package_nor_lexicon(monkeypatch):
    from speech import speech_correction

    monkeypatch.setattr(speech_correction, "_load_corrector", Mock(side_effect=AssertionError))
    env = {"STT_CORRECTION_ENABLED": "false", "STT_CORRECTION_LEXICON": "/does-not-exist"}
    assert create_correction(env) is None
    assert correction_assets(env) == {}
    assert correction_package_sources(env) == {}
    assert correction_dependency_extras(env) == ()
    assert correction_settings(env) == {"STT_CORRECTION_ENABLED": "false"}


@pytest.mark.parametrize("value", ["", "1", "yes", "invalid"])
def test_invalid_switch_fails(value):
    with pytest.raises(ValueError, match="STT_CORRECTION_ENABLED"):
        correction_settings({"STT_CORRECTION_ENABLED": value})


@pytest.mark.parametrize("env", [{}, {"STT_CORRECTION_ENABLED": "true"}])
def test_enabled_requires_explicit_lexicon(env):
    with pytest.raises(ValueError, match="STT_CORRECTION_LEXICON"):
        correction_settings(env)


def test_correction_is_enabled_by_default():
    assert correction_settings({"STT_CORRECTION_LEXICON": "terms.txt"}) == {
        "STT_CORRECTION_ENABLED": "true",
        "STT_CORRECTION_LEXICON": "terms.txt",
    }


def test_well_lexicon_is_optional():
    assert correction_settings(
        {
            "STT_CORRECTION_LEXICON": "terms.txt",
            "STT_CORRECTION_WELL_LEXICON": "well_names.txt",
        }
    ) == {
        "STT_CORRECTION_ENABLED": "true",
        "STT_CORRECTION_LEXICON": "terms.txt",
        "STT_CORRECTION_WELL_LEXICON": "well_names.txt",
    }


@pytest.mark.parametrize("use_bonuses", [False, True])
def test_create_correction_passes_configured_resources(monkeypatch, tmp_path, use_bonuses):
    from speech import speech_correction

    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("司钻\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text("华探8\n", encoding="utf-8")
    load = Mock(return_value=object())
    monkeypatch.setattr(speech_correction, "_load_corrector", load)
    env = {"STT_CORRECTION_LEXICON": str(lexicon), "STT_CORRECTION_WELL_LEXICON": str(wells)}
    bonuses = tmp_path / "bonuses.json"
    if use_bonuses:
        env["STT_CORRECTION_TERM_BONUSES"] = str(bonuses)
    assert create_correction(env) is load.return_value
    load.assert_called_once_with(
        lexicon.resolve(), wells.resolve(), bonuses if use_bonuses else None
    )


@pytest.mark.asyncio
async def test_corrected_copy_preserves_metadata_and_only_finals_are_corrected():
    correct = Mock(return_value="司钻")
    proc = await processor(correct)
    try:
        frame = transcript(language=Language.ZH, result={"provider": "value"})
        frame.metadata = {"segment": 1}
        frame.pts = 123
        frame.transport_source = "microphone"
        frame.transport_destination = "client"
        interim = InterimTranscriptionFrame("丝", "user", "now")
        provisional = TranscriptionFrame("丝钻", "user", "now")
        for item in (interim, provisional, frame):
            await proc.process_frame(item, DOWN)
        await eventually(lambda: len(emitted(proc)) == 3)
        assert [item.text for item in emitted(proc)] == ["丝", "丝钻", "司钻"]
        output = emitted(proc)[2]
        assert output is not frame and output.id != frame.id
        assert frame.text == "丝钻" and frame.metadata == {"segment": 1}
        assert output.language == Language.ZH and output.finalized
        assert output.timestamp == frame.timestamp and output.user_id == frame.user_id
        assert output.result == frame.result
        assert output.metadata["segment"] == 1 and output.pts == 123
        assert output.transport_source == "microphone"
        assert output.transport_destination == "client"
        correct.assert_called_once_with("丝钻")
    finally:
        await proc.cleanup()


@pytest.mark.asyncio
async def test_audio_and_cancel_do_not_wait_for_correction_and_late_result_is_dropped():
    started, release = threading.Event(), threading.Event()
    state = SimpleNamespace(token="a")

    def slow(text):
        started.set()
        assert release.wait(2)
        return "司钻"

    proc = await processor(slow, state)
    try:
        await proc.process_frame(transcript(), DOWN)
        await eventually(started.is_set)
        audio = InputAudioRawFrame(b"\0\0", 16000, 1)
        await proc.process_frame(audio, DOWN)
        assert audio in emitted(proc)
        await proc.process_frame(message("turn.cancel"), DOWN)
        assert not proc.accepts(transcript())
        state.token = None
        await proc.process_frame(message("turn.open", "b"), DOWN)
        state.token = "b"
        await proc.process_frame(transcript("新轮次"), DOWN)
        release.set()
        await eventually(lambda: not proc.pending("b"))
        finals = [item for item in emitted(proc) if isinstance(item, TranscriptionFrame)]
        assert len(finals) == 1
        assert finals[0].metadata["speech_correction_token"] == "b"
    finally:
        release.set()
        await proc.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [EndFrame, CancelFrame])
async def test_shutdown_discards_queued_work(ending):
    release = threading.Event()
    proc = await processor(lambda text: (release.wait(2), text)[1])
    try:
        await proc.process_frame(transcript(), DOWN)
        await proc.process_frame(transcript(), DOWN)
        await proc.process_frame(ending(), DOWN)
        release.set()
        await asyncio.sleep(0.01)
        assert not any(isinstance(item, TranscriptionFrame) for item in emitted(proc))
    finally:
        release.set()
        await proc.cleanup()


@pytest.mark.asyncio
async def test_closed_input_rejects_late_segments_and_wrong_cancel_preserves_current_turn():
    state = SimpleNamespace(accept=True)
    correct = Mock(return_value="司钻")
    proc = await processor(correct, accept_input=lambda: state.accept)
    try:
        await proc.process_frame(message("turn.cancel", "another-turn"), DOWN)
        await proc.process_frame(transcript(), DOWN)
        await eventually(lambda: correct.call_count == 1 and not proc.pending("a"))
        state.accept = False
        await proc.process_frame(transcript(), DOWN)
        await asyncio.sleep(0)
        correct.assert_called_once()
    finally:
        await proc.cleanup()


@pytest.mark.asyncio
async def test_pending_includes_downstream_delivery_and_rejects_duplicate_consumption():
    proc = await processor(lambda text: "司钻")
    proc.push_frame.side_effect = None
    try:
        await proc.process_frame(transcript(), DOWN)
        await eventually(lambda: len(emitted(proc)) == 1)
        assert proc.pending("a")
        corrected = emitted(proc)[0]
        assert proc.consume(corrected)
        assert not proc.pending("a")
        assert not proc.consume(corrected)
    finally:
        await proc.cleanup()


@pytest.mark.asyncio
async def test_long_input_fails_before_calling_corrector():
    correct = Mock()
    proc = await processor(correct, max_chars=4)
    try:
        await proc.process_frame(transcript("五个以上的字符"), DOWN)
        correct.assert_not_called()
        proc.push_error.assert_awaited_once()
    finally:
        await proc.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "timeout", "overflow"])
async def test_failure_is_explicit_and_never_releases_raw_text(failure):
    release = threading.Event()

    def correct(text):
        if failure == "exception":
            raise ValueError("private user content")
        release.wait(2)
        return text

    proc = await processor(correct, timeout=0.01, max_pending=1)
    try:
        await proc.process_frame(transcript(), DOWN)
        if failure == "overflow":
            await proc.process_frame(transcript(), DOWN)
        await eventually(lambda: proc.push_error.await_count > 0)
        assert proc.pending("a")
        proc.push_error.assert_awaited_once_with(
            "Speech correction failed", force_treat_as_permanent=True
        )
        assert not any(isinstance(item, TranscriptionFrame) for item in emitted(proc))
    finally:
        release.set()
        await proc.cleanup()


@pytest.mark.asyncio
async def test_observer_publishes_only_current_boundary_outputs():
    state = SimpleNamespace(token="a")
    proc = await processor(lambda text: text.replace("丝钻", "司钻"), state)
    rtvi = SimpleNamespace(push_transport_message=AsyncMock())
    observer = TranscriptionObserver(proc, rtvi)
    try:
        raw = transcript()
        await proc.process_frame(raw, DOWN)
        await eventually(lambda: len(emitted(proc)) == 1)
        corrected = emitted(proc)[0]
        for source, frame in ((object(), raw), (proc, corrected), (object(), corrected)):
            await observer.on_push_frame(FramePushed(source, None, frame, DOWN, 0))
        rtvi.push_transport_message.assert_awaited_once()
        payload = rtvi.push_transport_message.call_args.args[0]
        assert payload.type == "user-transcription"
        assert payload.data.text == "司钻" and payload.data.final
        await proc.process_frame(transcript("井控"), DOWN)
        await eventually(lambda: len(emitted(proc)) == 2)
        await observer.on_push_frame(FramePushed(proc, None, emitted(proc)[1], DOWN, 0))
        assert rtvi.push_transport_message.call_args.args[0].data.text == "司钻 井控"
        state.token = "b"
        await observer.on_push_frame(FramePushed(proc, None, corrected, DOWN, 0))
        assert rtvi.push_transport_message.await_count == 2
    finally:
        await proc.cleanup()


@pytest.mark.asyncio
async def test_pipeline_notifications_share_the_corrected_frame_stream():
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker_observer import WorkerObserver
    from pipecat.tests.utils import QueuedFrameProcessor

    proc = TranscriptionCorrectionProcessor(
        lambda text: text.replace("丝钻", "司钻"), turn_token=lambda: "a"
    )
    rtvi = SimpleNamespace(push_transport_message=AsyncMock())
    observer = TranscriptionObserver(proc, rtvi)
    proxy = WorkerObserver(observers=[observer])
    manager = TaskManager()
    queue = asyncio.Queue()
    sink = QueuedFrameProcessor(queue=queue, queue_direction=DOWN)
    pipeline = Pipeline([proc, sink])
    await proxy.setup(manager)
    await pipeline.setup(frame_processor_setup(manager, observer=proxy))
    try:
        for frame in (
            StartFrame(),
            InterimTranscriptionFrame("丝", "user", "now"),
            transcript(),
            transcript("井控"),
        ):
            await pipeline.queue_frame(frame, DOWN)
        await eventually(lambda: rtvi.push_transport_message.await_count == 3)
        frames = [queue.get_nowait() for _ in range(queue.qsize())]
        finals = [frame.text for frame in frames if isinstance(frame, TranscriptionFrame)]
        assert finals == ["司钻", "井控"]
        messages = [call.args[0].data for call in rtvi.push_transport_message.await_args_list]
        assert [(data.text, data.final) for data in messages] == [
            ("丝", False),
            ("司钻", True),
            ("司钻 井控", True),
        ]
    finally:
        await pipeline.cleanup()
        await proxy.cleanup()
    assert not manager.current_tasks()


@pytest.mark.asyncio
async def test_commit_waits_for_all_corrections_but_acknowledges_immediately():
    release, started = threading.Event(), threading.Event()

    def correct(text):
        if text == "第二段":
            started.set()
            assert release.wait(2)
        return text + "已纠正"

    lifecycle = TurnLifecycleProcessor()
    lifecycle.push_frame = AsyncMock()
    proc = await processor(correct)
    commit = InputCommitProcessor(
        lifecycle, settle_timeout=0.005, input_pending=proc.pending, input_valid=proc.consume
    )

    async def forward_to_lifecycle(frame, direction=DOWN):
        await lifecycle.process_frame(frame, direction)

    commit.push_frame = AsyncMock(side_effect=forward_to_lifecycle)
    setup = frame_processor_setup(TaskManager())
    await lifecycle.setup(setup)
    await commit.setup(setup)
    await commit.process_frame(StartFrame(), DOWN)
    await commit.process_frame(message("turn.open", input="audio"), DOWN)
    assert lifecycle.audio_input_token == "a"

    async def forward(frame, direction=DOWN):
        await commit.process_frame(frame, direction)

    proc.push_frame.side_effect = forward
    try:
        await proc.process_frame(transcript("第一段"), DOWN)
        await proc.process_frame(transcript("第二段"), DOWN)
        await eventually(started.is_set)
        await commit.process_frame(message("turn.commit"), DOWN)
        assert lifecycle._input_committed
        await asyncio.sleep(0.025)
        assert not any(isinstance(item, LLMMessagesAppendFrame) for item in emitted(commit))
        release.set()
        await eventually(
            lambda: any(isinstance(item, LLMMessagesAppendFrame) for item in emitted(commit))
        )
        prompts = [item for item in emitted(commit) if isinstance(item, LLMMessagesAppendFrame)]
        assert len(prompts) == 1
        assert prompts[0].messages[0]["content"] == "第一段已纠正 第二段已纠正"
    finally:
        release.set()
        await proc.cleanup()
        await commit.cleanup()
        await lifecycle.cleanup()
