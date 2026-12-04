#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Snow Wolf voice assistant backed by the resident Agent session."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from dotenv import load_dotenv
from loguru import logger
from turns.voice_timing import load_voice_timing

if TYPE_CHECKING:
    from agent.agent_client import VoiceACPClient
    from agent.agent_http import VoiceHTTPClient

    from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
    from pipecat.services.stt_service import STTService
    from pipecat.services.tts_service import TTSService
    from pipecat.transports.base_transport import BaseTransport
    from pipecat.turns.user_turn_processor import UserTurnProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VOICE_LOG_LEVELS = {"INFO", "WARNING", "ERROR", "CRITICAL"}
_runtime_initialized = False
_Resource = TypeVar("_Resource")
# The voice process keeps one agent subprocess alive across pipeline rebuilds.
_resident_agent = None
_resident_agent_signature = None
_resident_agent_lock = asyncio.Lock()
_pipeline_lock = asyncio.Lock()


def load_voice_environment(project_root: Path = PROJECT_ROOT) -> None:
    """Use process settings first, then local settings, then packaged speech defaults."""
    load_dotenv(project_root / ".env", override=False)
    load_dotenv(project_root / "speech.env", override=False)


def _filter_voice_log(record: dict) -> bool:
    """Suppress framework branding and exclude exception payloads from diagnostics."""
    if record["name"] == "pipecat" and record["message"].startswith("ᓚᘏᗢ Pipecat "):
        return False
    exception = record["exception"]
    if exception is not None or record["level"].no >= 40:
        error_type = exception.type.__name__ if exception is not None else "unspecified"
        record["message"] = f"Operation failed; error_type={error_type}"
        record["exception"] = None
    return True


def configure_voice_logging() -> str:
    """Log operational metadata without debug text or exception values."""
    level = os.environ.get("VOICE_LOG_LEVEL", "INFO").strip().upper()
    if level not in VOICE_LOG_LEVELS:
        raise ValueError("VOICE_LOG_LEVEL must be INFO, WARNING, ERROR, or CRITICAL")
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        filter=_filter_voice_log,
        diagnose=False,
        backtrace=False,
    )
    return level


def initialize_voice_runtime() -> None:
    """Validate deployment settings and load resources once before accepting sessions."""
    global _runtime_initialized
    if _runtime_initialized:
        return
    load_voice_environment()
    configure_voice_logging()
    if not os.environ.get("AGENT_COMMAND", "").strip():
        raise ValueError("AGENT_COMMAND must be set")
    from agent.agent_client import (
        agent_skill_directory,
        agent_start_command,
        builtin_skills_disabled,
    )

    agent_start_command(os.environ)
    builtin_skills_disabled(os.environ)
    agent_skill_directory(os.environ)
    load_voice_timing()
    from speech.speech_factory import speech_mode
    from speech.speech_models import audio_input_denoise, tts_speed_mode

    speech_mode("STT")
    if speech_mode("TTS") == "local":
        tts_speed_mode(os.environ)
    from speech.fixed_prompts import load_prompt_texts
    from speech.speech_correction import create_correction
    from topic_gate.classifier import load_config as load_topic_gate_config

    load_topic_gate_config(os.environ)
    load_prompt_texts(os.environ)
    create_correction(os.environ)
    denoise_mode = audio_input_denoise(os.environ)
    if denoise_mode == "rnnoise":
        from speech.input_denoise import prepare_rnnoise

        prepare_rnnoise()
    logger.info("voice.input_denoise mode={}", denoise_mode)
    _runtime_initialized = True


def create_user_turn_processor() -> UserTurnProcessor:
    """Emit speech activity events while product controls own Agent interruption."""
    from pipecat.turns.user_start import (
        TranscriptionUserTurnStartStrategy,
    )
    from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
    from pipecat.turns.user_turn_processor import UserTurnProcessor
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    return UserTurnProcessor(
        user_turn_strategies=UserTurnStrategies(
            start=[
                TranscriptionUserTurnStartStrategy(enable_interruptions=False),
            ],
            stop=[SpeechTimeoutUserTurnStopStrategy()],
        )
    )


async def acquire_resident_agent(
    *,
    signature: tuple,
    factory: Callable[[], object],
    configure: Callable[[object], None],
):
    """Reuse one agent client for the lifetime of this voice process.

    A backend restart can change the Agent environment (notably MCP tokens), so a
    changed signature still replaces the process. The common pipeline rebuild keeps
    the same signature and only resets per-pipeline state.
    """
    global _resident_agent, _resident_agent_signature
    signature_id = hashlib.sha256(repr(signature).encode()).hexdigest()[:12]
    async with _resident_agent_lock:
        if _resident_agent is None or _resident_agent_signature != signature:
            previous = (
                hashlib.sha256(repr(_resident_agent_signature).encode()).hexdigest()[:12]
                if _resident_agent_signature is not None
                else None
            )
            if _resident_agent is not None:
                await _resident_agent.close()
            _resident_agent = factory()
            _resident_agent_signature = signature
            logger.info(
                "voice.agent.started signature={} previous={}",
                signature_id,
                previous,
            )
        else:
            configure(_resident_agent)
            logger.info("voice.agent.reused signature={}", signature_id)
        return _resident_agent


async def close_resident_agent() -> None:
    """Terminate the resident agent child, if the voice process owns one."""
    global _resident_agent, _resident_agent_signature
    async with _resident_agent_lock:
        if _resident_agent is not None:
            await _resident_agent.close()
            _resident_agent = None
            _resident_agent_signature = None


async def prepare_voice_resources(
    client: VoiceACPClient | VoiceHTTPClient,
    stt_factory: Callable[[], STTService],
    tts_factory: Callable[[], TTSService],
    *,
    close_client_on_error: bool = True,
) -> tuple[STTService, TTSService]:
    """Overlap local model loading with agent startup without blocking health requests.

    API constructors remain on the event loop because their SDKs may bind to it.
    Native construction is joined even on cancellation before resources are released.
    """
    from speech.speech_factory import speech_mode
    from speech.speech_models import prepare_speech_resources

    prepare_speech_resources(os.environ)

    async def load(kind: str, factory: Callable[[], _Resource]) -> _Resource:
        started = time.monotonic()
        if speech_mode(kind) == "local":
            async with asyncio.TaskGroup() as group:
                pending = group.create_task(asyncio.to_thread(factory))
                try:
                    result = await asyncio.shield(pending)
                finally:
                    # Native constructors cannot be interrupted by task cancellation.
                    await pending
        else:
            result = factory()
        warmup = getattr(result, "warmup", None)
        if warmup is not None:
            await warmup()
        logger.info(
            "voice.startup_stage stage={} elapsed_ms={:.2f}",
            kind,
            (time.monotonic() - started) * 1000,
        )
        return result

    async def start_agent() -> None:
        started = time.monotonic()
        await client.start()
        logger.info(
            "voice.startup_stage stage=agent elapsed_ms={:.2f}", (time.monotonic() - started) * 1000
        )

    try:
        async with asyncio.TaskGroup() as group:
            stt = group.create_task(load("STT", stt_factory))
            tts = group.create_task(load("TTS", tts_factory))
            group.create_task(start_agent())
        return stt.result(), tts.result()
    except BaseException:
        if close_client_on_error:
            await client.close()
        raise


async def run_bot(transport: BaseTransport, runner_args: SmallWebRTCRunnerArguments):
    """Serialize pipelines so a reused Agent is never shared by two runners."""
    connection = runner_args.webrtc_connection
    disconnected = asyncio.Event()

    @connection.event_handler("closed")
    @connection.event_handler("failed")
    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(*_args):
        disconnected.set()

    async with _pipeline_lock:
        if not disconnected.is_set() and connection.pc.connectionState not in {"closed", "failed"}:
            await _run_bot(transport, runner_args, disconnected)


async def _run_bot(
    transport: BaseTransport,
    runner_args: SmallWebRTCRunnerArguments,
    disconnected: asyncio.Event,
):
    """Run the Snow Wolf voice assistant pipeline."""
    from agent.agent_client import (
        VoiceACPClient,
        agent_mcp_servers,
        agent_process_environment,
        agent_start_command,
        agent_tool_environment,
        agent_url,
    )
    from agent.agent_http import VoiceHTTPClient
    from agent.agent_reply import SessionReplyReader
    from notifications import notification_render
    from notifications.notification_speech import (
        NotificationAudioBuffer,
        NotificationSpeechProcessor,
    )
    from speech.audio_speed import TTSAudioSpeedProcessor
    from speech.fixed_prompts import FixedPromptStore, cache_directory, load_prompt_texts
    from speech.output_pcm import OrderedPcmOutput
    from speech.speech_factory import create_stt, create_tts, speech_mode
    from speech.speech_models import apply_speech_backend, speech_backends, tts_speed_mode
    from speech.tts_text import FirstClauseTextAggregator
    from topic_gate import topic_service
    from topic_gate.classifier import GateVerdicts, TopicClassifier, TopicGateProcessor
    from topic_gate.classifier import load_config as load_topic_gate_config
    from turns.product_turn import ProductTurns
    from turns.voice_output import VoiceControlProcessor
    from turns.voice_timing_report import VoiceTimingReporter
    from turns.voice_turns import (
        InputCommitProcessor,
        TurnDrainSinkProcessor,
        TurnLifecycleProcessor,
        VoiceAgentProcessor,
    )

    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
    from pipecat.processors.frameworks.rtvi import RTVIObserverParams, RTVIProcessor
    from pipecat.services.stt_service import SegmentedSTTService
    from pipecat.utils.text.markdown_text_filter import MarkdownTextFilter
    from pipecat.workers.runner import WorkerRunner

    logger.info("Starting Snow Wolf voice assistant")
    apply_speech_backend(os.environ)
    backends = speech_backends(os.environ)
    logger.info("voice.speech_backend stt={} tts={}", backends["STT"], backends["TTS"])
    timing = load_voice_timing()
    agent_tools = agent_tool_environment(
        runner_args.body, standalone_mcp_servers=os.environ.get("AGENT_MCP_SERVERS", "")
    )
    agent_command = agent_start_command(os.environ)
    agent_cwd = os.environ.get("AGENT_WORKDIR", "").strip() or "."
    agent_env = agent_process_environment(os.environ, agent_tools)
    mcp_servers = agent_mcp_servers(agent_tools)
    endpoint = agent_url(os.environ)
    product_mode = bool(agent_tools.get("AGENT_TOOL_URL"))
    reply_reader = None if product_mode else SessionReplyReader(endpoint, agent_cwd)

    def make_agent():
        if product_mode:
            return VoiceHTTPClient(
                agent_command,
                url=endpoint,
                cwd=agent_cwd,
                env=agent_env,
                tools=agent_tools,
                timing=timing,
            )
        return VoiceACPClient(
            agent_command,
            reply_reader=reply_reader,
            cwd=agent_cwd,
            # Safety net only: the client expires a turn after the configured
            # visible-text/idle deadlines. Keep this ceiling above those deadlines;
            # it is not a second business deadline.
            request_timeout=timing.agent_request_seconds,
            startup_timeout=timing.agent_startup_seconds,
            timing=timing,
            env=agent_env,
            mcp_servers=mcp_servers,
        )

    def configure_agent(client):
        if isinstance(client, VoiceACPClient):
            client.configure_for_pipeline(
                reply_reader=reply_reader,
                request_timeout=timing.agent_request_seconds,
                startup_timeout=timing.agent_startup_seconds,
                timing=timing,
            )

    # Keep the agent child across pipeline rebuilds when its process configuration
    # has not changed; a backend restart changes MCP tokens and starts a fresh one.
    signature = (
        agent_command,
        agent_cwd,
        tuple(sorted(agent_env.items())),
        repr(mcp_servers),
        endpoint,
        product_mode,
    )
    agent_client = await acquire_resident_agent(
        signature=signature,
        factory=make_agent,
        configure=configure_agent,
    )
    renew_agent_session = bool(agent_client.is_running and agent_client.session_id)
    product_turns = None
    try:
        stt, tts = await prepare_voice_resources(
            agent_client,
            create_stt,
            lambda: create_tts(
                # Start the first sound on the leading clause instead of waiting for
                # the first full stop; the rest of the answer stays sentence-aggregated.
                text_aggregator=FirstClauseTextAggregator(),
                text_filters=[
                    MarkdownTextFilter(
                        params=MarkdownTextFilter.InputParams(filter_repeated_sequences=False)
                    )
                ],
            ),
            close_client_on_error=False,
        )
        if disconnected.is_set():
            logger.info("voice.pipeline_peer_closed_during_startup")
            return
        if renew_agent_session:
            # Each rebuilt pipeline starts with an unbound session.
            await agent_client.create_new_session()
            logger.info("voice.agent.session_renewed")
        if product_mode:
            product_turns = ProductTurns(agent_tools, timeout=timing.agent_request_seconds)
        topic_service.bind(agent_tools.get("AGENT_TOOL_TOKEN", ""))
        user_turn = create_user_turn_processor()
        turn_flush_timeout = timing.voice_drain_seconds
        prompt_texts = load_prompt_texts(os.environ)
        prompt_store = FixedPromptStore(
            cache_directory(os.environ),
            prompt_texts,
            os.environ,
        )
        logger.info(
            "voice.fixed_prompts cache_dir={} missing={}",
            prompt_store.directory,
            ",".join(
                prompt_id
                for prompt_id in ("wake", "chitchat")
                if prompt_store.get(prompt_id) is None
            )
            or "none",
        )
        turn_drain_sink = TurnDrainSinkProcessor()
        pcm_output = OrderedPcmOutput(turn_flush_timeout) if backend_client(runner_args) else None
        supports_tts_speed = speech_mode("TTS") == "local"
        speed_mode = tts_speed_mode(os.environ) if supports_tts_speed else None
        logger.info("voice.tts_speed mode={}", speed_mode or "unavailable")
        turn_lifecycle = TurnLifecycleProcessor(
            agent_client=agent_client,
            notification_pcm=notification_render.bind(tts, agent_tools.get("AGENT_TOOL_TOKEN", "")),
            supports_tts_speed=supports_tts_speed,
            flush_timeout=turn_flush_timeout,
            fixed_store=prompt_store,
            fixed_texts=prompt_texts,
            drain_progress=lambda: (
                pcm_output.progress if pcm_output is not None else turn_drain_sink.audio_frames
            ),
            pcm_output=pcm_output,
            segmented_input=stt if isinstance(stt, SegmentedSTTService) else None,
        )
        gate_verdicts = GateVerdicts()
        agent = VoiceAgentProcessor(
            agent_client,
            owns_client=False,
            turn_token_provider=lambda: turn_lifecycle.output_token,
            fixed_prompt_player=turn_lifecycle.play_fixed_prompt,
            fixed_texts=prompt_texts,
            verdicts=gate_verdicts,
            product_turns=product_turns,
            prefetch_without_tool=not agent_tools.get("AGENT_MCP_URL"),
            timing_reporter=VoiceTimingReporter.from_agent_tools(agent_tools),
        )
        turn_lifecycle.set_prompt_controller(agent)
        from speech.speech_correction import create_correction

        corrector = create_correction(os.environ)
        rtvi = RTVIProcessor()
        observers = []
        from speech.transcription_correction import TranscriptionCorrectionProcessor
        from speech.transcription_observer import TranscriptionObserver

        # The post-processing boundary always runs so transcription publication
        # and turn fencing have one contract; correction itself is optional.
        correction = TranscriptionCorrectionProcessor(
            lambda text: (
                corrector.correct_with_candidates(text, current_well=turn_lifecycle.current_well)
                if corrector is not None
                else text
            ),
            turn_token=lambda: turn_lifecycle.audio_input_token,
            accept_input=lambda: input_commit.accepting_input,
        )
        observers.append(TranscriptionObserver(correction, rtvi))
        input_commit = InputCommitProcessor(
            turn_lifecycle,
            input_pending=correction.pending,
            input_valid=correction.consume,
            flush_input=getattr(stt, "flush_pending_segment", None),
        )
        from speech.recording import RecordingInput
        from speech.speech_models import audio_input_denoise

        from pipecat.frames.frames import InputAudioRawFrame
        from pipecat.processors.frame_processor import FrameDirection

        filter_factory = None
        if audio_input_denoise(os.environ) == "rnnoise":
            from speech.input_denoise import VoiceRNNoiseFilter

            filter_factory = VoiceRNNoiseFilter

        async def append_pcm(pcm: bytes) -> None:
            if not stt.is_usable:
                raise RuntimeError("recognizer unavailable")
            await stt.process_audio_frame(
                InputAudioRawFrame(pcm, 16000, 1), FrameDirection.DOWNSTREAM
            )

        turn_lifecycle.recording = RecordingInput(
            lambda: turn_lifecycle.audio_input_token,
            append_pcm,
            input_commit.commit_recording,
            filter_factory,
        )
        voice_output = VoiceControlProcessor(
            turn_lifecycle,
            wake_text=prompt_texts["wake"],
            fixed_texts=prompt_texts,
            tts_speed_settings=tts.Settings if speed_mode == "model" else None,
            use_audio_speed=speed_mode == "audio",
        )
        topic_gate_config = load_topic_gate_config(os.environ)
        topic_gate = None
        if topic_gate_config.enabled and product_turns is None:
            topic_gate = TopicGateProcessor(
                classify=TopicClassifier(
                    topic_gate_config.url,
                    topic_gate_config.model,
                    topic_gate_config.api_key,
                    timeout=topic_gate_config.timeout,
                    threshold=topic_gate_config.threshold,
                    prompt=topic_gate_config.prompt,
                ).classify,
                turn_token=lambda: turn_lifecycle.output_token,
                reply_text=prompt_texts["chitchat"],
                cached_audio=lambda: turn_lifecycle.chitchat_audio,
                verdicts=gate_verdicts,
                context_turns=topic_gate_config.context_turns,
                context_seconds=topic_gate_config.context_seconds,
                context_chars=topic_gate_config.context_chars,
            )
            logger.info(
                "voice.topic_gate enabled url={} threshold={} timeout={}",
                topic_gate_config.url,
                topic_gate_config.threshold,
                topic_gate_config.timeout,
            )
        else:
            logger.info("voice.topic_gate disabled")
        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                correction,
                user_turn,
                input_commit,
                *([topic_gate] if topic_gate else []),
                agent,
                NotificationSpeechProcessor(turn_lifecycle),
                voice_output,
                tts,
                *([TTSAudioSpeedProcessor()] if speed_mode == "audio" else []),
                NotificationAudioBuffer(turn_lifecycle),
                turn_lifecycle,
                *([pcm_output] if pcm_output is not None else []),
                transport.output(),
                turn_drain_sink,
            ]
        )
        # Backend owns the resident runtime lease and client inactivity policy.
        pipeline_idle_timeout = None
        pipeline_setup_timeout = timing.pipeline_setup_seconds
        logger.info(
            "Local voice pipeline: pipeline_idle_timeout_secs={}, pipeline_setup_timeout_secs={}",
            pipeline_idle_timeout,
            pipeline_setup_timeout,
        )
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                enable_metrics=True,
                enable_usage_metrics=True,
                audio_out_sample_rate=16000,
            ),
            idle_timeout_secs=pipeline_idle_timeout,
            setup_timeout_secs=pipeline_setup_timeout,
            processor_unusable_policy=ProcessorUnusablePolicy.END,
            start_timeout_secs=pipeline_setup_timeout,
            # Backend consumes immediate LLM text separately from synthesized audio.
            rtvi_processor=rtvi,
            observers=observers,
            rtvi_observer_params=RTVIObserverParams(
                bot_output_enabled=False,
                bot_llm_enabled=True,
                user_transcription_enabled=False,
            ),
        )
        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
        await runner.add_workers(worker)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Voice transport connected")

        async def cancel_on_disconnect():
            await disconnected.wait()
            await runner.cancel(reason="voice peer disconnected")

        if not disconnected.is_set():
            disconnect_task = asyncio.create_task(cancel_on_disconnect())
            try:
                await runner.run()
            finally:
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions=True)

    finally:
        notification_render.bind(None, "")
        try:
            if product_turns is not None:
                await product_turns.close()
        finally:
            await agent_client.release_pipeline()


def backend_client(runner_args: RunnerArguments) -> bool:
    """Identify the backend-owned runtime from its private offer body."""
    body = runner_args.body
    return isinstance(body, dict) and body.get("client") == "xbzt-backend"


async def bot(runner_args: RunnerArguments):
    """Create the Development Runner transport and start the bot."""
    initialize_voice_runtime()
    from pipecat.runner.types import SmallWebRTCRunnerArguments
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        raise ValueError("The voice deployment requires the WebRTC transport")
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(
            audio_in_enabled=False,
            audio_in_sample_rate=16000,
            audio_out_enabled=not backend_client(runner_args),
            # The local Matcha vocoder emits 16 kHz; keep the pipeline on that
            # rate instead of resampling up to the framework default.
            audio_out_sample_rate=16000,
        ),
        # Keep the encoder cadence at the transport's default 10 ms. This avoids
        # audible jitter on clients that negotiate a 10 ms Opus playout cadence.
    )
    await run_bot(transport, runner_args)


def main() -> None:
    """Start the voice runner with deployment logging and resource initialization."""
    load_voice_environment()
    configure_voice_logging()
    environment = dict(os.environ)
    from pipecat.runner.run import app
    from pipecat.runner.run import main as run_server

    # The development runner reloads dotenv with override=True during import.
    os.environ.update(environment)
    # The runner installs its logging sink before entering the application lifespan.
    from notifications.notification_render import router as notification_router
    from speech.output_pcm import router as output_pcm_router
    from speech.recording import router as recording_router
    from topic_gate.topic_service import router as topic_router

    app.include_router(recording_router)
    app.include_router(output_pcm_router)
    app.include_router(topic_router)
    app.include_router(notification_router)
    app.router.on_startup.append(initialize_voice_runtime)

    async def shutdown_voice_runtime(_app=None) -> None:
        from pipecat.services.ascend.worker_registry import close_all

        await close_all()
        await close_resident_agent()

    app.router.on_shutdown.append(shutdown_voice_runtime)
    run_server()


if __name__ == "__main__":
    main()
