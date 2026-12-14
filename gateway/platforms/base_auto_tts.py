"""Best-effort attachment speech owned independently of the conversation guard."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from agent.i18n import t
from agent.redact_phone_policy import redact_for_chat_egress
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)
AUDIO_DEADLINE_SECONDS = 120.0
NOTICE_TIMEOUT_SECONDS = 5.0
DEADLINE_NOTICE = "Audio missed its deadline. The full text reply is above."
FAILURE_NOTICE = "Audio could not be delivered. The full text reply is above."


MAX_PENDING_AUDIO = 2


def _safe_exc_info(exc):
    # Keep stack locations without logging arbitrary provider text, secrets or chains.
    safe = RuntimeError("Auto-TTS error details omitted")
    return RuntimeError, safe, exc.__traceback__


def _existing_tts_paths(tts_data):
    paths = tts_data.get("file_paths") or [tts_data.get("file_path")]
    declared = [str(path) for path in paths if path]
    if len(declared) != len(paths) or not declared or any(not Path(path).is_file() for path in declared):
        for path in declared:
            with contextlib.suppress(OSError):
                os.remove(path)
        raise RuntimeError("Incomplete auto-TTS output")
    return declared


def _profile_scope(adapter, source) -> contextlib.AbstractAsyncContextManager:
    """Re-enter the serving profile's secret scope after the text handler returns."""
    resolve = getattr(getattr(adapter, "gateway_runner", None), "_async_profile_scope_for_source", None)
    if not callable(resolve) or source is None:
        return contextlib.nullcontext()
    return resolve(source)


class AutoTTSMixin:
    def background_auto_tts(self, chat_id: str) -> bool:
        """Whether attachment speech may outlive the text turn (live playback must not)."""
        return False

    async def _synthesize_auto_tts(self, text_content: str, source=None, *, output_dir: Optional[str] = None) -> tuple[list[str], Optional[str], Optional[str]]:
        """Synthesize auto-TTS audio -> ``(existing_paths, requested_path, error_notice)``; empty/None on failure
        (logged, never raised). Path built platform-aware HERE: HERMES_SESSION_PLATFORM is cleared
        post-handler."""
        from gateway.platforms.base import build_auto_tts_output_path

        paths: list[str] = []
        requested_path = None
        error_notice = None
        try:
            from tools.tts_tool import text_to_speech_tool, check_tts_requirements
            async with _profile_scope(self, source):
                if output_dir is not None or check_tts_requirements():
                    import json as _json
                    speech_text = self.prepare_tts_text(text_content)  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
                    if not speech_text:
                        raise ValueError("Empty text after markdown cleanup")
                    requested_path = build_auto_tts_output_path(self.platform)  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
                    if output_dir is not None:
                        from gateway.platforms.base_auto_tts_worker import synthesize
                        requested_path = str(Path(output_dir) / Path(requested_path).name)
                        tts_data = await synthesize(speech_text, requested_path)
                    else:
                        tts_data = _json.loads(await asyncio.to_thread(
                            text_to_speech_tool, text=speech_text, output_path=requested_path))
                    if not tts_data.get("success", False):
                        raise RuntimeError("TTS tool returned success=false")
                    paths = await asyncio.to_thread(_existing_tts_paths, tts_data)
                else:
                    logger.warning("[%s] Auto-TTS skipped: provider requirements unavailable", self.name)  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
                    error_notice = "Audio could not be fully delivered because TTS failed with the configured provider."
        except Exception as tts_err:
            logger.warning("[%s] Auto-TTS failed (%s)", self.name, type(tts_err).__name__,  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
                           exc_info=_safe_exc_info(tts_err))
            error_notice = "Audio could not be fully delivered because TTS failed with the configured provider."
        if source is not None and output_dir is None:
            told = self.__dict__.setdefault("_voice_reply_failure_told", set())
            chat_id = str(source.chat_id)
            if paths:
                told.discard(chat_id)
            elif error_notice and chat_id in told:
                error_notice = None
            elif error_notice:
                told.add(chat_id)
        return paths, requested_path, error_notice

    def _wants_auto_tts(self, event: MessageEvent, session_key: str, interrupt_event: asyncio.Event,
                        text_content: str, media_files: list) -> bool:
        """Auto-TTS on voice input (voice-first), gated by /voice or voice.auto_tts;
        skipped when streaming TTS already delivered audio this turn."""
        from gateway.platforms.base import _AUDIO_EXTS
        generation = getattr(interrupt_event, "_hermes_run_generation", None)
        return bool(
            self._should_auto_tts_for_chat(event.source.chat_id)  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
            and event.message_type == MessageType.VOICE and text_content and not event.voice_reply_consumed
            and not any(os.path.splitext(p)[1].lower() in _AUDIO_EXTS for p, _ in media_files)
            and not self._streaming_tts_turn_completed(session_key, generation, event=event))  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin

    async def _play_tts_file(
        self, event: MessageEvent, text_content: str, tts_path: str, first: bool,
        metadata: dict[str, Any], record_delivery: Callable) -> bool:
        """Play one synthesized TTS file. Returns True when the ORIGINAL reply text rode
        along as a Telegram caption (first file, ≤1024 chars) so the text send is skipped."""
        caption = None
        if first and self.platform == Platform.TELEGRAM and text_content and text_content[:1024] == text_content:  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
            caption = text_content
        tts_result = await self.play_tts(  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
            chat_id=event.source.chat_id, audio_path=tts_path, caption=caption, metadata=metadata)
        record_delivery(tts_result)
        if not getattr(tts_result, "success", False):
            raise RuntimeError("Auto-TTS delivery returned success=false")
        return bool(caption)


async def schedule_auto_tts(adapter, event, session_key, text, reply_to, metadata):
    # No waiting synthesis queue: queued long replies could otherwise consume
    # unbounded memory/processes while the conversation continues normally.
    pending = sum(not task.done() and task.get_name().startswith("auto-tts:")
                  for task in adapter._background_tasks)
    if pending >= MAX_PENDING_AUDIO:
        task = asyncio.create_task(
            _notice(adapter, event, reply_to, metadata,
                    "Audio skipped because other audio jobs are still pending."),
            name=f"auto-tts-notice:{session_key}")
    else:
        task = asyncio.create_task(
            _deliver(adapter, event, text, reply_to, metadata), name=f"auto-tts:{session_key}")
    adapter._background_tasks.add(task)
    task.add_done_callback(adapter._background_tasks.discard)
    runner_tasks = getattr(adapter.gateway_runner, "_background_tasks", None)
    if isinstance(runner_tasks, set):
        runner_tasks.add(task)
        task.add_done_callback(runner_tasks.discard)


async def cancel_auto_tts(tasks, session_key):
    owned = [task for task in list(tasks) if not task.done()
             and task.get_name() in {f"auto-tts:{session_key}", f"auto-tts-notice:{session_key}"}]
    for task in owned:
        task.cancel()
    if owned:
        await asyncio.gather(*owned, return_exceptions=True)
    return bool(owned)


async def _notice(adapter, event, reply_to, metadata, notice):
    # One attempt only: retrying an ambiguous transport ACK risks duplicate notices.
    try:
        with adapter._media_delivery_scope(event.source):
            await asyncio.wait_for(adapter.send(
                event.source.chat_id, notice, reply_to=reply_to, metadata=metadata),
                NOTICE_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning("Could not deliver auto-TTS notice (%s)", type(exc).__name__,
                       exc_info=_safe_exc_info(exc))


async def _deliver(adapter, event, text, reply_to, metadata):
    paths, requested = [], None
    with adapter._media_delivery_scope(event.source):
        try:
            cache = get_hermes_home() / "cache" / "auto_tts"
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="job-", dir=cache) as directory:
                async with asyncio.timeout(AUDIO_DEADLINE_SECONDS):
                    paths, requested, _error_notice = await adapter._synthesize_auto_tts(text, output_dir=directory)
                    if not paths:
                        raise RuntimeError("Synthesis failed")
                    for path in paths:
                        result = await adapter.send_voice(
                            chat_id=event.source.chat_id, audio_path=path,
                            reply_to=reply_to, metadata=metadata, notify_failure=False)
                        if not result.success:
                            raise RuntimeError("Audio delivery failed")
        except Exception as exc:
            logger.warning("Auto-TTS attachment failed (%s)", type(exc).__name__,
                           exc_info=_safe_exc_info(exc))
            notice = DEADLINE_NOTICE if isinstance(exc, TimeoutError) else FAILURE_NOTICE
            await _notice(adapter, event, reply_to, metadata, notice)
        finally:
            for path in {requested, *paths}:
                if path is None:
                    continue
                with contextlib.suppress(OSError):
                    os.remove(path)

async def report_voice_reply(adapter, source, error: Optional[str]) -> None:
    """Tell the chat ONCE per failure streak why its voice reply is missing (a rejected key fails
    every reply the same way; the text reply stands); ``error=None`` (audio produced) re-arms it.
    A channel diagnostic: ``emit_warning`` honours ``display.suppress_warning_notifications``, the
    send is interim (never closes a stream), the reason is egress-redacted and capped, and a notice
    that did not go out is retried on the next failure. Never raises: the text reply must go out."""
    from gateway.platforms.base import _thread_metadata_for_source
    if source is None:
        return
    chat_id = str(source.chat_id)
    # Per adapter (one bot/profile), created on first use: base.py's __init__ is at its size cap.
    told = adapter.__dict__.setdefault("_voice_reply_failure_told", set())
    if error is None or chat_id in told:
        if error is None:
            told.discard(chat_id)
        return
    told.add(chat_id)
    try:
        reason = redact_for_chat_egress(" ".join(str(error).split()))[:300]
        metadata = {**(_thread_metadata_for_source(source) or {}), "_interim_send": True}
        result = await adapter.emit_warning(chat_id, t("gateway.voice.reply_failed", error=reason),
                                            metadata=metadata, logical_platform=source.platform)
        if result is not None and not result.success:
            told.discard(chat_id)  # not delivered: the next failure tries again
    except Exception as e:
        told.discard(chat_id)
        logger.warning("[%s] voice reply failure notice not delivered: %s", adapter.name, e, exc_info=True)
