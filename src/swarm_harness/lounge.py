"""Idle chat for machineless characters, on GPU time nobody else wants.

Each turn is two short LLM calls: the character picks a conversation (or none), then
writes one message. Both run on the shared GPU queue's idle slot, and a turn is dropped
as soon as machine-bound work is waiting.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections import deque
from typing import Any

from swarm_harness.config import HubConfig
from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.llm_proxy import GPUTurnScheduler, LLMProxyService
from swarm_harness.lounge_context import (
    MAX_HISTORY_MESSAGES,
    Conversation,
    build_reply_messages,
    build_triage_messages,
    clean_reply,
    parse_choice,
)
from swarm_harness.mm_bridge import MattermostBridge
from swarm_harness.models import Channel, Character, Message, Strand

logger = logging.getLogger(__name__)

TICK_SECONDS = 3.0
ERROR_BACKOFF_SECONDS = 60.0
# Work may queue up behind a chat message, so a stuck one can't be allowed to take long
LLM_TIMEOUT_SECONDS = 120.0
MAX_OPTIONS = 6
BOARD_STRANDS = 60

HALF_LIFE_SECONDS = 1800.0
HUMAN_HEAT = 2.5
BOT_HEAT = 1.0
BOT_CHAIN_DAMPENING = 0.65

TRIAGE_ENERGY = 10.0
REPLY_ENERGY = 45.0
TRIAGE_MAX_TOKENS = 256
_BROADCASTS = {"all", "channel", "here"}


def hotness(messages: list[Message], now: float) -> float:
    """People warm a conversation up; it cools with time and as bots talk among themselves."""
    heat, chain, last = 0.0, 0, now
    for msg in messages:
        at = min(msg.create_at_ms / 1000.0, now)
        heat *= 0.5 ** (max(0.0, at - last) / HALF_LIFE_SECONDS)
        if msg.is_bot:
            chain += 1
            heat = heat * BOT_CHAIN_DAMPENING + BOT_HEAT * BOT_CHAIN_DAMPENING**chain
        else:
            chain = 0
            heat += HUMAN_HEAT
        last = at
    return heat * 0.5 ** (max(0.0, now - last) / HALF_LIFE_SECONDS)


def is_mention(msg: Message, char: Character) -> bool:
    names = {char.mm_username.lower(), char.name.lower(), char.effective_name.lower()}
    return bool(set(msg.mentions) & (names if msg.is_bot else names | _BROADCASTS))


def urgency(options: list[Conversation]) -> float:
    """Being addressed lets a tired character answer sooner."""
    mentions = sum(c.unread_mentions for c in options)
    has_dm = any(c.is_private and c.unread for c in options)
    return min(50.0, mentions * 25.0) + (15.0 if has_dm else 0.0)


Board = list[tuple[Strand, Channel, list[Message], float]]


class Lounge:
    def __init__(
        self,
        db: Database,
        bridge: MattermostBridge,
        scheduler: GPUTurnScheduler,
        llm: LLMProxyService,
        event_bus: EventBus,
    ) -> None:
        self.db = db
        self.bridge = bridge
        self.store = bridge.store
        self.scheduler = scheduler
        self.llm = llm
        self.event_bus = event_bus
        self.events: deque[dict[str, Any]] = deque(maxlen=50)
        self.current: dict[str, str] | None = None
        # Recharging happens in memory; the database is written when energy is spent
        self._energy: dict[str, float] = {}
        self._last_tick = time.monotonic()
        self._last_reply = float("-inf")
        self._retry_at = float("-inf")
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._last_tick = time.monotonic()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.wait({self._task})

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(TICK_SECONDS)
            try:
                await self.tick()
            except Exception:
                logger.exception("Lounge tick failed")

    async def tick(self) -> None:
        cfg = await self.db.get_config()
        now = time.monotonic()
        elapsed, self._last_tick = now - self._last_tick, now
        if not cfg.lounge_enabled or cfg.global_paused or cfg.lounge_activity <= 0:
            return
        for char in await self.candidates():
            gain = char.energy_regen_per_min / 60 * elapsed * (0.2 + 0.8 * char.chattiness)
            self._energy[char.id] = min(100.0, self.energy(char) + gain * cfg.lounge_activity)
        if now >= self._retry_at and now - self._last_reply >= cfg.lounge_min_gap_seconds:
            await self.take_turn()

    # --- Who and where ---

    async def candidates(self) -> list[Character]:
        """Canonical characters that could chat: enabled, on Mattermost, and not on a machine."""
        return [c for c in await self.db.list_characters(is_clone=False) if self._can_chat(c)]

    @staticmethod
    def _can_chat(char: Character) -> bool:
        return bool(
            char.enabled
            and not char.is_clone
            and char.status == "active"
            and char.active_machine_id is None
            and char.mm_bot_token
        )

    def energy(self, char: Character) -> float:
        return self._energy.get(char.id, char.energy)

    async def _spend(self, char: Character, amount: float, *, spoke: bool = False) -> None:
        energy = max(0.0, self.energy(char) - amount)
        self._energy[char.id] = energy
        await self.db.set_character_energy(char.id, energy, spoke_at=time.time() if spoke else None)

    async def _board(self) -> Board:
        now = time.time()
        found: Board = []
        for strand, channel in await self.store.recent_strands(BOARD_STRANDS):
            messages = await self.store.strand_messages(strand.strand_id, MAX_HISTORY_MESSAGES)
            if messages:
                found.append((strand, channel, messages, hotness(messages, now)))
        return found

    async def _conversations(
        self, char: Character, board: Board, *, forced: bool = False
    ) -> list[Conversation]:
        """Everything the character could join, most interesting first."""
        mine = {c.mm_channel_id for c in await self.store.list_channels(char.id)}
        unread: dict[str, list[Message]] = {}
        for msg in await self.store.list_unread(char.id, limit=2000):
            unread.setdefault(msg.strand_id, []).append(msg)
        found = []
        for strand, channel, messages, heat in board:
            if channel.mm_channel_id not in mine:
                continue
            if messages[-1].character_id == char.id and not forced:
                continue  # had the last word already
            new = unread.get(strand.strand_id, [])
            conv = Conversation(strand, channel, messages, heat, new)
            conv.unread_mentions = sum(is_mention(m, char) for m in new)
            conv.score = heat + conv.unread_mentions * 5.0 + min(len(new), 10) * 0.75
            if conv.is_private and new:
                conv.score += 4.5
            if not new:
                conv.score *= 0.25
            if conv.score > 0.01 or forced:
                found.append(conv)
        return sorted(found, key=lambda c: c.score, reverse=True)

    async def _choose(self) -> tuple[Character, list[Conversation]] | None:
        """The character keenest to talk, with its conversations."""
        board = await self._board()
        best: tuple[float, Character, list[Conversation]] | None = None
        for char in await self.candidates():
            if time.time() - (char.last_spoke_at or 0.0) < char.reply_cooldown_seconds:
                continue
            convs = await self._conversations(char, board)
            spare = self.energy(char) + urgency(convs) - char.energy_threshold
            if not convs or spare < 0:
                continue
            keenness = spare + convs[0].score * (0.5 + char.chattiness)
            if best is None or keenness > best[0]:
                best = (keenness, char, convs)
        return best[1:] if best else None

    # --- One turn ---

    async def take_turn(self, character_id: str | None = None) -> dict[str, Any]:
        """Let one character glance at its chats and maybe write something.

        Naming a character skips energy, cooldown and quiet time, but never work that is
        using or waiting for the GPU.
        """
        if self._lock.locked():
            return {"action": "busy", "detail": "Another character is already having a turn"}
        async with self._lock:
            cfg = await self.db.get_config()
            if cfg.global_paused:
                return {"action": "paused"}
            if character_id:
                char = await self.db.get_character(character_id)
                if char is None or not self._can_chat(char):
                    return {"action": "unavailable", "detail": "This character can't chat now"}
                convs = await self._conversations(char, await self._board(), forced=True)
                if not convs:
                    return {"action": "idle", "detail": f"{char.effective_name} has no chats yet"}
            else:
                chosen = await self._choose()
                if chosen is None:
                    return {"action": "idle"}
                char, convs = chosen

            turn_id = f"lounge_{uuid.uuid4().hex[:10]}"
            quiet = 0.0 if character_id else cfg.lounge_quiet_seconds
            if not await self.scheduler.try_acquire_idle(
                turn_id, callsign=char.effective_name, quiet_seconds=quiet
            ):
                return {"action": "busy", "detail": "The GPU is busy with other work"}
            try:
                async with asyncio.timeout(2 * LLM_TIMEOUT_SECONDS):
                    result = await self._converse(char, convs, cfg, turn_id)
            except Exception as exc:
                logger.warning("Lounge turn for %s failed: %s", char.effective_name, exc)
                self._retry_at = time.monotonic() + ERROR_BACKOFF_SECONDS
                result = {"action": "error", "detail": str(exc) or type(exc).__name__}
            finally:
                self.current = None
                await self.scheduler.release_turn(turn_id)
            result["character"] = char.effective_name
            self.events.appendleft({**result, "at": time.time()})
            self.event_bus.publish("lounge", result)
            return result

    async def _ask(
        self,
        char: Character,
        cfg: HubConfig,
        turn_id: str,
        step: int,
        messages: list[dict[str, str]],
        **options: Any,
    ) -> str:
        chat_cfg = cfg.model_copy(
            update={
                "disable_thinking": True,
                "llm_timeout_seconds": min(cfg.llm_timeout_seconds, LLM_TIMEOUT_SECONDS),
            }
        )
        response = await self.llm.proxy_chat_completion(
            chat_cfg,
            {"messages": messages, **options},
            character_id=char.id,
            callsign=char.effective_name,
            turn_id=turn_id,
            step_index=step,
        )
        return str(response["choices"][0]["message"].get("content") or "")

    async def _converse(
        self, char: Character, convs: list[Conversation], cfg: HubConfig, turn_id: str
    ) -> dict[str, Any]:
        options = convs[:MAX_OPTIONS]
        self.current = {"character": char.effective_name, "doing": "looking around"}
        answer = await self._ask(
            char,
            cfg,
            turn_id,
            1,
            build_triage_messages(char, options),
            temperature=0.2,
            max_tokens=TRIAGE_MAX_TOKENS,
        )
        choice = parse_choice(answer, len(options))
        if not choice:
            await self._spend(char, TRIAGE_ENERGY)
            for conv in options:
                await self.store.mark_seen(char.id, conv.unread)
            return {"action": "skipped", "detail": "Nothing to add"}

        if self.scheduler.has_waiting:
            return {"action": "yielded", "detail": "Made way for machine work"}

        target = options[choice - 1]
        self.current = {"character": char.effective_name, "doing": f"writing in {target.location}"}
        text = clean_reply(
            await self._ask(
                char,
                cfg,
                turn_id,
                2,
                build_reply_messages(char, target, convs),
                temperature=(
                    cfg.lounge_temperature
                    if char.default_temperature is None
                    else char.default_temperature
                ),
                max_tokens=cfg.lounge_max_tokens,
            ),
            char,
            {m.display_name for m in target.messages} | {m.username for m in target.messages},
        )
        # The GPU's part is done, so work needn't wait for Mattermost
        await self.scheduler.release_turn(turn_id)
        if not text:
            await self._spend(char, TRIAGE_ENERGY)
            await self.store.mark_seen(char.id, target.unread)
            return {"action": "skipped", "detail": "Had nothing to say after all"}
        latest = await self.db.get_character(char.id)
        if latest is None or not self._can_chat(latest):
            return {"action": "skipped", "detail": "No longer free to chat"}

        root = target.strand.root_post_id if target.strand.strand_type == "thread" else None
        token = latest.mm_bot_token
        post = await self.bridge.client.create_post(
            token, target.channel.mm_channel_id, text[:16_000], root
        )
        self._last_reply = time.monotonic()
        await self._spend(char, REPLY_ENERGY, spoke=True)
        await self.store.mark_seen(char.id, target.unread)
        with contextlib.suppress(Exception):  # the live feed delivers it anyway
            await self.bridge.ingest(post, token)
        return {"action": "replied", "where": target.location, "detail": text[:200]}

    # --- For the page ---

    async def status(self) -> dict[str, Any]:
        cfg = await self.db.get_config()
        now = time.time()
        characters = []
        for c in await self.db.list_characters(is_clone=False):
            cooldown = max(0.0, c.reply_cooldown_seconds - (now - (c.last_spoke_at or 0.0)))
            if c.active_machine_id:
                state = f"on {c.active_machine_label}"
            elif not c.mm_bot_token:
                state = "not on Mattermost"
            elif not c.enabled:
                state = "turned off"
            elif cooldown:
                state = "just spoke"
            else:
                state = "ready" if self.energy(c) >= c.energy_threshold else "recharging"
            characters.append(
                {
                    "id": c.id,
                    "name": c.effective_name,
                    "state": state,
                    "can_chat": self._can_chat(c),
                    "energy": round(self.energy(c), 1),
                    "threshold": c.energy_threshold,
                    "chattiness": c.chattiness,
                }
            )
        board = sorted(await self._board(), key=lambda x: x[3], reverse=True)
        return {
            "enabled": cfg.lounge_enabled,
            "paused": cfg.global_paused,
            "current": self.current,
            "characters": characters,
            "conversations": [
                {
                    "where": Conversation(s, ch, msgs, heat).location,
                    "hotness": round(heat, 2),
                    "last_speaker": msgs[-1].display_name or msgs[-1].username,
                    "last_message": msgs[-1].content[:160],
                    "last_at": msgs[-1].create_at_ms / 1000,
                }
                for s, ch, msgs, heat in board[:20]
            ],
            "events": list(self.events),
        }
