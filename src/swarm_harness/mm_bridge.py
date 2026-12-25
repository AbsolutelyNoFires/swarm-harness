"""Mirrors Mattermost into the Hub: one live WebSocket per character, plus REST catch-up.

Mattermost only sends events for channels the connected account belongs to, and never
other people's DMs, so every character listens with its own bot token.

No post is lost across disconnects: after each (re)connect the socket is opened first,
then REST fetches everything since the channel's cursor while new events queue up behind
it. Only REST catch-up moves the cursor, so a gap in the live feed can't skip past a post.
Duplicates are dropped by post id.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager
from typing import Any

from websockets.asyncio.client import connect as websocket_connect

from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.mattermost import MattermostClient, MattermostError, is_system_post
from swarm_harness.mm_store import MessageStore, extract_mentions, strand_for_post
from swarm_harness.models import Channel, Character, Message

logger = logging.getLogger(__name__)

# Re-read this much before the cursor, in case posts were committed out of order
CATCHUP_OVERLAP_MS = 60_000
# On joining a channel, treat only this much earlier chat as unread
JOIN_GRACE_MS = 10 * 60_000
# Safety net on top of live events and sequence-gap detection
RESYNC_SECONDS = 300.0
SUPERVISE_SECONDS = 30.0
AUTH_TIMEOUT_SECONDS = 15.0
MAX_BACKOFF_SECONDS = 60.0

_MEMBERSHIP_EVENTS = {
    "user_added",
    "user_removed",
    "direct_added",
    "group_added",
    "channel_updated",
    "channel_deleted",
}

WebSocketFactory = Callable[[str], AbstractAsyncContextManager[Any]]


def _open_websocket(url: str) -> AbstractAsyncContextManager[Any]:
    return websocket_connect(url, max_queue=1024, max_size=8 * 1024 * 1024, close_timeout=3)


def _display_name(user: dict[str, Any]) -> str:
    full = f"{user.get('first_name') or ''} {user.get('last_name') or ''}".strip()
    return str(full or user.get("nickname") or user.get("username") or "")


class _Listener:
    """Keeps one character connected."""

    def __init__(self, bridge: MattermostBridge, char: Character, base_url: str) -> None:
        self.bridge = bridge
        self.character_id = char.id
        self.user_id = char.mm_user_id
        self.token = char.mm_bot_token
        self.base_url = base_url
        self.state = "connecting"
        self.error = ""
        self.channel_ids: set[str] = set()
        self.task = asyncio.create_task(self._run())

    @property
    def key(self) -> tuple[str, str, str]:
        return self.user_id, self.token, self.base_url

    async def stop(self) -> None:
        self.task.cancel()
        await asyncio.wait({self.task})

    def _set_state(self, state: str, error: str = "") -> None:
        if (state, error) == (self.state, self.error):
            return
        self.state, self.error = state, error
        self.bridge.event_bus.publish(
            "mm_connection", {"character_id": self.character_id, "state": state, "error": error}
        )

    async def _run(self) -> None:
        failures = 0
        while True:
            try:
                await self._session()
                error = "connection closed"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                logger.warning("Mattermost listener %s: %s", self.character_id, error)
            # A session that got as far as syncing was healthy, so start backing off afresh
            failures = 1 if self.state == "connected" else failures + 1
            self._set_state("disconnected", error)
            delay = min(MAX_BACKOFF_SECONDS, self.bridge.backoff_base * 2 ** (failures - 1))
            await asyncio.sleep(delay * random.uniform(0.5, 1.0))

    async def _session(self) -> None:
        url = f"{self.base_url.replace('http', 'ws', 1)}/api/v4/websocket"
        async with self.bridge.ws_factory(url) as ws:
            await ws.send(
                json.dumps(
                    {
                        "seq": 1,
                        "action": "authentication_challenge",
                        "data": {"token": self.token},
                    }
                )
            )
            async with asyncio.timeout(AUTH_TIMEOUT_SECONDS):
                hello = {}
                while hello.get("event") != "hello":
                    hello = json.loads(await ws.recv())
                    if hello.get("status") == "FAIL":
                        raise MattermostError("Mattermost rejected the bot token")
            await self._resync()
            self._set_state("connected")

            expected = int(hello.get("seq") or 0) + 1
            next_resync = time.monotonic() + RESYNC_SECONDS
            while True:
                try:
                    async with asyncio.timeout(max(0.0, next_resync - time.monotonic())):
                        frame = json.loads(await ws.recv())
                except TimeoutError:
                    await self._resync()
                    next_resync = time.monotonic() + RESYNC_SECONDS
                    continue
                if "event" not in frame:
                    continue  # reply to our own request
                seq = int(frame.get("seq") or 0)
                if seq != expected:
                    await self._resync()
                expected = seq + 1
                await self._handle(frame)

    async def _resync(self) -> None:
        self.channel_ids = await self.bridge.sync_character(
            self.character_id, self.user_id, self.token
        )

    async def _handle(self, frame: dict[str, Any]) -> None:
        event, data = frame["event"], frame.get("data") or {}
        if event in _MEMBERSHIP_EVENTS:
            await self._resync()
        elif event == "posted":
            post = json.loads(data["post"])
            if self.bridge.is_ignored(post["channel_id"]):
                return
            if post["channel_id"] not in self.channel_ids:
                await self._resync()  # picks the post up too
            else:
                await self.bridge.ingest(post, self.token)
        elif event == "post_edited":
            post = json.loads(data["post"])
            await self.bridge.store.edit_message(post["id"], str(post.get("message") or ""))
        elif event == "post_deleted":
            await self.bridge.store.delete_message(json.loads(data["post"])["id"])


class MattermostBridge:
    def __init__(
        self,
        db: Database,
        client: MattermostClient,
        event_bus: EventBus,
        *,
        ws_factory: WebSocketFactory | None = None,
        backoff_base: float = 1.0,
    ) -> None:
        self.db = db
        self.client = client
        self.event_bus = event_bus
        self.store = MessageStore(db)
        self.ws_factory = ws_factory or _open_websocket
        self.backoff_base = backoff_base
        # Called with a character id whenever it may have something new to read
        self.on_unread: Callable[[str], Awaitable[None]] | None = None
        self._ignored_ids: set[str] = set()
        self._listeners: dict[str, _Listener] = {}
        self._channel_locks: dict[str, asyncio.Lock] = {}
        self._wake = asyncio.Event()
        self._supervisor: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._supervisor = asyncio.create_task(self._supervise())

    async def stop(self) -> None:
        if self._supervisor:
            # wait(), not await-and-suppress: that would also swallow our own cancellation
            self._supervisor.cancel()
            await asyncio.wait({self._supervisor})
        await asyncio.gather(*(x.stop() for x in self._listeners.values()))
        self._listeners.clear()

    def is_ignored(self, channel_id: str) -> bool:
        return channel_id in self._ignored_ids

    async def _notify(self, character_ids: Iterable[str]) -> None:
        if self.on_unread is None:
            return
        for character_id in character_ids:
            try:
                await self.on_unread(character_id)
            except Exception:
                logger.exception("Could not wake %s", character_id)

    def refresh(self) -> None:
        """Re-check which characters should be connected, e.g. after provisioning one."""
        self._wake.set()

    def status(self) -> dict[str, dict[str, Any]]:
        return {
            cid: {"state": x.state, "error": x.error, "channels": len(x.channel_ids)}
            for cid, x in self._listeners.items()
        }

    async def _supervise(self) -> None:
        while True:
            self._wake.clear()
            try:
                await self._reconcile()
            except Exception:
                logger.exception("Could not reconcile Mattermost listeners")
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(SUPERVISE_SECONDS):
                    await self._wake.wait()

    async def _reconcile(self) -> None:
        base_url = (await self.db.get_config()).mm_base_url.strip().rstrip("/")
        if self.client.base_url != base_url:
            self.client.base_url = base_url
            self.client.clear_user_cache()
        wanted = {
            c.id: c for c in await self.db.list_characters() if c.mm_bot_token and c.mm_user_id
        }
        for cid, listener in list(self._listeners.items()):
            char = wanted.get(cid)
            if char is None or listener.key != (char.mm_user_id, char.mm_bot_token, base_url):
                await listener.stop()
                del self._listeners[cid]
        for cid, char in wanted.items():
            if cid not in self._listeners:
                self._listeners[cid] = _Listener(self, char, base_url)

    # --- Ingestion ---

    async def sync_character(self, character_id: str, user_id: str, token: str) -> set[str]:
        """Refresh a character's memberships and catch up on every channel it is in."""
        channels: list[Channel] = []
        ignored_names = (await self.db.get_config()).ignored_channels
        for raw in await self.client.get_channels_for_user(token, user_id):
            if raw.get("delete_at"):
                continue
            if raw["type"] in ("O", "P") and raw.get("name") in ignored_names:
                self._ignored_ids.add(raw["id"])
                continue
            self._ignored_ids.discard(raw["id"])
            name = str(raw.get("display_name") or raw.get("name") or "")
            if raw["type"] == "D":
                pair = str(raw.get("name") or "").split("__")
                other = next((u for u in pair if u != user_id), user_id)
                name = f"DM with {_display_name(await self.client.get_user(token, other))}"
            members: list[str] = []
            try:
                raw_users = await self.client.get_channel_users(token, raw["id"])
                members = sorted(
                    {
                        str(u.get("username") or "").strip()
                        for u in raw_users
                        if u.get("username")
                    }
                )[:25]
            except MattermostError as exc:
                logger.debug("Could not fetch members for channel %s: %s", raw["id"], exc)
            channel = Channel(
                mm_channel_id=raw["id"],
                mm_team_id=str(raw.get("team_id") or ""),
                name=str(raw.get("name") or ""),
                display_name=name,
                channel_type=raw["type"],
                header=str(raw.get("header") or ""),
                members=members,
            )
            await self.store.upsert_channel(channel)
            channels.append(channel)
        ids = {c.mm_channel_id for c in channels}
        await self.store.sync_memberships(
            character_id, ids, unread_from_ms=int(time.time() * 1000) - JOIN_GRACE_MS
        )
        updated = [cid for cid in ids if await self._catch_up(cid, token)]
        await self._notify({character_id, *await self.store.members(updated)})
        return ids

    async def _catch_up(self, channel_id: str, token: str) -> bool:
        """Fetch what was missed. Returns whether anything new was stored."""
        async with self._channel_locks.setdefault(channel_id, asyncio.Lock()):
            channel = await self.store.get_channel(channel_id)
            if channel is None:
                return False
            cursor = channel.catchup_cursor_ms
            # 0 = never read: seed from the newest page only. Afterwards, walk back in full.
            after_ms = max(1, cursor - CATCHUP_OVERLAP_MS) if cursor else 0
            posts = await self.client.get_posts_after(token, channel_id, after_ms)
            stored = [await self._store_post(post, token) for post in posts]
            newest = int(posts[-1]["create_at"]) if posts else 1
            await self.store.set_catchup_cursor(channel_id, newest)
            return any(stored)

    async def ingest(self, post: dict[str, Any], token: str) -> None:
        """Store one live post and tell the characters in its channel."""
        if await self._store_post(post, token):
            await self._notify(await self.store.members([post["channel_id"]]))

    async def _store_post(self, post: dict[str, Any], token: str) -> bool:
        """Store one post; returns False for system posts and ones already stored."""
        if is_system_post(post):
            return False
        channel = await self.store.get_channel(post["channel_id"])
        if channel is None or await self.store.get_message(post["id"]):
            return False
        user = await self.client.get_user(token, post["user_id"])
        author = next(
            (c for c in await self.db.list_characters(status=None) if c.mm_user_id == user["id"]),
            None,
        )
        content = str(post.get("message") or "")
        root_id = str(post.get("root_id") or "") or None
        strand_id, strand_type = strand_for_post(channel, root_id)
        title = channel.label
        if strand_type == "thread":
            root = await self.store.get_message(root_id or "")
            title = " ".join(root.content.split())[:80] if root else f"Thread in {channel.label}"
        message = Message(
            mm_post_id=post["id"],
            strand_id=strand_id,
            mm_channel_id=channel.mm_channel_id,
            root_post_id=root_id,
            user_id=user["id"],
            username=str(user.get("username") or ""),
            display_name=author.effective_name if author else _display_name(user),
            is_bot=bool(author or user.get("is_bot")),
            character_id=author.id if author else None,
            content=content,
            mentions=extract_mentions(content),
            create_at_ms=int(post["create_at"]),
        )
        if not await self.store.insert_message(message, strand_type=strand_type, title=title):
            return False
        self.event_bus.publish(
            "mm_message",
            {
                "post_id": message.mm_post_id,
                "channel_id": channel.mm_channel_id,
                "is_bot": message.is_bot,
                "channel": channel.label,
                "username": message.username,
                "content": message.content,
            },
        )
        return True
