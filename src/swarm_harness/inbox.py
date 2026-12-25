"""What a machine-bound character has not read yet, and whether it should wake for it.

Covers the Hub's own team chat plus every Mattermost channel and DM the character is in.
Read positions only move once the Spoke confirms the messages are in its context, so a
crash or lost response repeats messages instead of dropping them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from swarm_harness.db import Database
from swarm_harness.mm_store import MessageStore
from swarm_harness.models import Channel, ChatMessage, Message, Team, TeamAssignment

HUB_CHAT = "team chat"
MAX_MESSAGE_CHARS = 16_000
# Chatter that doesn't concern the character directly is limited to the latest few
MAX_CHATTER_PER_STRAND = 20
HISTORY_MESSAGES = 40
_BROADCASTS = {"all", "channel", "here"}


@dataclass
class _Item:
    strand: str
    seq: int
    channel: str
    reply_to: str  # what to pass to send_chat; "" is the team's own channel
    text: str
    wake: Literal["", "normal", "high"] = ""
    reason: str = "new_chat"


def _line(sender: str, content: str) -> str:
    if len(content) > MAX_MESSAGE_CHARS:
        content = f"{content[:MAX_MESSAGE_CHARS]} [truncated]"
    # Nobody may close the block early and speak as the Hub
    return f"{sender}: {content.replace('</swarm_', '< /swarm_')}"


def _blocks(items: list[_Item], skipped: Counter[str] | None = None) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in items:
        block = grouped.setdefault(
            item.strand,
            {
                "channel": item.channel,
                "reply_to": item.reply_to,
                "skipped": (skipped or {}).get(item.strand, 0),
                "lines": [],
            },
        )
        block["lines"].append(item.text)
    return list(grouped.values())


class Inbox:
    def __init__(self, db: Database, store: MessageStore) -> None:
        self.db = db
        self.store = store

    # --- Turning messages into items ---

    def _hub_item(self, msg: ChatMessage, asg: TeamAssignment, team: Team) -> _Item:
        item = _Item("hub", msg.team_seq, HUB_CHAT, "", "")
        if msg.sender_type == "system":
            item.text = _line(f"[{msg.sender_name}]", msg.content)
            return item
        human = msg.sender_type == "operator"
        me = " (you)" if msg.assignment_id == asg.id else ""
        item.text = _line(f"@{msg.sender_name}{' (human)' if human else me}", msg.content)
        if asg.callsign.lower() in {m.lower() for m in msg.mentions}:
            item.wake, item.reason = "high", "mention"
        elif human:
            item.wake, item.reason = "high", "operator_message"
        elif self._hears_chatter(asg, team):
            item.wake = "normal"
        return item

    def _mm_item(
        self, msg: Message, channel: Channel, asg: TeamAssignment, team: Team
    ) -> _Item:
        direct = channel.channel_type in ("D", "G")
        in_team = channel.mm_channel_id == team.mm_channel_id
        label, reply_to = channel.label, channel.label
        if channel.channel_type == "D":
            reply_to = f"@{msg.username}"
        elif not direct and msg.root_post_id:
            reply_to = f"{channel.label}/{msg.root_post_id[:8]}"
            label = f"{channel.label} (thread)"
        elif in_team:
            reply_to = ""

        human = not msg.is_bot
        me = " (you)" if msg.character_id == asg.character_id else ""
        item = _Item(
            msg.strand_id,
            msg.seq,
            label,
            reply_to,
            _line(f"@{msg.username}{' (human)' if human else me}", msg.content),
        )
        mentioned = {asg.callsign.lower(), asg.mm_username.lower()} & set(msg.mentions)
        if direct and human:
            item.wake, item.reason = "high", "direct_message"
        elif mentioned or (human and _BROADCASTS & set(msg.mentions)):
            item.wake, item.reason = "high", "mention"
        elif in_team and human:
            item.wake, item.reason = "high", "operator_message"
        elif direct:
            item.wake, item.reason = "normal", "direct_message"
        elif in_team and self._hears_chatter(asg, team):
            item.wake = "normal"
        return item

    @staticmethod
    def _hears_chatter(asg: TeamAssignment, team: Team) -> bool:
        return team.config.auto_wake_on_chat and asg.agent_state != "done"

    async def _unread(self, asg: TeamAssignment, team: Team) -> list[_Item]:
        chats = await self.db.list_chat_messages(
            team.id, after_team_seq=asg.last_chat_seq, limit=1000
        )
        items = [self._hub_item(m, asg, team) for m in chats if m.assignment_id != asg.id]
        channels = {c.mm_channel_id: c for c in await self.store.list_channels(asg.character_id)}
        for msg in await self.store.list_unread(asg.character_id, limit=2000):
            if channel := channels.get(msg.mm_channel_id):  # may have joined just now
                items.append(self._mm_item(msg, channel, asg, team))
        return items

    # --- Used by the Hub ---

    async def wake_for(self, asg: TeamAssignment, team: Team) -> tuple[str, str] | None:
        """(priority, reason) if anything unread should start a turn."""
        items = await self._unread(asg, team)
        for priority in ("high", "normal"):
            for item in reversed(items):
                if item.wake == priority:
                    return priority, item.reason
        return None

    async def take(
        self, asg: TeamAssignment, team: Team, *, max_chars: int
    ) -> dict[str, Any]:
        """Unread messages for the Spoke, plus the `ack` that marks them read."""
        items = await self._unread(asg, team)
        newest: dict[str, int] = {}
        for item in items:
            newest[item.strand] = max(item.seq, newest.get(item.strand, 0))

        # When there is too much, keep what is addressed to the character, then the latest
        shown: set[int] = set()
        chatter: Counter[str] = Counter()
        skipped: Counter[str] = Counter()
        used = 0
        ranked = sorted(
            range(len(items)), key=lambda i: (items[i].wake == "high", i), reverse=True
        )
        for i in ranked:
            item = items[i]
            is_chatter = item.wake != "high"
            too_many = is_chatter and chatter[item.strand] >= MAX_CHATTER_PER_STRAND
            if too_many or (shown and used + len(item.text) > max_chars):
                skipped[item.strand] += 1
                continue
            shown.add(i)
            used += len(item.text)
            chatter[item.strand] += is_chatter

        waking = [x for x in items if x.wake]
        urgent = [x for x in items if x.wake == "high"]
        answer = (urgent or waking or [None])[-1]
        return {
            "blocks": _blocks([x for i, x in enumerate(items) if i in shown], skipped),
            # Where a plain-text answer belongs; None if nothing here calls for one
            "reply_to": answer.reply_to if answer else None,
            "urgent": bool(urgent),
            "ack": {"assignment_id": asg.id, "seen": newest} if newest else None,
        }

    async def acknowledge(self, asg: TeamAssignment, ack: Any) -> None:
        """Move read positions to what the Spoke now has in its context."""
        if not isinstance(ack, dict) or ack.get("assignment_id") != asg.id:
            return
        seen = {str(k): int(v) for k, v in dict(ack.get("seen") or {}).items()}
        if hub_seq := seen.pop("hub", 0):
            await self.db.mark_chat_seen(asg.id, hub_seq)
        await self.store.advance(asg.character_id, seen)

    async def history(self, asg: TeamAssignment, team: Team) -> list[dict[str, Any]]:
        """Recent already-read conversation, to open a fresh context with."""
        chats = await self.db.list_chat_messages(team.id, limit=HISTORY_MESSAGES, newest=True)
        items = [
            self._hub_item(m, asg, team)
            for m in chats
            if m.team_seq <= asg.last_chat_seq or m.assignment_id == asg.id
        ]
        channels = {
            c.mm_channel_id: c
            for c in await self.store.list_channels(asg.character_id)
            if c.channel_type in ("D", "G") or c.mm_channel_id == team.mm_channel_id
        }
        unread = {m.seq for m in await self.store.list_unread(asg.character_id, limit=2000)}
        for msg in await self.store.list_recent(channels, limit=HISTORY_MESSAGES):
            if msg.seq not in unread:
                items.append(self._mm_item(msg, channels[msg.mm_channel_id], asg, team))
        blocks = _blocks(items)
        for block in blocks:
            block["reply_to"] = ""  # nothing here is waiting for an answer
        return blocks
