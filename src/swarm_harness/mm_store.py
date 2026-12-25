"""Storage for mirrored Mattermost channels, posts, and per-character read positions."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Collection

import aiosqlite

from swarm_harness.db import Database
from swarm_harness.models import Channel, Message, Strand

_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._-])@([A-Za-z0-9_.-]+)")


def extract_mentions(content: str) -> list[str]:
    """Unique lowercase @usernames in order of appearance."""
    names = (m.group(1).rstrip(".-").lower() for m in _MENTION_RE.finditer(content))
    return list(dict.fromkeys(n for n in names if n))


def strand_for_post(channel: Channel, root_post_id: str | None) -> tuple[str, str]:
    """(strand_id, strand_type): DMs are one strand; channel threads are their own."""
    cid = channel.mm_channel_id
    if channel.channel_type == "D":
        return f"dm:{cid}", "dm"
    if channel.channel_type == "G":
        return f"gm:{cid}", "gm"
    if root_post_id:
        return f"thread:{cid}:{root_post_id}", "thread"
    return f"channel_top:{cid}", "channel_top"


class MessageStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    # --- Channels and memberships ---

    @staticmethod
    def _row_to_channel(row: aiosqlite.Row) -> Channel:
        data = dict(row)
        data["members"] = json.loads(data.pop("members_json", None) or "[]")
        return Channel.model_validate(data)

    async def upsert_channel(self, channel: Channel) -> None:
        """Insert or refresh a channel, leaving its catch-up cursor alone."""
        await self.db.conn.execute(
            """
            INSERT INTO channels
                (mm_channel_id, mm_team_id, name, display_name, channel_type, header,
                 members_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(mm_channel_id) DO UPDATE SET
                name = excluded.name, display_name = excluded.display_name,
                channel_type = excluded.channel_type, header = excluded.header,
                members_json = excluded.members_json, updated_at = excluded.updated_at
            """,
            (
                channel.mm_channel_id,
                channel.mm_team_id,
                channel.name,
                channel.display_name,
                channel.channel_type,
                channel.header,
                json.dumps(channel.members),
                time.time(),
            ),
        )
        await self.db.conn.commit()

    async def get_channel(self, channel_id: str) -> Channel | None:
        async with self.db.conn.execute(
            "SELECT * FROM channels WHERE mm_channel_id = ?", (channel_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_channel(row) if row else None

    async def list_channels(self, character_id: str) -> list[Channel]:
        async with self.db.conn.execute(
            """
            SELECT c.* FROM channels c
            JOIN character_channels cc ON cc.mm_channel_id = c.mm_channel_id
            WHERE cc.character_id = ? ORDER BY c.display_name
            """,
            (character_id,),
        ) as cur:
            return [self._row_to_channel(r) for r in await cur.fetchall()]

    async def set_catchup_cursor(self, channel_id: str, cursor_ms: int) -> None:
        await self.db.conn.execute(
            "UPDATE channels SET catchup_cursor_ms = MAX(catchup_cursor_ms, ?) WHERE mm_channel_id = ?",
            (cursor_ms, channel_id),
        )
        await self.db.conn.commit()

    async def sync_memberships(
        self, character_id: str, channel_ids: Collection[str], *, unread_from_ms: int
    ) -> None:
        """Make memberships match the server. New ones ignore posts older than unread_from_ms."""
        marks = ",".join("?" for _ in channel_ids)
        await self.db.conn.execute(
            f"DELETE FROM character_channels WHERE character_id = ? AND mm_channel_id NOT IN ({marks})",
            (character_id, *channel_ids),
        )
        await self.db.conn.executemany(
            "INSERT OR IGNORE INTO character_channels VALUES (?, ?, ?)",
            [(character_id, cid, unread_from_ms) for cid in channel_ids],
        )
        await self.db.conn.commit()

    # --- Messages ---

    @staticmethod
    def _row_to_message(row: aiosqlite.Row) -> Message:
        data = dict(row)
        data["mentions"] = json.loads(data.pop("mentions_json"))
        return Message.model_validate(data)

    async def insert_message(self, msg: Message, *, strand_type: str, title: str) -> bool:
        """Store a post once. Returns False if it was already here."""
        await self.db.conn.execute(
            """
            INSERT INTO strands
                (strand_id, mm_channel_id, root_post_id, strand_type, title, last_activity_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(strand_id) DO UPDATE SET
                last_activity_at = MAX(last_activity_at, excluded.last_activity_at)
            """,
            (
                msg.strand_id,
                msg.mm_channel_id,
                msg.root_post_id if strand_type == "thread" else None,
                strand_type,
                title,
                msg.create_at_ms / 1000.0,
            ),
        )
        cur = await self.db.conn.execute(
            """
            INSERT INTO messages
                (mm_post_id, strand_id, mm_channel_id, root_post_id, user_id, username,
                 display_name, is_bot, character_id, content, mentions_json, create_at_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(mm_post_id) DO NOTHING
            """,
            (
                msg.mm_post_id,
                msg.strand_id,
                msg.mm_channel_id,
                msg.root_post_id,
                msg.user_id,
                msg.username,
                msg.display_name,
                int(msg.is_bot),
                msg.character_id,
                msg.content,
                json.dumps(msg.mentions),
                msg.create_at_ms,
            ),
        )
        await self.db.conn.commit()
        return cur.rowcount > 0

    async def get_message(self, post_id: str) -> Message | None:
        async with self.db.conn.execute(
            "SELECT * FROM messages WHERE mm_post_id = ?", (post_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_message(row) if row else None

    async def edit_message(self, post_id: str, content: str) -> None:
        await self.db.conn.execute(
            "UPDATE messages SET content = ?, mentions_json = ? WHERE mm_post_id = ?",
            (content, json.dumps(extract_mentions(content)), post_id),
        )
        await self.db.conn.commit()

    async def delete_message(self, post_id: str) -> None:
        await self.db.conn.execute("DELETE FROM messages WHERE mm_post_id = ?", (post_id,))
        await self.db.conn.commit()

    # --- Read positions ---

    async def list_unread(self, character_id: str, limit: int = 200) -> list[Message]:
        """Oldest unread posts by others, across every channel and DM the character is in."""
        async with self.db.conn.execute(
            """
            SELECT m.* FROM messages m
            JOIN character_channels cc
                ON cc.mm_channel_id = m.mm_channel_id AND cc.character_id = ?1
            LEFT JOIN character_strand_state s
                ON s.strand_id = m.strand_id AND s.character_id = ?1
            WHERE m.seq > COALESCE(s.last_seen_seq, 0)
                AND m.create_at_ms >= cc.unread_from_ms
                AND m.character_id IS NOT ?1
            ORDER BY m.seq LIMIT ?2
            """,
            (character_id, limit),
        ) as cur:
            return [self._row_to_message(r) for r in await cur.fetchall()]

    async def list_recent(self, channel_ids: Collection[str], limit: int) -> list[Message]:
        """The latest posts across some channels, oldest first."""
        marks = ",".join("?" for _ in channel_ids)
        async with self.db.conn.execute(
            f"SELECT * FROM messages WHERE mm_channel_id IN ({marks})"
            " ORDER BY create_at_ms DESC, seq DESC LIMIT ?",
            (*channel_ids, limit),
        ) as cur:
            return [self._row_to_message(r) for r in await cur.fetchall()][::-1]

    async def recent_strands(self, limit: int) -> list[tuple[Strand, Channel]]:
        """Most recently active conversations in channels some character is still in."""
        async with self.db.conn.execute(
            """
            SELECT * FROM strands WHERE mm_channel_id IN
                (SELECT mm_channel_id FROM character_channels)
            ORDER BY last_activity_at DESC LIMIT ?
            """,
            (limit,),
        ) as cur:
            strands = [Strand.model_validate(dict(r)) for r in await cur.fetchall()]
        found = []
        for strand in strands:
            if channel := await self.get_channel(strand.mm_channel_id):
                found.append((strand, channel))
        return found

    async def strand_messages(self, strand_id: str, limit: int) -> list[Message]:
        """The latest posts of one conversation, oldest first. A thread includes its root."""
        async with self.db.conn.execute(
            """
            SELECT * FROM messages
            WHERE strand_id = ?1
                OR mm_post_id = (SELECT root_post_id FROM strands WHERE strand_id = ?1)
            ORDER BY create_at_ms DESC, seq DESC LIMIT ?2
            """,
            (strand_id, limit),
        ) as cur:
            return [self._row_to_message(r) for r in await cur.fetchall()][::-1]

    async def find_thread(self, channel_id: str, id_prefix: str) -> str | None:
        """Full root post id for the shortened one agents are shown."""
        if not re.fullmatch(r"[A-Za-z0-9]{4,}", id_prefix):
            return None
        async with self.db.conn.execute(
            """
            SELECT DISTINCT COALESCE(root_post_id, mm_post_id) AS root FROM messages
            WHERE mm_channel_id = ? AND root LIKE ? || '%'
            """,
            (channel_id, id_prefix),
        ) as cur:
            rows = await cur.fetchall()
        return rows[0]["root"] if len(rows) == 1 else None

    async def members(self, channel_ids: Collection[str]) -> set[str]:
        """Characters in any of these channels."""
        marks = ",".join("?" for _ in channel_ids)
        async with self.db.conn.execute(
            f"SELECT DISTINCT character_id FROM character_channels WHERE mm_channel_id IN ({marks})",
            tuple(channel_ids),
        ) as cur:
            return {r["character_id"] for r in await cur.fetchall()}

    async def mark_seen(self, character_id: str, messages: Collection[Message]) -> None:
        """Advance read positions past exactly the messages the character was shown."""
        newest: dict[str, int] = {}
        for msg in messages:
            newest[msg.strand_id] = max(msg.seq, newest.get(msg.strand_id, 0))
        await self.advance(character_id, newest)

    async def advance(self, character_id: str, seen: dict[str, int]) -> None:
        """Move read positions forward, given {strand_id: last seen seq}."""
        now = time.time()
        # Joined to strands so an id that no longer exists is skipped
        await self.db.conn.executemany(
            """
            INSERT INTO character_strand_state (character_id, strand_id, last_seen_seq, updated_at)
            SELECT ?, strand_id, ?, ? FROM strands WHERE strand_id = ?
            ON CONFLICT(character_id, strand_id) DO UPDATE SET
                last_seen_seq = MAX(last_seen_seq, excluded.last_seen_seq),
                updated_at = excluded.updated_at
            """,
            [(character_id, seq, now, strand) for strand, seq in seen.items()],
        )
        await self.db.conn.commit()
