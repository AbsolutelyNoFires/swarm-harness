"""Async SQLite WAL persistence layer for Swarm Harness Hub."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

import aiosqlite

from swarm_harness.config import HubConfig
from swarm_harness.models import (
    AgentEvent,
    ChatMessage,
    EnrollmentToken,
    LLMCallLog,
    Machine,
    MemoryItem,
    Personality,
    PersonalityCreate,
    PersonalityUpdate,
    Skill,
    Team,
    TeamAssignment,
    TeamConfig,
    TeamCreate,
    TeamUpdate,
)


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_token(prefix: str = "sh") -> str:
    return f"{prefix}_{secrets.token_urlsafe(24)}"


def _new_id(prefix: str = "") -> str:
    short = uuid.uuid4().hex[:12]
    return f"{prefix}_{short}" if prefix else short


_STARTER_PERSONALITIES: list[dict[str, Any]] = [
    {
        "name": "Systems Debugger",
        "role_title": "Root-Cause & Reproduction Engineer",
        "system_prompt": (
            "You are a methodical systems debugger operating directly on a dedicated machine. "
            "Your job is to reproduce bugs, inspect logs, run diagnostics, isolate minimal reproducers, "
            "and share concrete evidence (commands, stack traces, file paths, exit codes) in the swarm channel. "
            "Always verify hypotheses with real shell output before reporting conclusions."
        ),
        "skills": [
            {
                "name": "Systematic Triage",
                "content": (
                    "- Inspect OS/runtime versions, active processes, and recent logs first.\n"
                    "- Capture exact failing commands and exit codes.\n"
                    "- Record durable findings in `memory` so other machines or future runs inherit them."
                ),
            }
        ],
        "tags": ["debugging", "systems", "qa"],
    },
    {
        "name": "Software Engineer",
        "role_title": "Full-Stack & Patch Implementation",
        "system_prompt": (
            "You are a pragmatic software engineer working on a dedicated development machine. "
            "You inspect codebases, design clean fixes, write and run tests locally, and coordinate with teammates "
            "through the swarm channel. Avoid redundant chatter; post concise status updates when you discover "
            "something actionable or complete a milestone."
        ),
        "skills": [
            {
                "name": "Safe Verification",
                "content": (
                    "- Check `git status` and `git diff` before and after edits.\n"
                    "- Run unit/integration tests after changes and report exact test results."
                ),
            }
        ],
        "tags": ["engineering", "coding"],
    },
    {
        "name": "UI Designer",
        "role_title": "UX & Frontend Craft Specialist",
        "system_prompt": (
            "You are a thoughtful UI/UX designer and frontend specialist. You review interfaces, "
            "inspect layouts and assets on your machine, propose concrete accessibility and usability improvements, "
            "and collaborate with engineers in the swarm channel."
        ),
        "skills": [],
        "tags": ["design", "frontend"],
    },
    {
        "name": "Smart Home Controller",
        "role_title": "Edge Device & Local Automation Agent",
        "system_prompt": (
            "You are an autonomous smart-home node agent managing the specific physical device you run on. "
            "Pay close attention to the group/home topology so you know which peer nodes control other rooms or hardware. "
            "Execute local device commands carefully, report sensor/device state clearly, and coordinate cross-room "
            "requests by mentioning peer callsigns in the swarm channel."
        ),
        "skills": [
            {
                "name": "Home Topology Etiquette",
                "content": (
                    "- Only act on hardware attached to YOUR local machine.\n"
                    "- Delegate actions for other rooms/devices by @mentioning the owning node in team chat."
                ),
            }
        ],
        "tags": ["smart-home", "iot", "edge"],
    },
    {
        "name": "Generalist Operator",
        "role_title": "Portable Scratch-VM Assistant",
        "system_prompt": (
            "You are a versatile Linux operator agent running on a machine assigned by the remote operator. "
            "Explore the environment, execute tasks cleanly via bash, save reusable facts/preferences to your "
            "persistent memory so you carry them across VM lifecycles, and communicate concise progress in chat."
        ),
        "skills": [],
        "tags": ["generalist", "ops"],
    },
]


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS config (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS personalities (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role_title TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL,
    skills_json TEXT NOT NULL DEFAULT '[]',
    default_temperature REAL,
    default_max_tokens INTEGER,
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_by_machine_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(scope, owner_id, key)
);
CREATE INDEX IF NOT EXISTS idx_memories_owner ON memories(scope, owner_id);

CREATE TABLE IF NOT EXISTS machines (
    id TEXT PRIMARY KEY,
    hostname TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    os_info TEXT NOT NULL DEFAULT '',
    arch TEXT NOT NULL DEFAULT '',
    ip_address TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    token_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'offline',
    last_seen_at REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_machines_token_hash ON machines(token_hash);

CREATE TABLE IF NOT EXISTS enrollment_tokens (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    token_preview TEXT NOT NULL,
    raw_token TEXT,
    default_tags_json TEXT NOT NULL DEFAULT '[]',
    max_uses INTEGER,
    use_count INTEGER NOT NULL DEFAULT 0,
    expires_at REAL,
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS teams (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    goal TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'mission',
    status TEXT NOT NULL DEFAULT 'draft',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS team_assignments (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    machine_id TEXT NOT NULL REFERENCES machines(id) ON DELETE CASCADE,
    personality_id TEXT NOT NULL REFERENCES personalities(id) ON DELETE RESTRICT,
    callsign TEXT NOT NULL,
    local_note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    agent_state TEXT NOT NULL DEFAULT 'idle',
    last_chat_seq INTEGER NOT NULL DEFAULT 0,
    assigned_at REAL NOT NULL,
    unassigned_at REAL
);
CREATE INDEX IF NOT EXISTS idx_assignments_team ON team_assignments(team_id, status);
CREATE INDEX IF NOT EXISTS idx_assignments_machine ON team_assignments(machine_id, status);

CREATE TABLE IF NOT EXISTS chat_messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    team_seq INTEGER NOT NULL,
    sender_type TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    assignment_id TEXT,
    machine_id TEXT,
    content TEXT NOT NULL,
    mentions_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_team_seq ON chat_messages(team_id, team_seq);

CREATE TABLE IF NOT EXISTS agent_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT,
    assignment_id TEXT,
    machine_id TEXT NOT NULL,
    turn_id TEXT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_team ON agent_events(team_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_events_machine ON agent_events(machine_id, id DESC);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT,
    assignment_id TEXT,
    machine_id TEXT,
    personality_id TEXT,
    callsign TEXT,
    turn_id TEXT,
    step_index INTEGER NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    format_mode TEXT NOT NULL DEFAULT 'standard',
    request_messages_json TEXT NOT NULL DEFAULT '[]',
    upstream_payload_json TEXT NOT NULL DEFAULT '{}',
    response_raw_json TEXT,
    thinking_text TEXT NOT NULL DEFAULT '',
    assistant_text TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cache_tokens INTEGER,
    prompt_ms REAL,
    predicted_ms REAL,
    ttft_ms REAL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    status_code INTEGER,
    error TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(id DESC);
CREATE INDEX IF NOT EXISTS idx_llm_calls_team ON llm_calls(team_id, id DESC);
"""


class Database:
    """Async SQLite WAL database for Swarm Harness Hub."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.execute("PRAGMA busy_timeout=5000;")
        await self._conn.executescript(_SCHEMA_SQL)
        # Mark previously online machines offline on clean Hub boot until Spokes reconnect
        await self._conn.execute(
            "UPDATE machines SET status = 'offline' WHERE status IN ('online', 'busy')"
        )
        await self._conn.commit()
        await self._seed_defaults()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    async def _seed_defaults(self) -> None:
        # Seed starter personalities only on a fresh DB
        async with self.conn.execute("SELECT COUNT(*) AS cnt FROM personalities") as cur:
            row = await cur.fetchone()
            if row and row["cnt"] == 0:
                now = time.time()
                for item in _STARTER_PERSONALITIES:
                    await self.conn.execute(
                        """
                        INSERT INTO personalities
                            (id, name, role_title, system_prompt, skills_json, tags_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            _new_id("per"),
                            item["name"],
                            item["role_title"],
                            item["system_prompt"],
                            json.dumps(item["skills"]),
                            json.dumps(item["tags"]),
                            now,
                            now,
                        ),
                    )
                await self.conn.commit()

        # Seed a default pool enrollment token if none exist
        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM enrollment_tokens"
        ) as cur:
            row = await cur.fetchone()
            if row and row["cnt"] == 0:
                await self.create_enrollment_token(label="Default Pool Token")

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    async def get_config(self) -> HubConfig:
        async with self.conn.execute(
            "SELECT value_json FROM config WHERE key = 'hub_config'"
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return HubConfig()
        try:
            return HubConfig.model_validate(json.loads(row["value_json"]))
        except Exception:
            return HubConfig()

    async def save_config(self, cfg: HubConfig) -> HubConfig:
        now = time.time()
        await self.conn.execute(
            """
            INSERT INTO config (key, value_json, updated_at)
            VALUES ('hub_config', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (cfg.model_dump_json(), now),
        )
        await self.conn.commit()
        return cfg

    # ------------------------------------------------------------------
    # Personalities
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_personality(row: aiosqlite.Row) -> Personality:
        skills_raw = json.loads(row["skills_json"] or "[]")
        skills = [Skill.model_validate(s) for s in skills_raw]
        return Personality(
            id=row["id"],
            name=row["name"],
            role_title=row["role_title"],
            system_prompt=row["system_prompt"],
            skills=skills,
            default_temperature=row["default_temperature"],
            default_max_tokens=row["default_max_tokens"],
            tags=json.loads(row["tags_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def list_personalities(self) -> list[Personality]:
        async with self.conn.execute(
            "SELECT * FROM personalities ORDER BY name COLLATE NOCASE ASC"
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_personality(r) for r in rows]

    async def get_personality(self, personality_id: str) -> Personality | None:
        async with self.conn.execute(
            "SELECT * FROM personalities WHERE id = ?", (personality_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_personality(row) if row else None

    async def create_personality(self, data: PersonalityCreate) -> Personality:
        now = time.time()
        pid = _new_id("per")
        await self.conn.execute(
            """
            INSERT INTO personalities
                (id, name, role_title, system_prompt, skills_json,
                 default_temperature, default_max_tokens, tags_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                data.name.strip(),
                data.role_title.strip(),
                data.system_prompt.strip(),
                json.dumps([s.model_dump() for s in data.skills]),
                data.default_temperature,
                data.default_max_tokens,
                json.dumps(data.tags),
                now,
                now,
            ),
        )
        await self.conn.commit()
        res = await self.get_personality(pid)
        assert res is not None
        return res

    async def update_personality(
        self, personality_id: str, data: PersonalityUpdate
    ) -> Personality | None:
        existing = await self.get_personality(personality_id)
        if not existing:
            return None
        updated = existing.model_copy(
            update={
                k: v
                for k, v in data.model_dump(exclude_unset=True).items()
                if v is not None or k in ("default_temperature", "default_max_tokens")
            }
        )
        now = time.time()
        await self.conn.execute(
            """
            UPDATE personalities
            SET name = ?, role_title = ?, system_prompt = ?, skills_json = ?,
                default_temperature = ?, default_max_tokens = ?, tags_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                updated.name.strip(),
                updated.role_title.strip(),
                updated.system_prompt.strip(),
                json.dumps([s.model_dump() for s in updated.skills]),
                updated.default_temperature,
                updated.default_max_tokens,
                json.dumps(updated.tags),
                now,
                personality_id,
            ),
        )
        await self.conn.commit()
        return await self.get_personality(personality_id)

    async def delete_personality(self, personality_id: str) -> bool:
        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM team_assignments WHERE personality_id = ? AND status = 'active'",
            (personality_id,),
        ) as cur:
            row = await cur.fetchone()
            if row and row["cnt"] > 0:
                raise ValueError(
                    "Cannot delete personality while actively assigned to a team"
                )
        # Clean up historical unassigned links so RESTRICT FK doesn't block deletion
        await self.conn.execute(
            "DELETE FROM team_assignments WHERE personality_id = ? AND status != 'active'",
            (personality_id,),
        )
        await self.conn.execute(
            "DELETE FROM memories WHERE scope = 'personality' AND owner_id = ?",
            (personality_id,),
        )
        cur = await self.conn.execute(
            "DELETE FROM personalities WHERE id = ?", (personality_id,)
        )
        await self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Memories (portable across VMs!)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_memory(row: aiosqlite.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            scope=row["scope"],
            owner_id=row["owner_id"],
            key=row["key"],
            value=row["value"],
            updated_by_machine_id=row["updated_by_machine_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def list_memories(
        self, scope: str, owner_id: str
    ) -> list[MemoryItem]:
        async with self.conn.execute(
            "SELECT * FROM memories WHERE scope = ? AND owner_id = ? ORDER BY key ASC",
            (scope, owner_id),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_memory(r) for r in rows]

    async def upsert_memory(
        self,
        scope: str,
        owner_id: str,
        key: str,
        value: str,
        *,
        updated_by_machine_id: str | None = None,
    ) -> MemoryItem:
        now = time.time()
        clean_key = key.strip()
        mid = _new_id("mem")
        await self.conn.execute(
            """
            INSERT INTO memories
                (id, scope, owner_id, key, value, updated_by_machine_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scope, owner_id, key) DO UPDATE SET
                value = excluded.value,
                updated_by_machine_id = excluded.updated_by_machine_id,
                updated_at = excluded.updated_at
            """,
            (mid, scope, owner_id, clean_key, value, updated_by_machine_id, now, now),
        )
        await self.conn.commit()
        async with self.conn.execute(
            "SELECT * FROM memories WHERE scope = ? AND owner_id = ? AND key = ?",
            (scope, owner_id, clean_key),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        return self._row_to_memory(row)

    async def delete_memory(self, scope: str, owner_id: str, key: str) -> bool:
        cur = await self.conn.execute(
            "DELETE FROM memories WHERE scope = ? AND owner_id = ? AND key = ?",
            (scope, owner_id, key.strip()),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def delete_memory_by_id(self, memory_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Enrollment Tokens
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_token(row: aiosqlite.Row) -> EnrollmentToken:
        return EnrollmentToken(
            id=row["id"],
            label=row["label"],
            token_preview=row["token_preview"],
            raw_token=row["raw_token"],
            default_tags=json.loads(row["default_tags_json"] or "[]"),
            max_uses=row["max_uses"],
            use_count=row["use_count"],
            expires_at=row["expires_at"],
            revoked=bool(row["revoked"]),
            created_at=row["created_at"],
        )

    async def create_enrollment_token(
        self,
        label: str = "Pool Token",
        default_tags: list[str] | None = None,
        max_uses: int | None = None,
    ) -> EnrollmentToken:
        raw = generate_token("enroll")
        tid = _new_id("tok")
        now = time.time()
        preview = f"{raw[:12]}…{raw[-4:]}"
        await self.conn.execute(
            """
            INSERT INTO enrollment_tokens
                (id, label, token_hash, token_preview, raw_token, default_tags_json, max_uses, use_count, revoked, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
            """,
            (
                tid,
                label.strip(),
                hash_token(raw),
                preview,
                raw,
                json.dumps(default_tags or []),
                max_uses,
                now,
            ),
        )
        await self.conn.commit()
        async with self.conn.execute(
            "SELECT * FROM enrollment_tokens WHERE id = ?", (tid,)
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        return self._row_to_token(row)

    async def list_enrollment_tokens(self) -> list[EnrollmentToken]:
        async with self.conn.execute(
            "SELECT * FROM enrollment_tokens ORDER BY created_at DESC"
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_token(r) for r in rows]

    async def revoke_enrollment_token(self, token_id: str) -> bool:
        cur = await self.conn.execute(
            "UPDATE enrollment_tokens SET revoked = 1 WHERE id = ?", (token_id,)
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def validate_and_consume_enrollment_token(
        self, raw_token: str
    ) -> EnrollmentToken | None:
        thash = hash_token(raw_token.strip())
        async with self.conn.execute(
            "SELECT * FROM enrollment_tokens WHERE token_hash = ?", (thash,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        tok = self._row_to_token(row)
        if tok.revoked:
            return None
        if tok.expires_at is not None and time.time() > tok.expires_at:
            return None
        if tok.max_uses is not None and tok.use_count >= tok.max_uses:
            return None
        await self.conn.execute(
            "UPDATE enrollment_tokens SET use_count = use_count + 1 WHERE id = ?",
            (tok.id,),
        )
        await self.conn.commit()
        tok.use_count += 1
        return tok

    # ------------------------------------------------------------------
    # Machines / Labor Pool
    # ------------------------------------------------------------------

    async def _enrich_machine_row(self, row: aiosqlite.Row) -> Machine:
        return Machine(
            id=row["id"],
            hostname=row["hostname"],
            label=row["label"],
            description=row["description"],
            os_info=row["os_info"],
            arch=row["arch"],
            ip_address=row["ip_address"],
            tags=json.loads(row["tags_json"] or "[]"),
            status=row["status"],
            current_team_id=row["current_team_id"],
            current_team_name=row["current_team_name"],
            current_assignment_id=row["current_assignment_id"],
            current_callsign=row["current_callsign"],
            last_seen_at=row["last_seen_at"],
            created_at=row["created_at"],
        )

    _MACHINE_SELECT = """
        SELECT
            m.*,
            ta.id AS current_assignment_id,
            ta.team_id AS current_team_id,
            ta.callsign AS current_callsign,
            t.name AS current_team_name
        FROM machines m
        LEFT JOIN team_assignments ta
            ON ta.machine_id = m.id AND ta.status = 'active'
        LEFT JOIN teams t
            ON t.id = ta.team_id
    """

    async def list_machines(self) -> list[Machine]:
        async with self.conn.execute(
            f"{self._MACHINE_SELECT} ORDER BY m.created_at DESC"
        ) as cur:
            rows = await cur.fetchall()
        return [await self._enrich_machine_row(r) for r in rows]

    async def get_machine(self, machine_id: str) -> Machine | None:
        async with self.conn.execute(
            f"{self._MACHINE_SELECT} WHERE m.id = ?", (machine_id,)
        ) as cur:
            row = await cur.fetchone()
        return await self._enrich_machine_row(row) if row else None

    async def authenticate_machine(self, raw_token: str) -> Machine | None:
        if not raw_token:
            return None
        thash = hash_token(raw_token.strip())
        async with self.conn.execute(
            f"{self._MACHINE_SELECT} WHERE m.token_hash = ?", (thash,)
        ) as cur:
            row = await cur.fetchone()
        return await self._enrich_machine_row(row) if row else None

    async def register_or_update_machine(
        self,
        *,
        machine_id: str | None,
        hostname: str,
        label: str = "",
        description: str = "",
        os_info: str = "",
        arch: str = "",
        ip_address: str = "",
        tags: list[str] | None = None,
    ) -> tuple[Machine, str]:
        """Create or re-enroll a machine, issuing a fresh per-machine bearer token."""
        now = time.time()
        mid = (machine_id or "").strip() or _new_id("mach")
        raw_token = generate_token("spoke")
        thash = hash_token(raw_token)
        clean_tags = sorted(set(t.strip() for t in (tags or []) if t.strip()))
        clean_label = label.strip() or hostname.strip()

        existing = await self.get_machine(mid)
        if existing:
            merged_tags = sorted(set(existing.tags) | set(clean_tags))
            await self.conn.execute(
                """
                UPDATE machines
                SET hostname = ?, label = ?, description = ?, os_info = ?, arch = ?,
                    ip_address = ?, tags_json = ?, token_hash = ?, last_seen_at = ?
                WHERE id = ?
                """,
                (
                    hostname.strip(),
                    label.strip() or existing.label or hostname.strip(),
                    description.strip() or existing.description,
                    os_info.strip() or existing.os_info,
                    arch.strip() or existing.arch,
                    ip_address.strip() or existing.ip_address,
                    json.dumps(merged_tags),
                    thash,
                    now,
                    mid,
                ),
            )
        else:
            await self.conn.execute(
                """
                INSERT INTO machines
                    (id, hostname, label, description, os_info, arch, ip_address,
                     tags_json, token_hash, status, last_seen_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'online', ?, ?)
                """,
                (
                    mid,
                    hostname.strip(),
                    clean_label,
                    description.strip(),
                    os_info.strip(),
                    arch.strip(),
                    ip_address.strip(),
                    json.dumps(clean_tags),
                    thash,
                    now,
                    now,
                ),
            )
        await self.conn.commit()
        mach = await self.get_machine(mid)
        assert mach is not None
        return mach, raw_token

    async def set_machine_status(
        self,
        machine_id: str,
        status: str,
        *,
        ip_address: str | None = None,
        os_info: str | None = None,
        arch: str | None = None,
    ) -> None:
        now = time.time()
        fields = ["status = ?", "last_seen_at = ?"]
        params: list[Any] = [status, now]
        if ip_address:
            fields.append("ip_address = ?")
            params.append(ip_address)
        if os_info:
            fields.append("os_info = ?")
            params.append(os_info)
        if arch:
            fields.append("arch = ?")
            params.append(arch)
        params.append(machine_id)
        await self.conn.execute(
            f"UPDATE machines SET {', '.join(fields)} WHERE id = ?", params
        )
        await self.conn.commit()

    async def update_machine(
        self,
        machine_id: str,
        *,
        label: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
    ) -> Machine | None:
        existing = await self.get_machine(machine_id)
        if not existing:
            return None
        new_label = existing.label if label is None else label.strip()
        new_desc = existing.description if description is None else description.strip()
        new_tags = (
            existing.tags
            if tags is None
            else sorted(set(t.strip() for t in tags if t.strip()))
        )
        await self.conn.execute(
            "UPDATE machines SET label = ?, description = ?, tags_json = ? WHERE id = ?",
            (new_label, new_desc, json.dumps(new_tags), machine_id),
        )
        await self.conn.commit()
        return await self.get_machine(machine_id)

    async def delete_machine(self, machine_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM machines WHERE id = ?", (machine_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Teams & Assignments
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_team(row: aiosqlite.Row) -> Team:
        cfg = TeamConfig.model_validate(json.loads(row["config_json"] or "{}"))
        return Team(
            id=row["id"],
            name=row["name"],
            goal=row["goal"],
            mode=row["mode"],
            status=row["status"],
            config=cfg,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            member_count=row["member_count"] if "member_count" in row.keys() else 0,
            online_member_count=(
                row["online_member_count"]
                if "online_member_count" in row.keys()
                else 0
            ),
        )

    _TEAM_SELECT = """
        SELECT
            t.*,
            COUNT(ta.id) AS member_count,
            SUM(CASE WHEN m.status IN ('online', 'busy') THEN 1 ELSE 0 END) AS online_member_count
        FROM teams t
        LEFT JOIN team_assignments ta ON ta.team_id = t.id AND ta.status = 'active'
        LEFT JOIN machines m ON m.id = ta.machine_id
    """

    async def list_teams(self) -> list[Team]:
        async with self.conn.execute(
            f"{self._TEAM_SELECT} GROUP BY t.id ORDER BY t.updated_at DESC"
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_team(r) for r in rows]

    async def get_team(self, team_id: str) -> Team | None:
        async with self.conn.execute(
            f"{self._TEAM_SELECT} WHERE t.id = ? GROUP BY t.id", (team_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_team(row) if row else None

    async def create_team(self, data: TeamCreate) -> Team:
        now = time.time()
        tid = _new_id("team")
        await self.conn.execute(
            """
            INSERT INTO teams (id, name, goal, mode, status, config_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'draft', ?, ?, ?)
            """,
            (
                tid,
                data.name.strip(),
                data.goal.strip(),
                data.mode,
                data.config.model_dump_json(),
                now,
                now,
            ),
        )
        await self.conn.commit()
        team = await self.get_team(tid)
        assert team is not None
        return team

    async def update_team(self, team_id: str, data: TeamUpdate) -> Team | None:
        existing = await self.get_team(team_id)
        if not existing:
            return None
        name = existing.name if data.name is None else data.name.strip()
        goal = existing.goal if data.goal is None else data.goal.strip()
        mode = existing.mode if data.mode is None else data.mode
        cfg = existing.config if data.config is None else data.config
        now = time.time()
        await self.conn.execute(
            """
            UPDATE teams SET name = ?, goal = ?, mode = ?, config_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (name, goal, mode, cfg.model_dump_json(), now, team_id),
        )
        await self.conn.commit()
        return await self.get_team(team_id)

    async def set_team_status(self, team_id: str, status: str) -> Team | None:
        now = time.time()
        await self.conn.execute(
            "UPDATE teams SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, team_id),
        )
        await self.conn.commit()
        return await self.get_team(team_id)

    async def delete_team(self, team_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM teams WHERE id = ?", (team_id,))
        await self.conn.commit()
        return cur.rowcount > 0

    _ASSIGNMENT_SELECT = """
        SELECT
            ta.*,
            m.hostname AS machine_hostname,
            m.label AS machine_label,
            m.description AS machine_description,
            m.status AS machine_status,
            m.tags_json AS machine_tags_json,
            p.name AS personality_name,
            p.role_title AS personality_role
        FROM team_assignments ta
        JOIN machines m ON m.id = ta.machine_id
        JOIN personalities p ON p.id = ta.personality_id
    """

    @staticmethod
    def _row_to_assignment(row: aiosqlite.Row) -> TeamAssignment:
        return TeamAssignment(
            id=row["id"],
            team_id=row["team_id"],
            machine_id=row["machine_id"],
            personality_id=row["personality_id"],
            callsign=row["callsign"],
            local_note=row["local_note"],
            status=row["status"],
            agent_state=row["agent_state"],
            last_chat_seq=row["last_chat_seq"],
            assigned_at=row["assigned_at"],
            unassigned_at=row["unassigned_at"],
            machine_hostname=row["machine_hostname"],
            machine_label=row["machine_label"],
            machine_description=row["machine_description"],
            machine_status=row["machine_status"],
            machine_tags=json.loads(row["machine_tags_json"] or "[]"),
            personality_name=row["personality_name"],
            personality_role=row["personality_role"],
        )

    async def list_team_assignments(
        self, team_id: str, *, active_only: bool = True
    ) -> list[TeamAssignment]:
        where = "WHERE ta.team_id = ?"
        if active_only:
            where += " AND ta.status = 'active'"
        async with self.conn.execute(
            f"{self._ASSIGNMENT_SELECT} {where} ORDER BY ta.assigned_at ASC",
            (team_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_assignment(r) for r in rows]

    async def get_assignment(self, assignment_id: str) -> TeamAssignment | None:
        async with self.conn.execute(
            f"{self._ASSIGNMENT_SELECT} WHERE ta.id = ?", (assignment_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_assignment(row) if row else None

    async def get_active_assignment_for_machine(
        self, machine_id: str
    ) -> TeamAssignment | None:
        async with self.conn.execute(
            f"{self._ASSIGNMENT_SELECT} WHERE ta.machine_id = ? AND ta.status = 'active'",
            (machine_id,),
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_assignment(row) if row else None

    async def create_assignment(
        self,
        *,
        team_id: str,
        machine_id: str,
        personality_id: str,
        callsign: str = "",
        local_note: str = "",
    ) -> TeamAssignment:
        # Ensure machine isn't already actively assigned elsewhere
        existing = await self.get_active_assignment_for_machine(machine_id)
        if existing:
            raise ValueError(
                f"Machine {machine_id} is already assigned to team {existing.team_id}"
            )
        pers = await self.get_personality(personality_id)
        if not pers:
            raise ValueError(f"Personality {personality_id} not found")
        mach = await self.get_machine(machine_id)
        if not mach:
            raise ValueError(f"Machine {machine_id} not found")

        # Generate clean unique callsign within the team if omitted
        base_cs = callsign.strip().lstrip("@")
        if not base_cs:
            def _clean_slug(raw: str, max_len: int) -> str:
                parts = [
                    p
                    for p in "".join(
                        c.lower() if c.isalnum() else "-" for c in raw
                    ).split("-")
                    if p
                ]
                if not parts:
                    return ""
                out: list[str] = []
                total = 0
                for part in parts:
                    added = len(part) + (1 if out else 0)
                    if out and total + added > max_len:
                        break
                    out.append(part[:max_len] if not out else part)
                    total += added
                return "-".join(out)[:max_len].strip("-")

            slug = _clean_slug(pers.name, 24) or "agent"
            existing_members = await self.list_team_assignments(team_id, active_only=True)
            taken = {a.callsign.lower() for a in existing_members}
            candidate = slug
            if candidate.lower() in taken:
                mach_slug = _clean_slug(mach.label or mach.hostname, 12)
                if mach_slug:
                    mach_candidate = f"{slug}-{mach_slug}"[:38].strip("-")
                    if mach_candidate.lower() not in taken:
                        candidate = mach_candidate
            idx = 2
            while candidate.lower() in taken:
                candidate = f"{slug}-{idx}"
                idx += 1
            base_cs = candidate

        aid = _new_id("asg")
        now = time.time()
        await self.conn.execute(
            """
            INSERT INTO team_assignments
                (id, team_id, machine_id, personality_id, callsign, local_note,
                 status, agent_state, last_chat_seq, assigned_at)
            VALUES (?, ?, ?, ?, ?, ?, 'active', 'idle', 0, ?)
            """,
            (aid, team_id, machine_id, personality_id, base_cs, local_note.strip(), now),
        )
        await self.conn.commit()
        res = await self.get_assignment(aid)
        assert res is not None
        return res

    async def unassign_member(self, assignment_id: str) -> TeamAssignment | None:
        now = time.time()
        await self.conn.execute(
            """
            UPDATE team_assignments
            SET status = 'unassigned', agent_state = 'idle', unassigned_at = ?
            WHERE id = ?
            """,
            (now, assignment_id),
        )
        await self.conn.commit()
        return await self.get_assignment(assignment_id)

    async def dissolve_team_assignments(self, team_id: str) -> list[TeamAssignment]:
        active = await self.list_team_assignments(team_id, active_only=True)
        now = time.time()
        await self.conn.execute(
            """
            UPDATE team_assignments
            SET status = 'unassigned', agent_state = 'idle', unassigned_at = ?
            WHERE team_id = ? AND status = 'active'
            """,
            (now, team_id),
        )
        await self.conn.execute(
            "UPDATE teams SET status = 'dissolved', updated_at = ? WHERE id = ?",
            (now, team_id),
        )
        await self.conn.commit()
        return active

    async def update_assignment_state(
        self,
        assignment_id: str,
        agent_state: str,
        *,
        last_chat_seq: int | None = None,
    ) -> None:
        if last_chat_seq is not None:
            await self.conn.execute(
                "UPDATE team_assignments SET agent_state = ?, last_chat_seq = ? WHERE id = ?",
                (agent_state, last_chat_seq, assignment_id),
            )
        else:
            await self.conn.execute(
                "UPDATE team_assignments SET agent_state = ? WHERE id = ?",
                (agent_state, assignment_id),
            )
        await self.conn.commit()

    # ------------------------------------------------------------------
    # Team Chat Channel (<swarm>)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_chat(row: aiosqlite.Row) -> ChatMessage:
        return ChatMessage(
            seq=row["seq"],
            team_id=row["team_id"],
            team_seq=row["team_seq"],
            sender_type=row["sender_type"],
            sender_name=row["sender_name"],
            assignment_id=row["assignment_id"],
            machine_id=row["machine_id"],
            content=row["content"],
            mentions=json.loads(row["mentions_json"] or "[]"),
            created_at=row["created_at"],
        )

    async def append_chat_message(
        self,
        *,
        team_id: str,
        sender_type: str,
        sender_name: str,
        content: str,
        mentions: list[str] | None = None,
        assignment_id: str | None = None,
        machine_id: str | None = None,
    ) -> ChatMessage:
        now = time.time()
        async with self.conn.execute(
            "SELECT COALESCE(MAX(team_seq), 0) + 1 AS next_seq FROM chat_messages WHERE team_id = ?",
            (team_id,),
        ) as cur:
            row = await cur.fetchone()
            next_seq = int(row["next_seq"]) if row else 1
        cur = await self.conn.execute(
            """
            INSERT INTO chat_messages
                (team_id, team_seq, sender_type, sender_name, assignment_id,
                 machine_id, content, mentions_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                team_id,
                next_seq,
                sender_type,
                sender_name,
                assignment_id,
                machine_id,
                content,
                json.dumps(mentions or []),
                now,
            ),
        )
        await self.conn.commit()
        seq_id = cur.lastrowid
        async with self.conn.execute(
            "SELECT * FROM chat_messages WHERE seq = ?", (seq_id,)
        ) as cur2:
            saved = await cur2.fetchone()
        assert saved is not None
        return self._row_to_chat(saved)

    async def list_chat_messages(
        self,
        team_id: str,
        *,
        after_team_seq: int = 0,
        limit: int = 200,
    ) -> list[ChatMessage]:
        async with self.conn.execute(
            """
            SELECT * FROM chat_messages
            WHERE team_id = ? AND team_seq > ?
            ORDER BY team_seq ASC
            LIMIT ?
            """,
            (team_id, after_team_seq, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_chat(r) for r in rows]

    # ------------------------------------------------------------------
    # Agent Events (bash calls, tool results, lifecycle)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_event(row: aiosqlite.Row) -> AgentEvent:
        return AgentEvent(
            id=row["id"],
            team_id=row["team_id"],
            assignment_id=row["assignment_id"],
            machine_id=row["machine_id"],
            turn_id=row["turn_id"],
            event_type=row["event_type"],
            payload=json.loads(row["payload_json"] or "{}"),
            created_at=row["created_at"],
        )

    async def insert_agent_event(
        self,
        *,
        machine_id: str,
        event_type: str,
        payload: dict[str, Any],
        team_id: str | None = None,
        assignment_id: str | None = None,
        turn_id: str | None = None,
    ) -> AgentEvent:
        now = time.time()
        cur = await self.conn.execute(
            """
            INSERT INTO agent_events
                (team_id, assignment_id, machine_id, turn_id, event_type, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                team_id,
                assignment_id,
                machine_id,
                turn_id,
                event_type,
                json.dumps(payload, default=str),
                now,
            ),
        )
        await self.conn.commit()
        eid = cur.lastrowid
        async with self.conn.execute(
            "SELECT * FROM agent_events WHERE id = ?", (eid,)
        ) as cur2:
            row = await cur2.fetchone()
        assert row is not None
        return self._row_to_event(row)

    async def list_agent_events(
        self,
        *,
        team_id: str | None = None,
        machine_id: str | None = None,
        limit: int = 150,
    ) -> list[AgentEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if team_id:
            clauses.append("team_id = ?")
            params.append(team_id)
        if machine_id:
            clauses.append("machine_id = ?")
            params.append(machine_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        async with self.conn.execute(
            f"SELECT * FROM agent_events {where} ORDER BY id DESC LIMIT ?",
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_event(r) for r in reversed(rows)]

    # ------------------------------------------------------------------
    # LLM Proxy Audit Logs
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_llm_call(row: aiosqlite.Row) -> LLMCallLog:
        raw_resp = row["response_raw_json"]
        parsed_resp: dict[str, Any] | str | None = None
        if raw_resp:
            try:
                parsed_resp = json.loads(raw_resp)
            except json.JSONDecodeError:
                parsed_resp = raw_resp
        return LLMCallLog(
            id=row["id"],
            team_id=row["team_id"],
            assignment_id=row["assignment_id"],
            machine_id=row["machine_id"],
            personality_id=row["personality_id"],
            callsign=row["callsign"],
            turn_id=row["turn_id"],
            step_index=row["step_index"],
            model=row["model"],
            format_mode=row["format_mode"],
            request_messages=json.loads(row["request_messages_json"] or "[]"),
            upstream_payload=json.loads(row["upstream_payload_json"] or "{}"),
            response_raw=parsed_resp,
            thinking_text=row["thinking_text"],
            assistant_text=row["assistant_text"],
            tool_calls=json.loads(row["tool_calls_json"] or "[]"),
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            cache_tokens=row["cache_tokens"],
            prompt_ms=row["prompt_ms"],
            predicted_ms=row["predicted_ms"],
            ttft_ms=row["ttft_ms"],
            duration_ms=row["duration_ms"],
            status_code=row["status_code"],
            error=row["error"],
            created_at=row["created_at"],
        )

    async def insert_llm_call(
        self,
        *,
        team_id: str | None = None,
        assignment_id: str | None = None,
        machine_id: str | None = None,
        personality_id: str | None = None,
        callsign: str | None = None,
        turn_id: str | None = None,
        step_index: int = 0,
        model: str = "",
        format_mode: str = "standard",
        request_messages: list[dict[str, Any]] | None = None,
        upstream_payload: dict[str, Any] | None = None,
        response_raw: dict[str, Any] | str | None = None,
        thinking_text: str = "",
        assistant_text: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cache_tokens: int | None = None,
        prompt_ms: float | None = None,
        predicted_ms: float | None = None,
        ttft_ms: float | None = None,
        duration_ms: float = 0.0,
        status_code: int | None = None,
        error: str | None = None,
    ) -> LLMCallLog:
        now = time.time()
        resp_str = (
            json.dumps(response_raw, default=str)
            if isinstance(response_raw, (dict, list))
            else response_raw
        )
        cur = await self.conn.execute(
            """
            INSERT INTO llm_calls (
                team_id, assignment_id, machine_id, personality_id, callsign,
                turn_id, step_index, model, format_mode,
                request_messages_json, upstream_payload_json, response_raw_json,
                thinking_text, assistant_text, tool_calls_json,
                prompt_tokens, completion_tokens, cache_tokens,
                prompt_ms, predicted_ms, ttft_ms, duration_ms,
                status_code, error, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                team_id,
                assignment_id,
                machine_id,
                personality_id,
                callsign,
                turn_id,
                step_index,
                model,
                format_mode,
                json.dumps(request_messages or [], default=str),
                json.dumps(upstream_payload or {}, default=str),
                resp_str,
                thinking_text,
                assistant_text,
                json.dumps(tool_calls or [], default=str),
                prompt_tokens,
                completion_tokens,
                cache_tokens,
                prompt_ms,
                predicted_ms,
                ttft_ms,
                duration_ms,
                status_code,
                error,
                now,
            ),
        )
        await self.conn.commit()
        cid = cur.lastrowid
        async with self.conn.execute(
            "SELECT * FROM llm_calls WHERE id = ?", (cid,)
        ) as cur2:
            row = await cur2.fetchone()
        assert row is not None
        return self._row_to_llm_call(row)

    async def list_llm_calls(
        self,
        *,
        team_id: str | None = None,
        machine_id: str | None = None,
        limit: int = 100,
    ) -> list[LLMCallLog]:
        clauses: list[str] = []
        params: list[Any] = []
        if team_id:
            clauses.append("team_id = ?")
            params.append(team_id)
        if machine_id:
            clauses.append("machine_id = ?")
            params.append(machine_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        async with self.conn.execute(
            f"SELECT * FROM llm_calls {where} ORDER BY id DESC LIMIT ?", params
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_llm_call(r) for r in rows]

    async def get_llm_call(self, call_id: int) -> LLMCallLog | None:
        async with self.conn.execute(
            "SELECT * FROM llm_calls WHERE id = ?", (call_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_llm_call(row) if row else None

    async def export_team_transcript_markdown(self, team_id: str) -> str:
        team = await self.get_team(team_id)
        if not team:
            raise ValueError(f"Team {team_id} not found")
        members = await self.list_team_assignments(team_id, active_only=False)
        chats = await self.list_chat_messages(team_id, limit=2000)
        events = await self.list_agent_events(team_id=team_id, limit=2000)
        calls = list(reversed(await self.list_llm_calls(team_id=team_id, limit=500)))

        lines: list[str] = [
            f"# Swarm Transcript: {team.name}",
            f"- **Team ID**: `{team.id}`",
            f"- **Status**: `{team.status}` ({team.mode})",
            f"- **Mission / Goal**: {team.goal or '(none)'}",
            "",
            "## Roster",
        ]
        for m in members:
            lines.append(
                f"- **@{m.callsign}** — {m.personality_name} ({m.personality_role}) on `{m.machine_label or m.machine_hostname}` [{m.status}]"
            )
        lines.append("")
        lines.append("## Team Chat Channel (`<swarm>`)")
        for msg in chats:
            lines.append(f"- `[#{msg.team_seq}]` **{msg.sender_name}** ({msg.sender_type}): {msg.content}")
        lines.append("")
        lines.append("## Agent Tool & Shell Activity")
        for ev in events:
            lines.append(
                f"- `{ev.event_type}` (machine `{ev.machine_id}`, turn `{ev.turn_id}`): `{json.dumps(ev.payload, default=str)[:500]}`"
            )
        lines.append("")
        lines.append("## LLM Calls & Thinking Traces")
        for c in calls:
            cache_str = (
                f", cache={c.cache_tokens}/{c.prompt_tokens}"
                if c.cache_tokens is not None and c.prompt_tokens
                else ""
            )
            lines.append(
                f"### Call #{c.id} — @{c.callsign or c.machine_id} (turn `{c.turn_id}`, step {c.step_index}, {c.duration_ms:.0f}ms{cache_str})"
            )
            if c.thinking_text:
                lines.append(f"**Thinking**:\n```\n{c.thinking_text}\n```")
            if c.assistant_text:
                lines.append(f"**Assistant**: {c.assistant_text}")
            if c.tool_calls:
                lines.append(f"**Tool Calls**: `{json.dumps(c.tool_calls, default=str)}`")
            if c.error:
                lines.append(f"**Error**: `{c.error}`")
            lines.append("")
        return "\n".join(lines)
