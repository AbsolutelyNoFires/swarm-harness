"""Async SQLite WAL persistence layer for Swarm Harness Hub."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
import uuid
import zlib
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
    Character,
    CharacterArchive,
    CharacterCreate,
    CharacterFields,
    CharacterUpdate,
    RoleDefinition,
    RoleUpdate,
    Skill,
    Team,
    TeamAssignment,
    TeamConfig,
    TeamCreate,
    TeamUpdate,
    TempMachine,
)
from swarm_harness.naming import generate_clone_name, mm_handle
from swarm_harness.roles import BUILTIN_ROLES, ROLE_ORDER, dynamic_facts_for_role

# Bump whenever _SCHEMA_SQL changes shape. A database from another version is refused
# with a clear message (unless _MIGRATIONS covers it) instead of failing later.
SCHEMA_VERSION = 8

# version -> statements that bring a database from version-1 up to it. New tables and
# indexes need no entry: _SCHEMA_SQL creates whatever is missing.
_MIGRATIONS: dict[int, tuple[str, ...]] = {
    3: (),
    4: (
        "ALTER TABLE teams ADD COLUMN mm_channel_id TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE teams ADD COLUMN mm_channel_name TEXT NOT NULL DEFAULT ''",
    ),
    5: ("ALTER TABLE teams ADD COLUMN created_by_character_id TEXT",),
    6: ("DROP TABLE IF EXISTS machine_reservations",),  # never used; now temp_machines
    7: (),
    8: (
        "ALTER TABLE team_assignments ADD COLUMN reports_to_character_id TEXT",
        "ALTER TABLE team_assignments ADD COLUMN report_channel_id TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE temp_machines ADD COLUMN reports_to_character_id TEXT",
        "ALTER TABLE temp_machines ADD COLUMN report_channel_id TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE channels ADD COLUMN members_json TEXT NOT NULL DEFAULT '[]'",
    ),
}

# How much bash/thinking/tool history is frozen into an archived clone
ARCHIVE_EVENT_LIMIT = 200

_JSON_FIELDS = {
    "skills": "skills_json",
    "roles": "roles_json",
    "tags": "tags_json",
    "card_raw_json": "card_raw_json",
}


def _character_columns(fields: CharacterFields) -> dict[str, Any]:
    """Map editable character fields onto their SQLite columns."""
    cols: dict[str, Any] = {}
    for name in CharacterFields.model_fields:
        value = getattr(fields, name)
        if name == "skills":
            value = [s.model_dump() for s in value]
        if name in _JSON_FIELDS:
            cols[_JSON_FIELDS[name]] = json.dumps(value)
        elif isinstance(value, bool):
            cols[name] = int(value)
        else:
            cols[name] = value.strip() if isinstance(value, str) else value
    return cols


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _pack(value: Any) -> bytes:
    """Prompts repeat themselves a lot, so this makes the history several times smaller."""
    return zlib.compress(json.dumps(value, default=str).encode())


def _unpack(stored: bytes | str | None) -> Any:
    if not stored:
        return None
    if isinstance(stored, bytes):
        return json.loads(zlib.decompress(stored))
    try:
        return json.loads(stored)  # saved before version 7
    except json.JSONDecodeError:
        return stored


def generate_token(prefix: str = "sh") -> str:
    return f"{prefix}_{secrets.token_urlsafe(24)}"


def _new_id(prefix: str = "") -> str:
    short = uuid.uuid4().hex[:12]
    return f"{prefix}_{short}" if prefix else short


_STARTER_CHARACTERS: list[dict[str, Any]] = [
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
        "roles": ["team_artifacts"],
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
        "roles": ["team_artifacts"],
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
        "roles": ["team_artifacts"],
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
        "roles": ["team_artifacts"],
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
        "roles": ["team_artifacts"],
    },
]


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS config (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    role_title TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL DEFAULT '',
    skills_json TEXT NOT NULL DEFAULT '[]',
    roles_json TEXT NOT NULL DEFAULT '[]',
    default_temperature REAL,
    default_max_tokens INTEGER,
    tags_json TEXT NOT NULL DEFAULT '[]',
    avatar_path TEXT,
    card_description TEXT NOT NULL DEFAULT '',
    card_personality TEXT NOT NULL DEFAULT '',
    card_scenario TEXT NOT NULL DEFAULT '',
    card_first_mes TEXT NOT NULL DEFAULT '',
    card_mes_example TEXT NOT NULL DEFAULT '',
    card_system_prompt TEXT NOT NULL DEFAULT '',
    card_post_history_instructions TEXT NOT NULL DEFAULT '',
    card_creator_notes TEXT NOT NULL DEFAULT '',
    card_raw_json TEXT NOT NULL DEFAULT '{}',
    mm_username TEXT NOT NULL DEFAULT '',
    mm_user_id TEXT NOT NULL DEFAULT '',
    mm_bot_token TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    chattiness REAL NOT NULL DEFAULT 0.5,
    energy REAL NOT NULL DEFAULT 50.0,
    energy_regen_per_min REAL NOT NULL DEFAULT 12.0,
    energy_threshold REAL NOT NULL DEFAULT 60.0,
    reply_cooldown_seconds REAL NOT NULL DEFAULT 45.0,
    last_spoke_at REAL,
    is_clone INTEGER NOT NULL DEFAULT 0,
    parent_character_id TEXT REFERENCES characters(id) ON DELETE SET NULL,
    clone_note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    archived_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_characters_parent ON characters(parent_character_id);

CREATE TABLE IF NOT EXISTS character_archives (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    parent_character_id TEXT,
    callsign TEXT NOT NULL DEFAULT '',
    machine_id TEXT,
    team_id TEXT,
    reason TEXT NOT NULL DEFAULT '',
    memories_snapshot_json TEXT NOT NULL DEFAULT '[]',
    recent_events_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_archives_character ON character_archives(character_id);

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
    lifecycle TEXT NOT NULL DEFAULT 'persistent',
    proxmox_vmid INTEGER,
    semaphore_task_id TEXT,
    pending_destroy INTEGER NOT NULL DEFAULT 0,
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
    updated_at REAL NOT NULL,
    mm_channel_id TEXT NOT NULL DEFAULT '',
    mm_channel_name TEXT NOT NULL DEFAULT '',
    created_by_character_id TEXT
);

CREATE TABLE IF NOT EXISTS team_assignments (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    machine_id TEXT NOT NULL REFERENCES machines(id) ON DELETE CASCADE,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE RESTRICT,
    callsign TEXT NOT NULL,
    local_note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    agent_state TEXT NOT NULL DEFAULT 'idle',
    last_chat_seq INTEGER NOT NULL DEFAULT 0,
    reports_to_character_id TEXT,
    report_channel_id TEXT NOT NULL DEFAULT '',
    assigned_at REAL NOT NULL,
    unassigned_at REAL
);
CREATE INDEX IF NOT EXISTS idx_assignments_team ON team_assignments(team_id, status);
CREATE INDEX IF NOT EXISTS idx_assignments_machine ON team_assignments(machine_id, status);
-- Machine-bound characters are strictly 1:1 with a machine; fork a clone to scale out
CREATE UNIQUE INDEX IF NOT EXISTS idx_assignments_one_per_machine
    ON team_assignments(machine_id) WHERE status = 'active';
CREATE UNIQUE INDEX IF NOT EXISTS idx_assignments_one_per_character
    ON team_assignments(character_id) WHERE status = 'active';

-- No foreign keys: a container must stay on record until it is destroyed, even if its
-- character, team or machine entry is deleted first.
CREATE TABLE IF NOT EXISTS temp_machines (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    vmid INTEGER NOT NULL,
    hostname TEXT NOT NULL,
    status TEXT NOT NULL,
    character_id TEXT NOT NULL,
    character_name TEXT NOT NULL,
    team_id TEXT NOT NULL,
    note TEXT NOT NULL,
    requested_by TEXT,
    reports_to_character_id TEXT,
    report_channel_id TEXT NOT NULL DEFAULT '',
    machine_id TEXT,
    connected INTEGER NOT NULL,
    spawn_task_id INTEGER,
    destroy_task_id INTEGER,
    attempts INTEGER NOT NULL,
    retry_at REAL NOT NULL,
    error TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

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

-- Bots of departed characters that Mattermost hasn't confirmed as disabled yet
CREATE TABLE IF NOT EXISTS retiring_bots (
    mm_user_id TEXT PRIMARY KEY,
    base_url TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT,
    assignment_id TEXT,
    machine_id TEXT,
    character_id TEXT,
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
-- Mattermost mirror. messages.seq is the local arrival order: read positions use it
-- rather than server timestamps, so a post that arrives late still counts as unread.
CREATE TABLE IF NOT EXISTS channels (
    mm_channel_id TEXT PRIMARY KEY,
    mm_team_id TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    channel_type TEXT NOT NULL DEFAULT 'O',
    header TEXT NOT NULL DEFAULT '',
    members_json TEXT NOT NULL DEFAULT '[]',
    catchup_cursor_ms INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS character_channels (
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    mm_channel_id TEXT NOT NULL REFERENCES channels(mm_channel_id) ON DELETE CASCADE,
    unread_from_ms INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (character_id, mm_channel_id)
);
CREATE INDEX IF NOT EXISTS idx_character_channels_channel ON character_channels(mm_channel_id);

CREATE TABLE IF NOT EXISTS strands (
    strand_id TEXT PRIMARY KEY,
    mm_channel_id TEXT NOT NULL REFERENCES channels(mm_channel_id) ON DELETE CASCADE,
    root_post_id TEXT,
    strand_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    last_activity_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_strands_channel ON strands(mm_channel_id);

CREATE TABLE IF NOT EXISTS messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    mm_post_id TEXT NOT NULL UNIQUE,
    strand_id TEXT NOT NULL REFERENCES strands(strand_id) ON DELETE CASCADE,
    mm_channel_id TEXT NOT NULL,
    root_post_id TEXT,
    user_id TEXT NOT NULL,
    username TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    is_bot INTEGER NOT NULL DEFAULT 0,
    character_id TEXT,
    content TEXT NOT NULL,
    mentions_json TEXT NOT NULL DEFAULT '[]',
    create_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_strand ON messages(strand_id, seq);
CREATE INDEX IF NOT EXISTS idx_messages_channel ON messages(mm_channel_id, seq);

CREATE TABLE IF NOT EXISTS character_strand_state (
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    strand_id TEXT NOT NULL REFERENCES strands(strand_id) ON DELETE CASCADE,
    last_seen_seq INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    PRIMARY KEY (character_id, strand_id)
);

CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(id DESC);
CREATE INDEX IF NOT EXISTS idx_llm_calls_team ON llm_calls(team_id, id DESC);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL DEFAULT 1,
    description TEXT NOT NULL DEFAULT '',
    uploaded_by_character_id TEXT,
    uploaded_by_callsign TEXT NOT NULL DEFAULT '',
    storage_relpath TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(team_id, path)
);
CREATE INDEX IF NOT EXISTS idx_artifacts_team ON artifacts(team_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS roles (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    is_builtin INTEGER NOT NULL DEFAULT 1,
    applies_to_all INTEGER NOT NULL DEFAULT 0,
    instructions TEXT NOT NULL DEFAULT '',
    tool_instructions_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);
"""


class Database:
    """Async SQLite WAL database for Swarm Harness Hub."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        try:
            await self._open()
        except BaseException:
            await self.close()  # its worker thread would keep the process alive
            raise

    async def _open(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.execute("PRAGMA busy_timeout=5000;")
        await self._check_schema_version()
        await self._conn.executescript(_SCHEMA_SQL)
        await self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        # Mark previously online machines offline on clean Hub boot until Spokes reconnect
        await self._conn.execute(
            "UPDATE machines SET status = 'offline' WHERE status IN ('online', 'busy')"
        )
        await self._conn.execute(
            "UPDATE team_assignments SET agent_state = 'offline' WHERE status = 'active'"
        )
        await self._conn.commit()
        await self._seed_defaults()

    async def _check_schema_version(self) -> None:
        async with self.conn.execute("PRAGMA user_version") as cur:
            version = (await cur.fetchone())[0]
        async with self.conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'config'"
        ) as cur:
            is_existing = (await cur.fetchone())[0] > 0
        steps = range(version + 1, SCHEMA_VERSION + 1)
        if is_existing and version < SCHEMA_VERSION and all(v in _MIGRATIONS for v in steps):
            for step in steps:
                for statement in _MIGRATIONS[step]:
                    await self._run_migration_statement(statement)
            return
        if is_existing and version != SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.db_path} uses schema version {version}, but this Hub needs "
                f"version {SCHEMA_VERSION} and has no migration for it. Move the file "
                "aside to start with a fresh database."
            )

    async def _run_migration_statement(self, statement: str) -> None:
        m = re.match(
            r"^\s*ALTER\s+TABLE\s+(\w+)\s+ADD\s+COLUMN\s+(\w+)\b",
            statement,
            re.IGNORECASE,
        )
        if m:
            table, col = m.group(1), m.group(2)
            async with self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ) as cur:
                if not await cur.fetchone():
                    return  # _SCHEMA_SQL will create the table with this column
            async with self.conn.execute(f"PRAGMA table_info({table})") as cur:
                cols = {row["name"] for row in await cur.fetchall()}
            if col in cols:
                return
        await self.conn.execute(statement)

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
        # Seed starter characters only on a fresh DB
        async with self.conn.execute("SELECT COUNT(*) AS cnt FROM characters") as cur:
            row = await cur.fetchone()
            if row and row["cnt"] == 0:
                for item in _STARTER_CHARACTERS:
                    # Work personas: keep them out of idle chat unless the operator opts in
                    await self.create_character(
                        CharacterCreate.model_validate({**item, "enabled": False})
                    )

        # Seed a default pool enrollment token if none exist
        async with self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM enrollment_tokens"
        ) as cur:
            row = await cur.fetchone()
            if row and row["cnt"] == 0:
                await self.create_enrollment_token(label="Default Pool Token")

        # Seed built-in roles (idempotent; preserves operator edits)
        now = time.time()
        for role_id in ROLE_ORDER:
            spec = BUILTIN_ROLES[role_id]
            await self.conn.execute(
                """
                INSERT OR IGNORE INTO roles
                    (id, display_name, description, is_builtin, applies_to_all,
                     instructions, tool_instructions_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec["id"],
                    spec["display_name"],
                    spec["description"],
                    int(spec["is_builtin"]),
                    int(spec["applies_to_all"]),
                    spec["instructions"],
                    json.dumps(spec["tool_instructions"]),
                    now,
                ),
            )
        await self.conn.commit()

    # ------------------------------------------------------------------
    # Roles Registry (Roles -> Tools -> Instructions)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_role(row: aiosqlite.Row, cfg: HubConfig | None = None) -> RoleDefinition:
        rid = row["id"]
        builtin = BUILTIN_ROLES.get(rid) or {}
        stored_ti = json.loads(row["tool_instructions_json"] or "{}")
        # Fill any newly added built-in tools with their default text while keeping saved edits
        merged_ti = {**(builtin.get("tool_instructions") or {}), **stored_ti}
        return RoleDefinition(
            id=rid,
            display_name=row["display_name"],
            description=row["description"],
            is_builtin=bool(row["is_builtin"]),
            applies_to_all=bool(row["applies_to_all"]),
            tools=list(builtin.get("tools") or list(merged_ti.keys())),
            instructions=row["instructions"],
            tool_instructions=merged_ti,
            dynamic_facts=dynamic_facts_for_role(rid, cfg) if cfg else [],
            updated_at=row["updated_at"],
        )

    async def list_roles(self, cfg: HubConfig | None = None) -> list[RoleDefinition]:
        async with self.conn.execute("SELECT * FROM roles") as cur:
            rows = await cur.fetchall()
        order = {rid: idx for idx, rid in enumerate(ROLE_ORDER)}
        items = [self._row_to_role(r, cfg) for r in rows]
        items.sort(key=lambda r: (order.get(r.id, 999), r.id))
        return items

    async def get_role(
        self, role_id: str, cfg: HubConfig | None = None
    ) -> RoleDefinition | None:
        async with self.conn.execute(
            "SELECT * FROM roles WHERE id = ?", (role_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_role(row, cfg) if row else None

    async def update_role(
        self, role_id: str, data: RoleUpdate, cfg: HubConfig | None = None
    ) -> RoleDefinition | None:
        existing = await self.get_role(role_id, cfg)
        if not existing:
            return None
        display_name = (
            existing.display_name if data.display_name is None else data.display_name.strip()
        )
        description = (
            existing.description if data.description is None else data.description.strip()
        )
        instructions = (
            existing.instructions if data.instructions is None else data.instructions.strip()
        )
        tool_instructions = dict(existing.tool_instructions)
        if data.tool_instructions is not None:
            for k, v in data.tool_instructions.items():
                if k in existing.tools or not existing.is_builtin:
                    tool_instructions[str(k)] = str(v).strip()
        now = time.time()
        await self.conn.execute(
            """
            UPDATE roles
            SET display_name = ?, description = ?, instructions = ?,
                tool_instructions_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                display_name,
                description,
                instructions,
                json.dumps(tool_instructions),
                now,
                role_id,
            ),
        )
        await self.conn.commit()
        return await self.get_role(role_id, cfg)

    async def reset_role(
        self, role_id: str, cfg: HubConfig | None = None
    ) -> RoleDefinition | None:
        spec = BUILTIN_ROLES.get(role_id)
        if not spec:
            return None
        now = time.time()
        await self.conn.execute(
            """
            UPDATE roles
            SET display_name = ?, description = ?, instructions = ?,
                tool_instructions_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                spec["display_name"],
                spec["description"],
                spec["instructions"],
                json.dumps(spec["tool_instructions"]),
                now,
                role_id,
            ),
        )
        await self.conn.commit()
        return await self.get_role(role_id, cfg)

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

    async def get_server_token(self, name: str, base_url: str) -> str:
        """A saved credential, but only for the server it was saved for.

        Repointing the Hub at another URL must not hand that server our credential.
        """
        async with self.conn.execute(
            "SELECT value_json FROM config WHERE key = ?", (name,)
        ) as cur:
            row = await cur.fetchone()
        saved = json.loads(row["value_json"]) if row else {}
        return saved.get("token", "") if saved.get("base_url") == base_url else ""

    async def set_server_token(self, name: str, token: str, base_url: str) -> None:
        """Save a credential for one server; an empty token removes it."""
        if token:
            await self.conn.execute(
                """
                INSERT INTO config (key, value_json, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (name, json.dumps({"token": token, "base_url": base_url}), time.time()),
            )
        else:
            await self.conn.execute("DELETE FROM config WHERE key = ?", (name,))
        await self.conn.commit()

    async def get_mm_admin_token(self, base_url: str) -> str:
        return await self.get_server_token("mm_admin_token", base_url)

    async def set_mm_admin_token(self, token: str, base_url: str) -> None:
        await self.set_server_token("mm_admin_token", token, base_url)

    # ------------------------------------------------------------------
    # Characters
    # ------------------------------------------------------------------

    _CHARACTER_SELECT = """
        SELECT
            c.*,
            ta.id AS active_assignment_id,
            ta.machine_id AS active_machine_id,
            ta.team_id AS active_team_id,
            ta.callsign AS active_callsign,
            COALESCE(NULLIF(m.label, ''), m.hostname) AS active_machine_label,
            t.name AS active_team_name
        FROM characters c
        LEFT JOIN team_assignments ta
            ON ta.character_id = c.id AND ta.status = 'active'
        LEFT JOIN machines m ON m.id = ta.machine_id
        LEFT JOIN teams t ON t.id = ta.team_id
    """

    @staticmethod
    def _row_to_character(row: aiosqlite.Row) -> Character:
        data = dict(row)
        for field, column in _JSON_FIELDS.items():
            data[field] = json.loads(data.pop(column))
        return Character.model_validate(data)

    async def list_characters(
        self, *, status: str | None = "active", is_clone: bool | None = None
    ) -> list[Character]:
        """List characters; pass status=None to include archived clones."""
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("c.status = ?")
            params.append(status)
        if is_clone is not None:
            clauses.append("c.is_clone = ?")
            params.append(int(is_clone))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self.conn.execute(
            f"{self._CHARACTER_SELECT} {where} ORDER BY c.name COLLATE NOCASE ASC",
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_character(r) for r in rows]

    async def get_character(self, character_id: str) -> Character | None:
        async with self.conn.execute(
            f"{self._CHARACTER_SELECT} WHERE c.id = ?", (character_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_character(row) if row else None

    async def _insert_character(self, columns: dict[str, Any]) -> None:
        names = ", ".join(columns)
        marks = ", ".join("?" for _ in columns)
        await self.conn.execute(
            f"INSERT INTO characters ({names}) VALUES ({marks})", tuple(columns.values())
        )

    async def create_character(self, data: CharacterCreate) -> Character:
        now = time.time()
        cid = _new_id("char")
        await self._insert_character(
            {"id": cid, **_character_columns(data), "created_at": now, "updated_at": now}
        )
        await self.conn.commit()
        res = await self.get_character(cid)
        assert res is not None
        return res

    async def update_character(
        self, character_id: str, data: CharacterUpdate
    ) -> Character | None:
        existing = await self.get_character(character_id)
        if not existing:
            return None
        if existing.status == "archived":
            raise ValueError("Archived clones are read-only")
        merged = {n: getattr(existing, n) for n in CharacterFields.model_fields}
        for name in data.model_fields_set:
            value = getattr(data, name)
            if value is not None or name in ("default_temperature", "default_max_tokens"):
                merged[name] = value
        columns = _character_columns(CharacterCreate.model_validate(merged))
        columns["updated_at"] = time.time()
        await self.conn.execute(
            f"UPDATE characters SET {', '.join(f'{c} = ?' for c in columns)} WHERE id = ?",
            (*columns.values(), character_id),
        )
        await self.conn.commit()
        return await self.get_character(character_id)

    async def set_character_avatar(
        self, character_id: str, avatar_path: str | None
    ) -> None:
        await self.conn.execute(
            "UPDATE characters SET avatar_path = ?, updated_at = ? WHERE id = ?",
            (avatar_path, time.time(), character_id),
        )
        await self.conn.commit()

    async def clone_character(
        self,
        parent_id: str,
        *,
        name: str = "",
        theme: str = "",
        note: str = "",
    ) -> Character:
        """Fork an independent character with a snapshot of the parent's memories.

        Prompt, card, skills, roles and sliders are copied. Mattermost identity, bot
        token and channel memberships never are: the clone gets its own handle and is
        provisioned separately.
        """
        parent = await self.get_character(parent_id)
        if not parent:
            raise LookupError(f"Character {parent_id} not found")
        if parent.status == "archived":
            raise ValueError("Archived clones cannot be cloned")

        everyone = await self.list_characters(status=None)
        clean_name = name.strip()
        if clean_name:
            if any(c.status == "active" and c.name.lower() == clean_name.lower() for c in everyone):
                raise ValueError(f"A character named '{clean_name}' already exists")
        else:
            clean_name = generate_clone_name({c.name for c in everyone}, theme=theme)
        handle = mm_handle(clean_name, {c.mm_username for c in everyone})

        copied = {n: getattr(parent, n) for n in CharacterFields.model_fields}
        copied.update(
            name=clean_name,
            display_name=clean_name,
            mm_username=handle,
            mm_user_id="",
            mm_bot_token="",
            energy=CharacterFields.model_fields["energy"].default,
        )
        now = time.time()
        cid = _new_id("char")
        await self._insert_character(
            {
                "id": cid,
                **_character_columns(CharacterCreate.model_validate(copied)),
                "is_clone": 1,
                "parent_character_id": parent.id,
                "clone_note": note.strip(),
                "created_at": now,
                "updated_at": now,
            }
        )
        await self.conn.execute(
            """
            INSERT INTO memories
                (id, scope, owner_id, key, value, updated_by_machine_id, created_at, updated_at)
            SELECT 'mem_' || lower(hex(randomblob(6))), scope, ?, key, value,
                   updated_by_machine_id, created_at, updated_at
            FROM memories WHERE scope = 'character' AND owner_id = ?
            """,
            (cid, parent.id),
        )
        await self.conn.commit()
        res = await self.get_character(cid)
        assert res is not None
        return res

    async def archive_character(
        self, character_id: str, *, reason: str = ""
    ) -> CharacterArchive:
        """Freeze a clone's memories and recent activity, making it read-only."""
        char = await self.get_character(character_id)
        if not char:
            raise LookupError(f"Character {character_id} not found")
        if not char.is_clone:
            raise ValueError("Only clones can be archived; unassign the character instead")
        if char.status == "archived":
            raise ValueError("Clone is already archived")
        if char.active_assignment_id:
            raise ValueError("Unassign the clone from its machine before archiving it")

        async with self.conn.execute(
            """
            SELECT * FROM team_assignments WHERE character_id = ?
            ORDER BY assigned_at DESC LIMIT 1
            """,
            (character_id,),
        ) as cur:
            last = await cur.fetchone()
        async with self.conn.execute(
            """
            SELECT * FROM agent_events
            WHERE assignment_id IN (SELECT id FROM team_assignments WHERE character_id = ?)
            ORDER BY id DESC LIMIT ?
            """,
            (character_id, ARCHIVE_EVENT_LIMIT),
        ) as cur:
            events = [self._row_to_event(r) for r in reversed(await cur.fetchall())]
        memories = await self.list_memories("character", character_id)

        now = time.time()
        await self.conn.execute(
            """
            INSERT INTO character_archives
                (id, character_id, parent_character_id, callsign, machine_id, team_id,
                 reason, memories_snapshot_json, recent_events_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _new_id("arc"),
                character_id,
                char.parent_character_id,
                last["callsign"] if last else "",
                last["machine_id"] if last else None,
                last["team_id"] if last else None,
                reason.strip(),
                json.dumps([m.model_dump() for m in memories]),
                json.dumps([e.model_dump() for e in events]),
                now,
            ),
        )
        # The clone can never act again, so don't keep a usable credential around
        await self.conn.execute(
            """
            UPDATE characters
            SET status = 'archived', archived_at = ?, updated_at = ?, enabled = 0, mm_bot_token = ''
            WHERE id = ?
            """,
            (now, now, character_id),
        )
        await self.conn.commit()
        archive = await self.get_character_archive(character_id)
        assert archive is not None
        return archive

    async def get_character_archive(self, character_id: str) -> CharacterArchive | None:
        async with self.conn.execute(
            "SELECT * FROM character_archives WHERE character_id = ?", (character_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_archive(row) if row else None

    async def list_team_archives(self, team_id: str) -> list[CharacterArchive]:
        async with self.conn.execute(
            "SELECT * FROM character_archives WHERE team_id = ? ORDER BY created_at DESC",
            (team_id,),
        ) as cur:
            return [self._row_to_archive(r) for r in await cur.fetchall()]

    @staticmethod
    def _row_to_archive(row: aiosqlite.Row) -> CharacterArchive:
        data = dict(row)
        data["memories"] = json.loads(data.pop("memories_snapshot_json"))
        data["recent_events"] = json.loads(data.pop("recent_events_json"))
        return CharacterArchive.model_validate(data)

    async def _ensure_memory_writable(self, scope: str, owner_id: str) -> None:
        if scope != "character":
            return
        async with self.conn.execute(
            "SELECT status FROM characters WHERE id = ?", (owner_id,)
        ) as cur:
            row = await cur.fetchone()
        if row and row["status"] == "archived":
            raise ValueError("This clone is archived; its memories are read-only")

    async def delete_character(self, character_id: str) -> bool:
        char = await self.get_character(character_id)
        if not char:
            return False
        if char.active_assignment_id:
            raise ValueError("Cannot delete character while actively assigned to a team")
        # Clean up historical unassigned links so RESTRICT FK doesn't block deletion
        await self.conn.execute(
            "DELETE FROM team_assignments WHERE character_id = ? AND status != 'active'",
            (character_id,),
        )
        await self.conn.execute(
            "DELETE FROM memories WHERE scope = 'character' AND owner_id = ?",
            (character_id,),
        )
        cur = await self.conn.execute(
            "DELETE FROM characters WHERE id = ?", (character_id,)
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
        await self._ensure_memory_writable(scope, owner_id)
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
        await self._ensure_memory_writable(scope, owner_id)
        cur = await self.conn.execute(
            "DELETE FROM memories WHERE scope = ? AND owner_id = ? AND key = ?",
            (scope, owner_id, key.strip()),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def delete_memory_by_id(self, memory_id: str) -> bool:
        async with self.conn.execute(
            "SELECT scope, owner_id FROM memories WHERE id = ?", (memory_id,)
        ) as lookup:
            row = await lookup.fetchone()
        if not row:
            return False
        await self._ensure_memory_writable(row["scope"], row["owner_id"])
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
            lifecycle=row["lifecycle"],
            proxmox_vmid=row["proxmox_vmid"],
            semaphore_task_id=row["semaphore_task_id"],
            pending_destroy=bool(row["pending_destroy"]),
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

    async def set_machine_managed(self, machine_id: str, vmid: int) -> None:
        await self.conn.execute(
            "UPDATE machines SET lifecycle = 'managed_ephemeral', proxmox_vmid = ? WHERE id = ?",
            (vmid, machine_id),
        )
        await self.conn.commit()

    async def set_machine_pending_destroy(self, machine_id: str) -> None:
        await self.conn.execute(
            "UPDATE machines SET pending_destroy = 1 WHERE id = ?", (machine_id,)
        )
        await self.conn.commit()

    # Temporary machines, see temp_machines.py

    async def create_temp_machine(self, tm: TempMachine, raw_token: str) -> TempMachine:
        row = {**tm.model_dump(), "token_hash": hash_token(raw_token)}
        await self.conn.execute(
            f"INSERT INTO temp_machines ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            tuple(row.values()),
        )
        await self.conn.commit()
        return tm

    async def _temp_machines(self, where: str, *params: Any) -> list[TempMachine]:
        async with self.conn.execute(
            f"SELECT * FROM temp_machines WHERE {where} ORDER BY created_at", params
        ) as cur:
            return [TempMachine.model_validate(dict(r)) for r in await cur.fetchall()]

    async def list_temp_machines(self) -> list[TempMachine]:
        """Every one that may still exist."""
        return await self._temp_machines("status != 'destroyed'")

    async def get_temp_machine(self, temp_id: str) -> TempMachine | None:
        return next(iter(await self._temp_machines("id = ?", temp_id)), None)

    async def find_temp_machine(self, raw_token: str) -> TempMachine | None:
        found = await self._temp_machines("token_hash = ?", hash_token(raw_token.strip()))
        return next(iter(found), None)

    async def update_temp_machine(self, temp_id: str, **changes: Any) -> TempMachine:
        assert set(changes) <= set(TempMachine.model_fields)
        await self.conn.execute(
            f"UPDATE temp_machines SET {', '.join(f'{k} = ?' for k in changes)} WHERE id = ?",
            (*changes.values(), temp_id),
        )
        await self.conn.commit()
        updated = await self.get_temp_machine(temp_id)
        assert updated is not None
        return updated

    async def mark_temp_machine_connected(self, machine_id: str) -> None:
        await self.conn.execute(
            "UPDATE temp_machines SET connected = 1 WHERE machine_id = ? AND connected = 0",
            (machine_id,),
        )
        await self.conn.commit()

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
            mm_channel_id=row["mm_channel_id"],
            mm_channel_name=row["mm_channel_name"],
            created_by_character_id=row["created_by_character_id"],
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

    async def create_team(self, data: TeamCreate, *, created_by: str | None = None) -> Team:
        now = time.time()
        tid = _new_id("team")
        await self.conn.execute(
            """
            INSERT INTO teams
                (id, name, goal, mode, status, config_json, created_at, updated_at,
                 created_by_character_id)
            VALUES (?, ?, ?, ?, 'draft', ?, ?, ?, ?)
            """,
            (
                tid,
                data.name.strip(),
                data.goal.strip(),
                data.mode,
                data.config.model_dump_json(),
                now,
                now,
                created_by,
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

    async def set_team_channel(
        self, team_id: str, mm_channel_id: str, mm_channel_name: str
    ) -> Team | None:
        await self.conn.execute(
            "UPDATE teams SET mm_channel_id = ?, mm_channel_name = ?, updated_at = ? WHERE id = ?",
            (mm_channel_id, mm_channel_name, time.time(), team_id),
        )
        await self.conn.commit()
        return await self.get_team(team_id)

    async def set_team_coordinator(self, team_id: str, character_id: str) -> None:
        await self.conn.execute(
            "UPDATE teams SET created_by_character_id = ? WHERE id = ?", (character_id, team_id)
        )
        await self.conn.commit()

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
            p.name AS character_name,
            p.role_title AS character_role,
            p.is_clone AS is_clone,
            p.mm_username AS mm_username
        FROM team_assignments ta
        JOIN machines m ON m.id = ta.machine_id
        JOIN characters p ON p.id = ta.character_id
    """

    @staticmethod
    def _row_to_assignment(row: aiosqlite.Row) -> TeamAssignment:
        return TeamAssignment(
            id=row["id"],
            team_id=row["team_id"],
            machine_id=row["machine_id"],
            character_id=row["character_id"],
            callsign=row["callsign"],
            local_note=row["local_note"],
            status=row["status"],
            agent_state=row["agent_state"],
            last_chat_seq=row["last_chat_seq"],
            reports_to_character_id=row["reports_to_character_id"],
            report_channel_id=row["report_channel_id"] or "",
            assigned_at=row["assigned_at"],
            unassigned_at=row["unassigned_at"],
            machine_hostname=row["machine_hostname"],
            machine_label=row["machine_label"],
            machine_description=row["machine_description"],
            machine_status=row["machine_status"],
            machine_tags=json.loads(row["machine_tags_json"] or "[]"),
            character_name=row["character_name"],
            character_role=row["character_role"],
            is_clone=bool(row["is_clone"]),
            mm_username=row["mm_username"] or "",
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

    async def list_active_assignments(self) -> list[TeamAssignment]:
        async with self.conn.execute(
            f"{self._ASSIGNMENT_SELECT} WHERE ta.status = 'active' ORDER BY ta.assigned_at ASC"
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_assignment(r) for r in rows]

    async def reassign_direct_reports(
        self, from_character_id: str, to_character_id: str | None
    ) -> None:
        """Transfer active direct reports and pending spawns when a sub-manager departs."""
        await self.conn.execute(
            """
            UPDATE team_assignments
            SET reports_to_character_id = ?
            WHERE reports_to_character_id = ? AND status = 'active'
            """,
            (to_character_id, from_character_id),
        )
        await self.conn.execute(
            """
            UPDATE temp_machines
            SET reports_to_character_id = ?
            WHERE reports_to_character_id = ? AND status IN ('pending', 'claimed')
            """,
            (to_character_id, from_character_id),
        )
        await self.conn.commit()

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

    async def get_active_assignment_for_character(
        self, character_id: str
    ) -> TeamAssignment | None:
        async with self.conn.execute(
            f"{self._ASSIGNMENT_SELECT} WHERE ta.character_id = ? AND ta.status = 'active'",
            (character_id,),
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_assignment(row) if row else None

    async def create_assignment(
        self,
        *,
        team_id: str,
        machine_id: str,
        character_id: str,
        callsign: str = "",
        local_note: str = "",
        reports_to_character_id: str | None = None,
        report_channel_id: str = "",
    ) -> TeamAssignment:
        # Ensure machine isn't already actively assigned elsewhere
        existing = await self.get_active_assignment_for_machine(machine_id)
        if existing:
            raise ValueError(
                f"Machine {machine_id} is already assigned to team {existing.team_id}"
            )
        pers = await self.get_character(character_id)
        if not pers:
            raise ValueError(f"Character {character_id} not found")
        if pers.status == "archived":
            raise ValueError(f"{pers.name} is archived and cannot be assigned")
        if pers.active_assignment_id:
            raise ValueError(
                f"{pers.name} is already bound to {pers.active_machine_label}; "
                "clone the card to run it on another machine"
            )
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
                (id, team_id, machine_id, character_id, callsign, local_note,
                 status, agent_state, last_chat_seq, reports_to_character_id,
                 report_channel_id, assigned_at)
            VALUES (?, ?, ?, ?, ?, ?, 'active', 'idle', 0, ?, ?, ?)
            """,
            (
                aid,
                team_id,
                machine_id,
                character_id,
                base_cs,
                local_note.strip(),
                reports_to_character_id,
                report_channel_id.strip(),
                now,
            ),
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

    async def update_assignment_state(self, assignment_id: str, agent_state: str) -> None:
        await self.conn.execute(
            "UPDATE team_assignments SET agent_state = ? WHERE id = ?",
            (agent_state, assignment_id),
        )
        await self.conn.commit()

    # Housekeeping, see housekeeping.py

    async def add_retiring_bot(self, mm_user_id: str, base_url: str) -> None:
        await self.conn.execute(
            "INSERT OR REPLACE INTO retiring_bots VALUES (?, ?)", (mm_user_id, base_url)
        )
        await self.conn.commit()

    async def remove_retiring_bot(self, mm_user_id: str) -> None:
        await self.conn.execute("DELETE FROM retiring_bots WHERE mm_user_id = ?", (mm_user_id,))
        await self.conn.commit()

    async def list_retiring_bots(self, base_url: str) -> list[str]:
        async with self.conn.execute(
            "SELECT mm_user_id FROM retiring_bots WHERE base_url = ?", (base_url,)
        ) as cur:
            return [r["mm_user_id"] for r in await cur.fetchall()]

    async def used_mb(self) -> float:
        """Space taken by data. The file keeps freed space and fills it again."""
        sizes = []
        for pragma in ("page_count", "freelist_count", "page_size"):
            async with self.conn.execute(f"PRAGMA {pragma}") as cur:
                sizes.append((await cur.fetchone())[0])
        return (sizes[0] - sizes[1]) * sizes[2] / 1e6

    async def prune_history(self) -> int:
        """Drop the oldest tenth of the LLM calls, and activity from the same time."""
        async with self.conn.execute(
            """
            SELECT id, created_at FROM llm_calls ORDER BY id
            LIMIT 1 OFFSET (SELECT COUNT(*) / 10 + 1 FROM llm_calls)
            """
        ) as cur:
            keep_from = await cur.fetchone()
        if keep_from is None:
            return 0
        cur = await self.conn.execute("DELETE FROM llm_calls WHERE id < ?", (keep_from["id"],))
        await self.conn.execute(
            "DELETE FROM agent_events WHERE created_at < ?", (keep_from["created_at"],)
        )
        await self.conn.commit()
        return cur.rowcount

    async def set_character_energy(
        self, character_id: str, energy: float, *, spoke_at: float | None = None
    ) -> None:
        """Lounge bookkeeping; not an edit, so updated_at stays put."""
        await self.conn.execute(
            "UPDATE characters SET energy = ?, last_spoke_at = COALESCE(?, last_spoke_at) WHERE id = ?",
            (energy, spoke_at, character_id),
        )
        await self.conn.commit()

    async def has_worked(self, assignment_id: str) -> bool:
        """Whether this assignment ever got as far as an LLM call."""
        async with self.conn.execute(
            """
            SELECT 1 FROM llm_calls WHERE assignment_id = ?1
            UNION ALL  -- its calls may have been pruned
            SELECT 1 FROM team_assignments WHERE id = ?1 AND assigned_at <
                (SELECT created_at FROM llm_calls WHERE id > 1 ORDER BY id LIMIT 1)
                AND NOT EXISTS (SELECT 1 FROM llm_calls WHERE id = 1)
            LIMIT 1
            """,
            (assignment_id,),
        ) as cur:
            return await cur.fetchone() is not None

    async def mark_chat_seen(self, assignment_id: str, team_seq: int) -> None:
        await self.conn.execute(
            "UPDATE team_assignments SET last_chat_seq = MAX(last_chat_seq, ?) WHERE id = ?",
            (team_seq, assignment_id),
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
        newest: bool = False,
    ) -> list[ChatMessage]:
        """Oldest first. `newest` picks which end `limit` keeps."""
        async with self.conn.execute(
            f"""
            SELECT * FROM chat_messages
            WHERE team_id = ? AND team_seq > ?
            ORDER BY team_seq {"DESC" if newest else "ASC"}
            LIMIT ?
            """,
            (team_id, after_team_seq, limit),
        ) as cur:
            chats = [self._row_to_chat(r) for r in await cur.fetchall()]
        return chats[::-1] if newest else chats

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
        return LLMCallLog(
            id=row["id"],
            team_id=row["team_id"],
            assignment_id=row["assignment_id"],
            machine_id=row["machine_id"],
            character_id=row["character_id"],
            callsign=row["callsign"],
            turn_id=row["turn_id"],
            step_index=row["step_index"],
            model=row["model"],
            format_mode=row["format_mode"],
            request_messages=_unpack(row["request_messages_json"]) or [],
            upstream_payload=_unpack(row["upstream_payload_json"]) or {},
            response_raw=_unpack(row["response_raw_json"]),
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
        character_id: str | None = None,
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
        cur = await self.conn.execute(
            """
            INSERT INTO llm_calls (
                team_id, assignment_id, machine_id, character_id, callsign,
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
                character_id,
                callsign,
                turn_id,
                step_index,
                model,
                format_mode,
                _pack(request_messages or []),
                _pack(upstream_payload or {}),
                None if response_raw is None else _pack(response_raw),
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
                f"- **@{m.callsign}** — {m.character_name} ({m.character_role}) on `{m.machine_label or m.machine_hostname}` [{m.status}]"
            )
        lines.append("")
        lines.append("## Team Chat Channel (`<swarm>`)")
        for msg in chats:
            lines.append(f"- `[#{msg.team_seq}]` **{msg.sender_name}** ({msg.sender_type}): {msg.content}")
        if team.mm_channel_id:
            lines += ["", f"## Mattermost Channel (`#{team.mm_channel_name}`)"]
            async with self.conn.execute(
                "SELECT username, content FROM messages WHERE mm_channel_id = ?"
                " ORDER BY create_at_ms LIMIT 2000",
                (team.mm_channel_id,),
            ) as cur:
                lines += [f"- **@{r['username']}**: {r['content']}" for r in await cur.fetchall()]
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
