"""Canonical Team File Store (`/<team-slug>/<path>`) backed by SQLite metadata and Hub disk."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.models import Artifact, Character, Team, TeamAssignment
from swarm_harness.org_graph import descendant_team_ids, team_slug

MAX_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_INLINE_TEXT_CHARS = 16_000

_SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,120}$")
_EXTRA_MIME: dict[str, str] = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".py": "text/x-python",
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".ts": "text/typescript",
    ".tsx": "text/typescript",
    ".jsx": "text/javascript",
    ".css": "text/css",
    ".html": "text/html",
    ".htm": "text/html",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".yaml": "text/yaml",
    ".yml": "text/yaml",
    ".toml": "application/toml",
    ".sh": "text/x-shellscript",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".log": "text/plain",
}


def validate_rel_path(raw: str) -> str:
    """Normalize and strictly validate a relative artifact path inside a team."""
    clean = raw.strip().lstrip("/")
    if not clean:
        raise ValueError("Artifact path is required")
    if "\\" in clean:
        raise ValueError("Artifact path must use forward slashes '/' only")
    if clean.endswith("/"):
        raise ValueError("Artifact path must name a file, not a directory")
    parts = clean.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Invalid path segment in '{raw}'")
    normalized = "/".join(parts)
    if not _SAFE_PATH_RE.fullmatch(normalized):
        raise ValueError(
            f"Invalid artifact path '{raw}': use letters, digits, '.', '_', '-', and '/' "
            "(1–121 chars, starting with a letter or digit)"
        )
    return normalized


def guess_content_type(rel_path: str, explicit: str = "") -> str:
    if explicit and explicit.strip():
        return explicit.strip().split(";", 1)[0]
    ext = Path(rel_path).suffix.lower()
    if ext in _EXTRA_MIME:
        return _EXTRA_MIME[ext]
    guessed, _ = mimetypes.guess_type(rel_path)
    return guessed or "application/octet-stream"


def fmt_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def is_sandboxed_mime(content_type: str) -> bool:
    ct = content_type.lower().split(";", 1)[0].strip()
    return ct in ("text/html", "application/xhtml+xml", "image/svg+xml")


class ArtifactStore:
    """Manages team-scoped artifact files on disk + metadata in SQLite."""

    def __init__(self, db: Database, root_dir: str | Path, event_bus: EventBus) -> None:
        self.db = db
        self.root_dir = Path(root_dir)
        self.event_bus = event_bus

    def _row_to_artifact(self, row: Any, slug: str) -> Artifact:
        canon = f"/{slug}/{row['path']}"
        return Artifact(
            id=row["id"],
            team_id=row["team_id"],
            team_slug=slug,
            path=row["path"],
            canonical_path=canon,
            url=f"/artifacts{canon}",
            content_type=row["content_type"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            revision=row["revision"],
            description=row["description"],
            uploaded_by_character_id=row["uploaded_by_character_id"],
            uploaded_by_callsign=row["uploaded_by_callsign"],
            storage_relpath=row["storage_relpath"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def find_team_by_slug(self, slug: str) -> Team | None:
        wanted = slug.strip().lstrip("/#").lower()
        if not wanted:
            return None
        teams = await self.db.list_teams()
        # Prefer active/non-dissolved match if two historical teams shared a slug
        non_dissolved = [
            t
            for t in teams
            if t.status != "dissolved"
            and wanted in (team_slug(t), t.mm_channel_name.lower(), t.id.lower())
        ]
        if non_dissolved:
            return non_dissolved[0]
        for t in teams:
            if wanted in (team_slug(t), t.mm_channel_name.lower(), t.id.lower()):
                return t
        return None

    async def resolve_for_caller(
        self,
        caller_char: Character,
        caller_asg: TeamAssignment,
        raw_path: str,
        *,
        allow_empty_rel: bool = False,
    ) -> tuple[Team, str]:
        """Resolve relative or canonical `/<team-slug>/<path>` and enforce Org Graph ACL."""
        own_team = await self.db.get_team(caller_asg.team_id)
        if not own_team:
            raise LookupError("Your assigned team was not found")

        raw = (raw_path or "").strip()
        if not raw:
            if allow_empty_rel:
                return own_team, ""
            raise ValueError("Artifact path is required")

        if raw.startswith("/"):
            stripped = raw.lstrip("/")
            if not stripped:
                if allow_empty_rel:
                    return own_team, ""
                raise ValueError("Artifact path is required")
            parts = stripped.split("/", 1)
            target_slug = parts[0].strip().lower()
            rest = parts[1].strip() if len(parts) > 1 else ""
            target_team = await self.find_team_by_slug(target_slug)
            if not target_team:
                raise LookupError(f"No team found for '/{target_slug}'")

            if target_team.id != own_team.id:
                if "swarm_manage" not in caller_char.roles:
                    raise PermissionError(
                        f"Access denied to '/{target_slug}': you can only access your own team's "
                        f"files ('/{team_slug(own_team)}/...')."
                    )
                allowed_ids = await descendant_team_ids(
                    self.db, caller_char.id, include_own=True, include_dissolved=True
                )
                if target_team.id not in allowed_ids:
                    raise PermissionError(
                        f"Access denied to '/{target_slug}': that team is not in your managed org subtree."
                    )

            if not rest:
                if allow_empty_rel:
                    return target_team, ""
                raise ValueError(
                    f"Specify a file path inside '/{team_slug(target_team)}/', "
                    f"e.g. '/{team_slug(target_team)}/app.py'"
                )
            return target_team, validate_rel_path(rest)

        # Relative path -> caller's own team
        if allow_empty_rel and raw.endswith("/"):
            prefix = raw.strip("/")
            return own_team, validate_rel_path(prefix) if prefix else ""
        return own_team, validate_rel_path(raw)

    async def list_artifacts(self, team: Team, prefix: str = "") -> list[Artifact]:
        slug = team_slug(team)
        async with self.db.conn.execute(
            "SELECT * FROM artifacts WHERE team_id = ? ORDER BY path ASC", (team.id,)
        ) as cur:
            rows = await cur.fetchall()
        items = [self._row_to_artifact(r, slug) for r in rows]
        if prefix:
            norm = prefix.strip("/")
            items = [a for a in items if a.path == norm or a.path.startswith(norm + "/")]
        return items

    async def put_artifact(
        self,
        team: Team,
        rel_path: str,
        data: bytes,
        *,
        description: str = "",
        content_type: str = "",
        uploaded_by_character_id: str | None = None,
        uploaded_by_callsign: str = "",
    ) -> Artifact:
        norm_path = validate_rel_path(rel_path)
        if len(data) > MAX_ARTIFACT_BYTES:
            raise ValueError(
                f"Artifact exceeds maximum size of {fmt_size(MAX_ARTIFACT_BYTES)} "
                f"(got {fmt_size(len(data))})"
            )
        ctype = guess_content_type(norm_path, content_type)
        digest = hashlib.sha256(data).hexdigest()
        now = time.time()
        desc = description.strip()[:500]

        async with self.db.conn.execute(
            "SELECT * FROM artifacts WHERE team_id = ? AND path = ?",
            (team.id, norm_path),
        ) as cur:
            existing = await cur.fetchone()

        if existing:
            art_id = existing["id"]
            revision = int(existing["revision"]) + 1
            rel_storage = existing["storage_relpath"]
        else:
            art_id = f"art_{uuid.uuid4().hex[:12]}"
            revision = 1
            rel_storage = f"{team.id}/{art_id}"

        disk_path = self.root_dir / rel_storage
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".art_", dir=str(disk_path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_name, disk_path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        if existing:
            await self.db.conn.execute(
                """
                UPDATE artifacts
                SET content_type = ?, size_bytes = ?, sha256 = ?, revision = ?,
                    description = ?, uploaded_by_character_id = ?,
                    uploaded_by_callsign = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    ctype,
                    len(data),
                    digest,
                    revision,
                    desc or existing["description"],
                    uploaded_by_character_id,
                    uploaded_by_callsign,
                    now,
                    art_id,
                ),
            )
        else:
            await self.db.conn.execute(
                """
                INSERT INTO artifacts
                    (id, team_id, path, content_type, size_bytes, sha256, revision,
                     description, uploaded_by_character_id, uploaded_by_callsign,
                     storage_relpath, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    art_id,
                    team.id,
                    norm_path,
                    ctype,
                    len(data),
                    digest,
                    revision,
                    desc,
                    uploaded_by_character_id,
                    uploaded_by_callsign,
                    rel_storage,
                    now,
                    now,
                ),
            )
        await self.db.conn.commit()

        async with self.db.conn.execute(
            "SELECT * FROM artifacts WHERE id = ?", (art_id,)
        ) as cur:
            saved = await cur.fetchone()
        assert saved is not None
        art = self._row_to_artifact(saved, team_slug(team))
        self.event_bus.publish(
            "artifact_updated",
            {
                "team_id": team.id,
                "artifact_id": art.id,
                "canonical_path": art.canonical_path,
                "revision": art.revision,
                "size_bytes": art.size_bytes,
                "uploaded_by_callsign": art.uploaded_by_callsign,
            },
        )
        return art

    async def get_artifact(self, team: Team, rel_path: str) -> tuple[Artifact, bytes]:
        norm_path = validate_rel_path(rel_path)
        async with self.db.conn.execute(
            "SELECT * FROM artifacts WHERE team_id = ? AND path = ?",
            (team.id, norm_path),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            raise LookupError(f"Artifact '/{team_slug(team)}/{norm_path}' not found")
        art = self._row_to_artifact(row, team_slug(team))
        disk_path = self.root_dir / row["storage_relpath"]
        if not disk_path.exists():
            raise LookupError(f"Artifact file missing on disk for '{art.canonical_path}'")
        return art, disk_path.read_bytes()

    async def delete_artifact(self, team: Team, rel_path: str) -> bool:
        norm_path = validate_rel_path(rel_path)
        async with self.db.conn.execute(
            "SELECT id, storage_relpath FROM artifacts WHERE team_id = ? AND path = ?",
            (team.id, norm_path),
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return False
        await self.db.conn.execute("DELETE FROM artifacts WHERE id = ?", (row["id"],))
        await self.db.conn.commit()
        disk_path = self.root_dir / row["storage_relpath"]
        if disk_path.exists():
            disk_path.unlink(missing_ok=True)
        self.event_bus.publish(
            "artifact_deleted",
            {"team_id": team.id, "path": norm_path, "canonical_path": f"/{team_slug(team)}/{norm_path}"},
        )
        return True

    def delete_team_artifacts(self, team_id: str) -> None:
        """Remove all disk files for a deleted team (SQLite rows cascade-delete with teams)."""
        team_dir = self.root_dir / team_id
        if team_dir.exists():
            shutil.rmtree(team_dir, ignore_errors=True)
