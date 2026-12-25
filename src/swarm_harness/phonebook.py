"""Phone Book operations that span the database and avatar files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from swarm_harness.cards import (
    CardParseError,
    parse_character_card_json,
    parse_character_card_png,
    save_avatar,
)
from swarm_harness.db import Database
from swarm_harness.models import Character, CharacterCreate

BUNDLE_FORMAT = "swarm-harness-character-v1"
MAX_IMPORT_BYTES = 20 * 1024 * 1024
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Identity on this Hub's Mattermost server; meaningless or unsafe anywhere else
_NOT_EXPORTED = {"mm_username", "mm_user_id", "mm_bot_token"}


class PhoneBook:
    def __init__(self, db: Database, avatar_dir: str | Path) -> None:
        self.db = db
        self.avatar_dir = Path(avatar_dir)

    def _avatar_file(self, char: Character) -> Path | None:
        if not char.avatar_path:
            return None
        path = self.avatar_dir / Path(char.avatar_path).name
        return path if path.is_file() else None

    async def set_avatar(self, character_id: str, png: bytes) -> None:
        filename = save_avatar(character_id, png, self.avatar_dir)
        await self.db.set_character_avatar(character_id, filename)

    async def clone(
        self, parent_id: str, *, name: str = "", theme: str = "", note: str = ""
    ) -> Character:
        parent = await self.db.get_character(parent_id)
        clone = await self.db.clone_character(parent_id, name=name, theme=theme, note=note)
        source = self._avatar_file(parent) if parent else None
        if source:
            filename = f"{clone.id}.png"
            shutil.copyfile(source, self.avatar_dir / filename)
            await self.db.set_character_avatar(clone.id, filename)
        return await self.db.get_character(clone.id) or clone

    async def delete(self, character_id: str) -> bool:
        char = await self.db.get_character(character_id)
        deleted = await self.db.delete_character(character_id)
        if deleted and char and (avatar := self._avatar_file(char)):
            avatar.unlink(missing_ok=True)
        return deleted

    async def export_bundle(self, char: Character) -> dict[str, Any]:
        """Full backup of a character, including its memories."""
        fields = set(CharacterCreate.model_fields) - _NOT_EXPORTED
        memories = await self.db.list_memories("character", char.id)
        return {
            "format": BUNDLE_FORMAT,
            "character": char.model_dump(include=fields),
            "memories": [{"key": m.key, "value": m.value} for m in memories],
        }

    async def import_card(self, raw: bytes) -> tuple[Character, list[str]]:
        """Import a SillyTavern PNG/JSON card or a Hub bundle.

        Returns the new character and any roles the file asked for. Roles are never
        granted by the import itself: a card from elsewhere must not be able to give
        itself management powers, so the operator confirms them separately.
        """
        if len(raw) > MAX_IMPORT_BYTES:
            raise CardParseError("Card file is larger than 20 MB")
        avatar: bytes | None = None
        memories: list[Any] = []
        if raw.startswith(_PNG_MAGIC):
            card, avatar = parse_character_card_png(raw)
        else:
            try:
                parsed = json.loads(raw.decode("utf-8-sig"))
            except ValueError as exc:
                raise CardParseError(f"Not a PNG or JSON character card: {exc}") from exc
            if isinstance(parsed, dict) and parsed.get("format") == BUNDLE_FORMAT:
                try:
                    card = CharacterCreate.model_validate(parsed.get("character"))
                except ValidationError as exc:
                    raise CardParseError(f"Invalid character bundle: {exc}") from exc
                memories = parsed.get("memories") or []
            else:
                card = parse_character_card_json(parsed)

        requested_roles = list(card.roles)
        card = card.model_copy(
            update={"roles": [], **{name: "" for name in _NOT_EXPORTED}}
        )
        char = await self.db.create_character(card)
        if avatar:
            await self.set_avatar(char.id, avatar)
        for mem in memories:
            if isinstance(mem, dict) and str(mem.get("key") or "").strip():
                await self.db.upsert_memory(
                    "character", char.id, str(mem["key"]), str(mem.get("value", ""))
                )
        return await self.db.get_character(char.id) or char, requested_roles
