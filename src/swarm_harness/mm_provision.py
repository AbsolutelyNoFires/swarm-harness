"""Gives characters their own Mattermost bot accounts."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from swarm_harness.cards import load_avatar_bytes
from swarm_harness.config import EnvSettings
from swarm_harness.db import Database
from swarm_harness.mattermost import MattermostClient, MattermostError
from swarm_harness.mm_bridge import MattermostBridge
from swarm_harness.models import Character, CharacterUpdate
from swarm_harness.naming import mm_handle


class MattermostNotConfigured(MattermostError):
    """No admin token is available for the configured server."""


class MattermostProvisioner:
    def __init__(
        self,
        db: Database,
        client: MattermostClient,
        bridge: MattermostBridge,
        env: EnvSettings,
        avatar_dir: Path,
    ) -> None:
        self.db = db
        self.client = client
        self.bridge = bridge
        self.env = env
        self.avatar_dir = avatar_dir
        self._lock = asyncio.Lock()

    async def admin_token(self) -> str:
        """Point the client at the configured server and return its admin token, if any."""
        base_url = (await self.db.get_config()).mm_base_url.strip().rstrip("/")
        self.client.base_url = base_url
        saved = await self.db.get_mm_admin_token(base_url)
        if saved or base_url != self.env.mm_base_url.strip().rstrip("/"):
            return saved
        return self.env.mm_admin_token.strip()

    async def require_admin(self) -> str:
        token = await self.admin_token()
        if not token:
            raise MattermostNotConfigured("Add a Mattermost admin token on the Config page first")
        return token

    async def default_team_id(self, admin: str) -> str:
        configured = (await self.db.get_config()).mm_default_team_id.strip()
        if configured:
            return configured
        teams = await self.client.list_teams(admin)
        if len(teams) != 1:
            raise MattermostError(
                f"Choose a default Mattermost team on the Config page ({len(teams)} teams found)"
            )
        return str(teams[0]["id"])

    async def provision(self, character_id: str) -> Character:
        """Create or re-enable a character's bot. Safe to repeat after a partial failure."""
        async with self._lock:
            admin = await self.require_admin()
            char = await self.db.get_character(character_id)
            if not char:
                raise LookupError(f"Character {character_id} not found")
            if char.status == "archived":
                raise ValueError("Archived clones cannot be connected to Mattermost")
            team_id = await self.default_team_id(admin)

            if char.mm_user_id:
                await self.client.enable_bot(admin, char.mm_user_id)
            else:
                taken = {c.mm_username for c in await self.db.list_characters(status=None)}
                bot = await self.client.create_bot(
                    admin,
                    char.mm_username or mm_handle(char.name, taken),
                    display_name=char.effective_name[:64],
                    description="Swarm Harness character",
                )
                # Saved at once, so a failure further down resumes with this same bot
                char = await self._save(
                    char, mm_user_id=bot["user_id"], mm_username=bot["username"]
                )
            await self.client.add_user_to_team(admin, team_id, char.mm_user_id)
            await self.client.set_user_avatar(
                admin, char.mm_user_id, load_avatar_bytes(char, self.avatar_dir)
            )
            if not char.mm_bot_token:
                token = await self.client.create_user_access_token(
                    admin, char.mm_user_id, "swarm-harness"
                )
                char = await self._save(char, mm_bot_token=token)
        self.bridge.refresh()
        return char

    async def _save(self, char: Character, **fields: str) -> Character:
        updated = await self.db.update_character(char.id, CharacterUpdate(**fields))
        assert updated is not None
        return updated

    async def disable(self, char: Character) -> None:
        """Turn off a character's bot. The account stays, so its old posts keep their author.

        If that fails, `finish_retiring` tries again later.
        """
        if not char.mm_user_id:
            return
        base_url = (await self.db.get_config()).mm_base_url.strip().rstrip("/")
        await self.db.add_retiring_bot(char.mm_user_id, base_url)
        await self._disable(await self.require_admin(), char.mm_user_id)
        self.bridge.refresh()

    async def finish_retiring(self) -> None:
        base_url = (await self.db.get_config()).mm_base_url.strip().rstrip("/")
        for user_id in await self.db.list_retiring_bots(base_url):
            await self._disable(await self.require_admin(), user_id)

    async def _disable(self, admin: str, user_id: str) -> None:
        try:
            await self.client.disable_bot(admin, user_id)
        except MattermostError as exc:
            if exc.status_code != 404:  # otherwise it was deleted, which is fine too
                raise
        await self.db.remove_retiring_bot(user_id)

    async def check(self) -> dict[str, Any]:
        """Verify connectivity and everything provisioning needs, without creating anything."""
        result: dict[str, Any] = {"ok": False, "problems": [], "teams": [], "admin": None}
        problems: list[str] = result["problems"]
        try:
            admin = await self.require_admin()
            me = await self.client.get_me(admin)
            result["admin"] = me.get("username")
            if "system_admin" not in str(me.get("roles") or "").split():
                problems.append(f"@{me.get('username')} is not a Mattermost system admin")
            settings = await self.client.get_client_config(admin)
            for key, label in (
                ("EnableBotAccountCreation", "bot account creation"),
                ("EnableUserAccessTokens", "personal access tokens"),
            ):
                if str(settings.get(key)).lower() != "true":
                    problems.append(f"Turn on {label} in the Mattermost System Console")
            result["teams"] = [
                {"id": t["id"], "name": t.get("display_name") or t.get("name")}
                for t in await self.client.list_teams(admin)
            ]
            team_id = await self.default_team_id(admin)
            if team_id not in {t["id"] for t in result["teams"]}:
                problems.append("The default team no longer exists; choose another")
        except MattermostError as exc:
            problems.append(str(exc))
        result["ok"] = not problems
        return result
