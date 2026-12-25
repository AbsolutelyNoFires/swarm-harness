"""Links teams to Mattermost channels and posts there as the characters themselves."""

from __future__ import annotations

import re

from swarm_harness.db import Database
from swarm_harness.mattermost import MattermostClient
from swarm_harness.mm_provision import MattermostProvisioner
from swarm_harness.mm_store import MessageStore
from swarm_harness.models import Character, Team, TeamAssignment

# Mattermost rejects posts over 16383 characters and headers over 1024
MAX_POST_CHARS = 16_000
MAX_HEADER_CHARS = 1024


class ChatTargetError(ValueError):
    """The agent named a channel or person that can't be used; the text tells it why."""


def channel_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:64].strip("-")


class TeamChat:
    def __init__(
        self,
        db: Database,
        client: MattermostClient,
        store: MessageStore,
        provisioner: MattermostProvisioner,
    ) -> None:
        self.db = db
        self.client = client
        self.store = store
        self.mm = provisioner

    # --- Linking teams to channels ---

    async def connect_team(
        self, team: Team, *, channel: str = "", hub_url: str, new: bool = False
    ) -> Team:
        """Give a team its channel (existing or new) and add its members.

        Safe to repeat: a team that already has a channel just gets its header link and
        members put right. With `new`, a channel that already exists is refused.
        """
        admin = await self.mm.require_admin()
        if not team.mm_channel_id:
            slug = channel_slug(channel or team.name)
            if not slug:
                raise ValueError("Give the channel a name with letters or numbers")
            if slug in (await self.db.get_config()).ignored_channels:
                raise ValueError(f"#{slug} is set to be ignored on the Config page")
            mm_team = await self.mm.default_team_id(admin)
            found = await self.client.get_channel_by_name(admin, mm_team, slug)
            if found and new:
                raise ValueError(f"#{slug} already exists in Mattermost; pick another name")
            if found:
                for other in await self.db.list_teams():
                    if other.mm_channel_id == found["id"] and other.status != "dissolved":
                        raise ValueError(f"#{slug} already belongs to {other.name}")
            else:
                found = await self.client.create_channel(
                    admin, mm_team, slug, (channel or team.name).lstrip("#")[:64]
                )
            linked = await self.db.set_team_channel(team.id, found["id"], found["name"])
            assert linked is not None
            team = linked

        link = f"{hub_url}/teams/{team.id}"
        header = str((await self.client.get_channel(admin, team.mm_channel_id)).get("header") or "")
        if link not in header:
            updated = f"{header} | [Hub workspace]({link})" if header else f"[Hub workspace]({link})"
            if len(updated) <= MAX_HEADER_CHARS:
                await self.client.update_channel_header(admin, team.mm_channel_id, updated)
        for member in await self.db.list_team_assignments(team.id):
            await self.add_member(team, member.character_id)
        return team

    async def add_member(self, team: Team, character_id: str) -> None:
        """Put a character in its team's channel, creating its bot account if needed."""
        await self.add_user_to_channel(team.mm_channel_id, character_id)

    async def add_user_to_channel(self, channel_id: str, character_id: str) -> None:
        """Put a character in a Mattermost channel, creating its bot account if needed."""
        char = await self.db.get_character(character_id)
        if char is None:
            raise LookupError(f"Character {character_id} not found")
        if not char.mm_bot_token:
            char = await self.mm.provision(character_id)
        if channel_id:
            await self.client.add_user_to_channel(
                await self.mm.require_admin(), channel_id, char.mm_user_id
            )

    # --- Posting ---

    async def send(
        self, asg: TeamAssignment, team: Team, content: str, channel: str = ""
    ) -> str:
        """Post as the assigned character. Returns where it went, e.g. `#project-x`."""
        char = await self.db.get_character(asg.character_id)
        if char is None or not char.mm_bot_token:
            raise ChatTargetError(
                "You have no Mattermost account; call send_chat without a channel"
            )
        channel_id, root_id, label = await self._resolve(char, asg, team, channel.strip())
        for start in range(0, len(content), MAX_POST_CHARS):
            await self.client.create_post(
                char.mm_bot_token, channel_id, content[start : start + MAX_POST_CHARS], root_id
            )
        return label

    async def _resolve(
        self, char: Character, asg: TeamAssignment, team: Team, target: str
    ) -> tuple[str, str | None, str]:
        """(channel id, thread root, label) for `#channel`, `#channel/thread`, or `@person`."""
        if not target and team.mm_channel_id:
            return team.mm_channel_id, None, f"#{team.mm_channel_name}"
        if target.startswith("@"):
            return await self._resolve_person(char, asg, target[1:].lower())

        channels = await self.store.list_channels(char.id)
        name, _, thread = target.lstrip("#").partition("/")
        for c in channels:
            if name and name.lower() in (c.name.lower(), c.display_name.lower()):
                root = await self.store.find_thread(c.mm_channel_id, thread) if thread else None
                if thread and not root:
                    raise ChatTargetError(f"There is no thread {thread} in {c.label}")
                return c.mm_channel_id, root, target if root else c.label
        if name and name.lower() == team.mm_channel_name:  # joined, but not synced yet
            return team.mm_channel_id, None, f"#{team.mm_channel_name}"
        known = ", ".join(c.label for c in channels if c.channel_type not in ("D", "G"))
        problem = f"You are not in '{target}'" if target else "Say where to post"
        raise ChatTargetError(
            f"{problem}. Pass channel=\"@username\" for a direct message"
            + (f", or one of: {known}" if known else "")
        )

    async def _resolve_person(
        self, char: Character, asg: TeamAssignment, username: str
    ) -> tuple[str, str | None, str]:
        for member in await self.db.list_team_assignments(asg.team_id):
            if member.callsign.lower() == username and member.mm_username:
                username = member.mm_username
        if username == char.mm_username:
            raise ChatTargetError("That is you")
        token = char.mm_bot_token
        user = await self.client.get_user_by_username(token, username)
        if not user:
            raise ChatTargetError(f"There is nobody called @{username} on Mattermost")
        dm = await self.client.create_direct_channel(token, char.mm_user_id, user["id"])
        return dm["id"], None, f"DM with @{username}"


