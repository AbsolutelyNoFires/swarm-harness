"""Putting characters on machines and letting them go, for operators and coordinators alike."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.mattermost import MattermostError
from swarm_harness.mm_provision import MattermostProvisioner
from swarm_harness.models import (
    Character,
    CharacterArchive,
    Team,
    TeamAssignment,
    TeamAssignmentCreate,
)
from swarm_harness.phonebook import PhoneBook
from swarm_harness.team_chat import TeamChat

if TYPE_CHECKING:
    from swarm_harness.hub_manager import HubManager


class Staffing:
    def __init__(
        self,
        db: Database,
        phonebook: PhoneBook,
        mm: MattermostProvisioner,
        chat: TeamChat,
        hub: HubManager,
        event_bus: EventBus,
    ) -> None:
        self.db = db
        self.phonebook = phonebook
        self.mm = mm
        self.chat = chat
        self.hub = hub
        self.event_bus = event_bus
        # Two people picking the same free machine must not both get it
        self._lock = asyncio.Lock()

    async def retire_bot(self, char: Character) -> str | None:
        """Disable a departing character's bot; a Mattermost outage must not block that."""
        try:
            await self.mm.disable(char)
        except MattermostError as exc:
            return f"@{char.mm_username} is still enabled in Mattermost. The Hub will keep trying. ({exc})"
        finally:
            self.mm.bridge.refresh()
        return None

    async def assign(self, team: Team, data: TeamAssignmentCreate) -> TeamAssignment:
        """Bind a character, or a fresh clone of it, to a machine as a team member.

        Raises LookupError, ValueError or MattermostError, leaving nothing half-made.
        """
        async with self._lock:
            await self._check_can_bind(data)
            clone: Character | None = None
            try:
                if data.clone:
                    clone = await self.phonebook.clone(
                        data.character_id, name=data.clone_name, note=data.local_note
                    )
                character_id = clone.id if clone else data.character_id
                # A solo character is only reachable over Mattermost, if that is set up
                if team.mm_channel_id or (team.config.solo and await self.mm.admin_token()):
                    await self.chat.add_member(team, character_id)
                if data.report_channel_id and data.report_channel_id != team.mm_channel_id:
                    await self.chat.add_user_to_channel(data.report_channel_id, character_id)
                return await self.hub.assign_machine_to_team(
                    team_id=team.id,
                    machine_id=data.machine_id,
                    character_id=character_id,
                    callsign=data.callsign,
                    local_note=data.local_note,
                    reports_to_character_id=data.reports_to_character_id,
                    report_channel_id=data.report_channel_id,
                )
            except (LookupError, ValueError, MattermostError):
                if clone and (clone := await self.db.get_character(clone.id)):
                    await self.retire_bot(clone)
                    await self.phonebook.delete(clone.id)
                raise

    async def _check_can_bind(self, data: TeamAssignmentCreate) -> None:
        """Refuse early, before a clone or a Mattermost account is made for nothing."""
        machine = await self.db.get_machine(data.machine_id)
        if not machine:
            raise LookupError(f"Machine {data.machine_id} not found")
        if machine.lifecycle != "persistent":
            raise ValueError(f"{machine.label} is a temporary machine, made for one member only")
        if asg := await self.db.get_active_assignment_for_machine(data.machine_id):
            raise ValueError(
                f"{machine.label or machine.hostname} is already assigned to team {asg.team_id}"
            )
        char = await self.db.get_character(data.character_id)
        if char and char.active_machine_id and not data.clone:
            raise ValueError(
                f"{char.name} is already bound to {char.active_machine_label}; "
                "clone the card to run it on another machine"
            )

    async def unassign(
        self, assignment_id: str, *, collect_activity: bool = False
    ) -> TeamAssignment | None:
        """Free the machine. A character bound on its own takes its one-member team along."""
        asg = await self.hub.unassign_member(
            assignment_id, collect_activity=collect_activity
        )
        if asg:
            team = await self.db.get_team(asg.team_id)
            if team and team.config.solo:
                await self.hub.dissolve_team(team.id)
        return asg

    async def dissolve_team(
        self, team_id: str, reason: str = "Team dissolved"
    ) -> tuple[list[TeamAssignment], list[str]]:
        """Dissolve a team, archiving any clone members and disabling their Mattermost bots."""
        released = await self.hub.dissolve_team(team_id)
        warnings: list[str] = []
        for asg in released:
            char = await self.db.get_character(asg.character_id)
            if not char or not char.is_clone or char.status != "active":
                continue
            archive = await self.db.archive_character(char.id, reason=reason)
            if warning := await self.retire_bot(char):
                warnings.append(warning)
            self.event_bus.publish(
                "character_archived",
                {"id": char.id, "name": char.name, "team_id": archive.team_id},
            )
        return released, warnings

    async def part_ways(
        self, char: Character, reason: str = ""
    ) -> tuple[CharacterArchive | None, str | None]:
        """Take a character off its machine. A clone is then archived and its bot disabled.

        Returns the archive (None for a character that isn't a clone, which simply goes
        back to the Phone Book with its memories) and a warning, if any.
        """
        if char.active_assignment_id:
            await self.unassign(char.active_assignment_id, collect_activity=char.is_clone)
        if not char.is_clone:
            return None, None
        archive = await self.db.archive_character(char.id, reason=reason)
        warning = await self.retire_bot(char)
        self.event_bus.publish(
            "character_archived", {"id": char.id, "name": char.name, "team_id": archive.team_id}
        )
        return archive, warning
