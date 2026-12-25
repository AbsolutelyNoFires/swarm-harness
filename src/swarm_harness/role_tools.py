"""Extra tools for characters whose card has a role, run by the Hub on their behalf.

Spokes only pass calls along. Every call is checked here against the role the character
has right now, and a coordinator can only manage its own team and teams it set up.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from swarm_harness.artifacts import MAX_INLINE_TEXT_CHARS, ArtifactStore, fmt_size
from swarm_harness.config import HubConfig
from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.mattermost import MattermostError
from swarm_harness.mm_bridge import MattermostBridge
from swarm_harness.models import (
    Character,
    Machine,
    RoleDefinition,
    Team,
    TeamAssignment,
    TeamAssignmentCreate,
    TeamCreate,
)
from swarm_harness.org_graph import format_org_text
from swarm_harness.roles import BUILTIN_ROLES, dynamic_facts_for_role
from swarm_harness.semaphore import SemaphoreError
from swarm_harness.staffing import Staffing
from swarm_harness.team_chat import channel_slug
from swarm_harness.temp_machines import TempMachines

logger = logging.getLogger(__name__)

MAX_RESULT_CHARS = 8000
MAX_TEXT_CHARS = 4000


def _tool(
    name: str, description: str, required: tuple[str, ...] = (), /, **params: Any
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": params, "required": list(required)},
        },
    }


def _text(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


_TEAM_CHANNEL = _text("A team channel you manage, such as '#project-x'. Blank for your own team.")
_REPORT_CHANNEL = _text(
    "Optional coordination channel you are in (e.g. '#xo-direct-reports') where this member "
    "should report status back to you. Leave blank for direct-message check-ins (or in-channel if you joined)."
)

ROLE_TOOLS: dict[str, list[dict[str, Any]]] = {
    "swarm_manage": [
        _tool(
            "create_team_channel",
            "Start a team with its own new Mattermost channel (the human administrator is added "
            "automatically). By default you stay OUT of sub-team chatter (join_channel=false) "
            "and monitor teams via inspect_org plus direct reports or a coordination channel.",
            ("name", "goal"),
            name=_text("Short channel name using letters, digits, and hyphens, such as 'project-x'."),
            goal=_text("The mission. Every member starts from this, so give all they need."),
            join_channel={
                "type": "boolean",
                "description": "False (default) keeps you out of sub-team worker chatter. Set True "
                "only for a coordination channel you want to participate in directly (e.g. '#xo-direct-reports').",
            },
        ),
        _tool("list_phonebook", "List the character cards you can assign or clone."),
        _tool("list_machines", "List machines, and which are free."),
        _tool(
            "inspect_org",
            "Walk your org graph: inspect your teams, nested sub-teams created by your underlings, "
            "each member's live state and reporting line, pending machines, and team artifact paths.",
            team_channel=_text(
                "Optional team channel anywhere in your org subtree (e.g. '#project-x'). "
                "Blank shows your full managed hierarchy."
            ),
        ),
        _tool(
            "assign_card",
            "Put a character on a free machine as a team member reporting to you. It starts work right away.",
            ("card_name", "machine_id"),
            card_name=_text("A name from list_phonebook."),
            machine_id=_text("A free machine from list_machines."),
            team_channel=_TEAM_CHANNEL,
            clone={
                "type": "boolean",
                "description": "True (default) adds a copy with its own memories. False moves the "
                "character itself, which can only be on one machine.",
            },
            custom_name=_text("Name for the clone. Blank for a generated one."),
            note=_text("What this member in particular should do."),
            report_channel=_REPORT_CHANNEL,
        ),
        _tool(
            "spawn_member",
            "Add a clone of a card on a new temporary machine reporting to you. Use it when no "
            "suitable machine is free. It takes a few minutes and starts work by itself; end your "
            "turn meanwhile. The machine and all files on it are destroyed when you part ways.",
            ("card_name",),
            card_name=_text("A name from list_phonebook."),
            team_channel=_TEAM_CHANNEL,
            custom_name=_text("Name for the clone. Blank for a generated one."),
            note=_text("What this member in particular should do."),
            report_channel=_REPORT_CHANNEL,
        ),
        _tool(
            "part_ways",
            "Release a direct team member once its work is finished and deliverables are secured, "
            "freeing its machine. A clone is archived for good, and you inherit any open sub-teams "
            "or direct reports it leaves behind.",
            ("agent_callsign",),
            agent_callsign=_text("The member's @name from inspect_org."),
            reason=_text("Why, for the archive."),
        ),
    ],
    "team_artifacts": [
        _tool(
            "artifact_list",
            "List files in your team's file store (or in a descendant team you manage via '/<team-slug>'). "
            "Returns canonical paths, sizes, revisions, and preview URLs.",
            path=_text(
                "Optional relative prefix (e.g. 'src/') or canonical '/<team-slug>' for a managed sub-team. "
                "Blank lists all files in your team."
            ),
        ),
        _tool(
            "artifact_put",
            "Save or overwrite a file in the team file store (/<team-slug>/<path>). "
            "Prefer file_path to upload directly from local disk using zero LLM tokens; "
            "use content only for short inline text.",
            ("path",),
            path=_text("Destination path, e.g. 'app.py', 'reports/today.md', or '/<sub-team>/file.txt'."),
            file_path=_text("Local file path on your machine to upload straight from disk (recommended)."),
            content=_text("Inline UTF-8 text content (only if file_path is omitted)."),
            description=_text("Short description of this file."),
        ),
        _tool(
            "artifact_get",
            "Fetch a file from your team store or from a managed sub-team (/<sub-team-slug>/<path>). "
            "Pass file_path to save directly to local disk (zero LLM tokens), or omit file_path to "
            "read short UTF-8 text inline (up to 16,000 chars).",
            ("path",),
            path=_text("Relative path in your team or canonical '/<team-slug>/<path>'."),
            file_path=_text("Optional local destination path on your machine to save directly to disk."),
        ),
        _tool(
            "artifact_delete",
            "Delete a file from your team's file store (or a managed sub-team).",
            ("path",),
            path=_text("Relative path or canonical '/<team-slug>/<path>' to delete."),
        ),
    ],
}


def tools_for(
    char: Character,
    cfg: HubConfig,
    roles_map: dict[str, RoleDefinition] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for role in char.roles:
        rdef = roles_map.get(role) if roles_map else None
        overrides = rdef.tool_instructions if rdef else {}
        for tool in ROLE_TOOLS.get(role, []):
            tname = tool["function"]["name"]
            if not cfg.can_spawn and tname == "spawn_member":
                continue
            custom_desc = overrides.get(tname)
            if custom_desc:
                tool = {
                    **tool,
                    "function": {**tool["function"], "description": custom_desc},
                }
            out.append(tool)
    return out


def role_instructions(
    char: Character,
    cfg: HubConfig,
    roles_map: dict[str, RoleDefinition] | None = None,
) -> list[str]:
    """Assemble role instructions from DB RoleDefinitions (base_agent + character's roles) + dynamic facts."""
    active_role_ids = ["base_agent", *[r for r in char.roles if r != "base_agent"]]
    lines: list[str] = []
    for rid in active_role_ids:
        rdef = roles_map.get(rid) if roles_map else None
        text = (
            rdef.instructions
            if rdef is not None
            else str((BUILTIN_ROLES.get(rid) or {}).get("instructions") or "")
        )
        facts = (
            rdef.dynamic_facts
            if rdef is not None and rdef.dynamic_facts
            else dynamic_facts_for_role(rid, cfg)
        )
        role_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        role_lines.extend(f"- {f}" if not f.startswith("-") else f for f in facts)
        if role_lines:
            title = rdef.display_name if rdef else str((BUILTIN_ROLES.get(rid) or {}).get("display_name") or rid)
            lines.append(f"#### {title} (`{rid}`)")
            lines.extend(role_lines)
    return lines


def _one_line(text: str, limit: int = 160) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else f"{line[: limit - 1]}…"


def _label(team: Team) -> str:
    return f"#{team.mm_channel_name}" if team.mm_channel_id else team.name


class RoleTools:
    def __init__(
        self,
        db: Database,
        staffing: Staffing,
        temp_machines: TempMachines,
        bridge: MattermostBridge,
        event_bus: EventBus,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.db = db
        self.staffing = staffing
        self.temp_machines = temp_machines
        self.hub = staffing.hub
        self.chat = staffing.chat
        self.bridge = bridge
        self.event_bus = event_bus
        self.artifacts = artifacts
        self._create_lock = asyncio.Lock()
        self._handlers: dict[str, Callable[..., Awaitable[str]]] = {
            "create_team_channel": self._create_team_channel,
            "list_phonebook": self._list_phonebook,
            "list_machines": self._list_machines,
            "inspect_org": self._inspect_org,
            "assign_card": self._assign_card,
            "spawn_member": self._spawn_member,
            "part_ways": self._part_ways,
            "artifact_list": self._artifact_list,
            "artifact_put": self._artifact_put,
            "artifact_get": self._artifact_get,
            "artifact_delete": self._artifact_delete,
        }

    async def run(
        self, machine_id: str, name: str, args: dict[str, Any], *, turn_id: str, hub_url: str
    ) -> dict[str, Any]:
        """Run a tool for the character on a machine. Problems come back as text for it."""
        asg = await self.db.get_active_assignment_for_machine(machine_id)
        char = await self.db.get_character(asg.character_id) if asg else None
        if not asg or not char:
            return {"ok": False, "result": "You are no longer assigned to a team"}
        try:
            await self._check_allowed(char, asg, name)
            result = await self._handlers[name](char, asg, args, hub_url)
            ok = True
        except (LookupError, ValueError, PermissionError, MattermostError, SemaphoreError) as exc:
            ok, result = False, f"{name} failed: {exc}"
        result = result[:MAX_RESULT_CHARS]
        event = await self.db.insert_agent_event(
            machine_id=machine_id,
            team_id=asg.team_id,
            assignment_id=asg.id,
            turn_id=turn_id or None,
            event_type="hub_tool",
            payload={
                "callsign": asg.callsign,
                "tool": name[:80],
                "arguments": {str(k)[:80]: str(v)[:500] for k, v in list(args.items())[:12]},
                "ok": ok,
                "result": result[:1000],
            },
        )
        self.event_bus.publish("agent_event", event.model_dump())
        return {"ok": ok, "result": result}

    async def _check_allowed(self, char: Character, asg: TeamAssignment, name: str) -> None:
        cfg = await self.db.get_config()
        if name not in {t["function"]["name"] for t in tools_for(char, cfg)}:
            raise ValueError("you don't have a role that allows this")
        team = await self.db.get_team(asg.team_id)
        if cfg.global_paused or not team or team.status != "active":
            raise ValueError("the operator has paused your work")

    # --- Which teams a coordinator may touch ---

    async def _managed_teams(self, char: Character, asg: TeamAssignment) -> list[Team]:
        return [
            t
            for t in await self.db.list_teams()
            if t.status != "dissolved"
            and not t.config.solo
            and (t.id == asg.team_id or t.created_by_character_id == char.id)
        ]

    async def _find_team(self, char: Character, asg: TeamAssignment, args: dict[str, Any]) -> Team:
        teams = await self._managed_teams(char, asg)
        wanted = _arg(args, "team_channel").lstrip("#").lower()
        if wanted:
            found = [t for t in teams if wanted in (t.mm_channel_name.lower(), t.name.lower())]
        else:
            found = [t for t in teams if t.id == asg.team_id] or teams
        if len(found) == 1:
            return found[0]
        known = ", ".join(_label(t) for t in teams) or "none yet, so use create_team_channel first"
        problem = f"you don't manage '{wanted}'" if wanted and not found else "say which team"
        raise ValueError(f"{problem}. Teams you manage: {known}")

    async def _resolve_report_channel(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any]
    ) -> tuple[str, str]:
        """Resolve an optional report_channel (that the caller belongs to) -> (mm_channel_id, label)."""
        raw = _arg(args, "report_channel")
        if not raw:
            return "", ""
        wanted = raw.lstrip("#").lower()
        channels = [
            c
            for c in await self.bridge.store.list_channels(char.id)
            if c.channel_type not in ("D", "G")
        ]
        for c in channels:
            if wanted in (c.name.lower(), c.display_name.lower()):
                return c.mm_channel_id, c.label
        for t in await self._managed_teams(char, asg):
            if t.mm_channel_id and wanted in (t.mm_channel_name.lower(), t.name.lower()):
                return t.mm_channel_id, _label(t)
        known = ", ".join(c.label for c in channels) or "none"
        raise ValueError(
            f"report_channel '{raw}' is not a channel you are in. Your channels: {known}"
        )

    # --- The tools ---

    async def _create_team_channel(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        name = _arg(args, "name", required=True)[:64]
        goal = _arg(args, "goal", required=True)
        join_channel = str(args.get("join_channel", False)).strip().lower() in (
            "true",
            "1",
            "yes",
        )
        slug = channel_slug(name)
        async with self._create_lock:
            team = next(
                (
                    t
                    for t in await self._managed_teams(char, asg)
                    if t.created_by_character_id == char.id and slug and t.mm_channel_name == slug
                ),
                None,
            )
            created = team is None
            if team is None:
                team = await self._new_team(char, name, goal, hub_url)
            if team.status == "draft":
                await self.hub.start_team(team.id, wake=False)
            if join_channel:
                await self.chat.add_member(team, char.id)
        if join_channel:
            with contextlib.suppress(MattermostError):  # so it can post there straight away
                fresh = await self.db.get_character(char.id)
                if fresh:
                    await self.bridge.sync_character(fresh.id, fresh.mm_user_id, fresh.mm_bot_token)
        verb = "Created" if created else "You already have"
        cfg = await self.db.get_config()
        if cfg.can_spawn:
            staff_hint = (
                f"Add members with spawn_member(team_channel=\"{_label(team)}\", ...) for fresh "
                f"temporary machines, or assign_card(team_channel=\"{_label(team)}\", ...) for "
                "free persistent machines."
            )
        else:
            staff_hint = f"Add members with assign_card(team_channel=\"{_label(team)}\", ...)."
        if join_channel:
            return (
                f"{verb} {_label(team)} (you and the administrator are in it). {staff_hint} "
                f"Post there with send_chat(channel=\"{_label(team)}\")."
            )
        return (
            f"{verb} {_label(team)} (administrator is in it; you stayed out of sub-team chatter). "
            f"{staff_hint} Use inspect_org() to monitor its members and files; pass "
            "report_channel=... when staffing if you want reports in a coordination channel, "
            "otherwise members check in by DM."
        )

    async def _new_team(self, char: Character, name: str, goal: str, hub_url: str) -> Team:
        team = await self.db.create_team(TeamCreate(name=name, goal=goal), created_by=char.id)
        try:
            # Only ever a new channel: an existing one may be private, or somebody else's
            return await self.chat.connect_team(team, channel=name, hub_url=hub_url, new=True)
        except (LookupError, ValueError, MattermostError) as exc:
            linked = await self.db.get_team(team.id)
            if linked and linked.mm_channel_id:
                logger.warning("Channel for %s has no Hub link: %s", name, exc)
                return linked
            await self.db.delete_team(team.id)
            raise

    async def _list_phonebook(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        lines = []
        for c in await self.db.list_characters(is_clone=False):
            about = _one_line(c.role_title or c.card_description or c.system_prompt)
            skills = ", ".join(s.name for s in c.skills)
            lines.append(
                f"- {c.name}"
                + (f": {about}" if about else "")
                + (" [COORDINATOR: can lead a team of its own]" if "swarm_manage" in c.roles else "")
                + (f" Skills: {_one_line(skills)}." if skills else "")
                + (f" (on {c.active_machine_label}, clone only)" if c.active_machine_id else "")
            )
        return "\n".join(lines) or "The Phone Book is empty."

    async def _list_machines(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        lines = []
        for m in sorted(await self.db.list_machines(), key=self._is_free, reverse=True):
            if m.id == asg.machine_id:
                state = "yours"
            elif m.current_assignment_id:
                state = f"busy with @{m.current_callsign} in {m.current_team_name}"
            else:
                state = "FREE" if self._is_free(m) else "offline"
            about = "; ".join(x for x in (m.label, m.description, m.os_info, *m.tags) if x)
            lines.append(f"- {m.id} [{state}] {_one_line(about)}".rstrip())
        cfg = await self.db.get_config()
        if cfg.can_spawn:
            used = len(await self.db.list_temp_machines())
            avail = max(0, cfg.max_temp_machines - used)
            lines.append(
                f"Temporary machines (via spawn_member): {used}/{cfg.max_temp_machines} in use, "
                f"{avail} available (fresh container per member, destroyed on part_ways)."
            )
        return "\n".join(lines) or "No machines are enrolled."

    def _is_free(self, machine: Machine) -> bool:
        return (
            not machine.current_assignment_id
            and machine.lifecycle == "persistent"
            and self.hub.is_connected(machine.id)
        )

    async def _inspect_org(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        return await format_org_text(
            self.db,
            self.bridge.store,
            self.hub.is_connected,
            char,
            asg,
            team_channel=_arg(args, "team_channel"),
        )

    async def _find_card(self, args: dict[str, Any]) -> Character:
        card = _arg(args, "card_name", required=True).lower()
        cards = await self.db.list_characters(is_clone=False)
        found = [c for c in cards if c.name.lower() == card] or [
            c for c in cards if c.effective_name.lower() == card
        ]
        if len(found) != 1:
            raise ValueError(
                f"{'several cards are' if found else 'no card is'} named '{card}'; "
                "use the exact name from list_phonebook"
            )
        return found[0]

    async def _spawn_member(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        team = await self._find_team(char, asg, args)
        card = await self._find_card(args)
        rc_id, rc_label = await self._resolve_report_channel(char, asg, args)
        _, clone = await self.temp_machines.spawn(
            team,
            card.id,
            name=_arg(args, "custom_name")[:120],
            note=_arg(args, "note"),
            requested_by=asg.id,
            reports_to_character_id=char.id,
            report_channel_id=rc_id,
            hub_url=hub_url,
        )
        via = f" and report to you in {rc_label}" if rc_label else ""
        return (
            f"A temporary machine for {clone.name} (@{clone.mm_username}) is being made. It will "
            f"join {_label(team)}{via} and start by itself in a few minutes. You'll be told if that "
            "fails, so don't wait for it in this turn."
        )

    async def _assign_card(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        team = await self._find_team(char, asg, args)
        card = await self._find_card(args)
        rc_id, rc_label = await self._resolve_report_channel(char, asg, args)
        wanted = _arg(args, "machine_id", required=True).lower()
        machines = await self.db.list_machines()
        fits = [m for m in machines if m.id.lower() == wanted] or [
            m for m in machines if wanted in (m.hostname.lower(), m.label.lower())
        ]
        if len(fits) != 1 or not self._is_free(fits[0]):
            free = ", ".join(m.id for m in machines if self._is_free(m)) or "none"
            raise ValueError(f"'{wanted}' is not a free machine. Free machines: {free}")

        clone = str(args.get("clone", True)).strip().lower() not in ("false", "0", "no")
        member = await self.staffing.assign(
            team,
            TeamAssignmentCreate(
                machine_id=fits[0].id,
                character_id=card.id,
                local_note=_arg(args, "note"),
                clone=clone,
                clone_name=_arg(args, "custom_name")[:120] if clone else "",
                reports_to_character_id=char.id,
                report_channel_id=rc_id,
            ),
        )
        handle = member.mm_username if team.mm_channel_id else member.callsign
        via = f" and will report to you in {rc_label}" if rc_label else " and will check in with you when done or blocked"
        return (
            f"{member.character_name} (@{handle or member.callsign}) joined {_label(team)} on "
            f"{fits[0].id}{via}."
        )

    async def _part_ways(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        wanted = _arg(args, "agent_callsign", required=True).lstrip("@").lower()
        members = [
            m
            for team in await self._managed_teams(char, asg)
            for m in await self.db.list_team_assignments(team.id)
        ]
        found = [m for m in members if m.mm_username.lower() == wanted] or [
            m for m in members if wanted in (m.callsign.lower(), m.character_name.lower())
        ]
        if len(found) != 1:
            problem = "several members are" if found else "nobody in your teams is"
            raise ValueError(f"{problem} called '{wanted}'; use the @name from inspect_org")
        if found[0].character_id == char.id:
            raise ValueError("you can't part ways with yourself; ask the operator")
        member = await self.db.get_character(found[0].character_id)
        if member is None:
            raise LookupError("that member is already gone")
        # Take over first, so a team is never without a coordinator who can release its members
        inherited = await self._take_over_teams(member, char)
        archive, warning = await self.staffing.part_ways(member, _arg(args, "reason"))
        fate = "Its memories are archived" if archive else "It keeps its memories in the Phone Book"
        note = f" Warning: {warning}" if warning else ""
        machine = await self.db.get_machine(found[0].machine_id)
        temporary = machine and machine.lifecycle != "persistent"
        after = "its machine is being destroyed" if temporary else f"{found[0].machine_id} is free again"
        takeover = (
            f" It was still leading {', '.join(inherited)}, which you lead now: finish that work, "
            "then part ways with those members."
            if inherited
            else ""
        )
        return f"{member.name} has left. {fate}, and {after}.{takeover}{note}"

    async def _take_over_teams(self, lead: Character, heir: Character) -> list[str]:
        """Pass on teams and direct reports a leaving coordinator leaves behind."""
        coming = {t.team_id for t in await self.db.list_temp_machines() if t.status == "pending"}
        await self.db.reassign_direct_reports(lead.id, heir.id)
        taken = []
        for team in await self.db.list_teams():
            if team.created_by_character_id != lead.id or team.status == "dissolved":
                continue
            if team.id not in coming and not await self.db.list_team_assignments(team.id):
                continue
            await self.db.set_team_coordinator(team.id, heir.id)
            await self.hub.refresh_team(team.id)  # members are told whom to report to
            taken.append(_label(team))
        return taken

    # --- team_artifacts tools ---

    def _require_artifacts(self) -> ArtifactStore:
        if self.artifacts is None:
            raise ValueError("artifact storage is not configured on this Hub")
        return self.artifacts

    async def _artifact_list(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        store = self._require_artifacts()
        team, prefix = await store.resolve_for_caller(
            char, asg, _arg(args, "path"), allow_empty_rel=True
        )
        items = await store.list_artifacts(team, prefix=prefix)
        if not items:
            scope = f"/{team.mm_channel_name or team.name}/{prefix}".rstrip("/")
            return f"No files stored in {scope}."
        lines = []
        for a in items:
            by = f", by @{a.uploaded_by_callsign}" if a.uploaded_by_callsign else ""
            desc = f" — {a.description}" if a.description else ""
            lines.append(
                f"- {a.canonical_path} ({fmt_size(a.size_bytes)}, rev {a.revision}{by}){desc}\n"
                f"  URL: {hub_url}{a.url}"
            )
        return "\n".join(lines)

    async def _artifact_put(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        store = self._require_artifacts()
        raw_path = _arg(args, "path", required=True)
        team, rel_path = await store.resolve_for_caller(char, asg, raw_path)
        content = args.get("content")
        if content is None:
            raise ValueError("provide file_path (local file) or content (text)")
        data = str(content).encode("utf-8")
        art = await store.put_artifact(
            team,
            rel_path,
            data,
            description=_arg(args, "description"),
            uploaded_by_character_id=char.id,
            uploaded_by_callsign=char.mm_username or asg.callsign,
        )
        return (
            f"Saved {art.canonical_path} ({fmt_size(art.size_bytes)}, rev {art.revision}). "
            f"URL: {hub_url}{art.url}"
        )

    async def _artifact_get(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        store = self._require_artifacts()
        raw_path = _arg(args, "path", required=True)
        team, rel_path = await store.resolve_for_caller(char, asg, raw_path)
        art, data = await store.get_artifact(team, rel_path)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return (
                f"{art.canonical_path} is binary ({art.content_type}, {fmt_size(art.size_bytes)}, "
                f"rev {art.revision}). Pass file_path='/tmp/...' to download it directly to disk."
            )
        if len(text) > MAX_INLINE_TEXT_CHARS:
            return (
                f"{art.canonical_path} is {fmt_size(art.size_bytes)} ({len(text)} chars, rev {art.revision}), "
                "which exceeds inline text display. Pass file_path='/tmp/...' to download directly to disk."
            )
        return f"=== {art.canonical_path} (rev {art.revision}, {fmt_size(art.size_bytes)}) ===\n{text}"

    async def _artifact_delete(
        self, char: Character, asg: TeamAssignment, args: dict[str, Any], hub_url: str
    ) -> str:
        store = self._require_artifacts()
        raw_path = _arg(args, "path", required=True)
        team, rel_path = await store.resolve_for_caller(char, asg, raw_path)
        deleted = await store.delete_artifact(team, rel_path)
        if not deleted:
            raise LookupError(f"Artifact '/{team.mm_channel_name or team.name}/{rel_path}' not found")
        return f"Deleted /{team.mm_channel_name or team.name}/{rel_path}."


def _arg(args: dict[str, Any], name: str, *, required: bool = False) -> str:
    value = args.get(name)
    text = "" if value is None else str(value).strip()[:MAX_TEXT_CHARS]
    if required and not text:
        raise ValueError(f"{name} is required")
    return text
