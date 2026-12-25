"""Hub Control Plane: Spoke WebSocket registry, assignment bundles, and <swarm> chat routing."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from swarm_harness.config import HubConfig
from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.inbox import HUB_CHAT, Inbox
from swarm_harness.llm_format import resolve_format_mode
from swarm_harness.llm_proxy import GPUTurnScheduler, TurnCancelled
from swarm_harness.mattermost import MattermostError
from swarm_harness.models import ChatMessage, Machine, Team, TeamAssignment
from swarm_harness.role_tools import role_instructions, tools_for
from swarm_harness.team_chat import ChatTargetError, TeamChat

_MENTION_RE = re.compile(r"@([A-Za-z0-9][A-Za-z0-9_-]{0,40})")


# How long one "is it my turn yet?" request is held open
TURN_POLL_SECONDS = 20.0

# How long to wait for a leaving Spoke's last activity; its record is frozen after that
FAREWELL_SECONDS = 3.0


def parse_mentions(text: str) -> list[str]:
    """Extract unique @callsign mentions preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _MENTION_RE.finditer(text or ""):
        name = match.group(1)
        low = name.lower()
        if low not in seen:
            seen.add(low)
            out.append(name)
    return out


class HubManager:
    """Coordinates live Spoke WebSocket connections, team lifecycle, and wakeup routing."""

    def __init__(
        self,
        db: Database,
        scheduler: GPUTurnScheduler,
        event_bus: EventBus,
        inbox: Inbox,
        chat: TeamChat,
        model_hint: Callable[[HubConfig], str] | None = None,
    ) -> None:
        self.db = db
        self.scheduler = scheduler
        self.event_bus = event_bus
        self.inbox = inbox
        self.chat = chat
        self._model_hint = model_hint
        self._connections: dict[str, WebSocket] = {}
        self._send_locks: dict[str, asyncio.Lock] = {}
        self._farewells: dict[str, asyncio.Event] = {}

    def is_connected(self, machine_id: str) -> bool:
        return machine_id in self._connections

    def connected_machine_ids(self) -> list[str]:
        return list(self._connections.keys())

    async def send_frame(self, machine_id: str, frame: dict[str, Any]) -> bool:
        ws = self._connections.get(machine_id)
        if ws is None:
            return False
        lock = self._send_locks.setdefault(machine_id, asyncio.Lock())
        try:
            async with lock:
                await ws.send_text(json.dumps(frame, default=str))
            return True
        except Exception:
            return False

    async def broadcast_all_spokes(self, frame: dict[str, Any]) -> None:
        for mid in list(self._connections.keys()):
            await self.send_frame(mid, frame)

    async def close_all(self) -> None:
        for mid, ws in list(self._connections.items()):
            try:
                await ws.close()
            except Exception:
                pass
            self._connections.pop(mid, None)
            self._send_locks.pop(mid, None)

    # ------------------------------------------------------------------
    # Assignment Bundle Builder
    # ------------------------------------------------------------------

    @staticmethod
    def _topology(members: list[TeamAssignment], team: Team, self_id: str) -> list[dict[str, Any]]:
        return [
            {
                "assignment_id": m.id,
                "callsign": m.callsign,
                "handle": HubManager._handle(m, team),
                "character_name": m.character_name,
                "character_role": m.character_role,
                "machine_id": m.machine_id,
                "machine_hostname": m.machine_hostname,
                "machine_label": m.machine_label,
                "machine_description": m.machine_description,
                "machine_status": m.machine_status,
                "local_note": m.local_note,
                "is_self": m.id == self_id,
            }
            for m in members
        ]

    @staticmethod
    def _handle(asg: TeamAssignment, team: Team) -> str:
        """The @name that reaches a member where the team talks."""
        on_mattermost = team.mm_channel_id or team.config.solo
        return (asg.mm_username if on_mattermost else "") or asg.callsign

    async def build_assignment_bundle(
        self, assignment_id: str
    ) -> dict[str, Any] | None:
        asg = await self.db.get_assignment(assignment_id)
        if not asg:
            return None
        team = await self.db.get_team(asg.team_id)
        char = await self.db.get_character(asg.character_id)
        mach = await self.db.get_machine(asg.machine_id)
        if not team or not char or not mach:
            return None

        members = await self.db.list_team_assignments(team.id, active_only=True)
        agent_mems = await self.db.list_memories("character", char.id)
        team_mems = await self.db.list_memories("team", team.id)
        all_machines = await self.db.list_machines()
        mach_labels = {
            m.id: (m.label or m.hostname or m.id) for m in all_machines
        }
        cfg = await self.db.get_config()

        topology = self._topology(members, team, asg.id)
        mm_channels = [
            c
            for c in await self.inbox.store.list_channels(char.id)
            if c.channel_type not in ("D", "G")
        ]
        channels = [c.label for c in mm_channels]
        channel_members = {c.label: c.members for c in mm_channels if c.members}

        boss_id = asg.reports_to_character_id or (
            team.created_by_character_id if team.created_by_character_id != char.id else None
        )
        lead = await self.db.get_character(boss_id) if boss_id else None
        coordinator_in_channel = False
        if lead and team.mm_channel_id:
            team_chan_members = await self.inbox.store.members([team.mm_channel_id])
            team_chan_obj = await self.inbox.store.get_channel(team.mm_channel_id)
            coordinator_in_channel = (
                lead.id in team_chan_members
                or (
                    bool(lead.mm_username)
                    and bool(team_chan_obj)
                    and lead.mm_username in team_chan_obj.members
                )
            )
        elif lead and not team.mm_channel_id:
            coordinator_in_channel = any(m.character_id == lead.id for m in members)

        report_channel_label = ""
        if asg.report_channel_id:
            rc = await self.inbox.store.get_channel(asg.report_channel_id)
            if rc:
                report_channel_label = rc.label
            else:
                for t_all in await self.db.list_teams():
                    if t_all.mm_channel_id == asg.report_channel_id and t_all.mm_channel_name:
                        report_channel_label = f"#{t_all.mm_channel_name}"
                        break

        def _fmt_mem(m: Any) -> dict[str, Any]:
            item: dict[str, Any] = {"key": m.key, "value": m.value}
            if m.updated_by_machine_id:
                item["updated_by_machine_id"] = m.updated_by_machine_id
                item["updated_by_machine_label"] = mach_labels.get(
                    m.updated_by_machine_id, m.updated_by_machine_id
                )
            return item

        roles_map = {r.id: r for r in await self.db.list_roles(cfg)}
        base_role = roles_map.get("base_agent")

        return {
            "assignment": asg.model_dump(),
            "team": team.model_dump(),
            # Only what the Spoke prompt needs: no sliders, raw card, or Mattermost identity
            "character": {
                "id": char.id,
                "name": char.name,
                "role_title": char.role_title,
                "system_prompt": char.persona_prompt,
                "skills": [s.model_dump() for s in char.skills],
            },
            "machine": mach.model_dump(),
            "topology": topology,
            "memories": {
                "agent": [_fmt_mem(m) for m in agent_mems],
                "team": [_fmt_mem(m) for m in team_mems],
            },
            "chat": {
                "handle": self._handle(asg, team),
                "team_channel": f"#{team.mm_channel_name}" if team.mm_channel_id else "",
                "has_team_chat": not team.config.solo,
                "on_mattermost": char.has_mm_token,
                "channels": channels,
                "channel_members": channel_members,
                "coordinator": lead.mm_username if lead and lead.active_machine_id else "",
                "coordinator_in_channel": coordinator_in_channel,
                "report_channel": report_channel_label,
            },
            "base_tool_instructions": dict(base_role.tool_instructions) if base_role else {},
            "extra_tools": tools_for(char, cfg, roles_map=roles_map),
            "role_instructions": role_instructions(char, cfg, roles_map=roles_map),
            "history": await self.inbox.history(asg, team),
            "runtime_config": {
                "llm_model": cfg.llm_model,
                "llm_tool_mode": cfg.llm_tool_mode,
                "uses_native_tools": self._uses_native_tools(cfg),
                "temperature": (
                    char.default_temperature
                    if char.default_temperature is not None
                    else cfg.temperature
                ),
                "max_tokens": (
                    char.default_max_tokens
                    if char.default_max_tokens is not None
                    else cfg.max_tokens
                ),
                "context_window": cfg.context_window,
                "compaction_threshold": cfg.compaction_threshold,
                "max_steps_per_turn": (
                    team.config.max_steps_per_turn
                    if team.config.max_steps_per_turn is not None
                    else cfg.max_steps_per_turn
                ),
                "max_auto_replies_without_tool": (
                    team.config.max_auto_replies_without_tool
                    if team.config.max_auto_replies_without_tool is not None
                    else cfg.max_auto_replies_without_tool
                ),
                "auto_post_plain_reply": cfg.auto_post_plain_reply,
                "llm_timeout_seconds": cfg.llm_timeout_seconds,
                "global_paused": cfg.global_paused,
            },
        }

    def _uses_native_tools(self, cfg: HubConfig) -> bool:
        if cfg.llm_tool_mode == "native":
            return True
        if cfg.llm_tool_mode == "json_prompt":
            return False
        hint = self._model_hint(cfg) if self._model_hint else cfg.llm_model.strip()
        fmt = resolve_format_mode(cfg.llm_format_mode, hint)
        return fmt != "gemma_strict" and (cfg.llm_format_mode != "auto" or bool(hint))

    # ------------------------------------------------------------------
    # Spoke Control WebSocket Handler
    # ------------------------------------------------------------------

    async def handle_spoke_ws(
        self, ws: WebSocket, machine: Machine, client_ip: str = ""
    ) -> None:
        await ws.accept()
        # Replace any stale socket for the same machine_id
        prev = self._connections.get(machine.id)
        if prev is not None and prev is not ws:
            try:
                await prev.close()
            except Exception:
                pass
        self._connections[machine.id] = ws
        self._send_locks.setdefault(machine.id, asyncio.Lock())

        active_asg = await self.db.get_active_assignment_for_machine(machine.id)
        initial_status = "busy" if active_asg else "online"
        await self.db.set_machine_status(
            machine.id, initial_status, ip_address=client_ip or None
        )
        self.event_bus.publish(
            "machine_status",
            {
                "machine_id": machine.id,
                "hostname": machine.hostname,
                "label": machine.label,
                "status": initial_status,
            },
        )

        cfg = await self.db.get_config()
        await self.send_frame(
            machine.id,
            {
                "type": "welcome",
                "machine_id": machine.id,
                "server_time": time.time(),
                "global_paused": cfg.global_paused,
            },
        )

        # Re-hydrate active assignment if machine reconnected mid-team
        if active_asg:
            if active_asg.agent_state == "offline":
                await self.db.update_assignment_state(active_asg.id, "idle")
            bundle = await self.build_assignment_bundle(active_asg.id)
            if bundle:
                await self.send_frame(
                    machine.id, {"type": "assign", "bundle": bundle}
                )
                team = await self.db.get_team(active_asg.team_id)
                started = await self.db.has_worked(active_asg.id)
                if team and not started and (team.goal or not team.config.solo):
                    await self._wake(active_asg, "reconnect_sync")
                else:
                    await self.wake_for_unread(active_asg)

        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                await self._handle_spoke_frame(machine.id, msg)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if self._connections.get(machine.id) is ws:
                self._connections.pop(machine.id, None)
                await self.db.set_machine_status(machine.id, "offline")
                await self.scheduler.release_machine_turns(machine.id, keep_queued=True)
                asg = await self.db.get_active_assignment_for_machine(machine.id)
                if asg:
                    await self.db.update_assignment_state(asg.id, "offline")
                    self.event_bus.publish(
                        "assignment_state",
                        {
                            "team_id": asg.team_id,
                            "assignment_id": asg.id,
                            "machine_id": machine.id,
                            "callsign": asg.callsign,
                            "agent_state": "offline",
                        },
                    )
                self.event_bus.publish(
                    "machine_status",
                    {
                        "machine_id": machine.id,
                        "hostname": machine.hostname,
                        "label": machine.label,
                        "status": "offline",
                    },
                )

    async def _handle_spoke_frame(
        self, machine_id: str, msg: dict[str, Any]
    ) -> None:
        mtype = msg.get("type")
        if mtype == "heartbeat":
            active_asg = await self.db.get_active_assignment_for_machine(machine_id)
            await self.db.set_machine_status(
                machine_id,
                "busy" if active_asg else "online",
                os_info=msg.get("os_info"),
                arch=msg.get("arch"),
            )
            await self.send_frame(
                machine_id, {"type": "heartbeat_ack", "server_time": time.time()}
            )
        elif mtype == "hello":
            active_asg = await self.db.get_active_assignment_for_machine(machine_id)
            await self.db.set_machine_status(
                machine_id,
                "busy" if active_asg else "online",
                os_info=msg.get("os_info"),
                arch=msg.get("arch"),
            )
        elif mtype == "state_update":
            asg_id = msg.get("assignment_id")
            state = msg.get("agent_state") or "idle"
            if asg_id:
                await self.db.update_assignment_state(asg_id, state)
                asg = await self.db.get_assignment(asg_id)
                if asg:
                    self.event_bus.publish(
                        "assignment_state",
                        {
                            "team_id": asg.team_id,
                            "assignment_id": asg.id,
                            "machine_id": machine_id,
                            "callsign": asg.callsign,
                            "agent_state": state,
                            "detail": msg.get("detail", ""),
                        },
                    )
        elif mtype == "unassigned":  # everything it did before leaving came first
            if left := self._farewells.get(str(msg.get("assignment_id"))):
                left.set()
        elif mtype == "event":
            ev = await self.db.insert_agent_event(
                machine_id=machine_id,
                team_id=msg.get("team_id"),
                assignment_id=msg.get("assignment_id"),
                turn_id=msg.get("turn_id"),
                event_type=str(msg.get("event_type") or "info"),
                payload=msg.get("payload") if isinstance(msg.get("payload"), dict) else {},
            )
            self.event_bus.publish("agent_event", ev.model_dump())

    # ------------------------------------------------------------------
    # Turns & Wakeups
    # ------------------------------------------------------------------

    async def _wake(
        self,
        asg: TeamAssignment,
        reason: str,
        *,
        priority: str = "normal",
        note: str = "",
    ) -> bool:
        """Ask a Spoke to start a turn, if its team is running.

        "high" gets past the Spoke's limit on replies without tool use. It never moves
        anyone up the GPU queue.
        """
        team = await self.db.get_team(asg.team_id)
        if not team or team.status != "active" or (await self.db.get_config()).global_paused:
            return False
        return await self.send_frame(
            asg.machine_id,
            {
                "type": "wake",
                "assignment_id": asg.id,
                "reason": reason,
                "priority": priority,
                "note": note,
            },
        )

    async def wake_for_unread(self, asg: TeamAssignment) -> None:
        """Wake a machine-bound character if something it hasn't read calls for it."""
        if not self.is_connected(asg.machine_id):
            return
        team = await self.db.get_team(asg.team_id)
        if team and (wake := await self.inbox.wake_for(asg, team)):
            await self._wake(asg, wake[1], priority=wake[0])

    async def wake_character(self, character_id: str) -> None:
        if asg := await self.db.get_active_assignment_for_character(character_id):
            await self.wake_for_unread(asg)

    async def wake_self(self, machine_id: str, note: str = "") -> bool:
        """Wake a machine's own active assignment (e.g. from local cron/systemd)."""
        asg = await self.db.get_active_assignment_for_machine(machine_id)
        if not asg:
            return False
        return await self._wake(asg, "scheduled_wake", priority="normal", note=note.strip())

    async def begin_step(self, machine_id: str, turn_id: str, ack: Any) -> dict[str, Any]:
        """Wait for a Spoke's turn on the GPU, then hand it everything it hasn't read.

        Messages are read only once the GPU is granted, so they are current however long
        the queue was. "wait" means ask again (the turn keeps its place); "stop" means
        this character should not be working now.
        """
        asg = await self.db.get_active_assignment_for_machine(machine_id)
        if not asg:
            return {"status": "stop"}
        await self.inbox.acknowledge(asg, ack)
        team = await self.db.get_team(asg.team_id)
        cfg = await self.db.get_config()
        if not team or team.status != "active" or cfg.global_paused:
            await self.scheduler.release_turn(turn_id)
            return {"status": "stop"}
        try:
            granted = await self.scheduler.request_turn(
                turn_id=turn_id,
                machine_id=machine_id,
                team_id=team.id,
                assignment_id=asg.id,
                callsign=asg.callsign,
                timeout=TURN_POLL_SECONDS,
            )
        except TurnCancelled:
            return {"status": "wait"}
        if not granted:
            return {"status": "wait"}
        # About a fifth of the context window, at four characters per token
        budget = int(cfg.context_window * 4 * 0.2)
        return {"status": "go", "inbox": await self.inbox.take(asg, team, max_chars=budget)}

    async def send_chat(self, machine_id: str, content: str, channel: str = "") -> dict[str, Any]:
        """Post for an agent. Problems come back as text the agent can act on."""
        asg = await self.db.get_active_assignment_for_machine(machine_id)
        team = await self.db.get_team(asg.team_id) if asg else None
        if not asg or not team:
            return {"ok": False, "error": "You are no longer assigned to a team"}
        channel = channel.strip()
        if channel.lower().lstrip("#") in ("team", HUB_CHAT) and not team.mm_channel_id:
            channel = ""
        if channel or team.mm_channel_id or team.config.solo:
            try:
                return {"ok": True, "posted_to": await self.chat.send(asg, team, content, channel)}
            except (ChatTargetError, MattermostError) as exc:
                return {"ok": False, "error": str(exc)}
        await self.post_chat_message(
            team_id=team.id,
            sender_type="agent",
            sender_name=asg.callsign,
            content=content,
            assignment_id=asg.id,
            machine_id=machine_id,
        )
        return {"ok": True, "posted_to": HUB_CHAT}

    # ------------------------------------------------------------------
    # Team Lifecycle & Topology Updates
    # ------------------------------------------------------------------

    async def _broadcast_topology(self, team_id: str) -> None:
        team = await self.db.get_team(team_id)
        if not team:
            return
        members = await self.db.list_team_assignments(team_id, active_only=True)
        for member in members:
            await self.send_frame(
                member.machine_id,
                {
                    "type": "topology_update",
                    "team_id": team_id,
                    "topology": self._topology(members, team, member.id),
                },
            )

    async def refresh_team(self, team_id: str) -> None:
        """Have members rebuild their prompt, e.g. after the team moved to Mattermost."""
        for member in await self.db.list_team_assignments(team_id):
            await self.send_frame(member.machine_id, {"type": "refresh"})

    async def assign_machine_to_team(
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
        asg = await self.db.create_assignment(
            team_id=team_id,
            machine_id=machine_id,
            character_id=character_id,
            callsign=callsign,
            local_note=local_note,
            reports_to_character_id=reports_to_character_id,
            report_channel_id=report_channel_id,
        )
        if self.is_connected(machine_id):
            await self.db.set_machine_status(machine_id, "busy")
            asg.machine_status = "busy"
        self.event_bus.publish("assignment_created", asg.model_dump())

        bundle = await self.build_assignment_bundle(asg.id)
        if bundle and self.is_connected(machine_id):
            await self.send_frame(machine_id, {"type": "assign", "bundle": bundle})
        await self._broadcast_topology(team_id)

        await self._wake(asg, "assigned_to_active_team")
        return asg

    async def unassign_member(
        self, assignment_id: str, *, collect_activity: bool = False
    ) -> TeamAssignment | None:
        """Free a machine. `collect_activity` waits until its last events have arrived."""
        asg = await self.db.get_assignment(assignment_id)
        if not asg:
            return None
        updated = await self.db.unassign_member(assignment_id)
        await self.scheduler.release_machine_turns(asg.machine_id)
        if self.is_connected(asg.machine_id):
            await self.db.set_machine_status(asg.machine_id, "online")
            left = self._farewells.setdefault(assignment_id, asyncio.Event())
            try:
                sent = await self.send_frame(
                    asg.machine_id,
                    {"type": "unassign", "assignment_id": assignment_id},
                )
                if sent and collect_activity:
                    async with asyncio.timeout(FAREWELL_SECONDS):
                        await left.wait()
            except TimeoutError:
                pass  # an older Spoke, or one that just dropped off
            finally:
                self._farewells.pop(assignment_id, None)
        await self._broadcast_topology(asg.team_id)
        self.event_bus.publish(
            "assignment_removed",
            {
                "team_id": asg.team_id,
                "assignment_id": assignment_id,
                "machine_id": asg.machine_id,
            },
        )
        return updated

    async def start_team(self, team_id: str, *, wake: bool = True) -> None:
        team = await self.db.get_team(team_id)
        if not team:
            raise ValueError(f"Team {team_id} not found")
        await self.db.set_team_status(team_id, "active")

        existing_chat = await self.db.list_chat_messages(team_id, limit=1)
        if not existing_chat and not team.mm_channel_id and not team.config.solo:
            kickoff_text = (
                f"Team '{team.name}' activated. Mission: {team.goal}"
                if team.goal
                else f"Team '{team.name}' activated."
            )
            kickoff = await self.db.append_chat_message(
                team_id=team_id,
                sender_type="system",
                sender_name="hub",
                content=kickoff_text,
            )
            self.event_bus.publish("chat_message", kickoff.model_dump())

        for m in await self.db.list_team_assignments(team_id, active_only=True):
            bundle = await self.build_assignment_bundle(m.id)
            if bundle:
                await self.send_frame(
                    m.machine_id, {"type": "assign", "bundle": bundle}
                )
            if wake:
                await self._wake(m, "team_start")
        self.event_bus.publish("team_status", {"team_id": team_id, "status": "active"})

    async def pause_team(self, team_id: str) -> None:
        await self.db.set_team_status(team_id, "paused")
        members = await self.db.list_team_assignments(team_id, active_only=True)
        for m in members:
            await self.send_frame(
                m.machine_id, {"type": "pause", "team_id": team_id}
            )
        self.event_bus.publish("team_status", {"team_id": team_id, "status": "paused"})

    async def dissolve_team(self, team_id: str) -> list[TeamAssignment]:
        prev_members = await self.db.dissolve_team_assignments(team_id)
        sys_msg = await self.db.append_chat_message(
            team_id=team_id,
            sender_type="system",
            sender_name="hub",
            content="Team dissolved by operator. Machines returned to unassigned labor pool.",
        )
        self.event_bus.publish("chat_message", sys_msg.model_dump())
        for m in prev_members:
            await self.scheduler.release_machine_turns(m.machine_id)
            if self.is_connected(m.machine_id):
                await self.db.set_machine_status(m.machine_id, "online")
                await self.send_frame(
                    m.machine_id,
                    {"type": "unassign", "assignment_id": m.id},
                )
        self.event_bus.publish(
            "team_status", {"team_id": team_id, "status": "dissolved"}
        )
        return prev_members

    async def nudge_assignment(
        self, assignment_id: str, note: str = ""
    ) -> bool:
        asg = await self.db.get_assignment(assignment_id)
        if not asg or asg.status != "active":
            return False
        note = note.strip()
        team = await self.db.get_team(asg.team_id)
        if note and team and not team.mm_channel_id and not team.config.solo:
            # Everyone sees it in the Hub's team chat, so it needs no separate note
            chat = await self.db.append_chat_message(
                team_id=asg.team_id,
                sender_type="operator",
                sender_name="operator",
                content=f"@{asg.callsign} {note}",
                mentions=[asg.callsign],
            )
            self.event_bus.publish("chat_message", chat.model_dump())
            note = ""
        return await self._wake(asg, "operator_nudge", priority="high", note=note)

    # ------------------------------------------------------------------
    # Team Chat Routing (<swarm>)
    # ------------------------------------------------------------------

    async def post_chat_message(
        self,
        *,
        team_id: str,
        sender_type: str,
        sender_name: str,
        content: str,
        assignment_id: str | None = None,
        machine_id: str | None = None,
    ) -> ChatMessage:
        mentions = parse_mentions(content)
        msg = await self.db.append_chat_message(
            team_id=team_id,
            sender_type=sender_type,
            sender_name=sender_name,
            content=content.strip(),
            mentions=mentions,
            assignment_id=assignment_id,
            machine_id=machine_id,
        )
        if assignment_id:
            await self.db.update_assignment_state(
                assignment_id, "running_tool"
            )
        self.event_bus.publish("chat_message", msg.model_dump())

        for member in await self.db.list_team_assignments(team_id, active_only=True):
            if member.id != assignment_id:
                await self.wake_for_unread(member)
        return msg

    async def set_global_paused(self, paused: bool) -> None:
        cfg = await self.db.get_config()
        cfg.global_paused = paused
        await self.db.save_config(cfg)
        self.scheduler.configure(
            max_concurrent=cfg.max_concurrent_llm,
            lease_idle_yield_seconds=cfg.lease_idle_yield_seconds,
            global_paused=paused,
        )
        await self.broadcast_all_spokes(
            {"type": "pause" if paused else "resume", "global": True}
        )
        if not paused:  # anything said during the pause is still unread
            for machine_id in self.connected_machine_ids():
                if asg := await self.db.get_active_assignment_for_machine(machine_id):
                    await self.wake_for_unread(asg)
        self.event_bus.publish("global_paused", {"paused": paused})
