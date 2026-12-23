"""Hub Control Plane: Spoke WebSocket registry, assignment bundles, and <swarm> chat routing."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.llm_proxy import GPUTurnScheduler
from swarm_harness.models import ChatMessage, Machine, TeamAssignment

_MENTION_RE = re.compile(r"@([A-Za-z0-9][A-Za-z0-9_-]{0,40})")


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
    ) -> None:
        self.db = db
        self.scheduler = scheduler
        self.event_bus = event_bus
        self._connections: dict[str, WebSocket] = {}
        self._send_locks: dict[str, asyncio.Lock] = {}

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

    async def build_assignment_bundle(
        self, assignment_id: str
    ) -> dict[str, Any] | None:
        asg = await self.db.get_assignment(assignment_id)
        if not asg:
            return None
        team = await self.db.get_team(asg.team_id)
        pers = await self.db.get_personality(asg.personality_id)
        mach = await self.db.get_machine(asg.machine_id)
        if not team or not pers or not mach:
            return None

        members = await self.db.list_team_assignments(team.id, active_only=True)
        agent_mems = await self.db.list_memories("personality", pers.id)
        team_mems = await self.db.list_memories("team", team.id)
        all_machines = await self.db.list_machines()
        mach_labels = {
            m.id: (m.label or m.hostname or m.id) for m in all_machines
        }
        chats = await self.db.list_chat_messages(team.id, limit=100)
        cfg = await self.db.get_config()

        topology = [
            {
                "assignment_id": m.id,
                "callsign": m.callsign,
                "personality_name": m.personality_name,
                "personality_role": m.personality_role,
                "machine_id": m.machine_id,
                "machine_hostname": m.machine_hostname,
                "machine_label": m.machine_label,
                "machine_description": m.machine_description,
                "machine_status": m.machine_status,
                "local_note": m.local_note,
                "is_self": m.id == asg.id,
            }
            for m in members
        ]

        def _fmt_mem(m: Any) -> dict[str, Any]:
            item: dict[str, Any] = {"key": m.key, "value": m.value}
            if m.updated_by_machine_id:
                item["updated_by_machine_id"] = m.updated_by_machine_id
                item["updated_by_machine_label"] = mach_labels.get(
                    m.updated_by_machine_id, m.updated_by_machine_id
                )
            return item

        return {
            "assignment": asg.model_dump(),
            "team": team.model_dump(),
            "personality": pers.model_dump(),
            "machine": mach.model_dump(),
            "topology": topology,
            "memories": {
                "agent": [_fmt_mem(m) for m in agent_mems],
                "team": [_fmt_mem(m) for m in team_mems],
            },
            "chat_history": [c.model_dump() for c in chats],
            "runtime_config": {
                "llm_model": cfg.llm_model,
                "llm_tool_mode": cfg.llm_tool_mode,
                "temperature": (
                    pers.default_temperature
                    if pers.default_temperature is not None
                    else cfg.temperature
                ),
                "max_tokens": (
                    pers.default_max_tokens
                    if pers.default_max_tokens is not None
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
            bundle = await self.build_assignment_bundle(active_asg.id)
            if bundle:
                await self.send_frame(
                    machine.id, {"type": "assign", "bundle": bundle}
                )
                team = await self.db.get_team(active_asg.team_id)
                if team and team.status == "active" and not cfg.global_paused:
                    unread = await self.db.list_chat_messages(
                        team.id, after_team_seq=active_asg.last_chat_seq
                    )
                    if unread or active_asg.last_chat_seq == 0:
                        await self.send_frame(
                            machine.id,
                            {
                                "type": "wake",
                                "assignment_id": active_asg.id,
                                "reason": "reconnect_sync",
                                "priority": "normal",
                                "messages": [m.model_dump() for m in unread],
                            },
                        )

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
                await self.scheduler.release_machine_turns(machine.id)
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
            last_seq = msg.get("last_chat_seq")
            if asg_id:
                await self.db.update_assignment_state(
                    asg_id,
                    state,
                    last_chat_seq=int(last_seq) if last_seq is not None else None,
                )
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
        elif mtype == "turn_release":
            turn_id = msg.get("turn_id")
            if turn_id:
                await self.scheduler.release_turn(str(turn_id))

    # ------------------------------------------------------------------
    # Team Lifecycle & Topology Updates
    # ------------------------------------------------------------------

    async def _broadcast_topology(self, team_id: str) -> None:
        members = await self.db.list_team_assignments(team_id, active_only=True)
        for member in members:
            topology = [
                {
                    "assignment_id": m.id,
                    "callsign": m.callsign,
                    "personality_name": m.personality_name,
                    "personality_role": m.personality_role,
                    "machine_id": m.machine_id,
                    "machine_hostname": m.machine_hostname,
                    "machine_label": m.machine_label,
                    "machine_description": m.machine_description,
                    "machine_status": m.machine_status,
                    "local_note": m.local_note,
                    "is_self": m.id == member.id,
                }
                for m in members
            ]
            await self.send_frame(
                member.machine_id,
                {
                    "type": "topology_update",
                    "team_id": team_id,
                    "topology": topology,
                },
            )

    async def assign_machine_to_team(
        self,
        *,
        team_id: str,
        machine_id: str,
        personality_id: str,
        callsign: str = "",
        local_note: str = "",
    ) -> TeamAssignment:
        asg = await self.db.create_assignment(
            team_id=team_id,
            machine_id=machine_id,
            personality_id=personality_id,
            callsign=callsign,
            local_note=local_note,
        )
        if self.is_connected(machine_id):
            await self.db.set_machine_status(machine_id, "busy")
        self.event_bus.publish("assignment_created", asg.model_dump())

        bundle = await self.build_assignment_bundle(asg.id)
        if bundle and self.is_connected(machine_id):
            await self.send_frame(machine_id, {"type": "assign", "bundle": bundle})
        await self._broadcast_topology(team_id)

        team = await self.db.get_team(team_id)
        cfg = await self.db.get_config()
        if team and team.status == "active" and not cfg.global_paused:
            await self.send_frame(
                machine_id,
                {
                    "type": "wake",
                    "assignment_id": asg.id,
                    "reason": "assigned_to_active_team",
                    "priority": "normal",
                    "messages": [],
                },
            )
        return asg

    async def unassign_member(self, assignment_id: str) -> TeamAssignment | None:
        asg = await self.db.get_assignment(assignment_id)
        if not asg:
            return None
        updated = await self.db.unassign_member(assignment_id)
        await self.scheduler.release_machine_turns(asg.machine_id)
        if self.is_connected(asg.machine_id):
            await self.db.set_machine_status(asg.machine_id, "online")
            await self.send_frame(
                asg.machine_id,
                {"type": "unassign", "assignment_id": assignment_id},
            )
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

    async def start_team(self, team_id: str) -> None:
        team = await self.db.get_team(team_id)
        if not team:
            raise ValueError(f"Team {team_id} not found")
        await self.db.set_team_status(team_id, "active")

        existing_chat = await self.db.list_chat_messages(team_id, limit=1)
        kickoff_msg: ChatMessage | None = None
        if not existing_chat:
            kickoff_text = (
                f"Team '{team.name}' activated. Mission: {team.goal}"
                if team.goal
                else f"Team '{team.name}' activated."
            )
            kickoff_msg = await self.db.append_chat_message(
                team_id=team_id,
                sender_type="system",
                sender_name="hub",
                content=kickoff_text,
            )
            self.event_bus.publish("chat_message", kickoff_msg.model_dump())

        cfg = await self.db.get_config()
        members = await self.db.list_team_assignments(team_id, active_only=True)
        for m in members:
            if not self.is_connected(m.machine_id):
                continue
            bundle = await self.build_assignment_bundle(m.id)
            if bundle:
                await self.send_frame(
                    m.machine_id, {"type": "assign", "bundle": bundle}
                )
            if not cfg.global_paused:
                await self.send_frame(
                    m.machine_id,
                    {
                        "type": "wake",
                        "assignment_id": m.id,
                        "reason": "team_start",
                        "priority": "normal",
                        "messages": [kickoff_msg.model_dump()] if kickoff_msg else [],
                    },
                )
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
        msgs: list[dict[str, Any]] = []
        if note.strip():
            chat = await self.db.append_chat_message(
                team_id=asg.team_id,
                sender_type="operator",
                sender_name="operator",
                content=f"@{asg.callsign} {note.strip()}",
                mentions=[asg.callsign],
            )
            self.event_bus.publish("chat_message", chat.model_dump())
            msgs.append(chat.model_dump())
        return await self.send_frame(
            asg.machine_id,
            {
                "type": "wake",
                "assignment_id": asg.id,
                "reason": "operator_nudge",
                "priority": "high",
                "messages": msgs,
            },
        )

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
                assignment_id, "running_tool", last_chat_seq=msg.team_seq
            )
        self.event_bus.publish("chat_message", msg.model_dump())

        team = await self.db.get_team(team_id)
        cfg = await self.db.get_config()
        if not team or team.status != "active" or cfg.global_paused:
            return msg

        mentions_lower = {m.lower() for m in mentions}
        is_operator = sender_type == "operator"
        members = await self.db.list_team_assignments(team_id, active_only=True)

        for member in members:
            if assignment_id and member.id == assignment_id:
                continue
            if not self.is_connected(member.machine_id):
                continue

            directly_mentioned = member.callsign.lower() in mentions_lower
            if directly_mentioned or is_operator:
                priority = "high"
                should_wake = True
                reason = "mention" if directly_mentioned else "operator_message"
            else:
                priority = "normal"
                # Agents that explicitly marked themselves "done" only wake on @mention or operator
                should_wake = (
                    team.config.auto_wake_on_chat and member.agent_state != "done"
                )
                reason = "new_chat"

            if should_wake:
                await self.send_frame(
                    member.machine_id,
                    {
                        "type": "wake",
                        "assignment_id": member.id,
                        "reason": reason,
                        "priority": priority,
                        "messages": [msg.model_dump()],
                    },
                )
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
        self.event_bus.publish("global_paused", {"paused": paused})
