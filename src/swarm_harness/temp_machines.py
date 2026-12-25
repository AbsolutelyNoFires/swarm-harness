"""Temporary machines: Proxmox containers made for one team member and destroyed after it.

The Hub asks Semaphore to run one of two fixed playbooks. It picks the container's VMID and
hostname itself and never believes what a container says about them, so the destroy playbook
only ever gets the values of a container the Hub had made. Enrolled machines of your own
have no record here and can't be destroyed.

Every step is a row in `temp_machines` that `reconcile` moves along, so nothing is forgotten
if the Hub restarts or Semaphore is away.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from typing import Any
from urllib.parse import urlsplit

from swarm_harness.config import HubConfig
from swarm_harness.db import Database, generate_token
from swarm_harness.events import EventBus
from swarm_harness.mattermost import MattermostError
from swarm_harness.models import Character, EnrollRequest, Machine, Team, TempMachine
from swarm_harness.semaphore import (
    FAILED,
    FINISHED,
    SemaphoreClient,
    SemaphoreError,
    SemaphoreUnreachable,
)
from swarm_harness.staffing import Staffing

logger = logging.getLogger(__name__)

# The playbooks refuse anything outside this range as well
VMIDS = range(8000, 9000)
# Semaphore refuses variables that a template's survey doesn't declare
DESTROY_VARIABLES = ("vmid", "lxc_hostname")
SPAWN_VARIABLES = (*DESTROY_VARIABLES, "hub_url", "reservation_token")
TICK_SECONDS = 5.0
# From asking for a machine until its Spoke must have connected
SPAWN_SECONDS = 900.0
RETRY_SECONDS = 60.0
MAX_RETRY_SECONDS = 3600.0


class TempMachines:
    def __init__(
        self, db: Database, client: SemaphoreClient, staffing: Staffing, event_bus: EventBus
    ) -> None:
        self.db = db
        self.client = client
        self.staffing = staffing
        self.hub = staffing.hub
        self.event_bus = event_bus
        # Keeps the quota honest, and enrolment apart from cleaning up
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.wait({self._task})
        await self.client.close()

    async def _run(self) -> None:
        while True:
            try:
                await self.reconcile()
            except Exception:
                logger.exception("Could not look after temporary machines")
            await asyncio.sleep(TICK_SECONDS)

    # --- Semaphore ---

    async def _token(self, cfg: HubConfig) -> str:
        token = await self.db.get_server_token("semaphore_token", cfg.semaphore_url)
        if not cfg.semaphore_url or not token:
            raise SemaphoreError("Semaphore is not set up on the Config page", refused=True)
        return token

    async def _start_task(
        self, template_id: int, tm: TempMachine, secrets: dict[str, str] | None = None, **extra: str
    ) -> int:
        cfg = await self.db.get_config()
        return await self.client.run(
            cfg.semaphore_url,
            await self._token(cfg),
            cfg.semaphore_project_id,
            template_id,
            {"vmid": tm.vmid, "lxc_hostname": tm.hostname, **extra},
            secrets=secrets,
            message=f"swarm-harness: {tm.hostname}",
        )

    async def _task_status(self, task_id: int) -> str:
        cfg = await self.db.get_config()
        token = await self._token(cfg)
        return await self.client.task_status(
            cfg.semaphore_url, token, cfg.semaphore_project_id, task_id
        )

    async def check(self, hub_url: str) -> dict[str, Any]:
        """Report what still stands in the way of spawning, for the Config page."""
        cfg = await self.db.get_config()
        problems: list[str] = []
        names: list[str] = []
        ids = (cfg.semaphore_spawn_template_id, cfg.semaphore_destroy_template_id)
        if not all(ids) or ids[0] == ids[1]:
            problems.append("Set two different templates, one to spawn and one to destroy.")
        if (urlsplit(hub_url).hostname or "") in ("localhost", "127.0.0.1", "::1"):
            problems.append("Set the public Hub URL: new machines can't reach this one.")
        try:
            token = await self._token(cfg)
            for template_id, needed in zip(ids, (SPAWN_VARIABLES, DESTROY_VARIABLES), strict=True):
                name, declared = await self.client.template(
                    cfg.semaphore_url, token, cfg.semaphore_project_id, template_id
                )
                names.append(name)
                if not name:
                    problems.append(f"Template {template_id} is not in this project.")
                elif missing := [v for v in needed if v not in declared]:
                    problems.append(f"Add survey variables to '{name}': {', '.join(missing)}.")
        except SemaphoreError as exc:
            problems.append(f"{exc}.")
        return {"ok": not problems, "problems": problems, "templates": names}

    # --- Making one ---

    async def spawn(
        self,
        team: Team,
        character_id: str,
        *,
        name: str = "",
        note: str = "",
        requested_by: str | None = None,
        reports_to_character_id: str | None = None,
        report_channel_id: str = "",
        hub_url: str,
    ) -> tuple[TempMachine, Character]:
        """Clone a character and have a machine made for it. It joins the team on arrival.

        Raises LookupError, ValueError, MattermostError or SemaphoreError.
        """
        async with self._lock:
            cfg = await self.db.get_config()
            await self._token(cfg)
            if not cfg.can_spawn:
                raise ValueError("Temporary machines are not set up on the Config page")
            if team.config.solo or team.status == "dissolved":
                raise ValueError("This team can't take new members")
            existing = await self.db.list_temp_machines()
            if len(existing) >= cfg.max_temp_machines:
                raise ValueError(
                    f"All {cfg.max_temp_machines} temporary machines are in use; "
                    "part ways with a member who has one first"
                )
            used = {tm.vmid for tm in existing}
            vmid = random.choice([v for v in VMIDS if v not in used])

            clone = await self.staffing.phonebook.clone(character_id, name=name, note=note)
            try:
                if team.mm_channel_id:
                    await self.staffing.chat.add_member(team, clone.id)
                if report_channel_id and report_channel_id != team.mm_channel_id:
                    await self.staffing.chat.add_user_to_channel(report_channel_id, clone.id)
            except (LookupError, MattermostError):
                await self._discard_clone(clone.id)
                raise
            token = generate_token("reserve")
            now = time.time()
            tm = await self.db.create_temp_machine(
                TempMachine(
                    id=uuid.uuid4().hex[:12],
                    vmid=vmid,
                    hostname=f"swarm-tmp-{uuid.uuid4().hex[:8]}",
                    character_id=clone.id,
                    character_name=clone.name,
                    team_id=team.id,
                    note=note,
                    requested_by=requested_by,
                    reports_to_character_id=reports_to_character_id,
                    report_channel_id=report_channel_id,
                    created_at=now,
                    expires_at=now + SPAWN_SECONDS,
                ),
                token,
            )
            try:
                task_id = await self._start_task(
                    cfg.semaphore_spawn_template_id,
                    tm,
                    {"reservation_token": token},
                    hub_url=hub_url,
                )
            except SemaphoreError as exc:
                await self._discard_clone(clone.id)
                # Unless it was refused outright, the machine may be on its way regardless
                await self._update(
                    tm, status="destroyed" if exc.refused else "destroying", error=str(exc)
                )
                raise
            return await self._update(tm, spawn_task_id=task_id), clone

    async def enroll(self, req: EnrollRequest, ip: str) -> tuple[Machine, str] | None:
        """Welcome a machine that carries a reservation. None if the token isn't one.

        The token works until the machine has connected, in case an answer gets lost.
        """
        async with self._lock:
            tm = await self.db.find_temp_machine(req.enrollment_token)
            if tm is None:
                return None
            if tm.status not in ("pending", "claimed") or tm.connected or tm.expires_at < time.time():
                raise ValueError("This reservation was used, cancelled or has run out")
            # Its own id, whatever it asked for: it must not take over another machine's
            machine, token = await self.db.register_or_update_machine(
                machine_id=f"mach_{tm.id}",
                hostname=tm.hostname,
                label=tm.hostname,
                description="Temporary machine",
                os_info=req.os_info,
                arch=req.arch,
                ip_address=ip,
                tags=["temporary"],
            )
            await self.db.set_machine_managed(machine.id, tm.vmid)
            tm = await self._update(tm, status="claimed", machine_id=machine.id)
            if not await self.db.get_active_assignment_for_machine(machine.id):
                try:
                    team = await self.db.get_team(tm.team_id)
                    if not team or team.status == "dissolved":
                        raise ValueError("its team is gone")
                    await self.hub.assign_machine_to_team(
                        team_id=team.id,
                        machine_id=machine.id,
                        character_id=tm.character_id,
                        local_note=tm.note,
                        reports_to_character_id=tm.reports_to_character_id,
                        report_channel_id=tm.report_channel_id,
                    )
                except (LookupError, ValueError) as exc:
                    await self._give_up(tm, f"It could not join: {exc}")
                    raise ValueError(str(exc)) from exc
            fresh = await self.db.get_machine(machine.id)
            assert fresh is not None
            return fresh, token

    async def cancel(self, temp_id: str, *, forget: bool = False) -> None:
        """Give up on a machine that hasn't arrived, or stop tracking one that is stuck."""
        async with self._lock:
            tm = await self.db.get_temp_machine(temp_id)
            if tm is None or tm.status == "destroyed":
                raise LookupError("There is no such temporary machine")
            if tm.status == "pending":
                await self._give_up(tm, "Cancelled by the operator")
            elif tm.status == "destroying" and forget:
                await self._finish(tm)
            elif tm.status == "claimed":
                raise ValueError("This machine is in use; part ways with its character instead")

    # --- Looking after them ---

    async def reconcile(self) -> None:
        async with self._lock:
            for tm in await self.db.list_temp_machines():
                try:
                    if tm.status == "pending":
                        await self._check_pending(tm)
                    elif tm.status == "claimed":
                        await self._check_claimed(tm)
                    else:
                        await self._destroy(tm)
                except SemaphoreError as exc:
                    tm = await self.db.get_temp_machine(tm.id) or tm  # it may have moved on
                    if tm.status == "destroying":
                        await self._update(tm, error=str(exc), retry_at=time.time() + RETRY_SECONDS)
                    elif str(exc) != tm.error:
                        await self._update(tm, error=str(exc))
                    if isinstance(exc, SemaphoreUnreachable) or not exc.refused:
                        break  # not answering; don't wait for it once per machine

    async def _check_pending(self, tm: TempMachine) -> None:
        char = await self.db.get_character(tm.character_id)
        team = await self.db.get_team(tm.team_id)
        if not char or char.status != "active" or not team or team.status == "dissolved":
            await self._give_up(tm, "Its character or team is gone")
        elif tm.expires_at < time.time():
            await self._give_up(tm, "It did not start up in time")
        elif tm.spawn_task_id:
            status = await self._task_status(tm.spawn_task_id)
            if status in FAILED:
                await self._give_up(tm, f"Semaphore task {tm.spawn_task_id} ended as '{status}'")
            elif tm.error:
                await self._update(tm, error="")  # Semaphore is answering again

    async def _check_claimed(self, tm: TempMachine) -> None:
        asg = await self.db.get_active_assignment_for_machine(tm.machine_id or "")
        if asg is None:
            if tm.machine_id:
                await self.db.set_machine_pending_destroy(tm.machine_id)
            await self._destroy(await self._update(tm, status="destroying"))
        elif not tm.connected and tm.expires_at < time.time():
            await self._give_up(tm, "It enrolled but never connected")

    async def _destroy(self, tm: TempMachine) -> None:
        """Run the destroy playbook until it succeeds. It does nothing if there's no container."""
        if tm.destroy_task_id:
            status = await self._task_status(tm.destroy_task_id)
            if status == "success":
                await self._finish(tm)
            elif status in FAILED or not status:
                wait = min(RETRY_SECONDS * 2**tm.attempts, MAX_RETRY_SECONDS)
                await self._update(
                    tm,
                    destroy_task_id=None,
                    attempts=tm.attempts + 1,
                    retry_at=time.time() + wait,
                    error=f"Destroy task {tm.destroy_task_id} ended as '{status or 'missing'}'",
                )
            return
        if tm.retry_at > time.time():
            return
        # Destroying before the spawn task is over could miss a container it is about to make
        if tm.spawn_task_id is None:
            if tm.expires_at > time.time():
                return
        elif (status := await self._task_status(tm.spawn_task_id)) and status not in FINISHED:
            if status != "stopping":
                cfg = await self.db.get_config()
                await self.client.stop(
                    cfg.semaphore_url,
                    await self._token(cfg),
                    cfg.semaphore_project_id,
                    tm.spawn_task_id,
                )
            return
        cfg = await self.db.get_config()
        task_id = await self._start_task(cfg.semaphore_destroy_template_id, tm)
        await self._update(tm, destroy_task_id=task_id)

    async def _give_up(self, tm: TempMachine, reason: str) -> None:
        """The machine won't be used: undo everything and tell whoever asked for it."""
        if tm.machine_id:
            if asg := await self.db.get_active_assignment_for_machine(tm.machine_id):
                await self.hub.unassign_member(asg.id)
            await self.db.set_machine_pending_destroy(tm.machine_id)
        await self._discard_clone(tm.character_id)
        await self._update(tm, status="destroying", error=reason)
        if tm.requested_by:
            await self.hub.nudge_assignment(
                tm.requested_by,
                note=f"The temporary machine for {tm.character_name} was not made: {reason}. "
                f"{tm.character_name} has been removed again.",
            )

    async def _discard_clone(self, character_id: str) -> None:
        """Remove a clone that never got to work. One archived meanwhile stays archived."""
        char = await self.db.get_character(character_id)
        if char and char.is_clone and char.status == "active" and not char.active_assignment_id:
            if warning := await self.staffing.retire_bot(char):
                logger.warning("%s", warning)
            await self.staffing.phonebook.delete(char.id)

    async def _finish(self, tm: TempMachine) -> None:
        if tm.machine_id:
            await self.db.delete_machine(tm.machine_id)
        await self._update(tm, status="destroyed")

    async def _update(self, tm: TempMachine, **changes: Any) -> TempMachine:
        updated = await self.db.update_temp_machine(tm.id, **changes)
        self.event_bus.publish(
            "temp_machine", {"id": tm.id, "team_id": tm.team_id, "status": updated.status}
        )
        return updated
