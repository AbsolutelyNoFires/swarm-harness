"""FastAPI Hub application: REST APIs, Spoke WebSocket, LLM Proxy, and Operator Web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
)
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from swarm_harness.config import EnvSettings, HubConfig
from swarm_harness.db import Database
from swarm_harness.deployer import deploy_via_ssh, render_enroll_script
from swarm_harness.events import EventBus
from swarm_harness.hub_manager import HubManager
from swarm_harness.llm_proxy import GPUTurnScheduler, LLMProxyError, LLMProxyService
from swarm_harness.models import (
    AgentEventCreate,
    ChatPostRequest,
    EnrollRequest,
    EnrollResponse,
    EnrollmentTokenCreate,
    Machine,
    MachineUpdate,
    MemoryUpsert,
    PersonalityCreate,
    PersonalityUpdate,
    SSHDeployRequest,
    TeamAssignmentCreate,
    TeamCreate,
    TeamUpdate,
)

_PKG_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _PKG_DIR / "templates"
_STATIC_DIR = _PKG_DIR / "static"
_SPOKE_FILE = _PKG_DIR / "spoke" / "swarm_spoke.py"


def _extract_bearer(auth_header: str | None) -> str:
    if not auth_header:
        return ""
    parts = auth_header.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return auth_header.strip()


def _resolve_hub_url(request: Request, cfg: HubConfig, env: EnvSettings) -> str:
    if cfg.public_hub_url.strip():
        return cfg.public_hub_url.strip().rstrip("/")
    if env.public_url.strip():
        return env.public_url.strip().rstrip("/")
    return str(request.base_url).rstrip("/")


def create_app(
    *,
    db_path: str | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    env = EnvSettings()
    effective_db_path = db_path if db_path is not None else env.db_path

    db = Database(effective_db_path)
    event_bus = EventBus()
    scheduler = GPUTurnScheduler(event_bus=event_bus)
    llm_proxy = LLMProxyService(
        db=db,
        scheduler=scheduler,
        event_bus=event_bus,
        transport=llm_transport,
    )
    hub = HubManager(db=db, scheduler=scheduler, event_bus=event_bus)
    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.connect()
        cfg = await db.get_config()
        scheduler.configure(
            max_concurrent=cfg.max_concurrent_llm,
            lease_idle_yield_seconds=cfg.lease_idle_yield_seconds,
            global_paused=cfg.global_paused,
        )
        scheduler.start()
        try:
            yield
        finally:
            await hub.close_all()
            await scheduler.stop()
            await llm_proxy.close()
            await db.close()

    app = FastAPI(title="Swarm Harness Hub", version="0.1.0", lifespan=lifespan)
    app.state.db = db
    app.state.event_bus = event_bus
    app.state.scheduler = scheduler
    app.state.llm_proxy = llm_proxy
    app.state.hub = hub
    app.state.env = env

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    async def require_spoke_machine(
        authorization: str | None = Header(default=None),
    ) -> Machine:
        token = _extract_bearer(authorization)
        mach = await db.authenticate_machine(token)
        if not mach:
            raise HTTPException(status_code=401, detail="Invalid Spoke bearer token")
        return mach

    # ==================================================================
    # Spoke Distribution, Enrollment & Control WebSocket
    # ==================================================================

    @app.get("/spoke/swarm_spoke.py", response_class=PlainTextResponse)
    async def download_spoke_script() -> PlainTextResponse:
        if not _SPOKE_FILE.exists():
            raise HTTPException(status_code=404, detail="swarm_spoke.py not found")
        return PlainTextResponse(
            _SPOKE_FILE.read_text(encoding="utf-8"),
            media_type="text/x-python",
        )

    @app.get("/enroll.sh", response_class=PlainTextResponse)
    async def get_enroll_script(
        request: Request,
        token: str = Query(default=""),
        label: str = Query(default=""),
        tags: str = Query(default=""),
        description: str = Query(default=""),
        template: bool = Query(default=False),
    ) -> PlainTextResponse:
        cfg = await db.get_config()
        enroll_token = token.strip()
        if not enroll_token:
            tokens = await db.list_enrollment_tokens()
            active = next((t for t in tokens if not t.revoked and t.raw_token), None)
            if not active or not active.raw_token:
                raise HTTPException(
                    status_code=400,
                    detail="No active enrollment token provided or available",
                )
            enroll_token = active.raw_token
        hub_url = _resolve_hub_url(request, cfg, env)
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        script = render_enroll_script(
            hub_url=hub_url,
            enrollment_token=enroll_token,
            label=label,
            tags=tag_list,
            description=description,
            template_mode=template,
        )
        return PlainTextResponse(script, media_type="text/x-shellscript")

    @app.post("/api/enroll", response_model=EnrollResponse)
    async def enroll_machine(req: EnrollRequest, request: Request) -> EnrollResponse:
        tok = await db.validate_and_consume_enrollment_token(req.enrollment_token)
        if not tok:
            raise HTTPException(
                status_code=401, detail="Invalid, expired, or revoked enrollment token"
            )
        client_ip = req.ip_address or (request.client.host if request.client else "")
        merged_tags = sorted(set(tok.default_tags) | set(req.tags))
        mach, raw_machine_token = await db.register_or_update_machine(
            machine_id=req.machine_id,
            hostname=req.hostname,
            label=req.label,
            description=req.description,
            os_info=req.os_info,
            arch=req.arch,
            ip_address=client_ip,
            tags=merged_tags,
        )
        event_bus.publish("machine_enrolled", mach.model_dump())
        return EnrollResponse(
            machine_id=mach.id,
            machine_token=raw_machine_token,
        )

    @app.websocket("/ws/spoke")
    async def ws_spoke(
        websocket: WebSocket,
        token: str = Query(default=""),
    ) -> None:
        raw_tok = token or _extract_bearer(websocket.headers.get("authorization"))
        mach = await db.authenticate_machine(raw_tok)
        if not mach:
            await websocket.close(code=4401, reason="Unauthorized spoke token")
            return
        client_ip = websocket.client.host if websocket.client else ""
        await hub.handle_spoke_ws(websocket, mach, client_ip=client_ip)

    @app.get("/api/spoke/bundle")
    async def spoke_get_bundle(
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        asg = await db.get_active_assignment_for_machine(mach.id)
        if not asg:
            return {"assignment": None}
        bundle = await hub.build_assignment_bundle(asg.id)
        return bundle or {"assignment": None}

    @app.post("/api/spoke/memories")
    async def spoke_memory_op(
        payload: dict[str, Any],
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        asg = await db.get_active_assignment_for_machine(mach.id)
        if not asg:
            raise HTTPException(status_code=409, detail="Machine has no active assignment")
        action = str(payload.get("action") or "list")
        scope_in = str(payload.get("scope") or "agent")
        if scope_in == "team":
            db_scope = "team"
            owner_id = asg.team_id
        else:
            db_scope = "personality"
            owner_id = asg.personality_id

        if action == "list":
            items = await db.list_memories(db_scope, owner_id)
            return {"memories": [m.model_dump() for m in items]}
        key = str(payload.get("key") or "").strip()
        if not key:
            raise HTTPException(status_code=400, detail="Memory key is required")
        if action == "set":
            val = str(payload.get("value") or "")
            item = await db.upsert_memory(
                db_scope, owner_id, key, val, updated_by_machine_id=mach.id
            )
            event_bus.publish("memory_updated", item.model_dump())
            return {"message": f"Saved {scope_in} memory '{key}'.", "memory": item.model_dump()}
        if action == "delete":
            deleted = await db.delete_memory(db_scope, owner_id, key)
            event_bus.publish(
                "memory_deleted",
                {"scope": db_scope, "owner_id": owner_id, "key": key},
            )
            return {
                "message": f"Deleted {scope_in} memory '{key}'."
                if deleted
                else f"Memory '{key}' not found."
            }
        raise HTTPException(status_code=400, detail=f"Unsupported action: {action}")

    @app.post("/api/spoke/chat")
    async def spoke_post_chat(
        payload: dict[str, Any],
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        content = str(payload.get("content") or "").strip()
        if not content:
            raise HTTPException(status_code=400, detail="Chat content cannot be empty")
        asg = await db.get_active_assignment_for_machine(mach.id)
        if not asg:
            raise HTTPException(status_code=409, detail="Machine has no active assignment")
        msg = await hub.post_chat_message(
            team_id=asg.team_id,
            sender_type="agent",
            sender_name=asg.callsign,
            content=content,
            assignment_id=asg.id,
            machine_id=mach.id,
        )
        return msg.model_dump()

    @app.post("/api/spoke/events")
    async def spoke_post_event(
        ev_in: AgentEventCreate,
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        ev = await db.insert_agent_event(
            machine_id=mach.id,
            team_id=ev_in.team_id,
            assignment_id=ev_in.assignment_id,
            turn_id=ev_in.turn_id,
            event_type=ev_in.event_type,
            payload=ev_in.payload,
        )
        event_bus.publish("agent_event", ev.model_dump())
        return ev.model_dump()

    @app.post("/api/spoke/turns/{turn_id}/release")
    async def spoke_release_turn(
        turn_id: str,
        _mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        released = await scheduler.release_turn(turn_id)
        return {"turn_id": turn_id, "released": released}

    # ==================================================================
    # OpenAI-Compatible Hub LLM Proxy
    # ==================================================================

    @app.get("/v1/models")
    async def proxy_models() -> dict[str, Any]:
        cfg = await db.get_config()
        try:
            models = await llm_proxy.list_models(cfg)
            return {
                "object": "list",
                "data": [{"id": m, "object": "model"} for m in models],
            }
        except LLMProxyError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.post("/v1/chat/completions")
    async def proxy_chat_completions(
        request: Request,
        authorization: str | None = Header(default=None),
        x_swarm_machine_id: str | None = Header(default=None),
        x_swarm_team_id: str | None = Header(default=None),
        x_swarm_assignment_id: str | None = Header(default=None),
        x_swarm_turn_id: str | None = Header(default=None),
        x_swarm_step_index: int = Header(default=1),
        x_swarm_priority: int = Header(default=1),
        x_swarm_turn_final: str = Header(default="false"),
    ) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        token = _extract_bearer(authorization)
        mach = await db.authenticate_machine(token) if token else None
        machine_id = mach.id if mach else x_swarm_machine_id
        team_id = x_swarm_team_id
        assignment_id = x_swarm_assignment_id
        personality_id: str | None = None
        callsign: str | None = None

        asg = None
        if assignment_id:
            asg = await db.get_assignment(assignment_id)
        elif machine_id:
            asg = await db.get_active_assignment_for_machine(machine_id)

        if asg:
            assignment_id = asg.id
            team_id = team_id or asg.team_id
            personality_id = asg.personality_id
            callsign = asg.callsign

        cfg = await db.get_config()
        try:
            result = await llm_proxy.proxy_chat_completion(
                cfg,
                body,
                team_id=team_id,
                assignment_id=assignment_id,
                machine_id=machine_id,
                personality_id=personality_id,
                callsign=callsign,
                turn_id=x_swarm_turn_id,
                step_index=x_swarm_step_index,
                priority=x_swarm_priority,
                release_after=(x_swarm_turn_final.lower() == "true"),
            )
            return JSONResponse(result)
        except LLMProxyError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "message": str(exc),
                        "type": exc.error_type,
                        "call_id": exc.call_id,
                    }
                },
            )

    # ==================================================================
    # Operator REST APIs
    # ==================================================================

    @app.get("/api/events")
    async def sse_events() -> StreamingResponse:
        return StreamingResponse(
            event_bus.subscribe(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/gpu-status")
    async def api_gpu_status() -> dict[str, Any]:
        return scheduler.get_status().model_dump()

    @app.post("/api/global-pause")
    async def api_global_pause(payload: dict[str, Any]) -> dict[str, Any]:
        paused = bool(payload.get("paused", True))
        await hub.set_global_paused(paused)
        return {"global_paused": paused}

    # --- Personalities ---
    @app.get("/api/personalities")
    async def api_list_personalities() -> list[dict[str, Any]]:
        return [p.model_dump() for p in await db.list_personalities()]

    @app.post("/api/personalities")
    async def api_create_personality(data: PersonalityCreate) -> dict[str, Any]:
        p = await db.create_personality(data)
        return p.model_dump()

    @app.get("/api/personalities/{personality_id}")
    async def api_get_personality(personality_id: str) -> dict[str, Any]:
        p = await db.get_personality(personality_id)
        if not p:
            raise HTTPException(status_code=404, detail="Personality not found")
        mems = await db.list_memories("personality", personality_id)
        return {**p.model_dump(), "memories": [m.model_dump() for m in mems]}

    @app.patch("/api/personalities/{personality_id}")
    async def api_update_personality(
        personality_id: str, data: PersonalityUpdate
    ) -> dict[str, Any]:
        p = await db.update_personality(personality_id, data)
        if not p:
            raise HTTPException(status_code=404, detail="Personality not found")
        return p.model_dump()

    @app.delete("/api/personalities/{personality_id}")
    async def api_delete_personality(personality_id: str) -> dict[str, Any]:
        try:
            ok = await db.delete_personality(personality_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Personality not found")
        return {"deleted": True}

    @app.get("/api/personalities/{personality_id}/export")
    async def api_export_personality(personality_id: str) -> JSONResponse:
        p = await db.get_personality(personality_id)
        if not p:
            raise HTTPException(status_code=404, detail="Personality not found")
        mems = await db.list_memories("personality", personality_id)
        bundle = {
            "format": "swarm-harness-personality-v1",
            "personality": p.model_dump(exclude={"id", "created_at", "updated_at"}),
            "memories": [{"key": m.key, "value": m.value} for m in mems],
        }
        return JSONResponse(bundle)

    @app.post("/api/personalities/import")
    async def api_import_personality(payload: dict[str, Any]) -> dict[str, Any]:
        pdata = payload.get("personality", payload)
        created = await db.create_personality(PersonalityCreate.model_validate(pdata))
        for mem in payload.get("memories") or []:
            if isinstance(mem, dict) and mem.get("key"):
                await db.upsert_memory(
                    "personality", created.id, str(mem["key"]), str(mem.get("value", ""))
                )
        return created.model_dump()

    # --- Memories ---
    @app.get("/api/memories")
    async def api_list_memories(
        scope: str = Query(default="personality"),
        owner_id: str = Query(...),
    ) -> list[dict[str, Any]]:
        return [m.model_dump() for m in await db.list_memories(scope, owner_id)]

    @app.post("/api/memories")
    async def api_upsert_memory(data: MemoryUpsert) -> dict[str, Any]:
        item = await db.upsert_memory(
            data.scope,
            data.owner_id,
            data.key,
            data.value,
            updated_by_machine_id=data.updated_by_machine_id,
        )
        event_bus.publish("memory_updated", item.model_dump())
        return item.model_dump()

    @app.delete("/api/memories/{memory_id}")
    async def api_delete_memory(memory_id: str) -> dict[str, Any]:
        ok = await db.delete_memory_by_id(memory_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True}

    # --- Machines & Tokens & SSH Deploy ---
    @app.get("/api/machines")
    async def api_list_machines() -> list[dict[str, Any]]:
        return [m.model_dump() for m in await db.list_machines()]

    @app.patch("/api/machines/{machine_id}")
    async def api_update_machine(
        machine_id: str, data: MachineUpdate
    ) -> dict[str, Any]:
        m = await db.update_machine(
            machine_id, label=data.label, description=data.description, tags=data.tags
        )
        if not m:
            raise HTTPException(status_code=404, detail="Machine not found")
        return m.model_dump()

    @app.delete("/api/machines/{machine_id}")
    async def api_delete_machine(machine_id: str) -> dict[str, Any]:
        await scheduler.release_machine_turns(machine_id)
        ok = await db.delete_machine(machine_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Machine not found")
        return {"deleted": True}

    @app.get("/api/tokens")
    async def api_list_tokens() -> list[dict[str, Any]]:
        return [t.model_dump() for t in await db.list_enrollment_tokens()]

    @app.post("/api/tokens")
    async def api_create_token(data: EnrollmentTokenCreate) -> dict[str, Any]:
        t = await db.create_enrollment_token(
            label=data.label,
            default_tags=data.default_tags,
            max_uses=data.max_uses,
        )
        return t.model_dump()

    @app.delete("/api/tokens/{token_id}")
    async def api_revoke_token(token_id: str) -> dict[str, Any]:
        ok = await db.revoke_enrollment_token(token_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Token not found")
        return {"revoked": True}

    @app.post("/api/machines/deploy-ssh")
    async def api_deploy_ssh(
        req: SSHDeployRequest, request: Request
    ) -> dict[str, Any]:
        cfg = await db.get_config()
        hub_url = _resolve_hub_url(request, cfg, env)
        enroll_tok = req.enrollment_token.strip()
        if not enroll_tok:
            tokens = await db.list_enrollment_tokens()
            active = next((t for t in tokens if not t.revoked and t.raw_token), None)
            if not active or not active.raw_token:
                raise HTTPException(
                    status_code=400, detail="No active enrollment token available"
                )
            enroll_tok = active.raw_token
        results = await deploy_via_ssh(
            req, hub_url=hub_url, enrollment_token=enroll_tok, event_bus=event_bus
        )
        return {"results": [r.model_dump() for r in results]}

    # --- Teams & Assignments & Chat ---
    @app.get("/api/teams")
    async def api_list_teams() -> list[dict[str, Any]]:
        return [t.model_dump() for t in await db.list_teams()]

    @app.post("/api/teams")
    async def api_create_team(data: TeamCreate) -> dict[str, Any]:
        t = await db.create_team(data)
        return t.model_dump()

    @app.get("/api/teams/{team_id}")
    async def api_get_team(team_id: str) -> dict[str, Any]:
        t = await db.get_team(team_id)
        if not t:
            raise HTTPException(status_code=404, detail="Team not found")
        members = await db.list_team_assignments(team_id, active_only=True)
        return {
            **t.model_dump(),
            "assignments": [m.model_dump() for m in members],
        }

    @app.patch("/api/teams/{team_id}")
    async def api_update_team(team_id: str, data: TeamUpdate) -> dict[str, Any]:
        t = await db.update_team(team_id, data)
        if not t:
            raise HTTPException(status_code=404, detail="Team not found")
        return t.model_dump()

    @app.delete("/api/teams/{team_id}")
    async def api_delete_team(team_id: str) -> dict[str, Any]:
        await hub.dissolve_team(team_id)
        ok = await db.delete_team(team_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Team not found")
        return {"deleted": True}

    @app.post("/api/teams/{team_id}/start")
    async def api_start_team(team_id: str) -> dict[str, Any]:
        try:
            await hub.start_team(team_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        team = await db.get_team(team_id)
        return team.model_dump() if team else {"status": "active"}

    @app.post("/api/teams/{team_id}/pause")
    async def api_pause_team(team_id: str) -> dict[str, Any]:
        await hub.pause_team(team_id)
        team = await db.get_team(team_id)
        return team.model_dump() if team else {"status": "paused"}

    @app.post("/api/teams/{team_id}/dissolve")
    async def api_dissolve_team(team_id: str) -> dict[str, Any]:
        released = await hub.dissolve_team(team_id)
        return {"status": "dissolved", "released_machines": [a.machine_id for a in released]}

    @app.get("/api/teams/{team_id}/transcript", response_class=PlainTextResponse)
    async def api_export_transcript(team_id: str) -> PlainTextResponse:
        try:
            md = await db.export_team_transcript_markdown(team_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return PlainTextResponse(
            md,
            media_type="text/markdown",
            headers={
                "Content-Disposition": f'attachment; filename="swarm-{team_id}-transcript.md"'
            },
        )

    @app.get("/api/teams/{team_id}/assignments")
    async def api_list_assignments(team_id: str) -> list[dict[str, Any]]:
        return [
            a.model_dump()
            for a in await db.list_team_assignments(team_id, active_only=True)
        ]

    @app.post("/api/teams/{team_id}/assignments")
    async def api_add_assignment(
        team_id: str, data: TeamAssignmentCreate
    ) -> dict[str, Any]:
        try:
            asg = await hub.assign_machine_to_team(
                team_id=team_id,
                machine_id=data.machine_id,
                personality_id=data.personality_id,
                callsign=data.callsign,
                local_note=data.local_note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return asg.model_dump()

    @app.delete("/api/assignments/{assignment_id}")
    async def api_unassign(assignment_id: str) -> dict[str, Any]:
        res = await hub.unassign_member(assignment_id)
        if not res:
            raise HTTPException(status_code=404, detail="Assignment not found")
        return res.model_dump()

    @app.post("/api/assignments/{assignment_id}/nudge")
    async def api_nudge_assignment(
        assignment_id: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        note = str((payload or {}).get("note") or "")
        sent = await hub.nudge_assignment(assignment_id, note=note)
        return {"sent": sent}

    @app.get("/api/teams/{team_id}/chat")
    async def api_list_chat(
        team_id: str, after_seq: int = Query(default=0), limit: int = Query(default=200)
    ) -> list[dict[str, Any]]:
        return [
            m.model_dump()
            for m in await db.list_chat_messages(
                team_id, after_team_seq=after_seq, limit=limit
            )
        ]

    @app.post("/api/teams/{team_id}/chat")
    async def api_post_chat(team_id: str, data: ChatPostRequest) -> dict[str, Any]:
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        msg = await hub.post_chat_message(
            team_id=team_id,
            sender_type="operator",
            sender_name=data.sender_name or "operator",
            content=data.content,
        )
        return msg.model_dump()

    @app.get("/api/teams/{team_id}/events")
    async def api_list_team_events(
        team_id: str, limit: int = Query(default=150)
    ) -> list[dict[str, Any]]:
        return [
            e.model_dump()
            for e in await db.list_agent_events(team_id=team_id, limit=limit)
        ]

    # --- LLM Proxy History ---
    @app.get("/api/history")
    async def api_list_history(
        team_id: str | None = Query(default=None),
        machine_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        calls = await db.list_llm_calls(
            team_id=team_id, machine_id=machine_id, limit=limit
        )
        return [c.model_dump() for c in calls]

    @app.get("/api/history/{call_id}")
    async def api_get_history_detail(call_id: int) -> dict[str, Any]:
        call = await db.get_llm_call(call_id)
        if not call:
            raise HTTPException(status_code=404, detail="LLM call log not found")
        return call.model_dump()

    # --- Config ---
    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        return (await db.get_config()).model_dump()

    @app.put("/api/config")
    async def api_save_config(cfg: HubConfig) -> dict[str, Any]:
        saved = await db.save_config(cfg)
        scheduler.configure(
            max_concurrent=saved.max_concurrent_llm,
            lease_idle_yield_seconds=saved.lease_idle_yield_seconds,
            global_paused=saved.global_paused,
        )
        return saved.model_dump()

    @app.get("/api/config/models")
    async def api_discover_models() -> dict[str, Any]:
        cfg = await db.get_config()
        try:
            models = await llm_proxy.list_models(cfg)
            detected_ctx = await llm_proxy.detect_context_window(cfg)
            return {
                "ok": True,
                "models": models,
                "detected_context_window": detected_ctx,
                "error": None,
            }
        except LLMProxyError as exc:
            return {
                "ok": False,
                "models": [],
                "detected_context_window": None,
                "error": str(exc),
            }

    @app.post("/api/config/test-llm")
    async def api_test_llm(override: HubConfig | None = None) -> dict[str, Any]:
        cfg = override or await db.get_config()
        return await llm_proxy.test_connection(cfg)

    # ==================================================================
    # Operator Web UI Pages
    # ==================================================================

    async def _base_ctx(request: Request, active_nav: str) -> dict[str, Any]:
        cfg = await db.get_config()
        return {
            "request": request,
            "active_nav": active_nav,
            "cfg": cfg,
            "gpu_status": scheduler.get_status(),
            "hub_url": _resolve_hub_url(request, cfg, env),
        }

    @app.get("/", response_class=HTMLResponse)
    async def page_dashboard(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "dashboard")
        machines = await db.list_machines()
        teams = await db.list_teams()
        personalities = await db.list_personalities()
        recent_calls = await db.list_llm_calls(limit=10)
        pool_online = [
            m for m in machines if m.status == "online" and not m.current_assignment_id
        ]
        assigned_online = [
            m for m in machines if m.status in ("online", "busy") and m.current_assignment_id
        ]
        ctx.update(
            {
                "teams": teams,
                "machines": machines,
                "pool_online": pool_online,
                "assigned_online": assigned_online,
                "personalities": personalities,
                "recent_calls": recent_calls,
            }
        )
        return templates.TemplateResponse(request, "dashboard.html", ctx)

    @app.get("/teams/{team_id}", response_class=HTMLResponse)
    async def page_team(request: Request, team_id: str) -> HTMLResponse:
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        ctx = await _base_ctx(request, "dashboard")
        assignments = await db.list_team_assignments(team_id, active_only=True)
        chats = await db.list_chat_messages(team_id, limit=250)
        events = await db.list_agent_events(team_id=team_id, limit=150)
        machines = await db.list_machines()
        available_machines = [m for m in machines if not m.current_assignment_id]
        personalities = await db.list_personalities()
        team_memories = await db.list_memories("team", team_id)
        ctx.update(
            {
                "team": team,
                "assignments": assignments,
                "chats": chats,
                "events": events,
                "available_machines": available_machines,
                "personalities": personalities,
                "team_memories": team_memories,
            }
        )
        return templates.TemplateResponse(request, "team.html", ctx)

    @app.get("/personalities", response_class=HTMLResponse)
    async def page_personalities(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "personalities")
        personalities = await db.list_personalities()
        mem_map: dict[str, list[dict[str, Any]]] = {}
        for p in personalities:
            mem_map[p.id] = [
                m.model_dump() for m in await db.list_memories("personality", p.id)
            ]
        ctx.update({"personalities": personalities, "mem_map": mem_map})
        return templates.TemplateResponse(request, "personalities.html", ctx)

    @app.get("/machines", response_class=HTMLResponse)
    async def page_machines(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "machines")
        machines = await db.list_machines()
        tokens = await db.list_enrollment_tokens()
        active_token = next((t for t in tokens if not t.revoked and t.raw_token), None)
        ctx.update(
            {
                "machines": machines,
                "tokens": tokens,
                "active_token": active_token,
            }
        )
        return templates.TemplateResponse(request, "machines.html", ctx)

    @app.get("/history", response_class=HTMLResponse)
    async def page_history(
        request: Request,
        team_id: str | None = Query(default=None),
        machine_id: str | None = Query(default=None),
    ) -> HTMLResponse:
        ctx = await _base_ctx(request, "history")
        calls = await db.list_llm_calls(
            team_id=team_id, machine_id=machine_id, limit=120
        )
        teams = await db.list_teams()
        machines = await db.list_machines()
        ctx.update(
            {
                "calls": calls,
                "teams": teams,
                "machines": machines,
                "filter_team_id": team_id or "",
                "filter_machine_id": machine_id or "",
            }
        )
        return templates.TemplateResponse(request, "history.html", ctx)

    @app.get("/config", response_class=HTMLResponse)
    async def page_config(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "config")
        return templates.TemplateResponse(request, "config.html", ctx)

    return app
