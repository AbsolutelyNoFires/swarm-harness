"""FastAPI Hub application: REST APIs, Spoke WebSocket, LLM Proxy, and Operator Web UI."""

from __future__ import annotations

import re
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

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
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pydantic import ValidationError

from swarm_harness.artifacts import (
    MAX_ARTIFACT_BYTES,
    ArtifactStore,
    fmt_size,
    is_sandboxed_mime,
    validate_rel_path,
)
from swarm_harness.cards import (
    CardParseError,
    build_card_payload,
    export_character_card_png,
    load_avatar_bytes,
)
from swarm_harness.character_maker import generate_character_card
from swarm_harness.config import EnvSettings, HubConfig
from swarm_harness.db import Database
from swarm_harness.deployer import deploy_via_ssh, render_enroll_script
from swarm_harness.events import EventBus
from swarm_harness.housekeeping import Housekeeping
from swarm_harness.hub_manager import HubManager
from swarm_harness.inbox import Inbox
from swarm_harness.llm_proxy import GPUTurnScheduler, LLMProxyError, LLMProxyService
from swarm_harness.lounge import Lounge
from swarm_harness.mattermost import MattermostClient, MattermostError
from swarm_harness.mm_bridge import MattermostBridge, WebSocketFactory
from swarm_harness.mm_provision import MattermostNotConfigured, MattermostProvisioner
from swarm_harness.models import (
    AgentEventCreate,
    KNOWN_ROLES,
    ChatPostRequest,
    EnrollRequest,
    EnrollResponse,
    EnrollmentTokenCreate,
    Machine,
    LoungeSettings,
    LoungeTurnRequest,
    MachineUpdate,
    ServerTokenRequest,
    MemoryUpsert,
    PartWaysRequest,
    RoleUpdate,
    Character,
    CharacterArchiveRequest,
    CharacterBindRequest,
    CharacterCloneRequest,
    CharacterCreate,
    CharacterGenerateRequest,
    CharacterUpdate,
    SSHDeployRequest,
    SpawnRequest,
    Team,
    TeamAssignment,
    TeamAssignmentCreate,
    TeamChannelRequest,
    TeamConfig,
    TeamCreate,
    TeamUpdate,
)
from swarm_harness.naming import DEFAULT_THEME, THEMES
from swarm_harness.org_graph import build_org_snapshot
from swarm_harness.phonebook import MAX_IMPORT_BYTES, PhoneBook
from swarm_harness.role_tools import RoleTools
from swarm_harness.semaphore import SemaphoreClient, SemaphoreError
from swarm_harness.staffing import Staffing
from swarm_harness.team_chat import TeamChat
from swarm_harness.temp_machines import TempMachines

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
    avatar_dir: str | None = None,
    artifacts_dir: str | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    mm_transport: httpx.AsyncBaseTransport | None = None,
    mm_ws_factory: WebSocketFactory | None = None,
    semaphore_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    env = EnvSettings()
    effective_db_path = db_path if db_path is not None else env.db_path

    db = Database(effective_db_path)
    phonebook = PhoneBook(
        db, avatar_dir or env.avatar_dir or Path(effective_db_path).parent / "avatars"
    )
    event_bus = EventBus()
    if artifacts_dir:
        eff_artifacts_dir = Path(artifacts_dir)
    elif effective_db_path == ":memory:":
        eff_artifacts_dir = Path(f"/tmp/swarm-artifacts-{id(db)}")
    else:
        eff_artifacts_dir = Path(effective_db_path).parent / "artifacts"
    artifact_store = ArtifactStore(db, eff_artifacts_dir, event_bus)
    scheduler = GPUTurnScheduler(event_bus=event_bus)
    llm_proxy = LLMProxyService(
        db=db,
        scheduler=scheduler,
        event_bus=event_bus,
        transport=llm_transport,
    )
    mm_client = MattermostClient(env.mm_base_url, transport=mm_transport)
    mm_bridge = MattermostBridge(db, mm_client, event_bus, ws_factory=mm_ws_factory)
    mm = MattermostProvisioner(db, mm_client, mm_bridge, env, phonebook.avatar_dir)
    team_chat = TeamChat(db, mm_client, mm_bridge.store, mm)
    hub = HubManager(
        db=db,
        scheduler=scheduler,
        event_bus=event_bus,
        inbox=Inbox(db, mm_bridge.store),
        chat=team_chat,
        model_hint=llm_proxy.cached_model,
    )
    mm_bridge.on_unread = hub.wake_character
    staffing = Staffing(db, phonebook, mm, team_chat, hub, event_bus)
    temp_machines = TempMachines(
        db, SemaphoreClient(transport=semaphore_transport), staffing, event_bus
    )
    housekeeping = Housekeeping(db, mm)
    role_tools = RoleTools(db, staffing, temp_machines, mm_bridge, event_bus, artifacts=artifact_store)
    lounge = Lounge(db, mm_bridge, scheduler, llm_proxy, event_bus)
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
        mm_bridge.start()
        lounge.start()
        temp_machines.start()
        housekeeping.start()
        try:
            yield
        finally:
            await housekeeping.stop()
            await temp_machines.stop()
            await lounge.stop()
            await mm_bridge.stop()
            await mm_client.close()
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
    app.state.phonebook = phonebook
    app.state.mm_bridge = mm_bridge
    app.state.lounge = lounge
    app.state.temp_machines = temp_machines
    app.state.housekeeping = housekeeping
    app.state.artifact_store = artifact_store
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
        client_ip = req.ip_address or (request.client.host if request.client else "")
        try:
            reserved = await temp_machines.enroll(req, client_ip)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        if reserved:
            event_bus.publish("machine_enrolled", reserved[0].model_dump())
            return EnrollResponse(machine_id=reserved[0].id, machine_token=reserved[1])
        tok = await db.validate_and_consume_enrollment_token(req.enrollment_token)
        if not tok:
            raise HTTPException(
                status_code=401, detail="Invalid, expired, or revoked enrollment token"
            )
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
        await db.mark_temp_machine_connected(mach.id)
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
            db_scope = "character"
            owner_id = asg.character_id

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
        return await hub.send_chat(mach.id, content, str(payload.get("channel") or ""))

    @app.post("/api/spoke/wake")
    async def spoke_wake_self(
        payload: dict[str, Any] | None = None,
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        """Allow a machine (e.g. from local cron/systemd) to wake its own active agent."""
        asg = await db.get_active_assignment_for_machine(mach.id)
        if not asg:
            raise HTTPException(status_code=409, detail="Machine has no active assignment")
        note = str((payload or {}).get("note") or "").strip()[:2000]
        sent = await hub.wake_self(mach.id, note=note)
        return {"ok": True, "sent": sent, "assignment_id": asg.id}

    @app.post("/api/spoke/tool")
    async def spoke_run_tool(
        payload: dict[str, Any],
        request: Request,
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        """Tools a character has through its role, e.g. a coordinator adding a teammate."""
        args = payload.get("arguments")
        return await role_tools.run(
            mach.id,
            str(payload.get("name") or ""),
            args if isinstance(args, dict) else {},
            turn_id=str(payload.get("turn_id") or ""),
            hub_url=_resolve_hub_url(request, await db.get_config(), env),
        )

    async def _require_spoke_artifact_caller(
        mach: Machine,
    ) -> tuple[Character, TeamAssignment]:
        asg = await db.get_active_assignment_for_machine(mach.id)
        char = await db.get_character(asg.character_id) if asg else None
        if not asg or not char:
            raise HTTPException(status_code=409, detail="Machine has no active assignment")
        if "team_artifacts" not in char.roles:
            raise HTTPException(
                status_code=403,
                detail="Character does not hold the 'team_artifacts' role",
            )
        team = await db.get_team(asg.team_id)
        cfg = await db.get_config()
        if cfg.global_paused or not team or team.status != "active":
            raise HTTPException(status_code=409, detail="Team or Hub is currently paused")
        return char, asg

    @app.post("/api/spoke/artifacts")
    async def spoke_put_artifact(
        request: Request,
        path: str = Query(...),
        description: str = Query(default=""),
        content_type: str = Query(default=""),
        turn_id: str = Query(default=""),
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        """Zero-token binary upload from a Spoke directly to the team file store."""
        char, asg = await _require_spoke_artifact_caller(mach)
        try:
            team, rel_path = await artifact_store.resolve_for_caller(char, asg, path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_ARTIFACT_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Artifact exceeds maximum size of {fmt_size(MAX_ARTIFACT_BYTES)}",
                )
            chunks.append(chunk)
        data = b"".join(chunks)
        try:
            art = await artifact_store.put_artifact(
                team,
                rel_path,
                data,
                description=description,
                content_type=content_type,
                uploaded_by_character_id=char.id,
                uploaded_by_callsign=char.mm_username or asg.callsign,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        hub_url = _resolve_hub_url(request, await db.get_config(), env)
        ev = await db.insert_agent_event(
            machine_id=mach.id,
            team_id=asg.team_id,
            assignment_id=asg.id,
            turn_id=turn_id or None,
            event_type="hub_tool",
            payload={
                "callsign": asg.callsign,
                "tool": "artifact_put",
                "arguments": {"path": art.canonical_path, "size_bytes": art.size_bytes},
                "ok": True,
                "result": f"Saved {art.canonical_path} (rev {art.revision})",
            },
        )
        event_bus.publish("agent_event", ev.model_dump())
        return {**art.model_dump(), "full_url": f"{hub_url}{art.url}"}

    @app.get("/api/spoke/artifacts/download")
    async def spoke_get_artifact(
        path: str = Query(...),
        turn_id: str = Query(default=""),
        mach: Machine = Depends(require_spoke_machine),
    ) -> Response:
        """Zero-token binary download from the team file store to a Spoke."""
        char, asg = await _require_spoke_artifact_caller(mach)
        try:
            team, rel_path = await artifact_store.resolve_for_caller(char, asg, path)
            art, data = await artifact_store.get_artifact(team, rel_path)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ev = await db.insert_agent_event(
            machine_id=mach.id,
            team_id=asg.team_id,
            assignment_id=asg.id,
            turn_id=turn_id or None,
            event_type="hub_tool",
            payload={
                "callsign": asg.callsign,
                "tool": "artifact_get",
                "arguments": {"path": art.canonical_path},
                "ok": True,
                "result": f"Fetched {art.canonical_path} ({fmt_size(art.size_bytes)}, rev {art.revision})",
            },
        )
        event_bus.publish("agent_event", ev.model_dump())
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={
                "X-Artifact-Canonical-Path": art.canonical_path,
                "X-Artifact-Content-Type": art.content_type,
                "X-Artifact-Revision": str(art.revision),
                "X-Artifact-Size": str(art.size_bytes),
            },
        )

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

    @app.post("/api/spoke/turns/{turn_id}/step")
    async def spoke_begin_step(
        turn_id: str,
        payload: dict[str, Any],
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        """Before every LLM call: wait for the GPU, then receive unread messages."""
        return await hub.begin_step(mach.id, turn_id, payload.get("ack"))

    @app.post("/api/spoke/turns/{turn_id}/release")
    async def spoke_release_turn(
        turn_id: str,
        payload: dict[str, Any],
        mach: Machine = Depends(require_spoke_machine),
    ) -> dict[str, Any]:
        if asg := await db.get_active_assignment_for_machine(mach.id):
            await hub.inbox.acknowledge(asg, payload.get("ack"))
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
        character_id: str | None = None
        callsign: str | None = None

        asg = None
        if assignment_id:
            asg = await db.get_assignment(assignment_id)
        elif machine_id:
            asg = await db.get_active_assignment_for_machine(machine_id)

        if asg:
            assignment_id = asg.id
            team_id = team_id or asg.team_id
            character_id = asg.character_id
            callsign = asg.callsign

        cfg = await db.get_config()
        try:
            result = await llm_proxy.proxy_chat_completion(
                cfg,
                body,
                team_id=team_id,
                assignment_id=assignment_id,
                machine_id=machine_id,
                character_id=character_id,
                callsign=callsign,
                turn_id=x_swarm_turn_id,
                step_index=x_swarm_step_index,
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

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        await db.get_config()  # fails if the database is unusable
        return {"ok": True}

    @app.get("/api/gpu-status")
    async def api_gpu_status() -> dict[str, Any]:
        return scheduler.get_status().model_dump()

    @app.post("/api/global-pause")
    async def api_global_pause(payload: dict[str, Any]) -> dict[str, Any]:
        paused = bool(payload.get("paused", True))
        await hub.set_global_paused(paused)
        return {"global_paused": paused}

    # --- Phone Book characters ---
    async def _require_character(character_id: str) -> Character:
        char = await db.get_character(character_id)
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        return char

    def _mm_http_error(exc: MattermostError) -> HTTPException:
        status = 409 if isinstance(exc, MattermostNotConfigured) else 502
        return HTTPException(status_code=status, detail=str(exc))

    @app.post("/api/characters/{character_id}/mattermost")
    async def api_connect_mattermost(character_id: str) -> dict[str, Any]:
        """Give a character its own Mattermost bot, or re-enable the one it has."""
        await _require_character(character_id)
        try:
            return (await mm.provision(character_id)).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except MattermostError as exc:
            raise _mm_http_error(exc) from exc

    async def _read_upload(request: Request) -> bytes:
        """Read a multipart `file` field, or the raw request body."""
        if int(request.headers.get("content-length") or 0) > MAX_IMPORT_BYTES + 65536:
            raise HTTPException(status_code=413, detail="File is larger than 20 MB")
        if request.headers.get("content-type", "").startswith("multipart/form-data"):
            async with request.form() as form:
                upload = form.get("file")
                if upload is None or isinstance(upload, str):
                    raise HTTPException(status_code=400, detail="Missing 'file' upload")
                return await upload.read()
        return await request.body()

    @app.get("/api/characters")
    async def api_list_characters(
        include_archived: bool = Query(default=False),
    ) -> list[dict[str, Any]]:
        chars = await db.list_characters(status=None if include_archived else "active")
        return [c.model_dump() for c in chars]

    @app.post("/api/characters")
    async def api_create_character(data: CharacterCreate) -> dict[str, Any]:
        return (await db.create_character(data)).model_dump()

    @app.post("/api/characters/import")
    async def api_import_character(request: Request) -> dict[str, Any]:
        raw = await _read_upload(request)
        try:
            char, requested_roles = await phonebook.import_card(raw)
        except CardParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**char.model_dump(), "requested_roles": requested_roles}

    @app.post("/api/characters/generate")
    async def api_generate_character(data: CharacterGenerateRequest) -> dict[str, Any]:
        """Draft a card with the LLM. The draft is returned for review, not saved."""
        try:
            card = await generate_character_card(
                data.prompt, llm_proxy, await db.get_config(), data.style_hint
            )
        except LLMProxyError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return card.model_dump()

    @app.get("/api/characters/{character_id}")
    async def api_get_character(character_id: str) -> dict[str, Any]:
        char = await _require_character(character_id)
        mems = await db.list_memories("character", character_id)
        return {**char.model_dump(), "memories": [m.model_dump() for m in mems]}

    @app.patch("/api/characters/{character_id}")
    async def api_update_character(
        character_id: str, data: CharacterUpdate
    ) -> dict[str, Any]:
        before = await db.get_character(character_id)
        try:
            char = await db.update_character(character_id, data)
        except ValidationError as exc:
            detail = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise HTTPException(status_code=422, detail=detail) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not char:
            raise HTTPException(status_code=404, detail="Character not found")
        if before and before.roles != char.roles and char.active_machine_id:
            await hub.send_frame(char.active_machine_id, {"type": "refresh"})  # its tools changed
        return char.model_dump()

    @app.delete("/api/characters/{character_id}")
    async def api_delete_character(character_id: str) -> dict[str, Any]:
        char = await _require_character(character_id)
        try:
            await phonebook.delete(character_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"deleted": True, "warning": await staffing.retire_bot(char)}

    @app.put("/api/characters/{character_id}/avatar")
    async def api_set_avatar(character_id: str, request: Request) -> dict[str, Any]:
        char = await _require_character(character_id)
        if char.status == "archived":
            raise HTTPException(status_code=409, detail="Archived clones are read-only")
        try:
            await phonebook.set_avatar(character_id, await _read_upload(request))
        except CardParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return (await _require_character(character_id)).model_dump()

    @app.get("/avatars/{character_id}.png")
    async def get_avatar(character_id: str) -> Response:
        char = await _require_character(character_id)
        return Response(
            load_avatar_bytes(char, phonebook.avatar_dir),
            media_type="image/png",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/characters/{character_id}/export")
    async def api_export_character(
        character_id: str,
        format: Literal["bundle", "card", "png"] = Query(default="bundle"),
    ) -> Response:
        """bundle = Hub backup with memories; card/png = SillyTavern, without memories."""
        char = await _require_character(character_id)
        slug = re.sub(r"[^a-z0-9]+", "-", char.name.lower()).strip("-") or "character"
        if format == "png":
            return Response(
                export_character_card_png(char, phonebook.avatar_dir),
                media_type="image/png",
                headers={"Content-Disposition": f'attachment; filename="{slug}.png"'},
            )
        if format == "card":
            payload, suffix = build_card_payload(char), "card"
        else:
            payload, suffix = await phonebook.export_bundle(char), "bundle"
        return JSONResponse(
            payload,
            headers={
                "Content-Disposition": f'attachment; filename="{slug}.{suffix}.json"'
            },
        )

    @app.post("/api/characters/{character_id}/clone")
    async def api_clone_character(
        character_id: str, data: CharacterCloneRequest
    ) -> dict[str, Any]:
        try:
            clone = await phonebook.clone(
                character_id, name=data.name, theme=data.theme, note=data.note
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="Character not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        event_bus.publish("character_cloned", {"id": clone.id, "name": clone.name})
        return clone.model_dump()

    @app.post("/api/characters/{character_id}/archive")
    async def api_archive_character(
        character_id: str, data: CharacterArchiveRequest | None = None
    ) -> dict[str, Any]:
        char = await _require_character(character_id)
        if not char.is_clone:
            raise HTTPException(
                status_code=409,
                detail="Only clones can be archived; unassign the character instead",
            )
        try:
            archive, warning = await staffing.part_ways(char, data.reason if data else "")
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        assert archive is not None
        return {**archive.model_dump(), "warning": warning}

    @app.get("/api/characters/{character_id}/archive")
    async def api_get_archive(character_id: str) -> dict[str, Any]:
        archive = await db.get_character_archive(character_id)
        if not archive:
            raise HTTPException(status_code=404, detail="No archive for this character")
        return archive.model_dump()

    # --- Lounge ---
    @app.get("/api/lounge")
    async def api_lounge_status() -> dict[str, Any]:
        return await lounge.status()

    @app.patch("/api/lounge/settings")
    async def api_lounge_settings(data: LoungeSettings) -> dict[str, Any]:
        cfg = await db.get_config()
        changes = data.model_dump(exclude_none=True)
        try:
            cfg = HubConfig.model_validate({**cfg.model_dump(), **changes})
        except ValidationError as exc:
            detail = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors())
            raise HTTPException(status_code=422, detail=detail) from exc
        await db.save_config(cfg)
        return {name: getattr(cfg, name) for name in LoungeSettings.model_fields}

    @app.post("/api/lounge/turn")
    async def api_lounge_turn(data: LoungeTurnRequest) -> dict[str, Any]:
        return await lounge.take_turn(data.character_id)

    # --- Mattermost ---
    @app.get("/api/mattermost/status")
    async def api_mm_status() -> dict[str, Any]:
        return {
            "base_url": (await db.get_config()).mm_base_url,
            "has_admin_token": bool(await mm.admin_token()),
            "connections": mm_bridge.status(),
        }

    @app.post("/api/mattermost/check")
    async def api_mm_check() -> dict[str, Any]:
        return await mm.check()

    @app.put("/api/mattermost/admin-token")
    async def api_mm_set_token(data: ServerTokenRequest) -> dict[str, Any]:
        base_url = (await db.get_config()).mm_base_url.strip().rstrip("/")
        await db.set_mm_admin_token(data.token.strip(), base_url)
        return {"has_admin_token": bool(await mm.admin_token())}

    @app.delete("/api/mattermost/admin-token")
    async def api_mm_clear_token() -> dict[str, Any]:
        await db.set_mm_admin_token("", "")
        return {"has_admin_token": bool(await mm.admin_token())}

    # --- Temporary machines ---
    @app.get("/api/temp-machines")
    async def api_list_temp_machines() -> list[dict[str, Any]]:
        return [tm.model_dump() for tm in await db.list_temp_machines()]

    @app.post("/api/teams/{team_id}/spawn")
    async def api_spawn_member(
        team_id: str, data: SpawnRequest, request: Request
    ) -> dict[str, Any]:
        """Clone a character onto a new temporary machine that joins the team."""
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        try:
            tm, _ = await temp_machines.spawn(
                team,
                data.character_id,
                name=data.clone_name,
                note=data.local_note,
                hub_url=_resolve_hub_url(request, await db.get_config(), env),
            )
        except MattermostError as exc:
            raise _mm_http_error(exc) from exc
        except SemaphoreError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (LookupError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return tm.model_dump()

    @app.delete("/api/temp-machines/{temp_id}")
    async def api_cancel_temp_machine(
        temp_id: str, forget: bool = Query(default=False)
    ) -> dict[str, Any]:
        """Cancel one that hasn't arrived. `forget` drops one that can't be destroyed."""
        try:
            await temp_machines.cancel(temp_id, forget=forget)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True}

    @app.put("/api/semaphore/token")
    async def api_semaphore_set_token(data: ServerTokenRequest) -> dict[str, Any]:
        base_url = (await db.get_config()).semaphore_url
        await db.set_server_token("semaphore_token", data.token.strip(), base_url)
        return {"ok": True}

    @app.post("/api/semaphore/check")
    async def api_semaphore_check(request: Request) -> dict[str, Any]:
        return await temp_machines.check(_resolve_hub_url(request, await db.get_config(), env))

    # --- Memories ---
    @app.get("/api/memories")
    async def api_list_memories(
        scope: str = Query(default="character"),
        owner_id: str = Query(...),
    ) -> list[dict[str, Any]]:
        return [m.model_dump() for m in await db.list_memories(scope, owner_id)]

    @app.post("/api/memories")
    async def api_upsert_memory(data: MemoryUpsert) -> dict[str, Any]:
        try:
            item = await db.upsert_memory(
                data.scope,
                data.owner_id,
                data.key,
                data.value,
                updated_by_machine_id=data.updated_by_machine_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        event_bus.publish("memory_updated", item.model_dump())
        return item.model_dump()

    @app.delete("/api/memories/{memory_id}")
    async def api_delete_memory(memory_id: str) -> dict[str, Any]:
        try:
            ok = await db.delete_memory_by_id(memory_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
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
        await staffing.dissolve_team(team_id, reason="Team deleted")
        ok = await db.delete_team(team_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Team not found")
        artifact_store.delete_team_artifacts(team_id)
        return {"deleted": True}

    # --- Team Artifacts (Operator REST + Safe Browser Serving) ---

    @app.get("/api/teams/{team_id}/artifacts")
    async def api_list_team_artifacts(team_id: str) -> list[dict[str, Any]]:
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        return [a.model_dump() for a in await artifact_store.list_artifacts(team)]

    @app.post("/api/teams/{team_id}/artifacts")
    async def api_upload_team_artifact(
        team_id: str,
        request: Request,
        path: str = Query(default=""),
        description: str = Query(default=""),
    ) -> dict[str, Any]:
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        ctype_hdr = (request.headers.get("content-type") or "").lower()
        if ctype_hdr.startswith("application/json"):
            body = await request.json()
            target_path = str(body.get("path") or path).strip()
            desc = str(body.get("description") or description).strip()
            data = str(body.get("content") or "").encode("utf-8")
        else:
            target_path = path.strip()
            desc = description.strip()
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_ARTIFACT_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Artifact exceeds maximum size of {fmt_size(MAX_ARTIFACT_BYTES)}",
                    )
                chunks.append(chunk)
            data = b"".join(chunks)
        try:
            art = await artifact_store.put_artifact(
                team,
                target_path,
                data,
                description=desc,
                uploaded_by_callsign="operator",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return art.model_dump()

    @app.delete("/api/teams/{team_id}/artifacts/{rel_path:path}")
    async def api_delete_team_artifact(team_id: str, rel_path: str) -> dict[str, Any]:
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        try:
            deleted = await artifact_store.delete_artifact(team, rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return {"deleted": True}

    @app.get("/artifacts/{team_slug_param}/{rel_path:path}")
    async def serve_artifact(
        team_slug_param: str,
        rel_path: str,
        download: int = Query(default=0),
    ) -> Response:
        team = await artifact_store.find_team_by_slug(team_slug_param)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        try:
            validate_rel_path(rel_path)
            art, data = await artifact_store.get_artifact(team, rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        headers: dict[str, str] = {"X-Content-Type-Options": "nosniff"}
        fname = Path(art.path).name.replace('"', "")
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{fname}"'
        elif is_sandboxed_mime(art.content_type):
            headers["Content-Security-Policy"] = "sandbox allow-scripts"
        return Response(content=data, media_type=art.content_type, headers=headers)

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
        released, warnings = await staffing.dissolve_team(team_id)
        return {
            "status": "dissolved",
            "released_machines": [a.machine_id for a in released],
            "warnings": warnings,
        }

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
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        return (await _assign(team, data)).model_dump()

    async def _assign(team: Team, data: TeamAssignmentCreate) -> TeamAssignment:
        try:
            return await staffing.assign(team, data)
        except MattermostError as exc:
            raise _mm_http_error(exc) from exc
        except (LookupError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/characters/{character_id}/bind")
    async def api_bind_character(character_id: str, data: CharacterBindRequest) -> dict[str, Any]:
        """Move a character onto a machine on its own, without a team to compose."""
        char = await _require_character(character_id)
        team = await db.create_team(
            TeamCreate(
                name=(data.clone_name if data.clone else "") or char.effective_name,
                goal=data.goal,
                mode="persistent",
                config=TeamConfig(solo=True),
            )
        )
        try:
            asg = await _assign(
                team,
                TeamAssignmentCreate(
                    machine_id=data.machine_id,
                    character_id=character_id,
                    clone=data.clone,
                    clone_name=data.clone_name,
                ),
            )
        except HTTPException:
            await db.delete_team(team.id)
            raise
        if data.clone:
            await db.update_team(team.id, TeamUpdate(name=asg.character_name))
        # With nothing to do yet it waits quietly for a DM or mention
        await hub.start_team(team.id, wake=bool(data.goal.strip()))
        return asg.model_dump()

    @app.post("/api/teams/{team_id}/mattermost")
    async def api_connect_team(
        team_id: str, data: TeamChannelRequest, request: Request
    ) -> dict[str, Any]:
        """Move a team's chat to its own Mattermost channel."""
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        hub_url = _resolve_hub_url(request, await db.get_config(), env)
        try:
            team = await team_chat.connect_team(team, channel=data.channel, hub_url=hub_url)
        except (LookupError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except MattermostError as exc:
            raise _mm_http_error(exc) from exc
        await hub.refresh_team(team_id)
        return team.model_dump()

    @app.delete("/api/assignments/{assignment_id}")
    async def api_unassign(assignment_id: str) -> dict[str, Any]:
        res = await staffing.unassign(assignment_id)
        if not res:
            raise HTTPException(status_code=404, detail="Assignment not found")
        return res.model_dump()

    @app.post("/api/assignments/{assignment_id}/part-ways")
    async def api_part_ways(assignment_id: str, data: PartWaysRequest) -> dict[str, Any]:
        """Release a member for good: a clone is archived, anyone else just unassigned."""
        asg = await db.get_assignment(assignment_id)
        if not asg or asg.status != "active":
            raise HTTPException(status_code=404, detail="Assignment not found")
        archive, warning = await staffing.part_ways(
            await _require_character(asg.character_id), data.reason
        )
        return {"archived": archive is not None, "warning": warning}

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
        if team.mm_channel_id:
            raise HTTPException(
                status_code=409, detail=f"This team talks in #{team.mm_channel_name} on Mattermost"
            )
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

    @app.get("/api/org")
    async def api_org_graph() -> dict[str, Any]:
        return await build_org_snapshot(db, mm_bridge.store, hub.is_connected)

    # --- Roles Registry (Roles -> Tools -> Instructions) ---

    async def _refresh_spokes_for_role(role_id: str, applies_to_all: bool) -> int:
        refreshed = 0
        for mid in hub.connected_machine_ids():
            asg = await db.get_active_assignment_for_machine(mid)
            if not asg:
                continue
            if applies_to_all:
                await hub.send_frame(mid, {"type": "refresh"})
                refreshed += 1
            else:
                char = await db.get_character(asg.character_id)
                if char and role_id in char.roles:
                    await hub.send_frame(mid, {"type": "refresh"})
                    refreshed += 1
        return refreshed

    @app.get("/api/roles")
    async def api_list_roles() -> list[dict[str, Any]]:
        cfg = await db.get_config()
        return [r.model_dump() for r in await db.list_roles(cfg)]

    @app.get("/api/roles/{role_id}")
    async def api_get_role(role_id: str) -> dict[str, Any]:
        cfg = await db.get_config()
        role = await db.get_role(role_id, cfg)
        if not role:
            raise HTTPException(status_code=404, detail="Role not found")
        return role.model_dump()

    @app.put("/api/roles/{role_id}")
    async def api_update_role(role_id: str, data: RoleUpdate) -> dict[str, Any]:
        cfg = await db.get_config()
        role = await db.update_role(role_id, data, cfg)
        if not role:
            raise HTTPException(status_code=404, detail="Role not found")
        refreshed = await _refresh_spokes_for_role(role.id, role.applies_to_all)
        event_bus.publish("role_updated", {"role_id": role.id, "refreshed_spokes": refreshed})
        return {**role.model_dump(), "refreshed_spokes": refreshed}

    @app.post("/api/roles/{role_id}/reset")
    async def api_reset_role(role_id: str) -> dict[str, Any]:
        cfg = await db.get_config()
        role = await db.reset_role(role_id, cfg)
        if not role:
            raise HTTPException(status_code=404, detail="Built-in role not found")
        refreshed = await _refresh_spokes_for_role(role.id, role.applies_to_all)
        event_bus.publish("role_updated", {"role_id": role.id, "refreshed_spokes": refreshed})
        return {**role.model_dump(), "refreshed_spokes": refreshed}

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
        # Settings the caller left out (such as the Lounge's) keep their value
        current = await db.get_config()
        saved = await db.save_config(current.model_copy(update=cfg.model_dump(exclude_unset=True)))
        scheduler.configure(
            max_concurrent=saved.max_concurrent_llm,
            lease_idle_yield_seconds=saved.lease_idle_yield_seconds,
            global_paused=saved.global_paused,
        )
        mm_bridge.refresh()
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
        characters = await db.list_characters()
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
                "characters": characters,
                "recent_calls": recent_calls,
            }
        )
        return templates.TemplateResponse(request, "dashboard.html", ctx)

    @app.get("/org", response_class=HTMLResponse)
    async def page_org(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "org")
        ctx["org"] = await build_org_snapshot(db, mm_bridge.store, hub.is_connected)
        return templates.TemplateResponse(request, "org.html", ctx)

    @app.get("/roles", response_class=HTMLResponse)
    async def page_roles(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "roles")
        ctx["roles"] = await db.list_roles(ctx["cfg"])
        return templates.TemplateResponse(request, "roles.html", ctx)

    @app.get("/teams/{team_id}", response_class=HTMLResponse)
    async def page_team(request: Request, team_id: str) -> HTMLResponse:
        team = await db.get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="Team not found")
        ctx = await _base_ctx(request, "dashboard")
        assignments = await db.list_team_assignments(team_id, active_only=True)
        if team.mm_channel_id:
            chats = [
                {
                    "sender_type": "agent" if m.is_bot else "operator",
                    "sender_name": m.username,
                    "content": m.content,
                }
                for m in await mm_bridge.store.list_recent([team.mm_channel_id], limit=250)
            ]
        else:
            chats = await db.list_chat_messages(team_id, limit=250, newest=True)
        events = await db.list_agent_events(team_id=team_id, limit=150)
        machines = await db.list_machines()
        available_machines = [
            m for m in machines if not m.current_assignment_id and m.lifecycle == "persistent"
        ]
        characters = await db.list_characters()
        team_memories = await db.list_memories("team", team_id)
        team_artifacts = await artifact_store.list_artifacts(team)
        ctx.update(
            {
                "team": team,
                "assignments": assignments,
                "chats": chats,
                "events": events,
                "available_machines": available_machines,
                "characters": characters,
                "team_memories": team_memories,
                "team_artifacts": team_artifacts,
                "managed": {m.id for m in machines if m.lifecycle != "persistent"},
                "coming": [
                    tm
                    for tm in await db.list_temp_machines()
                    if tm.team_id == team_id and tm.status == "pending"
                ],
                "former_members": [
                    (await db.get_character(a.character_id), a)
                    for a in await db.list_team_archives(team_id)
                ],
                "coordinator": await db.get_character(team.created_by_character_id or ""),
            }
        )
        return templates.TemplateResponse(request, "team.html", ctx)

    @app.get("/personalities", include_in_schema=False)
    async def redirect_personalities() -> RedirectResponse:
        return RedirectResponse("/phonebook", status_code=308)

    @app.get("/phonebook", response_class=HTMLResponse)
    async def page_phonebook(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "phonebook")
        ctx["mm_status"] = mm_bridge.status()
        characters = await db.list_characters(is_clone=False)
        clone_counts = Counter(
            c.parent_character_id for c in await db.list_characters(is_clone=True)
        )
        ctx.update(
            {
                "characters": characters,
                "clone_counts": clone_counts,
                "free_machines": [
                    m
                    for m in await db.list_machines()
                    if not m.current_assignment_id and m.lifecycle == "persistent"
                ],
                "mem_map": {
                    c.id: await db.list_memories("character", c.id) for c in characters
                },
                "roles": [r for r in await db.list_roles(ctx["cfg"]) if not r.applies_to_all],
                "themes": list(THEMES),
                "default_theme": DEFAULT_THEME,
            }
        )
        return templates.TemplateResponse(request, "phonebook.html", ctx)

    @app.get("/clones", response_class=HTMLResponse)
    async def page_clones(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "clones")
        ctx["mm_status"] = mm_bridge.status()
        everyone = await db.list_characters(status=None)
        clones = [c for c in everyone if c.is_clone]
        ctx.update(
            {
                "names": {c.id: c.name for c in everyone},
                "live": [c for c in clones if c.status == "active"],
                "archived": sorted(
                    (c for c in clones if c.status == "archived"),
                    key=lambda c: c.archived_at or 0.0,
                    reverse=True,
                ),
                "mem_map": {
                    c.id: await db.list_memories("character", c.id) for c in clones
                },
                "archives": {
                    c.id: await db.get_character_archive(c.id)
                    for c in clones
                    if c.status == "archived"
                },
            }
        )
        return templates.TemplateResponse(request, "clones.html", ctx)

    @app.get("/lounge", response_class=HTMLResponse)
    async def page_lounge(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "lounge.html", await _base_ctx(request, "lounge"))

    @app.get("/machines", response_class=HTMLResponse)
    async def page_machines(request: Request) -> HTMLResponse:
        ctx = await _base_ctx(request, "machines")
        machines = await db.list_machines()
        tokens = await db.list_enrollment_tokens()
        active_token = next((t for t in tokens if not t.revoked and t.raw_token), None)
        ctx.update(
            {
                "machines": machines,
                "temp_machines": await db.list_temp_machines(),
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
        ctx["used_mb"] = round(await db.used_mb())
        ctx["has_mm_token"] = bool(await mm.admin_token())
        ctx["has_semaphore_token"] = bool(
            await db.get_server_token("semaphore_token", ctx["cfg"].semaphore_url)
        )
        return templates.TemplateResponse(request, "config.html", ctx)

    return app
