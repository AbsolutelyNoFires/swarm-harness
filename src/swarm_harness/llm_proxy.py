"""OpenAI-compatible Hub LLM Proxy with KV-cache-respecting GPU Turn-Lease Scheduler."""

from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx

from swarm_harness.config import HubConfig
from swarm_harness.db import Database
from swarm_harness.events import EventBus
from swarm_harness.llm_format import (
    extract_thinking_and_content,
    extract_tool_calls,
    extract_usage_and_timings,
    normalize_messages,
    resolve_format_mode,
)
from swarm_harness.models import GPULeaseInfo, GPUQueueEntry, GPUQueueStatus


class LLMProxyError(Exception):
    """Raised when an upstream LLM error or policy rejection occurs."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_type: str = "upstream_error",
        call_id: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.call_id = call_id


@dataclasses.dataclass
class _ActiveLease:
    turn_id: str
    machine_id: str | None
    team_id: str | None
    assignment_id: str | None
    callsign: str | None
    acquired_at: float
    last_activity_at: float
    last_activity_mono: float
    step_index: int = 0
    in_flight: bool = False
    revoked: bool = False  # its machine left mid-call; release as soon as the call ends
    background: bool = False  # idle chat, which doesn't count as work
    crunch_started_at: float | None = None
    step_lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)


@dataclasses.dataclass
class _Waiter:
    turn_id: str
    machine_id: str | None
    team_id: str | None
    assignment_id: str | None
    callsign: str | None
    enqueued_at: float
    last_seen_at: float
    listeners: int = 0  # requests currently blocked on this waiter
    event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    cancelled: bool = False


class TurnCancelled(LLMProxyError):
    """The turn was taken out of the GPU queue, e.g. because its machine was unassigned."""

    def __init__(self) -> None:
        super().__init__(
            "Turn was removed from the GPU queue", status_code=409, error_type="turn_cancelled"
        )


# A queued turn whose spoke has stopped asking about it is dropped after this long
WAITER_STALE_SECONDS = 45.0


class GPUTurnScheduler:
    """First-come-first-served GPU scheduler with turn-affinity leases.

    Keeps a single agent's multi-step tool loop (`tool -> tool -> chat -> end`) sticky
    on the GPU so its KV-cache prefix stays hot across steps, while automatically
    yielding an idle lease after `lease_idle_yield_seconds` if another agent is waiting.
    An agent that lost its lease this way rejoins at the back of the queue.
    """

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._event_bus = event_bus
        self._state_lock = asyncio.Lock()
        self._active: dict[str, _ActiveLease] = {}
        self._waiters: list[_Waiter] = []
        self._last_work_at = float("-inf")
        self._reaper_task: asyncio.Task[None] | None = None
        self._lease_idle_yield_seconds: float = 30.0
        self._max_concurrent: int = 1
        self._global_paused: bool = False

        # Last observed KV-cache & latency metrics for UI banner
        self.last_prompt_tokens: int | None = None
        self.last_cache_tokens: int | None = None
        self.last_duration_ms: float | None = None

    def configure(
        self,
        *,
        max_concurrent: int,
        lease_idle_yield_seconds: float,
        global_paused: bool,
    ) -> None:
        self._max_concurrent = max(1, int(max_concurrent))
        self._lease_idle_yield_seconds = max(0.05, float(lease_idle_yield_seconds))
        self._global_paused = bool(global_paused)
        self._publish_status()

    def start(self) -> None:
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(self._reaper_loop())

    async def stop(self) -> None:
        if self._reaper_task and not self._reaper_task.done():
            self._reaper_task.cancel()
            try:
                await self._reaper_task
            except asyncio.CancelledError:
                pass
        self._reaper_task = None

    async def _reaper_loop(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            await self.reap_idle_leases()

    async def reap_idle_leases(self) -> list[str]:
        """Yield expired idle leases to waiting turns. Returns the turns that lost theirs."""
        async with self._state_lock:
            if not self._waiters:
                return []
            before = len(self._waiters)
            yielded = self._dispatch_locked()
            changed = bool(yielded) or len(self._waiters) != before
        if changed:
            self._publish_status()
        return yielded

    def _end_lease_locked(self, turn_id: str) -> bool:
        lease = self._active.pop(turn_id, None)
        if lease and not lease.background:
            self._last_work_at = time.monotonic()
        return lease is not None

    @property
    def has_waiting(self) -> bool:
        return bool(self._waiters)

    async def try_acquire_idle(
        self, turn_id: str, *, callsign: str, quiet_seconds: float = 0.0
    ) -> bool:
        """Take the GPU for idle chat, without ever queueing for it.

        Only succeeds if nobody is using or waiting for the GPU, and nobody has been for
        `quiet_seconds`. The holder should give up its turn once `has_waiting` is true.
        """
        async with self._state_lock:
            now = time.monotonic()
            if (
                self._global_paused
                or self._active
                or self._waiters
                or now - self._last_work_at < quiet_seconds
            ):
                return False
            self._active[turn_id] = _ActiveLease(
                turn_id=turn_id,
                machine_id=None,
                team_id=None,
                assignment_id=None,
                callsign=callsign,
                acquired_at=time.time(),
                last_activity_at=time.time(),
                last_activity_mono=now,
                background=True,
            )
        self._publish_status()
        return True

    def _dispatch_locked(self) -> list[str]:
        """Give free capacity to waiting turns in arrival order."""
        now = time.monotonic()
        self._waiters = [
            w
            for w in self._waiters
            if w.listeners or now - w.last_seen_at < WAITER_STALE_SECONDS
        ]
        yielded: list[str] = []
        if self._waiters:
            for tid, lease in list(self._active.items()):
                if (
                    not lease.in_flight
                    and now - lease.last_activity_mono >= self._lease_idle_yield_seconds
                ):
                    self._end_lease_locked(tid)
                    yielded.append(tid)
        while self._waiters and len(self._active) < self._max_concurrent:
            waiter = self._waiters.pop(0)
            self._active[waiter.turn_id] = _ActiveLease(
                turn_id=waiter.turn_id,
                machine_id=waiter.machine_id,
                team_id=waiter.team_id,
                assignment_id=waiter.assignment_id,
                callsign=waiter.callsign,
                acquired_at=time.time(),
                last_activity_at=time.time(),
                last_activity_mono=now,
            )
            waiter.event.set()
        return yielded

    async def _wait_for_lease(
        self,
        turn_id: str,
        *,
        machine_id: str | None,
        team_id: str | None,
        assignment_id: str | None,
        callsign: str | None,
        timeout: float | None,
    ) -> _ActiveLease | None:
        """Join the queue (or keep an existing place) and wait. None if `timeout` runs out."""
        async with self._state_lock:
            if lease := self._active.get(turn_id):
                lease.last_activity_at = time.time()
                lease.last_activity_mono = time.monotonic()
                return lease
            waiter = next((w for w in self._waiters if w.turn_id == turn_id), None)
            if waiter is None:
                waiter = _Waiter(
                    turn_id=turn_id,
                    machine_id=machine_id,
                    team_id=team_id,
                    assignment_id=assignment_id,
                    callsign=callsign,
                    enqueued_at=time.time(),
                    last_seen_at=time.monotonic(),
                )
                self._waiters.append(waiter)
            waiter.listeners += 1
            self._dispatch_locked()
        self._publish_status()

        try:
            async with asyncio.timeout(timeout):
                await waiter.event.wait()
        except TimeoutError:
            pass  # keeps its place in the queue for the next poll
        except BaseException:
            async with self._state_lock:
                if waiter in self._waiters:
                    if waiter.listeners == 1:
                        self._waiters.remove(waiter)
                elif not waiter.cancelled and waiter.listeners == 1:
                    self._end_lease_locked(turn_id)
                    self._dispatch_locked()
            self._publish_status()
            raise
        finally:
            waiter.listeners -= 1
            waiter.last_seen_at = time.monotonic()

        async with self._state_lock:
            if waiter.cancelled:
                raise TurnCancelled()
            lease = self._active.get(turn_id)
            if lease:
                lease.last_activity_at = time.time()
                lease.last_activity_mono = time.monotonic()
            return lease

    async def request_turn(
        self,
        *,
        turn_id: str,
        machine_id: str | None = None,
        team_id: str | None = None,
        assignment_id: str | None = None,
        callsign: str | None = None,
        timeout: float,
    ) -> bool:
        """Wait up to `timeout` for the GPU. Call again if False; the turn keeps its place."""
        lease = await self._wait_for_lease(
            turn_id,
            machine_id=machine_id,
            team_id=team_id,
            assignment_id=assignment_id,
            callsign=callsign,
            timeout=timeout,
        )
        return lease is not None

    async def acquire_step(
        self,
        *,
        turn_id: str,
        step_index: int,
        machine_id: str | None = None,
        team_id: str | None = None,
        assignment_id: str | None = None,
        callsign: str | None = None,
    ) -> _ActiveLease:
        """Acquire the GPU lease (reusing existing turn lease if held) and step lock."""
        lease = None
        while lease is None:
            lease = await self._wait_for_lease(
                turn_id,
                machine_id=machine_id,
                team_id=team_id,
                assignment_id=assignment_id,
                callsign=callsign,
                timeout=None,
            )

        await lease.step_lock.acquire()
        lease.in_flight = True
        lease.step_index = step_index
        lease.crunch_started_at = time.time()
        lease.last_activity_at = lease.crunch_started_at
        lease.last_activity_mono = time.monotonic()
        self._publish_status()
        return lease

    async def finish_step(
        self,
        lease: _ActiveLease,
        *,
        release_turn: bool = False,
        prompt_tokens: int | None = None,
        cache_tokens: int | None = None,
        duration_ms: float | None = None,
    ) -> None:
        """Mark an individual LLM call finished, optionally releasing the whole turn lease."""
        if prompt_tokens is not None:
            self.last_prompt_tokens = prompt_tokens
        if cache_tokens is not None:
            self.last_cache_tokens = cache_tokens
        if duration_ms is not None:
            self.last_duration_ms = duration_ms

        lease.in_flight = False
        lease.crunch_started_at = None
        lease.last_activity_at = time.time()
        lease.last_activity_mono = time.monotonic()
        if lease.step_lock.locked():
            lease.step_lock.release()

        if release_turn or lease.revoked:
            await self.release_turn(lease.turn_id)
        else:
            self._publish_status()

    async def release_turn(self, turn_id: str) -> bool:
        """Release a turn's lease, or its place in the queue, and start the next turn."""
        async with self._state_lock:
            removed = self._end_lease_locked(turn_id)
            removed |= self._cancel_waiters_locked(lambda w: w.turn_id == turn_id) > 0
            self._dispatch_locked()
        if removed:
            self._publish_status()
        return removed

    def _cancel_waiters_locked(self, match: Callable[[_Waiter], bool]) -> int:
        gone = [w for w in self._waiters if match(w)]
        self._waiters = [w for w in self._waiters if not match(w)]
        for waiter in gone:
            waiter.cancelled = True
            waiter.event.set()
        return len(gone)

    async def release_machine_turns(self, machine_id: str, *, keep_queued: bool = False) -> int:
        """Release what a disconnected or unassigned machine holds.

        A call already running on the GPU finishes first. With keep_queued, queued turns
        keep their place so a brief reconnect does not cost one; if the spoke never comes
        back they go stale.
        """
        async with self._state_lock:
            count = 0
            for tid, lease in list(self._active.items()):
                if lease.machine_id != machine_id:
                    continue
                if lease.in_flight:
                    lease.revoked = lease.revoked or not keep_queued
                else:
                    self._end_lease_locked(tid)
                    count += 1
            if not keep_queued:
                count += self._cancel_waiters_locked(lambda w: w.machine_id == machine_id)
            self._dispatch_locked()
        if count:
            self._publish_status()
        return count

    def get_status(self) -> GPUQueueStatus:
        hit_pct: float | None = None
        if (
            self.last_prompt_tokens
            and self.last_cache_tokens is not None
            and self.last_prompt_tokens > 0
        ):
            hit_pct = round(
                min(100.0, (self.last_cache_tokens / self.last_prompt_tokens) * 100.0),
                1,
            )
        return GPUQueueStatus(
            max_concurrent=self._max_concurrent,
            global_paused=self._global_paused,
            active_leases=[
                GPULeaseInfo(
                    turn_id=l.turn_id,
                    machine_id=l.machine_id,
                    team_id=l.team_id,
                    assignment_id=l.assignment_id,
                    callsign=l.callsign,
                    step_index=l.step_index,
                    in_flight=l.in_flight,
                    acquired_at=l.acquired_at,
                    last_activity_at=l.last_activity_at,
                    crunch_started_at=l.crunch_started_at,
                )
                for l in self._active.values()
            ],
            waiting_queue=[
                GPUQueueEntry(
                    turn_id=w.turn_id,
                    machine_id=w.machine_id,
                    callsign=w.callsign,
                    enqueued_at=w.enqueued_at,
                )
                for w in self._waiters
            ],
            last_prompt_tokens=self.last_prompt_tokens,
            last_cache_tokens=self.last_cache_tokens,
            last_cache_hit_pct=hit_pct,
            last_duration_ms=self.last_duration_ms,
        )

    def _publish_status(self) -> None:
        if self._event_bus is not None:
            self._event_bus.publish("gpu_status", self.get_status().model_dump())


class LLMProxyService:
    """Proxies OpenAI-compatible chat completions from Spokes to the local/remote LLM."""

    def __init__(
        self,
        db: Database,
        scheduler: GPUTurnScheduler,
        event_bus: EventBus | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.db = db
        self.scheduler = scheduler
        self.event_bus = event_bus
        self._client = httpx.AsyncClient(transport=transport)
        self._detected_model_cache: dict[str, tuple[str, float]] = {}

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _endpoint(base_url: str, path: str) -> str:
        base = base_url.rstrip("/")
        suffix = path if path.startswith("/") else f"/{path}"
        return f"{base}{suffix}"

    @staticmethod
    def _headers(cfg: HubConfig) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if cfg.llm_api_key.strip():
            headers["Authorization"] = f"Bearer {cfg.llm_api_key.strip()}"
        return headers

    async def list_models(self, cfg: HubConfig) -> list[str]:
        endpoint = self._endpoint(cfg.llm_base_url, "/models")
        try:
            resp = await self._client.get(
                endpoint,
                headers=self._headers(cfg),
                timeout=min(cfg.llm_timeout_seconds, 30.0),
            )
        except httpx.HTTPError as exc:
            raise LLMProxyError(
                f"Failed to query {endpoint}: {type(exc).__name__}: {exc}",
                status_code=502,
            ) from exc

        if resp.status_code < 200 or resp.status_code >= 300:
            raise LLMProxyError(
                f"Upstream /models returned HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise LLMProxyError(f"Invalid JSON from /models: {exc}", status_code=502) from exc

        model_ids: list[str] = []
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            for item in data["data"]:
                if isinstance(item, dict) and item.get("id"):
                    model_ids.append(str(item["id"]))
        elif isinstance(data, dict) and isinstance(data.get("models"), list):
            for item in data["models"]:
                if isinstance(item, str) and item:
                    model_ids.append(item)
                elif isinstance(item, dict) and (item.get("id") or item.get("name")):
                    model_ids.append(str(item.get("id") or item.get("name")))
        return model_ids

    async def detect_context_window(self, cfg: HubConfig) -> int | None:
        """Best-effort probe of llama.cpp /props for the loaded server n_ctx."""
        base = cfg.llm_base_url.rstrip("/")
        root = base[:-3] if base.endswith("/v1") else base
        props_url = f"{root}/props"
        try:
            resp = await self._client.get(
                props_url,
                headers=self._headers(cfg),
                timeout=min(cfg.llm_timeout_seconds, 5.0),
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        gen_settings = data.get("default_generation_settings")
        if isinstance(gen_settings, dict) and gen_settings.get("n_ctx"):
            try:
                return int(gen_settings["n_ctx"])
            except (TypeError, ValueError):
                return None
        if data.get("n_ctx"):
            try:
                return int(data["n_ctx"])
            except (TypeError, ValueError):
                return None
        return None

    def cached_model(self, cfg: HubConfig) -> str:
        """Return configured or recently auto-detected model ID without network I/O."""
        explicit = cfg.llm_model.strip()
        if explicit:
            return explicit
        cached = self._detected_model_cache.get(cfg.llm_base_url.rstrip("/"))
        return cached[0] if cached else ""

    async def _resolve_effective_model(
        self, cfg: HubConfig, requested_model: str
    ) -> str:
        """Resolve effective model ID, probing /models when blank/'default' for auto format detection."""
        explicit = cfg.llm_model.strip()
        if explicit:
            return explicit
        req_clean = requested_model.strip()
        if req_clean and req_clean.lower() != "default":
            return req_clean
        cache_key = cfg.llm_base_url.rstrip("/")
        now = time.monotonic()
        cached = self._detected_model_cache.get(cache_key)
        if cached and (now - cached[1]) < 60.0:
            return cached[0]
        try:
            models = await self.list_models(cfg)
            if models:
                self._detected_model_cache[cache_key] = (models[0], now)
                return models[0]
        except LLMProxyError:
            pass
        return req_clean or "default"

    async def _publish_assignment_state(
        self,
        *,
        assignment_id: str | None,
        team_id: str | None,
        machine_id: str | None,
        callsign: str | None,
        agent_state: str,
        detail: str = "",
    ) -> None:
        if not assignment_id:
            return
        try:
            await self.db.update_assignment_state(assignment_id, agent_state)
        except Exception:
            pass
        if self.event_bus is not None:
            self.event_bus.publish(
                "assignment_state",
                {
                    "team_id": team_id,
                    "assignment_id": assignment_id,
                    "machine_id": machine_id,
                    "callsign": callsign,
                    "agent_state": agent_state,
                    "detail": detail,
                },
            )

    async def test_connection(self, cfg: HubConfig) -> dict[str, Any]:
        """Discover models and run a short diagnostic chat completion through the proxy."""
        t0 = time.perf_counter()
        models: list[str] = []
        list_error: str | None = None
        try:
            models = await self.list_models(cfg)
        except LLMProxyError as exc:
            list_error = str(exc)

        chosen_model = cfg.llm_model.strip() or (models[0] if models else "default")
        detected_ctx = await self.detect_context_window(cfg)
        try:
            resp = await self.proxy_chat_completion(
                cfg,
                {
                    "model": chosen_model,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
                callsign="hub-test",
                bypass_pause=True,
                ephemeral_lease=True,
            )
            meta = resp.get("x_swarm_meta", {})
            choice_msg = (resp.get("choices") or [{}])[0].get("message", {})
            return {
                "ok": True,
                "models": models,
                "model_used": chosen_model,
                "detected_context_window": detected_ctx,
                "reply": choice_msg.get("content", ""),
                "thinking": meta.get("thinking_text", ""),
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "cache_tokens": meta.get("cache_tokens"),
                "prompt_tokens": meta.get("prompt_tokens"),
                "call_id": meta.get("call_id"),
                "error": None,
            }
        except LLMProxyError as exc:
            err = str(exc)
            if list_error and list_error not in err:
                err = f"{err} (models: {list_error})"
            return {
                "ok": False,
                "models": models,
                "model_used": chosen_model,
                "reply": None,
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "call_id": exc.call_id,
                "error": err,
            }

    async def proxy_chat_completion(
        self,
        cfg: HubConfig,
        request_body: dict[str, Any],
        *,
        team_id: str | None = None,
        assignment_id: str | None = None,
        machine_id: str | None = None,
        character_id: str | None = None,
        callsign: str | None = None,
        turn_id: str | None = None,
        step_index: int = 1,
        release_after: bool = False,
        ephemeral_lease: bool = False,
        bypass_pause: bool = False,
    ) -> dict[str, Any]:
        """Queue, normalize, proxy, log, and return an OpenAI-compatible chat completion."""
        self.scheduler.configure(
            max_concurrent=cfg.max_concurrent_llm,
            lease_idle_yield_seconds=cfg.lease_idle_yield_seconds,
            global_paused=cfg.global_paused,
        )

        if cfg.global_paused and not bypass_pause:
            raise LLMProxyError(
                "Hub is globally paused by operator",
                status_code=503,
                error_type="hub_paused",
            )

        effective_turn_id = turn_id or f"ephem_{uuid.uuid4().hex[:10]}"
        should_release = release_after or ephemeral_lease or (turn_id is None)

        raw_messages = request_body.get("messages")
        if not isinstance(raw_messages, list):
            raise LLMProxyError(
                "Request body must contain a 'messages' list",
                status_code=400,
                error_type="invalid_request",
            )

        model = await self._resolve_effective_model(
            cfg, str(request_body.get("model") or "")
        )
        fmt_mode = resolve_format_mode(cfg.llm_format_mode, model)
        normalized_messages = normalize_messages(
            raw_messages,
            fmt_mode,
            disable_thinking=cfg.disable_thinking,
        )

        upstream_payload: dict[str, Any] = {
            "model": model,
            "messages": normalized_messages,
            "temperature": (
                request_body["temperature"]
                if request_body.get("temperature") is not None
                else cfg.temperature
            ),
            "max_tokens": (
                request_body["max_tokens"]
                if request_body.get("max_tokens") is not None
                else cfg.max_tokens
            ),
            "stream": False,
        }

        # Forward tools only when tool_mode allows native tool calling AND not gemma_strict
        if (
            request_body.get("tools")
            and cfg.llm_tool_mode in ("auto", "native")
            and fmt_mode != "gemma_strict"
        ):
            upstream_payload["tools"] = request_body["tools"]
            if request_body.get("tool_choice") is not None:
                upstream_payload["tool_choice"] = request_body["tool_choice"]

        if request_body.get("stop"):
            upstream_payload["stop"] = request_body["stop"]

        # Pass cache_prompt=true for llama.cpp servers to explicitly preserve KV cache
        upstream_payload["cache_prompt"] = True

        await self._publish_assignment_state(
            assignment_id=assignment_id,
            team_id=team_id,
            machine_id=machine_id,
            callsign=callsign,
            agent_state="queued",
            detail=f"Waiting for GPU (step {step_index})",
        )

        lease = await self.scheduler.acquire_step(
            turn_id=effective_turn_id,
            step_index=step_index,
            machine_id=machine_id,
            team_id=team_id,
            assignment_id=assignment_id,
            callsign=callsign,
        )

        await self._publish_assignment_state(
            assignment_id=assignment_id,
            team_id=team_id,
            machine_id=machine_id,
            callsign=callsign,
            agent_state="crunching",
            detail=f"LLM step {step_index}",
        )

        endpoint = self._endpoint(cfg.llm_base_url, "/chat/completions")
        t0 = time.perf_counter()
        status_code: int | None = None
        response_data: dict[str, Any] | str | None = None
        error_text: str | None = None
        thinking_text = ""
        clean_content = ""
        parsed_tool_calls: list[dict[str, Any]] = []
        usage_info: dict[str, Any] = {
            "prompt_tokens": None,
            "completion_tokens": None,
            "cache_tokens": None,
            "prompt_ms": None,
            "predicted_ms": None,
        }

        try:
            resp = await self._client.post(
                endpoint,
                headers=self._headers(cfg),
                json=upstream_payload,
                timeout=httpx.Timeout(
                    connect=30.0,
                    read=cfg.llm_timeout_seconds,
                    write=60.0,
                    pool=30.0,
                ),
            )
            status_code = resp.status_code
            try:
                response_data = resp.json()
            except Exception:
                response_data = resp.text

            if status_code < 200 or status_code >= 300:
                error_text = f"Upstream returned HTTP {status_code}: {str(response_data)[:500]}"
                raise LLMProxyError(error_text, status_code=status_code)

            if not isinstance(response_data, dict):
                error_text = "Upstream returned non-JSON-object response"
                raise LLMProxyError(error_text, status_code=502)

            usage_info = extract_usage_and_timings(response_data)
            choices = response_data.get("choices") or []
            msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}

            thinking_text, clean_content = extract_thinking_and_content(msg)
            allowed = {
                str((t.get("function") or {}).get("name"))
                for t in request_body.get("tools") or []
                if isinstance(t, dict)
            } or None
            parsed_tool_calls, from_native = extract_tool_calls(
                msg,
                clean_content,
                tool_mode=cfg.llm_tool_mode,
                allowed_names=allowed,
            )

            duration_ms = (time.perf_counter() - t0) * 1000.0
            saved = await self.db.insert_llm_call(
                team_id=team_id,
                assignment_id=assignment_id,
                machine_id=machine_id,
                character_id=character_id,
                callsign=callsign,
                turn_id=effective_turn_id,
                step_index=step_index,
                model=str(response_data.get("model") or model),
                format_mode=fmt_mode,
                request_messages=raw_messages,
                upstream_payload=upstream_payload,
                response_raw=response_data,
                thinking_text=thinking_text,
                assistant_text=clean_content,
                tool_calls=parsed_tool_calls,
                prompt_tokens=usage_info["prompt_tokens"],
                completion_tokens=usage_info["completion_tokens"],
                cache_tokens=usage_info["cache_tokens"],
                prompt_ms=usage_info["prompt_ms"],
                predicted_ms=usage_info["predicted_ms"],
                ttft_ms=usage_info["prompt_ms"],
                duration_ms=duration_ms,
                status_code=status_code,
                error=None,
            )

            if self.event_bus is not None:
                self.event_bus.publish(
                    "llm_call",
                    {
                        "id": saved.id,
                        "team_id": team_id,
                        "assignment_id": assignment_id,
                        "machine_id": machine_id,
                        "callsign": callsign,
                        "turn_id": effective_turn_id,
                        "step_index": step_index,
                        "model": saved.model,
                        "thinking_preview": thinking_text[:400],
                        "assistant_preview": clean_content[:400],
                        "tool_names": [
                            tc.get("function", {}).get("name", "")
                            for tc in parsed_tool_calls
                        ],
                        "prompt_tokens": usage_info["prompt_tokens"],
                        "completion_tokens": usage_info["completion_tokens"],
                        "cache_tokens": usage_info["cache_tokens"],
                        "duration_ms": round(duration_ms, 1),
                    },
                )

            # Build OpenAI-compatible response augmented with parsed tool calls + Hub metadata
            enriched = dict(response_data)
            enriched_choices = [dict(c) for c in choices] if choices else [{"index": 0, "message": {"role": "assistant", "content": clean_content}, "finish_reason": "stop"}]
            out_msg = dict(enriched_choices[0].get("message") or {})
            out_msg["role"] = "assistant"
            out_msg["content"] = clean_content
            if parsed_tool_calls and not from_native:
                out_msg["tool_calls"] = parsed_tool_calls
                enriched_choices[0]["finish_reason"] = "tool_calls"
            elif parsed_tool_calls:
                out_msg["tool_calls"] = parsed_tool_calls
            enriched_choices[0]["message"] = out_msg
            enriched["choices"] = enriched_choices
            enriched["x_swarm_meta"] = {
                "call_id": saved.id,
                "turn_id": effective_turn_id,
                "step_index": step_index,
                "format_mode": fmt_mode,
                "finish_reason": enriched_choices[0].get("finish_reason"),
                "thinking_text": thinking_text,
                "prompt_tokens": usage_info["prompt_tokens"],
                "completion_tokens": usage_info["completion_tokens"],
                "cache_tokens": usage_info["cache_tokens"],
                "duration_ms": round(duration_ms, 1),
            }
            return enriched

        except LLMProxyError as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            saved = await self.db.insert_llm_call(
                team_id=team_id,
                assignment_id=assignment_id,
                machine_id=machine_id,
                character_id=character_id,
                callsign=callsign,
                turn_id=effective_turn_id,
                step_index=step_index,
                model=model,
                format_mode=fmt_mode,
                request_messages=raw_messages,
                upstream_payload=upstream_payload,
                response_raw=response_data,
                duration_ms=duration_ms,
                status_code=status_code or exc.status_code,
                error=str(exc),
            )
            exc.call_id = saved.id
            raise

        except httpx.HTTPError as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"Upstream HTTP error ({endpoint}): {type(exc).__name__}: {exc}"
            saved = await self.db.insert_llm_call(
                team_id=team_id,
                assignment_id=assignment_id,
                machine_id=machine_id,
                character_id=character_id,
                callsign=callsign,
                turn_id=effective_turn_id,
                step_index=step_index,
                model=model,
                format_mode=fmt_mode,
                request_messages=raw_messages,
                upstream_payload=upstream_payload,
                response_raw=None,
                duration_ms=duration_ms,
                status_code=502,
                error=err_msg,
            )
            raise LLMProxyError(err_msg, status_code=502, call_id=saved.id) from exc

        finally:
            await self.scheduler.finish_step(
                lease,
                release_turn=should_release,
                prompt_tokens=usage_info["prompt_tokens"],
                cache_tokens=usage_info["cache_tokens"],
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
