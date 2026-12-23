"""OpenAI-compatible Hub LLM Proxy with KV-cache-respecting GPU Turn-Lease Scheduler."""

from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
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
    step_index: int = 0
    in_flight: bool = False
    crunch_started_at: float | None = None
    step_lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)


@dataclasses.dataclass
class _Waiter:
    priority: int  # 0 = high (@mention/operator), 1 = normal
    seq: int
    turn_id: str
    machine_id: str | None
    team_id: str | None
    assignment_id: str | None
    callsign: str | None
    enqueued_at: float
    event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    granted: bool = False


class GPUTurnScheduler:
    """Sequential (or bounded-concurrency) GPU scheduler with turn-affinity leases.

    Keeps a single agent's multi-step tool loop (`tool -> tool -> chat -> end`) sticky
    on the GPU so its KV-cache prefix stays hot across steps, while automatically
    yielding an idle lease after `lease_idle_yield_seconds` if another agent is waiting.
    """

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._event_bus = event_bus
        self._state_lock = asyncio.Lock()
        self._active: dict[str, _ActiveLease] = {}
        self._waiters: list[_Waiter] = []
        self._waiter_seq = 0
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
        """Yield idle leases that have exceeded the idle grace window when waiters exist."""
        yielded: list[str] = []
        async with self._state_lock:
            if not self._waiters:
                return yielded
            now = time.monotonic()
            for tid, lease in list(self._active.items()):
                if (
                    not lease.in_flight
                    and (now - lease.last_activity_at) >= self._lease_idle_yield_seconds
                ):
                    self._active.pop(tid, None)
                    yielded.append(tid)
            if yielded:
                self._dispatch_waiters_locked()
        if yielded:
            self._publish_status()
        return yielded

    def _dispatch_waiters_locked(self) -> None:
        """Promote highest-priority waiters while capacity is available."""
        self._waiters.sort(key=lambda w: (w.priority, w.seq))
        now_wall = time.time()
        now_mono = time.monotonic()
        while self._waiters and len(self._active) < self._max_concurrent:
            waiter = self._waiters.pop(0)
            self._active[waiter.turn_id] = _ActiveLease(
                turn_id=waiter.turn_id,
                machine_id=waiter.machine_id,
                team_id=waiter.team_id,
                assignment_id=waiter.assignment_id,
                callsign=waiter.callsign,
                acquired_at=now_wall,
                last_activity_at=now_mono,
            )
            waiter.granted = True
            waiter.event.set()

    async def acquire_step(
        self,
        *,
        turn_id: str,
        step_index: int,
        machine_id: str | None = None,
        team_id: str | None = None,
        assignment_id: str | None = None,
        callsign: str | None = None,
        priority: int = 1,
    ) -> _ActiveLease:
        """Acquire the GPU lease (reusing existing turn lease if held) and step lock."""
        waiter: _Waiter | None = None
        async with self._state_lock:
            # First reap any idle leases immediately if someone else is waiting or we need a slot
            if turn_id not in self._active and len(self._active) >= self._max_concurrent:
                now_mono = time.monotonic()
                for tid, existing in list(self._active.items()):
                    if (
                        not existing.in_flight
                        and (now_mono - existing.last_activity_at)
                        >= self._lease_idle_yield_seconds
                    ):
                        self._active.pop(tid, None)

            if turn_id in self._active:
                lease = self._active[turn_id]
            elif len(self._active) < self._max_concurrent:
                now_wall = time.time()
                now_mono = time.monotonic()
                lease = _ActiveLease(
                    turn_id=turn_id,
                    machine_id=machine_id,
                    team_id=team_id,
                    assignment_id=assignment_id,
                    callsign=callsign,
                    acquired_at=now_wall,
                    last_activity_at=now_mono,
                )
                self._active[turn_id] = lease
            else:
                self._waiter_seq += 1
                waiter = _Waiter(
                    priority=priority,
                    seq=self._waiter_seq,
                    turn_id=turn_id,
                    machine_id=machine_id,
                    team_id=team_id,
                    assignment_id=assignment_id,
                    callsign=callsign,
                    enqueued_at=time.time(),
                )
                self._waiters.append(waiter)
                self._waiters.sort(key=lambda w: (w.priority, w.seq))

        if waiter is not None:
            self._publish_status()
            try:
                await waiter.event.wait()
            except BaseException:
                async with self._state_lock:
                    if waiter in self._waiters:
                        self._waiters.remove(waiter)
                    elif waiter.granted and turn_id in self._active:
                        self._active.pop(turn_id, None)
                        self._dispatch_waiters_locked()
                self._publish_status()
                raise
            async with self._state_lock:
                lease = self._active[turn_id]

        await lease.step_lock.acquire()
        lease.in_flight = True
        lease.step_index = step_index
        lease.crunch_started_at = time.time()
        lease.last_activity_at = time.monotonic()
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
        lease.last_activity_at = time.monotonic()
        if lease.step_lock.locked():
            lease.step_lock.release()

        if release_turn:
            await self.release_turn(lease.turn_id)
        else:
            self._publish_status()

    async def release_turn(self, turn_id: str) -> bool:
        """Explicitly release a turn lease and wake the next queued turn."""
        removed = False
        async with self._state_lock:
            if turn_id in self._active:
                self._active.pop(turn_id, None)
                removed = True
                self._dispatch_waiters_locked()
        if removed:
            self._publish_status()
        return removed

    async def release_machine_turns(self, machine_id: str) -> int:
        """Release any leases/waiters belonging to a disconnected or unassigned machine."""
        count = 0
        async with self._state_lock:
            for tid, lease in list(self._active.items()):
                if lease.machine_id == machine_id and not lease.in_flight:
                    self._active.pop(tid, None)
                    count += 1
            before = len(self._waiters)
            self._waiters = [w for w in self._waiters if w.machine_id != machine_id]
            count += before - len(self._waiters)
            if count:
                self._dispatch_waiters_locked()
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
                    priority=w.priority,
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

    SPOKE_TOOL_NAMES = {"bash", "memory", "send_chat", "end_turn"}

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
        personality_id: str | None = None,
        callsign: str | None = None,
        turn_id: str | None = None,
        step_index: int = 1,
        priority: int = 1,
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
            priority=priority,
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
            allowed = self.SPOKE_TOOL_NAMES if request_body.get("tools") else None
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
                personality_id=personality_id,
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
                personality_id=personality_id,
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
                personality_id=personality_id,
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
