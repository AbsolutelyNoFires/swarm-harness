"""Tests for LLM format normalization, dual tool parsing, and KV-cache GPU turn-lease scheduler."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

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
from swarm_harness.llm_proxy import GPUTurnScheduler, LLMProxyService


def test_gemma_strict_normalization_and_alternation():
    assert resolve_format_mode("auto", "gemma-3-27b-it") == "gemma_strict"
    assert resolve_format_mode("auto", "SmolLM3-3B") == "standard"
    assert resolve_format_mode("auto", "qwen3-14b") == "qwen"

    msgs = [
        {"role": "system", "content": "You are a debugger."},
        {"role": "user", "content": "<swarm_channel>Start</swarm_channel>"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "uname -a"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "bash", "content": "Linux 6.8"},
    ]
    norm = normalize_messages(msgs, "gemma_strict")
    # Strict user -> assistant -> user alternation, zero system/tool roles
    assert [m["role"] for m in norm] == ["user", "assistant", "user"]
    assert "You are a debugger." in norm[0]["content"]
    assert "<swarm_channel>Start</swarm_channel>" in norm[0]["content"]
    assert "uname -a" in norm[1]["content"]
    assert "Tool result (bash):" in norm[2]["content"]


def test_thinking_and_dual_tool_call_extraction():
    msg = {
        "role": "assistant",
        "reasoning_content": "Let me inspect disk space first.",
        "content": '<think>Checking root fs</think>\n{"tool": "bash", "arguments": {"command": "df -h"}}',
    }
    thinking, clean = extract_thinking_and_content(msg)
    assert "Let me inspect disk space first." in thinking
    assert "Checking root fs" in thinking
    assert "<think>" not in clean

    tcs, native = extract_tool_calls(
        msg, clean, tool_mode="auto", allowed_names={"bash", "memory", "send_chat", "end_turn"}
    )
    assert not native
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "bash"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"command": "df -h"}


def test_extract_llama_cpp_kv_cache_timings():
    raw = {
        "usage": {"prompt_tokens": 1200, "completion_tokens": 80},
        "timings": {"prompt_n": 100, "cache_n": 1100, "prompt_ms": 420.5, "predicted_ms": 950.2},
    }
    info = extract_usage_and_timings(raw)
    assert info["prompt_tokens"] == 1200
    assert info["completion_tokens"] == 80
    assert info["cache_tokens"] == 1100
    assert info["prompt_ms"] == 420.5


@pytest.mark.asyncio
async def test_gpu_turn_lease_affinity_and_idle_yield():
    scheduler = GPUTurnScheduler()
    scheduler.configure(max_concurrent=1, lease_idle_yield_seconds=0.15, global_paused=False)

    order: list[str] = []

    async def agent_a_two_steps():
        # Step 1
        lease = await scheduler.acquire_step(turn_id="turn_A", step_index=1, callsign="agent-a")
        order.append("A:step1:start")
        await asyncio.sleep(0.05)
        order.append("A:step1:end")
        await scheduler.finish_step(lease, release_turn=False)

        # Quick local bash command (0.02s < 0.15s yield window) -> MUST retain GPU lease!
        await asyncio.sleep(0.02)
        lease2 = await scheduler.acquire_step(turn_id="turn_A", step_index=2, callsign="agent-a")
        order.append("A:step2:start")
        await asyncio.sleep(0.02)
        order.append("A:step2:end")
        await scheduler.finish_step(lease2, release_turn=True)

    async def agent_b_waiting():
        await asyncio.sleep(0.01)  # Arrives while A step 1 is crunching
        lease = await scheduler.acquire_step(turn_id="turn_B", step_index=1, callsign="agent-b")
        order.append("B:step1:start")
        await scheduler.finish_step(lease, release_turn=True)

    await asyncio.gather(agent_a_two_steps(), agent_b_waiting())
    # Agent A MUST complete both steps before Agent B runs (KV-cache affinity!)
    assert order == [
        "A:step1:start",
        "A:step1:end",
        "A:step2:start",
        "A:step2:end",
        "B:step1:start",
    ]

    # Now verify idle lease yielding when Agent C stalls in a long bash command while Agent D waits
    scheduler.start()
    try:
        lease_c = await scheduler.acquire_step(turn_id="turn_C", step_index=1, callsign="agent-c")
        await scheduler.finish_step(lease_c, release_turn=False)

        # Agent D waits; reaper should yield C's idle lease after 0.15s
        lease_d = await asyncio.wait_for(
            scheduler.acquire_step(turn_id="turn_D", step_index=1, callsign="agent-d"),
            timeout=1.5,
        )
        assert lease_d.turn_id == "turn_D"
        await scheduler.finish_step(lease_d, release_turn=True)
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_llm_proxy_logs_canonical_normalized_and_kv_timings(tmp_path):
    db = Database(str(tmp_path / "proxy.db"))
    await db.connect()
    bus = EventBus()
    scheduler = GPUTurnScheduler(event_bus=bus)

    captured_upstream: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_upstream.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "gemma-3-27b-it",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '<think>Need hostname</think>\n{"tool": "bash", "arguments": {"command": "hostname"}}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 30},
                "timings": {"prompt_n": 50, "cache_n": 450, "prompt_ms": 120.0, "predicted_ms": 210.0},
            },
        )

    proxy = LLMProxyService(
        db=db, scheduler=scheduler, event_bus=bus, transport=httpx.MockTransport(handler)
    )
    try:
        cfg = HubConfig(
            llm_base_url="http://cuda:8080/v1",
            llm_model="gemma-3-27b-it",
            llm_format_mode="auto",
            llm_tool_mode="auto",
        )
        resp = await proxy.proxy_chat_completion(
            cfg,
            {
                "messages": [
                    {"role": "system", "content": "Sys prompt"},
                    {"role": "user", "content": "Hello"},
                ],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
            },
            machine_id="mach_1",
            callsign="debugger-1",
            turn_id="turn_99",
            step_index=2,
            release_after=True,
        )
        # Gemma strict should have folded system into user and omitted native tools param
        assert captured_upstream[0]["messages"][0]["role"] == "user"
        assert "tools" not in captured_upstream[0]
        assert captured_upstream[0]["cache_prompt"] is True

        # Proxy should inject parsed tool_calls into returned response for Spoke
        out_msg = resp["choices"][0]["message"]
        assert len(out_msg["tool_calls"]) == 1
        assert out_msg["tool_calls"][0]["function"]["name"] == "bash"
        assert resp["x_swarm_meta"]["cache_tokens"] == 450

        # Verify persisted audit log in SQLite
        logs = await db.list_llm_calls(limit=10)
        assert len(logs) == 1
        assert logs[0].thinking_text == "Need hostname"
        assert logs[0].cache_tokens == 450
        assert logs[0].format_mode == "gemma_strict"
        assert logs[0].request_messages[0]["role"] == "system"
        assert logs[0].upstream_payload["messages"][0]["role"] == "user"
    finally:
        await proxy.close()
        await db.close()


@pytest.mark.asyncio
async def test_llm_proxy_auto_detects_model_context_and_updates_assignment_state(tmp_path):
    from swarm_harness.models import TeamCreate

    db = Database(str(tmp_path / "auto_proxy.db"))
    await db.connect()
    bus = EventBus()
    scheduler = GPUTurnScheduler(event_bus=bus)

    captured_upstream: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "gemma-3-12b-it"}]},
            )
        if request.url.path.endswith("/props"):
            return httpx.Response(
                200,
                json={"default_generation_settings": {"n_ctx": 65536}},
            )
        payload = json.loads(request.content.decode("utf-8"))
        captured_upstream.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-auto",
                "model": "gemma-3-12b-it",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5},
            },
        )

    proxy = LLMProxyService(
        db=db, scheduler=scheduler, event_bus=bus, transport=httpx.MockTransport(handler)
    )
    try:
        pers = (await db.list_personalities())[0]
        mach, _ = await db.register_or_update_machine(machine_id="m1", hostname="box1")
        team = await db.create_team(TeamCreate(name="T", goal="G"))
        asg = await db.create_assignment(team_id=team.id, machine_id=mach.id, personality_id=pers.id)

        cfg = HubConfig(
            llm_base_url="http://cuda:8080/v1",
            llm_model="",  # blank -> should probe /models and auto-detect gemma_strict!
            llm_format_mode="auto",
            llm_tool_mode="auto",
        )
        assert await proxy.detect_context_window(cfg) == 65536

        await proxy.proxy_chat_completion(
            cfg,
            {
                "model": "default",
                "messages": [
                    {"role": "system", "content": "Sys"},
                    {"role": "user", "content": "Hi"},
                ],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
            },
            team_id=team.id,
            assignment_id=asg.id,
            machine_id=mach.id,
            callsign=asg.callsign,
            turn_id="turn_auto",
            step_index=1,
            release_after=True,
        )
        # Should have auto-detected gemma-3-12b-it -> gemma_strict (system folded into user, no native tools)
        assert captured_upstream[0]["model"] == "gemma-3-12b-it"
        assert captured_upstream[0]["messages"][0]["role"] == "user"
        assert "tools" not in captured_upstream[0]

        updated_asg = await db.get_assignment(asg.id)
        assert updated_asg is not None
        assert updated_asg.agent_state == "crunching"
    finally:
        await proxy.close()
        await db.close()
