"""End-to-end integration test with live Hub, mock LLM server, and 2 real swarm_spoke.py subprocesses."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest
import uvicorn

from swarm_harness.app import create_app

SPOKE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "swarm_harness" / "spoke" / "swarm_spoke.py"
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _MockLLMState:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.lock = threading.Lock()


def _start_mock_llm_server(state: _MockLLMState) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path.endswith("/models"):
                body = json.dumps({"object": "list", "data": [{"id": "mock-smollm"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages", [])
            sys_text = msgs[0].get("content", "") if msgs else ""
            tool_count = sum(1 for m in msgs if m.get("role") == "tool")

            with state.lock:
                state.calls.append(req)

            # Script deterministic multi-step behavior per agent callsign
            if "You are @alpha" in sys_text:
                if tool_count == 0:
                    reply_msg = {
                        "role": "assistant",
                        "content": "<think>Run bash and record memory first.</think>",
                        "tool_calls": [
                            {
                                "id": "call_a1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps({"command": "echo ALPHA_MARKER_42"}),
                                },
                            },
                            {
                                "id": "call_a2",
                                "type": "function",
                                "function": {
                                    "name": "memory",
                                    "arguments": json.dumps(
                                        {
                                            "action": "set",
                                            "scope": "agent",
                                            "key": "discovered_marker",
                                            "value": "ALPHA_MARKER_42",
                                        }
                                    ),
                                },
                            },
                        ],
                    }
                else:
                    reply_msg = {
                        "role": "assistant",
                        "content": "<think>Hand off to @beta.</think>",
                        "tool_calls": [
                            {
                                "id": "call_a3",
                                "type": "function",
                                "function": {
                                    "name": "send_chat",
                                    "arguments": json.dumps(
                                        {"message": "Observed ALPHA_MARKER_42. @beta please verify your host!"}
                                    ),
                                },
                            },
                            {
                                "id": "call_a4",
                                "type": "function",
                                "function": {
                                    "name": "end_turn",
                                    "arguments": json.dumps({"status": "done", "summary": "Handed off"}),
                                },
                            },
                        ],
                    }
            elif "You are @beta" in sys_text:
                # Wait until @alpha mentions @beta, or run bash immediately on wake
                if tool_count == 0:
                    reply_msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_b1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps({"command": "echo BETA_VERIFIED_99"}),
                                },
                            }
                        ],
                    }
                else:
                    reply_msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_b2",
                                "type": "function",
                                "function": {
                                    "name": "send_chat",
                                    "arguments": json.dumps({"message": "Verified BETA_VERIFIED_99 on my VM."}),
                                },
                            },
                            {
                                "id": "call_b3",
                                "type": "function",
                                "function": {
                                    "name": "end_turn",
                                    "arguments": json.dumps({"status": "done"}),
                                },
                            },
                        ],
                    }
            else:
                reply_msg = {"role": "assistant", "content": "OK"}

            resp_obj = {
                "id": "chatcmpl-mock",
                "model": "mock-smollm",
                "choices": [{"index": 0, "message": reply_msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 300 + tool_count * 40, "completion_tokens": 25},
                "timings": {"prompt_n": 40, "cache_n": 260 + tool_count * 40, "prompt_ms": 15.0, "predicted_ms": 20.0},
            }
            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    port = _free_port()
    srv = HTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/v1"


@pytest.mark.asyncio
async def test_two_spokes_full_lifecycle_and_web_ui(tmp_path):
    llm_state = _MockLLMState()
    mock_srv, mock_llm_url = _start_mock_llm_server(llm_state)

    hub_port = _free_port()
    hub_url = f"http://127.0.0.1:{hub_port}"
    app = create_app(db_path=str(tmp_path / "e2e.db"))
    config = uvicorn.Config(app, host="127.0.0.1", port=hub_port, log_level="warning")
    server = uvicorn.Server(config)
    hub_task = asyncio.create_task(server.serve())

    spoke_procs: list[subprocess.Popen] = []
    try:
        # Wait for Hub to listen
        async with httpx.AsyncClient(base_url=hub_url, timeout=15.0) as client:
            for _ in range(50):
                try:
                    r = await client.get("/api/gpu-status")
                    if r.status_code == 200:
                        break
                except Exception:
                    await asyncio.sleep(0.1)
            else:
                pytest.fail("Hub failed to start")

            # Point Hub config at mock LLM
            cfg_resp = await client.get("/api/config")
            cfg = cfg_resp.json()
            cfg["llm_base_url"] = mock_llm_url
            cfg["llm_model"] = "mock-smollm"
            cfg["llm_format_mode"] = "standard"
            await client.put("/api/config", json=cfg)

            # Verify test-llm endpoint works
            test_res = (await client.post("/api/config/test-llm")).json()
            assert test_res["ok"] is True
            assert "mock-smollm" in test_res["models"]

            # Fetch default enrollment token
            tokens = (await client.get("/api/tokens")).json()
            enroll_tok = tokens[0]["raw_token"]

            # Launch 2 real swarm_spoke.py subprocesses using pure stdlib!
            for idx in (1, 2):
                p = subprocess.Popen(
                    [
                        sys.executable,
                        str(SPOKE_PATH),
                        "--hub-url",
                        hub_url,
                        "--token",
                        enroll_tok,
                        "--machine-id",
                        f"vm_e2e_{idx}",
                        "--label",
                        f"Debug VM {idx}",
                        "--tags",
                        "e2e,dotnet",
                        "--state-file",
                        str(tmp_path / f"spoke_{idx}_state.json"),
                        "--workdir",
                        str(tmp_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                spoke_procs.append(p)

            # Wait until both machines appear ONLINE in the Unassigned Labor Pool
            machines = []
            for _ in range(60):
                machines = (await client.get("/api/machines")).json()
                online = [m for m in machines if m["status"] == "online"]
                if len(online) == 2:
                    break
                await asyncio.sleep(0.15)
            assert len([m for m in machines if m["status"] == "online"]) == 2

            # Create team & assign both machines with starter characters
            characters = (await client.get("/api/characters")).json()
            p_alpha = characters[0]["id"]
            p_beta = characters[1]["id"]

            team = (
                await client.post(
                    "/api/teams",
                    json={"name": "E2E Swarm", "goal": "Verify marker across VMs", "mode": "mission"},
                )
            ).json()

            await client.post(
                f"/api/teams/{team['id']}/assignments",
                json={"machine_id": "vm_e2e_1", "character_id": p_alpha, "callsign": "alpha"},
            )
            await client.post(
                f"/api/teams/{team['id']}/assignments",
                json={"machine_id": "vm_e2e_2", "character_id": p_beta, "callsign": "beta"},
            )

            # Start the team!
            await client.post(f"/api/teams/{team['id']}/start")

            # Wait for both @alpha and @beta to execute bash, save memory, and post to <swarm> chat
            chats = []
            for _ in range(80):
                chats = (await client.get(f"/api/teams/{team['id']}/chat")).json()
                contents = " ".join(c["content"] for c in chats)
                if "ALPHA_MARKER_42" in contents and "BETA_VERIFIED_99" in contents:
                    break
                await asyncio.sleep(0.15)

            contents = " ".join(c["content"] for c in chats)
            assert "ALPHA_MARKER_42" in contents
            assert "BETA_VERIFIED_99" in contents

            # Verify bash events, thinking traces, and KV-cache metrics were captured on Hub
            events = (await client.get(f"/api/teams/{team['id']}/events")).json()
            bash_results = [e for e in events if e["event_type"] == "bash_result"]
            assert any("ALPHA_MARKER_42" in e["payload"].get("stdout", "") for e in bash_results)
            assert any("BETA_VERIFIED_99" in e["payload"].get("stdout", "") for e in bash_results)

            history = (await client.get(f"/api/history?team_id={team['id']}")).json()
            assert len(history) >= 4
            assert any("Run bash and record memory first." in h["thinking_text"] for h in history)
            assert all(h["cache_tokens"] is not None for h in history)

            # Verify portable memory was synced to Hub for p_alpha
            mems = (
                await client.get(f"/api/memories?scope=character&owner_id={p_alpha}")
            ).json()
            assert any(m["key"] == "discovered_marker" and m["value"] == "ALPHA_MARKER_42" for m in mems)

            # Dissolve team -> both machines return to Unassigned Labor Pool!
            dissolved = (await client.post(f"/api/teams/{team['id']}/dissolve")).json()
            assert len(dissolved["released_machines"]) == 2
            await asyncio.sleep(0.25)
            machines_after = (await client.get("/api/machines")).json()
            assert all(m["current_team_id"] is None for m in machines_after)

            # Verify Web UI pages and distribution endpoints all return 200 OK
            for path in (
                "/",
                f"/teams/{team['id']}",
                "/phonebook",
                "/clones",
                "/machines",
                "/history",
                "/config",
                "/enroll.sh",
                "/spoke/swarm_spoke.py",
                f"/api/teams/{team['id']}/transcript",
            ):
                resp = await client.get(path)
                assert resp.status_code == 200, f"{path} returned {resp.status_code}"
    finally:
        for p in spoke_procs:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        server.should_exit = True
        await hub_task
        mock_srv.shutdown()
