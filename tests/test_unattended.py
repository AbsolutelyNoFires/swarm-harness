"""Running for a long time without anyone watching (Slice 7)."""

from __future__ import annotations

import asyncio
import http.server
import json
import logging
import os
import random
import re
import subprocess
import sys
import threading
import time

import httpx
import pytest
import uvicorn

import swarm_harness.lounge as lounge_module
from fake_mattermost import ADMIN, FakeMattermost, Hub, until
from swarm_harness.__main__ import _hide_tokens
from swarm_harness.app import create_app
from swarm_harness.db import Database
from swarm_harness.models import CharacterCreate, TeamCreate
from swarm_harness.spoke import swarm_spoke
from swarm_harness.spoke.swarm_spoke import ContextManager
from test_end_to_end import SPOKE_PATH, _free_port
from test_machine_bound import _tool, make_team


async def test_bots_are_disabled_later_if_mattermost_was_away(hub):
    _, [(jarvis, _)] = await make_team(hub, "Jarvis")
    keeper = hub.app.state.housekeeping
    clone = (await hub.api.post(f"/api/characters/{jarvis['id']}/clone", json={})).json()
    clone = (await hub.api.post(f"/api/characters/{clone['id']}/mattermost")).json()
    hub.mm.fail[r"/bots/\w+/disable"] = 503
    gone = (await hub.api.delete(f"/api/characters/{clone['id']}")).json()
    assert "keep trying" in gone["warning"] and not hub.mm.disabled
    hub.mm.fail[r"/bots/\w+/disable"] = 503
    await keeper.retire_bots()
    assert not hub.mm.disabled
    await hub.api.put("/api/config", json={"mm_base_url": "http://elsewhere:8065"})
    resp = await hub.api.put("/api/mattermost/admin-token", json={"token": ADMIN})
    assert resp.status_code == 200, resp.text
    await keeper.retire_bots()  # not that server's bot
    assert not hub.mm.disabled
    await hub.api.put("/api/config", json={"mm_base_url": "http://swarm:8065"})
    await keeper.retire_bots()
    assert hub.mm.disabled == {clone["mm_user_id"]}
    assert await hub.app.state.db.list_retiring_bots("http://swarm:8065") == []


async def test_history_is_compact_and_limited_but_memories_stay(tmp_path):
    db = Database(str(tmp_path / "h.db"))
    await db.connect()
    try:
        char = await db.create_character(CharacterCreate(name="Jarvis"))
        await db.upsert_memory("character", char.id, "k", "kept")
        team = await db.create_team(TeamCreate(name="T"))
        machine, _ = await db.register_or_update_machine(machine_id="m", hostname="m")
        asg = await db.create_assignment(team_id=team.id, machine_id="m", character_id=char.id)
        assert not await db.has_worked(asg.id)
        prompt = [{"role": "user", "content": os.urandom(20_000).hex()}]
        for i in range(120):
            await db.insert_llm_call(assignment_id=asg.id, step_index=i, request_messages=prompt,
                                     response_raw={"n": i})
        full = await db.used_mb()
        assert full < 120 * 0.04  # less than the text itself
        [last] = await db.list_llm_calls(limit=1)
        assert last.request_messages == prompt and last.response_raw == {"n": 119}
        for _ in range(3):
            assert await db.prune_history()
        assert await db.used_mb() < full * 0.8
        assert (await db.list_llm_calls(limit=1))[0].step_index == 119
        await db.conn.execute("UPDATE llm_calls SET assignment_id = 'other'")
        assert await db.has_worked(asg.id)
        assert (await db.list_memories("character", char.id))[0].value == "kept"
    finally:
        await db.close()


def test_a_broken_off_turn_leaves_a_valid_conversation():
    ctx = ContextManager()
    ctx.messages = [{"role": "user", "content": "go"}]
    ctx.append_assistant("", [_tool("bash", command="x"), _tool("send_chat", message="y")])
    ctx.append_tool_result("call_bash", "bash", "ok")
    ctx.close_open_calls()
    ctx.close_open_calls()
    assert [m.get("tool_call_id") for m in ctx.messages[2:]] == ["call_bash", "call_send_chat"]
    assert "Interrupted" in ctx.messages[-1]["content"]


def test_requests_wait_for_a_restarting_hub(monkeypatch):
    port = _free_port()
    got = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(self.rfile.read(int(self.headers["content-length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    def come_back():
        time.sleep(0.5)
        with http.server.HTTPServer(("127.0.0.1", port), Handler) as server:
            server.handle_request()

    back = threading.Thread(target=come_back)
    back.start()
    client = swarm_spoke.HubHTTPClient(f"http://127.0.0.1:{port}", "t")
    assert client.request_json("POST", "/api/spoke/chat", {"n": 1}) == {}
    back.join()
    assert got == [b'{"n": 1}']
    monkeypatch.setattr(swarm_spoke, "HUB_RESTART_SECONDS", 0)
    with pytest.raises(RuntimeError, match="refused"):
        client.request_json("POST", "/api/spoke/chat", {"n": 2})


def test_tokens_stay_out_of_the_log():
    args = (("10.0.0.1", 5), "/ws/spoke?token=spoke_SECRET&x=1")
    record = logging.LogRecord("uvicorn.error", 20, "", 0, '%s - "WebSocket %s" [accepted]', args, None)
    assert _hide_tokens(record)
    assert "SECRET" not in record.getMessage() and "x=1" in record.getMessage()


# --- A night in fast forward --------------------------------------------------

SECONDS = float(os.environ.get("SOAK_SECONDS", 15))


async def test_a_busy_night(tmp_path, monkeypatch, caplog):
    """Questions keep coming while the Hub restarts and Mattermost and the model drop out."""
    seed = int(os.environ.get("SOAK_SEED", random.randrange(10**6)))
    print("SOAK_SEED", seed)
    rng = random.Random(seed)
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setattr(lounge_module, "TICK_SECONDS", 0.2)
    busy, most_busy, llm_down, lounge_turns = 0, 0, False, 0

    async def llm(req: httpx.Request) -> httpx.Response:
        nonlocal busy, most_busy, lounge_turns
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "mock"}]})
        busy += 1
        most_busy = max(most_busy, busy)
        try:
            await asyncio.sleep(0.02)
        finally:
            busy -= 1
        if llm_down:
            return httpx.Response(503, text="model is loading")
        messages = json.loads(req.content)["messages"]
        if "tools" not in json.loads(req.content):
            lounge_turns += 1
            triage = "glancing at your chat app" in messages[0]["content"]
            message = {"role": "assistant", "content": "1" if triage else "nice night"}
            return httpx.Response(200, json={"choices": [{"message": message}]})
        # Every call must have its answer, whatever was interrupted
        calls = [c["id"] for m in messages for c in m.get("tool_calls") or []]
        assert calls == [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        asked: dict[str, str] = {}
        for m in messages:
            if m["role"] == "assistant":
                continue
            for block in re.finditer(r"<swarm_(?:update|history)([^>]*)>(.*?)</swarm", str(m["content"]), re.S):
                target = re.search(r'reply_with_channel="([^"]+)"', block[1])
                for q in re.findall(r"QUESTION-(\d+)", block[2]):
                    asked[q] = target[1] if target else ""
        failed = {m["tool_call_id"] for m in messages if m["role"] == "tool"
                  and str(m["content"]).startswith(("Not posted", "[Interrupted"))}
        text = json.dumps([c for m in messages for c in m.get("tool_calls") or []
                           if c["id"] not in failed])
        todo = [q for q in asked if f"ANSWER-{q}." not in text]
        n = len(calls)
        if todo and messages[-1]["role"] != "tool":
            reply = [_tool("bash", command="echo looking")]
        elif todo:
            args = {"message": f"ANSWER-{todo[0]}."}
            if asked[todo[0]]:
                args["channel"] = asked[todo[0]]
            reply = [_tool("send_chat", **args)]
        else:
            reply = [_tool("end_turn", status="idle")]
        for i, call in enumerate(reply):
            call["id"] = f"c{n + i}"
        message = {"role": "assistant", "content": "", "tool_calls": reply}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    server = FakeMattermost()
    port = _free_port()
    web = running = app = None

    async def start_hub():
        nonlocal web, running, app
        app = create_app(db_path=str(tmp_path / "h.db"), llm_transport=httpx.MockTransport(llm),
                         mm_transport=server.transport, mm_ws_factory=server.connect)
        app.state.mm_bridge.backoff_base = 0.05
        web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                            log_level="error", timeout_graceful_shutdown=1))
        running = asyncio.create_task(web.serve())
        await until(lambda: web.started)

    async def stop_hub():
        web.should_exit = True
        await running

    await start_hub()
    spokes: list[subprocess.Popen] = []
    machines = ["box-0", "box-1", "box-2", "box-3"]
    questions: dict[str, tuple[str, str]] = {}  # number -> (who, where)
    restarts = 0
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=15) as api:
            hub = Hub(app, api, server)
            token = (await api.get("/api/tokens")).json()[0]["raw_token"]
            for mid in machines:
                spokes.append(subprocess.Popen(
                    [sys.executable, "-S", str(SPOKE_PATH), "--hub-url", str(api.base_url),
                     "--token", token, "--machine-id", mid, "--workdir", str(tmp_path),
                     "--state-file", str(tmp_path / f"{mid}.json")],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            await until(lambda: len(app.state.hub.connected_machine_ids()) == 4, 15)
            await api.patch("/api/lounge/settings", json={
                "lounge_enabled": True, "lounge_quiet_seconds": 0.2, "lounge_min_gap_seconds": 0.2})
            team = (await api.post("/api/teams", json={"name": "Night Shift", "goal": "g"})).json()
            team = (await api.post(f"/api/teams/{team['id']}/mattermost", json={})).json()
            room = team["mm_channel_id"]
            server.join(room, "u_dave")
            await api.post(f"/api/teams/{team['id']}/start")
            workers = []
            for i in range(3):
                char = await hub.character(f"Worker {i}")
                resp = await api.post(f"/api/teams/{team['id']}/assignments", json={
                    "machine_id": machines[i], "character_id": char["id"]})
                assert resp.status_code == 200, resp.text
                char["dm"] = server.add_channel(  # named as Mattermost would find it again
                    "dm_" + "_".join(sorted(["u_dave", char["mm_user_id"]])),
                    "u_dave", char["mm_user_id"], kind="D")
                server.emit(char["dm"], "direct_added", {})
                workers.append(char)
            for name in ("Idler One", "Idler Two"):
                char = await hub.character(name)
                resp = await api.patch(f"/api/characters/{char['id']}", json={
                    "energy": 100, "energy_threshold": 5, "energy_regen_per_min": 200,
                    "reply_cooldown_seconds": 0})
                assert resp.status_code == 200, resp.text
                if "lobby" not in server.channels:
                    server.add_channel("lobby", "u_dave")
                server.join("lobby", char["mm_user_id"])

            async def clone_comes_and_goes():
                resp = await api.post(f"/api/teams/{team['id']}/assignments", json={
                    "machine_id": machines[3], "character_id": workers[0]["id"], "clone": True})
                if resp.status_code == 200:
                    await asyncio.sleep(rng.uniform(0.1, 1))
                    done = await api.post(f"/api/assignments/{resp.json()['id']}/part-ways", json={})
                    assert done.status_code == 200, done.text

            end = time.monotonic() + SECONDS
            events = ["restart", "restart", "llm", "drop", "clone", "clone"]
            due = sorted((time.monotonic() + SECONDS * rng.uniform(0.1, 0.85), e) for e in events)
            while time.monotonic() < end:
                for _ in range(rng.choice([0, 0, 1, 3])):
                    who, n = rng.choice(workers), str(len(questions))
                    where = who["dm"] if rng.random() < 0.5 else room
                    questions[n] = (who["mm_user_id"], where)
                    server.post(where, "u_dave", f"@{who['mm_username']} QUESTION-{n}")
                if rng.random() < 0.4:
                    server.post("lobby", "u_dave", "how is everyone?")
                while due and due[0][0] < time.monotonic():
                    event = due.pop(0)[1]
                    if event == "restart":
                        restarts += 1
                        await stop_hub()
                        await asyncio.sleep(rng.uniform(0, 1))
                        await start_hub()
                        hub = Hub(app, api, server)
                    elif event == "llm":
                        llm_down = True
                        await asyncio.sleep(1.0)
                        llm_down = False
                    elif event == "drop":
                        server.drop_sockets()
                    else:
                        await clone_comes_and_goes()
                await asyncio.sleep(rng.choice([0.05, 0.3, 0.3, 1.0]))

            def answered() -> set[str]:
                got = set()
                for p in server.posts:
                    if m := re.fullmatch(r"ANSWER-(\d+)\.", p["message"]):
                        if (p["user_id"], p["channel_id"]) == questions[m[1]]:
                            got.add(m[1])
                return got

            try:
                await until(lambda: answered() == set(questions), 30)
            except TimeoutError:
                missing = {q: questions[q] for q in set(questions) - answered()}
                states = [(a.callsign, a.agent_state) for a in
                          await app.state.db.list_team_assignments(team["id"])]
                calls = await app.state.db.list_llm_calls(limit=3000)
                seen = {}
                for q, (user, _) in missing.items():
                    char = next(w["id"] for w in workers if w["mm_user_id"] == user)
                    call = next((c for c in calls if c.character_id == char
                                 and f"QUESTION-{q}" in json.dumps(c.request_messages[1:])), None)
                    tried = {c["id"] for m in (call.request_messages if call else [])
                             for c in m.get("tool_calls") or [] if f"ANSWER-{q}." in str(c)}
                    seen[q] = call and [str(m["content"])[:300] for m in call.request_messages
                                        if m.get("tool_call_id") in tried]
                unread = {w["name"]: await hub.unread(w["id"]) for w in workers}
                raise AssertionError(
                    f"unanswered {missing}; agents {states}; in prompts {seen}; unread {unread}"
                ) from None
            wrong = [p for p in server.posts if (m := re.fullmatch(r"ANSWER-(\d+)\.", p["message"]))
                     and p["channel_id"] != questions[m[1]][1]]
            assert not wrong
            assert most_busy == 1 and restarts == 2
            await until(lambda: lounge_turns, 10)  # it had to wait for a quiet moment
            await api.patch("/api/lounge/settings", json={"lounge_enabled": False})

            # Nothing else comes along to wake this one up again
            async def states():
                return [a.agent_state for a in await app.state.db.list_team_assignments(team["id"])]

            llm_down = True
            questions["9999"] = (workers[0]["mm_user_id"], workers[0]["dm"])
            server.post(workers[0]["dm"], "u_dave", "QUESTION-9999")

            async def gave_up():
                return "error" in await states()

            await until(gave_up, 20)
            llm_down = False
            await until(lambda: "9999" in answered(), 20)
            await until(lambda: not app.state.scheduler.get_status().active_leases, 10)
            await app.state.housekeeping.retire_bots()
            everyone = await app.state.db.list_characters(status=None)
            clones = [c for c in everyone if c.is_clone]
            assert len(clones) == 2 and all(c.status == "archived" for c in clones)
            assert {c.mm_user_id for c in clones} <= server.disabled
            assert not [p for p in spokes if p.poll() is not None]
            errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
            assert not errors
            print(len(questions), "questions,", lounge_turns, "lounge calls")
    finally:
        for p in spokes:
            p.terminate()
        for p in spokes:
            p.wait(timeout=5)
        await stop_hub()
