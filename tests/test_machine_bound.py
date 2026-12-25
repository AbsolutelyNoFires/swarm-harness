"""Machine-bound characters working over Mattermost (Slice 3)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import httpx
import uvicorn

import swarm_harness.hub_manager as hub_module
from fake_mattermost import ADMIN, FakeMattermost, Hub, until
from swarm_harness.app import create_app
from test_end_to_end import SPOKE_PATH, _free_port


class Machine:
    """A connected machine whose Spoke is played by the test."""

    def __init__(self, hub: Hub, mid: str, token: str) -> None:
        self.hub, self.id = hub, mid
        self.auth = {"Authorization": f"Bearer {token}"}
        self.frames: list[dict] = []
        hub.app.state.hub._connections[mid] = self

    async def send_text(self, raw: str) -> None:
        frame = json.loads(raw)
        self.frames.append(frame)
        if frame["type"] == "unassign":
            reply = {"type": "unassigned", "assignment_id": frame["assignment_id"]}
            await self.hub.app.state.hub._handle_spoke_frame(self.id, reply)

    async def close(self) -> None:
        pass

    def wakes(self) -> list[tuple[str, str]]:
        found = [(f["priority"], f["reason"]) for f in self.frames if f["type"] == "wake"]
        self.frames.clear()
        return found

    async def call(self, path: str, body: dict) -> dict:
        resp = await self.hub.api.post(f"/api/spoke/{path}", json=body, headers=self.auth)
        assert resp.status_code == 200, resp.text
        return resp.json()

    async def step(self, ack=None, turn="t1") -> dict:
        return await self.call(f"turns/{turn}/step", {"ack": ack})

    async def read(self) -> str:
        """Take the inbox, confirm it, and return it as text."""
        inbox = (await self.step())["inbox"]
        await self.call("turns/t1/release", {"ack": inbox["ack"]})
        return json.dumps(inbox["blocks"])

    async def say(self, content: str, channel: str = "") -> dict:
        return await self.call("chat", {"content": content, "channel": channel})


async def enroll(hub: Hub, mid: str) -> Machine:
    token = (await hub.api.get("/api/tokens")).json()[0]["raw_token"]
    resp = await hub.api.post(
        "/api/enroll", json={"enrollment_token": token, "machine_id": mid, "hostname": mid}
    )
    return Machine(hub, mid, resp.json()["machine_token"])


async def make_team(hub: Hub, *names: str, linked: bool = True, goal: str = "Ship it"):
    """An active team with one machine per character."""
    team = (await hub.api.post("/api/teams", json={"name": "Project X", "goal": goal})).json()
    if linked:
        resp = await hub.api.post(f"/api/teams/{team['id']}/mattermost", json={})
        assert resp.status_code == 200, resp.text
        team = resp.json()
    members = []
    for name in names:
        char = await hub.character(name, connect=False)
        machine = await enroll(hub, f"m-{name.lower()}")
        resp = await hub.api.post(
            f"/api/teams/{team['id']}/assignments",
            json={"machine_id": machine.id, "character_id": char["id"]},
        )
        assert resp.status_code == 200, resp.text
        char = (await hub.api.get(f"/api/characters/{char['id']}")).json()
        if linked:
            await hub.connected(char["id"])
        members.append((char, machine))
    await hub.api.post(f"/api/teams/{team['id']}/start")
    for _, machine in members:
        machine.wakes()
    return team, members


async def expect_wake(machine: Machine, wake: tuple[str, str]) -> None:
    await until(lambda: any(f["type"] == "wake" for f in machine.frames))
    assert machine.wakes()[-1] == wake


# --- Waking and reading -----------------------------------------------------


async def test_what_wakes_a_machine_bound_character(hub):
    team, [(jarvis, m1), (friday, m2)] = await make_team(hub, "Jarvis", "Friday")
    room = team["mm_channel_id"]
    hub.mm.join(room, "u_dave")
    hub.mm.add_channel("general", "u_dave", jarvis["mm_user_id"], friday["mm_user_id"])
    dm = hub.mm.add_channel("dm1", "u_dave", jarvis["mm_user_id"], kind="D")

    hub.mm.post(room, "u_dave", "morning")
    await expect_wake(m1, ("high", "operator_message"))
    assert "@dave (human): morning" in await m1.read()
    hub.mm.post(room, friday["mm_user_id"], "on it")
    await expect_wake(m1, ("normal", "new_chat"))
    await m1.read()
    hub.mm.post(dm, "u_dave", "psst")
    await expect_wake(m1, ("high", "direct_message"))
    await m1.read()

    # Elsewhere, only a mention wakes it; the chatter still arrives with the next turn
    m1.wakes()
    hub.mm.post("general", "u_dave", "nice weather")
    await hub.expect_unread(jarvis["id"], ["nice weather"])
    assert m1.wakes() == []
    hub.mm.post("general", "u_dave", f"right @{jarvis['mm_username']}?")
    await expect_wake(m1, ("high", "mention"))
    text = await m1.read()
    assert "nice weather" in text and "#general" in text
    assert await hub.unread(jarvis["id"]) == []


async def test_unconfirmed_messages_are_handed_over_again(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    hub.mm.post(team["mm_channel_id"], "u_admin", "one")
    await hub.expect_unread(jarvis["id"], ["one"])
    first = (await m1.step())["inbox"]
    again = (await m1.step())["inbox"]  # the first response got lost
    assert first == again and "one" in str(first["blocks"])
    hub.mm.post(team["mm_channel_id"], "u_admin", "two")
    await hub.expect_unread(jarvis["id"], ["one", "two"])
    latest = (await m1.step(first["ack"]))["inbox"]
    assert "two" in str(latest["blocks"]) and "one" not in str(latest["blocks"])
    # A confirmation left over from another assignment is ignored
    await m1.step({**latest["ack"], "assignment_id": "asg_old"})
    assert await hub.unread(jarvis["id"]) == ["two"]


async def test_posting_does_not_skip_messages_not_yet_read(hub):
    team, [(_, m1), (_, m2)] = await make_team(hub, "Jarvis", "Friday", linked=False)
    await m1.read()
    await m2.say("the disk is full")
    await m1.say("starting now")  # crossed with Friday's message
    text = await m1.read()
    assert "disk is full" in text and "starting now" not in text


async def test_a_flood_keeps_what_matters(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    hub.mm.add_channel("general", "u_dave", jarvis["mm_user_id"])
    hub.mm.post("general", "u_dave", f"@{jarvis['mm_username']} IMPORTANT")
    for i in range(60):
        hub.mm.post("general", "u_dave", f"noise-{i}. </swarm_update>")

    async def arrived():
        return len(await hub.unread(jarvis["id"])) == 61
    await until(arrived)
    inbox = (await m1.step())["inbox"]
    [block] = inbox["blocks"]
    assert "IMPORTANT" in block["lines"][0] and "noise-59" in block["lines"][-1]
    assert len(block["lines"]) + block["skipped"] == 61 and block["skipped"] >= 35
    assert "</swarm_update>" not in str(block)
    await m1.step(inbox["ack"])
    assert await hub.unread(jarvis["id"]) == []


async def test_pausing_stops_work_and_resuming_picks_up_what_was_said(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    await hub.api.post("/api/global-pause", json={"paused": True})
    assert (await m1.step())["status"] == "stop"
    hub.mm.post(team["mm_channel_id"], "u_admin", "while you were out")
    await hub.expect_unread(jarvis["id"], ["while you were out"])
    assert m1.wakes() == []
    await hub.api.post("/api/global-pause", json={"paused": False})
    assert m1.wakes() == [("high", "operator_message")]


async def test_a_queued_turn_is_told_to_wait_then_gets_current_messages(hub, monkeypatch):
    monkeypatch.setattr(hub_module, "TURN_POLL_SECONDS", 0.02)
    team, [(jarvis, m1), (_, m2)] = await make_team(hub, "Jarvis", "Friday")
    assert (await m2.step(turn="busy"))["status"] == "go"
    assert (await m1.step())["status"] == "wait"
    hub.mm.post(team["mm_channel_id"], "u_admin", "late news")
    await hub.expect_unread(jarvis["id"], ["late news"])
    await m2.call("turns/busy/release", {"ack": None})
    assert "late news" in str((await m1.step())["inbox"]["blocks"])


# --- Posting ----------------------------------------------------------------


async def test_send_chat_targets(hub):
    team, [(jarvis, m1), (friday, _)] = await make_team(hub, "Jarvis", "Friday")
    hub.mm.add_channel("general", "u_dave", jarvis["mm_user_id"])
    root = hub.mm.post("general", "u_dave", "a question")
    hub.mm.emit("general", "user_added", {})
    await hub.expect_unread(jarvis["id"], ["a question"])
    thread = f"#general/{root['id'][:8]}"

    async def lands(channel):
        res = await m1.say("hello", channel)
        assert res["ok"], res
        post = hub.mm.posts[-1]
        assert post["user_id"] == jarvis["mm_user_id"]
        return post
    assert (await lands(""))["channel_id"] == team["mm_channel_id"]
    assert (await lands("#general"))["channel_id"] == "general"
    assert (await lands("GENERAL"))["root_id"] == ""
    assert (await lands(thread))["root_id"] == root["id"]
    dm = (await lands("@dave"))["channel_id"]
    assert hub.mm.members[dm] == {"u_dave", jarvis["mm_user_id"]}
    to_friday = (await lands(f"@{friday['mm_username']}"))["channel_id"]
    assert friday["mm_user_id"] in hub.mm.members[to_friday]

    count = len(hub.mm.posts)
    for bad, hint in (("#secret", "#general"), ("@nobody", "nobody"), ("#general/zzzz", "thread")):
        res = await m1.say("hello", bad)
        assert not res["ok"] and hint in res["error"]
    assert len(hub.mm.posts) == count


async def test_long_posts_are_split(hub):
    _, [(_, m1)] = await make_team(hub, "Jarvis")
    before = len(hub.mm.posts)
    text = "x" * 20_000
    assert (await m1.say(text))["ok"]
    parts = [p["message"] for p in hub.mm.posts[before:]]
    assert "".join(parts) == text and max(map(len, parts)) <= 16383


async def test_threads_are_answered_in_the_thread(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    root = hub.mm.post(team["mm_channel_id"], jarvis["mm_user_id"], "done!")
    hub.mm.post(team["mm_channel_id"], "u_admin", "how?", root_id=root["id"])
    await hub.expect_unread(jarvis["id"], ["how?"])
    target = (await m1.step())["inbox"]["reply_to"]
    assert (await m1.say("like this", target))["ok"]
    assert hub.mm.posts[-1]["root_id"] == root["id"]


# --- Teams and channels -----------------------------------------------------


async def test_linking_a_team_to_a_channel(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis", linked=False)
    url = f"/api/teams/{team['id']}/mattermost"
    hub.mm.add_channel("war-room", "u_dave")
    hub.mm.channels["war-room"]["header"] = "Important stuff"
    for bad in ("town-square", "!!!"):
        assert (await hub.api.post(url, json={"channel": bad})).status_code == 400
    linked = (await hub.api.post(url, json={"channel": "War Room"})).json()
    assert linked["mm_channel_name"] == "war-room"
    await hub.api.post(url, json={})  # repeating changes nothing
    header = hub.mm.channels["war-room"]["header"]
    assert header == f"Important stuff | [Hub workspace](http://t/teams/{team['id']})"
    char = (await hub.api.get(f"/api/characters/{jarvis['id']}")).json()
    assert char["mm_user_id"] in hub.mm.members["war-room"]
    assert "refresh" in [f["type"] for f in m1.frames]

    other = (await hub.api.post("/api/teams", json={"name": "Other"})).json()
    resp = await hub.api.post(f"/api/teams/{other['id']}/mattermost", json={"channel": "war-room"})
    assert resp.status_code == 400 and "Project X" in resp.json()["detail"]
    resp = await hub.api.post(f"/api/teams/{team['id']}/chat", json={"content": "hi"})
    assert resp.status_code == 409
    page = (await hub.api.get(f"/teams/{team['id']}")).text
    assert "war-room" in page


async def test_a_failed_link_can_be_retried(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis", linked=False)
    hub.mm.fail[r"/users/\w+/tokens"] = 500
    url = f"/api/teams/{team['id']}/mattermost"
    assert (await hub.api.post(url, json={})).status_code == 502
    assert (await hub.api.post(url, json={})).status_code == 200
    await hub.connected(jarvis["id"])
    assert list(hub.mm.channels).count("project-x") == 1


async def test_a_failed_clone_assignment_leaves_nothing_behind(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    machine = await enroll(hub, "spare")
    body = {"machine_id": machine.id, "character_id": jarvis["id"], "clone": True}
    hub.mm.fail[r"/channels/[\w-]+/members"] = 500
    url = f"/api/teams/{team['id']}/assignments"
    assert (await hub.api.post(url, json=body)).status_code == 502
    chars = (await hub.api.get("/api/characters")).json()
    assert not [c for c in chars if c["is_clone"]]
    assert len(hub.mm.disabled) == 1  # the clone's bot
    assert (await hub.api.post(url, json=body)).status_code == 200


async def test_binding_a_character_straight_to_a_machine(hub):
    jarvis = await hub.character("Jarvis", connect=False)
    laptop = await enroll(hub, "my-dell-laptop")
    await hub.api.post(
        "/api/memories",
        json={"scope": "character", "owner_id": jarvis["id"], "key": "k", "value": "kept"},
    )
    url = f"/api/characters/{jarvis['id']}/bind"
    resp = await hub.api.post(url, json={"machine_id": laptop.id})
    assert resp.status_code == 200, resp.text
    asg = resp.json()
    assert laptop.wakes() == []  # nothing to do yet
    await hub.connected(jarvis["id"])

    char = (await hub.api.get(f"/api/characters/{jarvis['id']}")).json()
    dm = hub.mm.add_channel("dm1", "u_dave", char["mm_user_id"], kind="D")
    hub.mm.post(dm, "u_dave", "hi Jarvis")
    await expect_wake(laptop, ("high", "direct_message"))
    inbox = (await laptop.step())["inbox"]
    assert inbox["reply_to"] == "@dave"
    lost = await laptop.say("hello?")
    assert not lost["ok"] and "@username" in lost["error"]
    # A second machine is refused without leaving a team behind
    spare = await enroll(hub, "spare")
    teams = len((await hub.api.get("/api/teams")).json())
    assert (await hub.api.post(url, json={"machine_id": spare.id})).status_code == 400
    assert len((await hub.api.get("/api/teams")).json()) == teams

    await hub.api.delete(f"/api/assignments/{asg['id']}")
    machines = {m["id"]: m for m in (await hub.api.get("/api/machines")).json()}
    assert machines[laptop.id]["current_team_id"] is None
    assert machines[laptop.id]["lifecycle"] == "persistent"
    mems = await hub.api.get(f"/api/memories?scope=character&owner_id={jarvis['id']}")
    assert mems.json()[0]["value"] == "kept"
    assert (await hub.api.post(url, json={"machine_id": laptop.id})).status_code == 200


# --- Acceptance: real Spokes ------------------------------------------------


def _tool(name: str, /, **args) -> dict:
    fn = {"name": name, "arguments": json.dumps(args)}
    return {"id": f"call_{name}", "type": "function", "function": fn}


async def test_a_queued_spoke_starts_with_messages_sent_while_it_waited(tmp_path, monkeypatch):
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setattr(hub_module, "TURN_POLL_SECONDS", 0.3)
    prompts: dict[str, list[list[dict]]] = {"Worker": [], "Jarvis": []}
    gpu_free = asyncio.Event()

    async def llm(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "mock"}]})
        messages = json.loads(req.content)["messages"]
        who = "Worker" if "(Worker" in messages[0]["content"] else "Jarvis"
        prompts[who].append(messages)
        reply = [_tool("end_turn", status="idle")]
        if who == "Worker":
            await gpu_free.wait()
        elif len(prompts[who]) == 1:
            reply = [
                _tool("bash", command="echo BASH_$((40+2))"),
                _tool("memory", action="set", key="fact", value="MEMORIZED"),
            ]
        elif len(prompts[who]) == 2:
            reply = [_tool("send_chat", message="All good, team."),
                     _tool("send_chat", message="Just for you, Dave.", channel="@dave"),
                     _tool("end_turn", status="idle")]
        message = {"role": "assistant", "content": "<think>SECRET_THOUGHT</think>",
                   "tool_calls": reply}
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": message}]})

    server = FakeMattermost()
    app = create_app(
        db_path=str(tmp_path / "h.db"),
        llm_transport=httpx.MockTransport(llm),
        mm_transport=server.transport,
        mm_ws_factory=server.connect,
    )
    port = _free_port()
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    running = asyncio.create_task(web.serve())
    spokes: list[subprocess.Popen] = []
    try:
        await until(lambda: web.started)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=15) as api:
            hub = Hub(app, api, server)
            enroll_token = (await api.get("/api/tokens")).json()[0]["raw_token"]
            for mid in ("box-worker", "box-jarvis"):
                spokes.append(subprocess.Popen(
                    [sys.executable, "-S", str(SPOKE_PATH), "--hub-url", str(api.base_url),
                     "--token", enroll_token, "--machine-id", mid, "--workdir", str(tmp_path),
                     "--state-file", str(tmp_path / f"{mid}.json")],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ))
            await until(lambda: len(app.state.hub.connected_machine_ids()) == 2, 15)

            team = (await api.post("/api/teams", json={"name": "Project X", "goal": "Go"})).json()
            team = (await api.post(f"/api/teams/{team['id']}/mattermost", json={})).json()
            room = team["mm_channel_id"]
            assert f"/teams/{team['id']}" in server.channels[room]["header"]
            await api.post(f"/api/teams/{team['id']}/start")

            async def assign(name: str, mid: str) -> dict:
                char = await hub.character(name)
                resp = await api.post(f"/api/teams/{team['id']}/assignments",
                                      json={"machine_id": mid, "character_id": char["id"]})
                assert resp.status_code == 200, resp.text
                return char

            await assign("Worker", "box-worker")
            await until(lambda: prompts["Worker"])  # now holding the GPU
            jarvis = await assign("Jarvis", "box-jarvis")
            await until(lambda: app.state.scheduler.get_status().waiting_queue)

            server.join(room, "u_dave")
            dm = server.add_channel("dm1", "u_dave", jarvis["mm_user_id"], kind="D")
            server.post(dm, "u_dave", "private question")
            server.post(room, "u_dave", f"@{jarvis['mm_username']} status?")

            async def both_mirrored():
                return len(await hub.unread(jarvis["id"])) == 2
            await until(both_mirrored)
            await asyncio.sleep(0.7)  # several polls: still queued, still nothing sent
            assert prompts["Jarvis"] == []
            gpu_free.set()

            def posts():
                return [p for p in server.posts if p["user_id"] == jarvis["mm_user_id"]]
            await until(lambda: len(posts()) == 2, 10)
            await until(lambda: not app.state.scheduler.get_status().active_leases, 10)

            first, second = prompts["Jarvis"][:2]
            assert str(first).count("private question") == 1 and str(first).count("status?") == 1
            assert 'reply_with_channel="@dave"' in str(first[-1]["content"])
            assert second[: len(first)] == first  # append-only
            assert "BASH_42" in str(second)

            assert [p["message"] for p in posts()] == ["All good, team.", "Just for you, Dave."]
            assert posts()[0]["channel_id"] == room
            assert server.members[posts()[1]["channel_id"]] == {"u_dave", jarvis["mm_user_id"]}
            everything_public = str(server.posts) + str(server.channels)
            for private in ("SECRET_THOUGHT", "BASH_42", "MEMORIZED"):
                assert private not in everything_public
            # Activity travels over the Spoke's WebSocket, separately from the calls above
            async def bash_logged():
                events = (await api.get(f"/api/teams/{team['id']}/events")).json()
                return any("BASH_42" in str(e["payload"]) for e in events)
            await until(bash_logged)
            calls = (await api.get(f"/api/history?team_id={team['id']}")).json()
            assert any("SECRET_THOUGHT" in c["thinking_text"] for c in calls)
            memories = await api.get(f"/api/memories?scope=character&owner_id={jarvis['id']}")
            assert memories.json()[0]["value"] == "MEMORIZED"
            assert await hub.unread(jarvis["id"]) == []
    finally:
        gpu_free.set()
        for p in spokes:
            p.terminate()
        for p in spokes:
            p.wait(timeout=5)
        web.should_exit = True
        await running


# --- Slice A: 16k parity, bot-to-bot DM wake, channel members & cron self-wake ---


async def test_slice_a_16k_message_parity_and_bot_to_bot_dm_wake(hub):
    team, [(jarvis, m1), (friday, m2)] = await make_team(hub, "Jarvis", "Friday")
    room = team["mm_channel_id"]

    # 12k message passes through intact (old limit was 4k)
    payload_12k = "A" * 12_000
    hub.mm.post(room, "u_admin", payload_12k)
    await expect_wake(m1, ("high", "operator_message"))
    text_12k = await m1.read()
    assert payload_12k in text_12k and "[truncated]" not in text_12k

    # >16k message is truncated cleanly
    payload_17k = "B" * 17_000
    hub.mm.post(room, "u_admin", payload_17k)
    await expect_wake(m1, ("high", "operator_message"))
    text_17k = await m1.read()
    assert "[truncated]" in text_17k and ("B" * 16_000) in text_17k

    # Bot-to-bot DM wakes with reason="direct_message" (not "new_chat")
    m1.wakes()
    dm = hub.mm.add_channel("dm_bot", jarvis["mm_user_id"], friday["mm_user_id"], kind="D")
    hub.mm.post(dm, friday["mm_user_id"], "Task complete, artifact ready")
    await expect_wake(m1, ("normal", "direct_message"))
    assert "Task complete, artifact ready" in await m1.read()


async def test_slice_a_channel_members_cached_and_in_bundle(hub):
    team, [(jarvis, m1), (friday, _)] = await make_team(hub, "Jarvis", "Friday")
    room = team["mm_channel_id"]
    hub.mm.join(room, "u_dave")
    hub.mm.add_channel("daily-ai-papers", "u_admin", jarvis["mm_user_id"])
    hub.mm.emit("daily-ai-papers", "user_added", {"user_id": jarvis["mm_user_id"]})

    async def members_synced():
        resp = await hub.api.get("/api/spoke/bundle", headers=m1.auth)
        cm = resp.json()["chat"].get("channel_members") or {}
        room_members = cm.get(f"#{team['mm_channel_name']}") or []
        return "dave" in room_members and "#daily-ai-papers" in cm

    await until(members_synced)
    bundle = (await hub.api.get("/api/spoke/bundle", headers=m1.auth)).json()
    cm = bundle["chat"]["channel_members"]
    assert "dave" in cm[f"#{team['mm_channel_name']}"]
    assert jarvis["mm_username"] in cm[f"#{team['mm_channel_name']}"]
    assert friday["mm_username"] in cm[f"#{team['mm_channel_name']}"]
    assert cm["#daily-ai-papers"] == sorted(["administrator", jarvis["mm_username"]])


async def test_slice_a_spoke_self_wake_endpoint(hub):
    team, [(_, m1), (_, m2)] = await make_team(hub, "Jarvis", "Friday")
    m1.wakes()
    m2.wakes()

    # Unauthorized request is rejected
    bad = await hub.api.post("/api/spoke/wake", json={"note": "hi"})
    assert bad.status_code == 401

    # Machine wakes only itself with scheduled_wake + note
    resp = await hub.api.post(
        "/api/spoke/wake", json={"note": "Run daily digest"}, headers=m1.auth
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["sent"] is True
    wake_frames = [f for f in m1.frames if f["type"] == "wake"]
    assert len(wake_frames) == 1
    assert wake_frames[0]["reason"] == "scheduled_wake"
    assert wake_frames[0]["priority"] == "normal"
    assert wake_frames[0]["note"] == "Run daily digest"
    assert m2.wakes() == []  # never wakes another machine

    # While globally paused, wake is accepted but not delivered
    await hub.api.post("/api/global-pause", json={"paused": True})
    paused_resp = await hub.api.post("/api/spoke/wake", json={"note": "paused"}, headers=m1.auth)
    assert paused_resp.status_code == 200 and paused_resp.json()["sent"] is False
    await hub.api.post("/api/global-pause", json={"paused": False})

    # Unassigned machine gets 409
    spare = await enroll(hub, "m-spare")
    unassigned = await hub.api.post("/api/spoke/wake", json={"note": "nope"}, headers=spare.auth)
    assert unassigned.status_code == 409


async def test_slice_a_spoke_wake_cli(tmp_path):
    server = FakeMattermost()
    app = create_app(
        db_path=str(tmp_path / "wake_cli.db"),
        mm_transport=server.transport,
        mm_ws_factory=server.connect,
    )
    port = _free_port()
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    running = asyncio.create_task(web.serve())
    try:
        await until(lambda: web.started)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=15) as api:
            hub = Hub(app, api, server)
            enroll_token = (await api.get("/api/tokens")).json()[0]["raw_token"]
            enr = (
                await api.post(
                    "/api/enroll",
                    json={"enrollment_token": enroll_token, "machine_id": "m-cron", "hostname": "cron-box"},
                )
            ).json()
            mach = Machine(hub, "m-cron", enr["machine_token"])
            char = await hub.character("CronBot", connect=False)
            team = (await api.post("/api/teams", json={"name": "CronTeam", "goal": "Tick"})).json()
            await api.post(
                f"/api/teams/{team['id']}/assignments",
                json={"machine_id": "m-cron", "character_id": char["id"]},
            )
            await api.post(f"/api/teams/{team['id']}/start")
            mach.wakes()

            state_path = tmp_path / "state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "machine_id": "m-cron",
                        "machine_token": enr["machine_token"],
                        "hub_url": f"http://127.0.0.1:{port}",
                    }
                ),
                encoding="utf-8",
            )
            proc = await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    "-S",
                    str(SPOKE_PATH),
                    "--state-file",
                    str(state_path),
                    "--wake",
                    "Hourly report",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert proc.returncode == 0, proc.stderr
            assert "Wake sent" in proc.stdout
            wake_frames = [f for f in mach.frames if f["type"] == "wake"]
            assert len(wake_frames) == 1
            assert wake_frames[0]["reason"] == "scheduled_wake"
            assert wake_frames[0]["note"] == "Hourly report"
    finally:
        web.should_exit = True
        await running
