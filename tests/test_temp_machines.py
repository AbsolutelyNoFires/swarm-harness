"""Temporary machines through Semaphore, played by a stand-in (Slice 6)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time

import httpx
import pytest
import uvicorn

import swarm_harness.temp_machines as temp_module
from fake_mattermost import ADMIN, FakeMattermost, Hub, until
from fake_semaphore import DESTROY, SPAWN, TOKEN, URL, FakeSemaphore
from swarm_harness.app import create_app
from test_coordinator import boss_on, bundle, use
from test_end_to_end import SPOKE_PATH, _free_port
from test_machine_bound import Machine, _tool, enroll, make_team

SETTINGS = {
    "semaphore_url": URL,
    "semaphore_spawn_template_id": SPAWN,
    "semaphore_destroy_template_id": DESTROY,
    "max_temp_machines": 2,
}


@pytest.fixture
async def hub(tmp_path, monkeypatch):
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setattr(temp_module, "TICK_SECONDS", 3600)  # tests reconcile themselves
    server, sem = FakeMattermost(), FakeSemaphore()
    app = create_app(db_path=str(tmp_path / "h.db"), mm_transport=server.transport,
                     mm_ws_factory=server.connect, semaphore_transport=sem.transport)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as api:
            hub = Hub(app, api, server)
            hub.sem, hub.temp, hub.tokens = sem, app.state.temp_machines, []
            sem.on_spawn = lambda vmid, env, secret: hub.tokens.append(secret["reservation_token"])
            await configure(api)
            yield hub


async def configure(api) -> None:
    assert (await api.put("/api/config", json=SETTINGS)).status_code == 200
    assert (await api.put("/api/semaphore/token", json={"token": TOKEN})).status_code == 200


async def spawn(hub, team, char, status=200, **extra) -> dict:
    resp = await hub.api.post(f"/api/teams/{team['id']}/spawn",
                              json={"character_id": char["id"], **extra})
    assert resp.status_code == status, resp.text
    return resp.json()


async def arrive(hub, token=None, status=200, **extra) -> Machine | None:
    """The container boots and its Spoke enrolls."""
    resp = await hub.api.post("/api/enroll", json={
        "enrollment_token": token or hub.tokens[-1], "hostname": "whatever", **extra})
    assert resp.status_code == status, resp.text
    if status == 200:
        return Machine(hub, resp.json()["machine_id"], resp.json()["machine_token"])


async def temps(hub) -> list[dict]:
    return (await hub.api.get("/api/temp-machines")).json()


async def clones(hub) -> list[str]:
    chars = (await hub.api.get("/api/characters")).json()
    return [c["name"] for c in chars if c["is_clone"]]


async def settle(hub) -> None:
    for _ in range(4):
        await hub.temp.reconcile()


# --- From request to destruction --------------------------------------------


async def test_a_member_comes_and_goes_with_its_machine(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    asked = await spawn(hub, team, jarvis, clone_name="Helper", local_note="Be quick")
    [task] = hub.sem.runs(SPAWN)
    env = json.loads(task["environment"])
    assert env == {"vmid": asked["vmid"], "lxc_hostname": asked["hostname"], "hub_url": "http://t"}
    assert hub.tokens[0] not in task["environment"] + task["message"]
    assert "machine being made" in (await hub.api.get(f"/teams/{team['id']}")).text

    machine = await arrive(hub)
    info = await bundle(hub, machine)
    assert info["character"]["name"] == "Helper"
    assert info["assignment"]["local_note"] == "Be quick"
    assert info["team"]["id"] == team["id"]
    mach = next(m for m in (await hub.api.get("/api/machines")).json() if m["id"] == machine.id)
    assert (mach["lifecycle"], mach["proxmox_vmid"]) == ("managed_ephemeral", asked["vmid"])
    await settle(hub)
    assert not hub.sem.runs(DESTROY)
    for page in (f"/teams/{team['id']}", "/machines", "/config"):
        assert (await hub.api.get(page)).status_code == 200

    url = f"/api/assignments/{info['assignment']['id']}/part-ways"
    assert (await hub.api.post(url, json={})).json()["archived"]
    await settle(hub)
    [task] = hub.sem.runs(DESTROY)
    assert json.loads(task["environment"]) == {
        "vmid": asked["vmid"], "lxc_hostname": asked["hostname"]}
    assert hub.sem.containers == {} and await temps(hub) == []
    assert machine.id not in [m["id"] for m in (await hub.api.get("/api/machines")).json()]
    archive = await hub.api.get(f"/api/characters/{info['character']['id']}/archive")
    assert archive.status_code == 200


@pytest.mark.parametrize("ending", ["dissolve", "delete_team", "unassign", "delete_machine"])
async def test_every_way_out_destroys_the_machine(hub, ending):
    team, [(jarvis, own)] = await make_team(hub, "Jarvis")
    await spawn(hub, team, jarvis)
    machine = await arrive(hub)
    asg = (await bundle(hub, machine))["assignment"]["id"]
    if ending == "dissolve":
        await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    elif ending == "delete_team":
        await hub.api.delete(f"/api/teams/{team['id']}")
    elif ending == "unassign":
        await hub.api.delete(f"/api/assignments/{asg}")
    else:
        await hub.api.delete(f"/api/machines/{machine.id}")
    await settle(hub)
    assert hub.sem.containers == {} and await temps(hub) == []
    assert own.id in [m["id"] for m in (await hub.api.get("/api/machines")).json()]


async def test_machines_of_your_own_are_never_destroyed(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    spare = await enroll(hub, "my-dell-laptop")
    asg = (await hub.api.post(f"/api/teams/{team['id']}/assignments", json={
        "machine_id": spare.id, "character_id": jarvis["id"], "clone": True})).json()
    # Even one that claims a container's number can't talk the Hub into anything
    await hub.api.post("/api/enroll", json={
        "enrollment_token": (await hub.api.get("/api/tokens")).json()[0]["raw_token"],
        "machine_id": spare.id, "hostname": "swarm-tmp-1", "proxmox_vmid": 8001})
    await hub.api.post(f"/api/assignments/{asg['id']}/part-ways", json={})
    await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    await settle(hub)
    assert hub.sem.tasks == {}
    kept = {m["id"]: m for m in (await hub.api.get("/api/machines")).json()}
    assert kept[spare.id]["lifecycle"] == "persistent" and not kept[spare.id]["pending_destroy"]


# --- Limits and abuse -------------------------------------------------------


async def test_the_limit_counts_machines_until_they_are_gone(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    results = await asyncio.gather(*(
        hub.api.post(f"/api/teams/{team['id']}/spawn", json={"character_id": jarvis["id"]})
        for _ in range(4)))
    assert sorted(r.status_code for r in results) == [200, 200, 400, 400]
    assert len({t["vmid"] for t in await temps(hub)}) == 2
    assert len(await clones(hub)) == 2
    hub.sem.hold = True
    await hub.api.delete(f"/api/temp-machines/{(await temps(hub))[0]['id']}")
    await settle(hub)
    await spawn(hub, team, jarvis, status=400)  # still being destroyed
    hub.sem.finish(hub.sem.runs(DESTROY)[0]["id"])
    await settle(hub)
    await spawn(hub, team, jarvis)


async def test_a_reservation_is_good_for_one_machine_only(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    await spawn(hub, team, jarvis)
    # It can't take over an existing machine by asking for its id
    machine = await arrive(hub, machine_id=m1.id)
    assert machine.id != m1.id
    assert (await m1.step())["status"] == "go"
    again = await arrive(hub)  # the first answer got lost on the way
    assert again.id == machine.id
    await hub.app.state.db.mark_temp_machine_connected(machine.id)
    await arrive(hub, status=401)
    await arrive(hub, token="reserve_guess", status=401)
    # Nor is the machine lent to anybody else
    other = await hub.character("Friday", connect=False)
    resp = await hub.api.post(f"/api/characters/{other['id']}/bind", json={"machine_id": machine.id})
    assert resp.status_code == 400 and "temporary" in resp.json()["detail"]


async def test_turning_spawning_off_still_cleans_up(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    await spawn(hub, team, jarvis)
    await arrive(hub)
    await hub.api.put("/api/config", json={"max_temp_machines": 0})
    await spawn(hub, team, jarvis, status=400)
    await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    await settle(hub)
    assert hub.sem.containers == {}


async def test_the_token_stays_with_its_server(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    await hub.api.put("/api/config", json={"semaphore_url": "http://evil:3000"})
    await spawn(hub, team, jarvis, status=502)
    assert hub.sem.tasks == {} and await clones(hub) == []
    assert TOKEN not in (await hub.api.get("/api/config")).text


# --- When things go wrong ---------------------------------------------------


async def test_a_refused_request_leaves_nothing_behind(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    for problem in (403, httpx.ConnectError("down")):
        hub.sem.fail = [problem]
        await spawn(hub, team, jarvis, status=502)
        assert await clones(hub) == [] and await temps(hub) == []
    hub.mm.fail[r"/channels/[\w-]+/members"] = 500
    await spawn(hub, team, jarvis, status=502)
    assert await clones(hub) == [] and hub.sem.tasks == {}


async def test_a_lost_answer_does_not_leak_a_container(hub, monkeypatch):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    hub.sem.lose_reply = True
    await spawn(hub, team, jarvis, status=502)
    assert len(hub.sem.containers) == 1 and await clones(hub) == []
    await arrive(hub, status=401)
    await settle(hub)
    assert not hub.sem.runs(DESTROY)  # it could still be in the making
    later = time.time() + temp_module.SPAWN_SECONDS + 1
    monkeypatch.setattr(temp_module.time, "time", lambda: later)
    await settle(hub)
    assert hub.sem.containers == {} and await temps(hub) == []


async def test_a_failed_spawn_is_reported_to_whoever_asked(hub):
    boss, m1 = await boss_on(hub)
    await hub.character("Engineer", connect=False)
    await use(m1, "create_team_channel", name="x-team", goal="g")
    hub.sem.hold = True
    asked = await use(m1, "spawn_member", card_name="Engineer", custom_name="Eng One")
    assert asked["ok"], asked
    assert "Eng One: waiting" in (await use(m1, "inspect_org"))["result"]
    hub.sem.finish(1, "error")
    m1.frames.clear()
    await hub.temp.reconcile()
    [wake] = [f for f in m1.frames if f["type"] == "wake"]
    assert "Eng One was not made" in wake["note"] and "error" in wake["note"]
    assert await clones(hub) == []


async def test_a_slow_machine_is_given_up_on(hub, monkeypatch):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    hub.sem.hold = True
    await spawn(hub, team, jarvis)
    now = time.time()
    monkeypatch.setattr(temp_module.time, "time", lambda: now + temp_module.SPAWN_SECONDS + 1)
    await settle(hub)
    # The spawn task is stopped, and only then is its container destroyed
    assert hub.sem.stopped == [1] and not hub.sem.runs(DESTROY)
    assert await clones(hub) == []
    hub.sem.finish(1, "stopped")
    hub.sem.hold = False
    await settle(hub)
    assert len(hub.sem.runs(DESTROY)) == 1 and await temps(hub) == []


async def test_a_failed_destroy_is_retried_and_can_be_forgotten(hub, monkeypatch):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    asked = await spawn(hub, team, jarvis)
    hub.sem.containers[asked["vmid"]] = "somebody-elses"  # must survive
    await hub.api.delete(f"/api/temp-machines/{asked['id']}")
    await settle(hub)
    [left] = await temps(hub)
    assert "error" in left["error"] and len(hub.sem.runs(DESTROY)) == 1
    assert "being destroyed" in (await hub.api.get("/machines")).text
    clock = time.time() + 120
    monkeypatch.setattr(temp_module.time, "time", lambda: clock)
    await settle(hub)
    assert len(hub.sem.runs(DESTROY)) == 2
    assert hub.sem.containers == {asked["vmid"]: "somebody-elses"}
    await hub.api.delete(f"/api/temp-machines/{asked['id']}?forget=true")
    assert await temps(hub) == []


async def test_an_outage_only_delays_cleaning_up(hub, monkeypatch):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    await spawn(hub, team, jarvis)
    await arrive(hub)
    await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    hub.sem.fail = [503]
    await settle(hub)
    assert len(hub.sem.containers) == 1
    clock = time.time() + 120
    monkeypatch.setattr(temp_module.time, "time", lambda: clock)
    await settle(hub)
    assert hub.sem.containers == {}


async def test_a_team_that_ends_first_cancels_the_machine(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    await spawn(hub, team, jarvis)
    await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    await arrive(hub, status=401)
    await settle(hub)
    assert hub.sem.containers == {} and await clones(hub) == []


async def test_setup_check_and_who_is_offered_the_tool(hub):
    _, m1 = await boss_on(hub)
    async def offered():
        return "spawn_member" in str((await bundle(hub, m1))["extra_tools"])
    assert await offered()
    check = (await hub.api.post("/api/semaphore/check")).json()
    assert check["ok"] and check["templates"] == ["spawn-worker-lxc", "destroy-worker-lxc"]
    hub.sem.survey[12] = []
    problems = str((await hub.api.post("/api/semaphore/check")).json()["problems"])
    assert "'destroy-worker-lxc': vmid, lxc_hostname" in problems
    await hub.api.put("/api/config", json={
        "semaphore_destroy_template_id": 99, "public_hub_url": "http://localhost:8780"})
    problems = str((await hub.api.post("/api/semaphore/check")).json()["problems"])
    assert "99" in problems and "public Hub URL" in problems
    await hub.api.put("/api/config", json={"semaphore_url": ""})
    assert not await offered()
    assert not (await use(m1, "spawn_member", card_name="x"))["ok"]


# --- Acceptance: a real Spoke in the stand-in's "container" -------------------


async def test_a_coordinator_makes_uses_and_drops_a_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setattr(temp_module, "TICK_SECONDS", 0.1)
    seen = {"boss": 0, "eng": 0}

    async def llm(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "mock"}]})
        system = json.loads(req.content)["messages"][0]["content"]
        who = "eng" if "(Eng One" in system else "boss"
        done = [_tool("end_turn", status="done")]
        script = {
            "boss": [[_tool("create_team_channel", name="project-x", goal="Build it")],
                     [_tool("spawn_member", card_name="Engineer", team_channel="project-x",
                            custom_name="Eng One")], done,
                     [_tool("part_ways", agent_callsign="Eng One", reason="Shipped")], done],
            "eng": [[_tool("bash", command="echo BUILT")],
                    [_tool("send_chat", channel=f"@{boss['mm_username']}", message="it works"), *done]],
        }[who]
        calls = script[seen[who]] if seen[who] < len(script) else done
        seen[who] += 1
        message = {"role": "assistant", "content": "", "tool_calls": calls}
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": message}]})

    server, sem = FakeMattermost(), FakeSemaphore()
    app = create_app(db_path=str(tmp_path / "h.db"), llm_transport=httpx.MockTransport(llm),
                     mm_transport=server.transport, mm_ws_factory=server.connect,
                     semaphore_transport=sem.transport)
    port = _free_port()
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    running = asyncio.create_task(web.serve())
    spokes: dict[object, subprocess.Popen] = {}

    def start_spoke(key, hub_url: str, token: str) -> None:
        spokes[key] = subprocess.Popen(
            [sys.executable, "-S", str(SPOKE_PATH), "--hub-url", hub_url, "--token", token,
             "--machine-id", str(key), "--workdir", str(tmp_path),
             "--state-file", str(tmp_path / f"{key}.json")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    sem.on_spawn = lambda vmid, env, secret: start_spoke(
        vmid, env["hub_url"], secret["reservation_token"])
    sem.on_destroy = lambda vmid: spokes[vmid].kill()
    try:
        await until(lambda: web.started)
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base, timeout=15) as api:
            hub = Hub(app, api, server)
            await configure(api)
            start_spoke("box-boss", base, (await api.get("/api/tokens")).json()[0]["raw_token"])
            await until(lambda: app.state.hub.connected_machine_ids(), 15)
            boss = await hub.character("Boss")
            await api.patch(f"/api/characters/{boss['id']}", json={"roles": ["swarm_manage"]})
            await hub.character("Engineer", connect=False)
            resp = await api.post(f"/api/characters/{boss['id']}/bind", json={
                "machine_id": "box-boss", "goal": "Build a robot"})
            assert resp.status_code == 200, resp.text

            await until(lambda: sem.runs(DESTROY) and not sem.containers, 25)
            await until(lambda: any(p["message"].endswith("it works") for p in server.posts))
            assert len(sem.runs(SPAWN)) == len(sem.runs(DESTROY)) == 1

            async def gone():
                return not await temps(hub)
            await until(gone)
            assert [m["id"] for m in (await api.get("/api/machines")).json()] == ["box-boss"]
    finally:
        for p in spokes.values():
            p.terminate()
        for p in spokes.values():
            p.wait(timeout=5)
        web.should_exit = True
        await running


async def test_coordinator_sees_temp_capacity_and_dissolve_retires_clones(hub):
    boss, m1 = await boss_on(hub)
    eng = await hub.character("Engineer", connect=False)

    info = await bundle(hub, m1)
    assert any("spawn_member" in line for line in info["role_instructions"])

    machines = (await use(m1, "list_machines"))["result"]
    assert "Temporary machines (via spawn_member): 0/2 in use, 2 available" in machines

    made = await use(m1, "create_team_channel", name="Daily-AI-Papers", goal="Daily digest")
    assert made["ok"]
    assert "spawn_member" in made["result"]
    assert "administrator" in made["result"]

    teams = (await hub.api.get("/api/teams")).json()
    team = next(t for t in teams if t["mm_channel_name"] == "daily-ai-papers")
    await spawn(hub, team, eng, clone_name="Worker Clone")
    worker_mach = await arrive(hub)
    worker_char_id = (await bundle(hub, worker_mach))["character"]["id"]

    resp = await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    assert resp.status_code == 200
    worker_char = (await hub.api.get(f"/api/characters/{worker_char_id}")).json()
    assert worker_char["status"] == "archived"
    assert worker_char["mm_user_id"] in hub.mm.disabled
    await settle(hub)
    assert hub.sem.containers == {} and await temps(hub) == []
