"""Coordinator role tools and parting ways (Slice 5)."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys

import httpx
import pytest
import uvicorn

import swarm_harness.hub_manager as hub_module
from fake_mattermost import ADMIN, FakeMattermost, Hub, until
from swarm_harness.app import create_app
from swarm_harness.db import Database
from test_end_to_end import SPOKE_PATH, _free_port
from test_machine_bound import Machine, _tool, enroll, make_team


async def use(machine: Machine, name: str, /, **args) -> dict:
    return await machine.call("tool", {"name": name, "arguments": args, "turn_id": "t1"})


async def boss_on(hub: Hub, name: str = "Boss") -> tuple[dict, Machine]:
    """A coordinator bound on its own to a machine."""
    char = await hub.character(name)
    await hub.api.patch(f"/api/characters/{char['id']}", json={"roles": ["swarm_manage"]})
    machine = await enroll(hub, f"m-{name.lower()}")
    resp = await hub.api.post(f"/api/characters/{char['id']}/bind", json={"machine_id": machine.id})
    assert resp.status_code == 200, resp.text
    return char, machine


async def bundle(hub: Hub, machine: Machine) -> dict:
    return (await hub.api.get("/api/spoke/bundle", headers=machine.auth)).json()


async def test_building_and_winding_down_a_team(hub):
    boss, m1 = await boss_on(hub)
    await hub.character("Engineer", connect=False)
    spare = await enroll(hub, "spare")

    # Default join_channel=False keeps the coordinator out of sub-team worker chatter
    made = await use(m1, "create_team_channel", name="Project X", goal="Build the thing")
    assert made["ok"], made
    assert boss["mm_user_id"] not in hub.mm.members["project-x"]
    assert "/teams/" in hub.mm.channels["project-x"]["header"]
    again = await use(m1, "create_team_channel", name="project-x", goal="Build the thing")
    assert again["ok"] and "already" in again["result"]

    # Opt-in join_channel=True adds the coordinator (e.g. a coordination channel)
    coord_ch = await use(
        m1, "create_team_channel", name="boss-reports", goal="Direct reports", join_channel=True
    )
    assert coord_ch["ok"], coord_ch
    assert boss["mm_user_id"] in hub.mm.members["boss-reports"]
    assert (await m1.say("welcome", "#boss-reports"))["ok"]

    assert "Engineer" in (await use(m1, "list_phonebook"))["result"]
    machines = (await use(m1, "list_machines"))["result"]
    assert "spare [FREE]" in machines and "m-boss [yours]" in machines
    joined = await use(m1, "assign_card", card_name="engineer", machine_id="spare",
                       team_channel="#project-x", custom_name="Eng One", note="Only the backend")
    assert joined["ok"], joined
    assert ("normal", "assigned_to_active_team") in spare.wakes()
    info = await bundle(hub, spare)
    assert info["team"]["goal"] == "Build the thing"
    assert info["assignment"]["local_note"] == "Only the backend"
    assert info["assignment"]["reports_to_character_id"] == boss["id"]
    assert info["chat"]["coordinator"] == boss["mm_username"]
    assert info["chat"]["coordinator_in_channel"] is False
    assert info["extra_tools"] == []
    handle = info["chat"]["handle"]
    org_text = (await use(m1, "inspect_org"))["result"]
    assert handle in org_text and "#project-x" in org_text
    await spare.call("memories", {"action": "set", "key": "lesson", "value": "learned"})

    left = await use(m1, "part_ways", agent_callsign=f"@{handle}", reason="All done")
    assert left["ok"], left
    archive = (await hub.api.get(f"/api/characters/{info['character']['id']}/archive")).json()
    assert archive["memories"][0]["value"] == "learned" and archive["reason"] == "All done"
    assert len(hub.mm.disabled) == 1
    assert "spare [FREE]" in (await use(m1, "list_machines"))["result"]
    page = (await hub.api.get(f"/teams/{info['team']['id']}")).text
    assert "Set up by Boss" in page and "Former members (1)" in page and "All done" in page

    events = (await hub.api.get(f"/api/teams/{(await bundle(hub, m1))['team']['id']}/events")).json()
    assert [e["payload"]["tool"] for e in events if e["event_type"] == "hub_tool"].count("part_ways") == 1


async def test_only_the_role_grants_tools_and_changes_apply_at_once(hub):
    _, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    for name in ("list_machines", "part_ways", "nonsense"):
        denied = await use(m1, name)
        assert not denied["ok"] and "role" in denied["result"]
    assert (await bundle(hub, m1))["extra_tools"] == []
    m1.frames.clear()
    url = f"/api/characters/{jarvis['id']}"
    await hub.api.patch(url, json={"roles": ["swarm_manage"]})
    assert [f["type"] for f in m1.frames] == ["refresh"]
    assert (await use(m1, "list_machines"))["ok"]
    assert len((await bundle(hub, m1))["extra_tools"]) == 6
    await hub.api.patch(url, json={"roles": []})
    assert not (await use(m1, "list_machines"))["ok"]


async def test_other_peoples_teams_and_channels_are_out_of_reach(hub):
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    boss, m1 = await boss_on(hub)
    await enroll(hub, "spare")
    left = await use(m1, "part_ways", agent_callsign=jarvis["mm_username"])
    assert not left["ok"]
    added = await use(m1, "assign_card", card_name="Jarvis", machine_id="spare",
                      team_channel="#project-x")
    assert not added["ok"] and "don't manage" in added["result"]
    # A private channel can't be entered by naming a team after it
    hub.mm.add_channel("secrets", "u_dave", kind="P")
    teams = len((await hub.api.get("/api/teams")).json())
    taken = await use(m1, "create_team_channel", name="secrets", goal="g")
    assert not taken["ok"] and "already exists" in taken["result"]
    assert hub.mm.members["secrets"] == {"u_dave"}
    assert len((await hub.api.get("/api/teams")).json()) == teams
    assert not (await use(m1, "create_team_channel", name="town-square", goal="g"))["ok"]
    assert not (await use(m1, "part_ways", agent_callsign=boss["mm_username"]))["ok"]


async def test_a_leads_team_passes_to_the_coordinator_that_lets_it_go(hub):
    boss, m1 = await boss_on(hub)
    lead_card = await hub.character("Lead", connect=False)
    await hub.api.patch(f"/api/characters/{lead_card['id']}", json={"roles": ["swarm_manage"]})
    await hub.character("Engineer", connect=False)
    m2, m3 = await enroll(hub, "m2"), await enroll(hub, "m3")
    book = (await use(m1, "list_phonebook"))["result"].splitlines()
    leads = [line for line in book if "[COORDINATOR" in line]
    assert any(line.startswith("- Lead") for line in leads)
    assert not any(line.startswith("- Engineer") for line in leads)

    await use(m1, "create_team_channel", name="outer", goal="g")
    assert (await use(m1, "assign_card", card_name="Lead", machine_id="m2", team_channel="#outer",
                      custom_name="Sub Lead"))["ok"]
    for name in ("inner", "finished"):
        assert (await use(m2, "create_team_channel", name=name, goal="g"))["ok"]
    assert (await use(m2, "assign_card", card_name="Engineer", machine_id="m3",
                      team_channel="#inner", custom_name="Eng One"))["ok"]
    # Boss can walk the descendant org tree via inspect_org without sitting in #inner,
    # while direct part_ways on a grandchild worker still waits until Sub Lead leaves.
    tree = (await use(m1, "inspect_org"))["result"]
    assert "#outer" in tree and "#inner" in tree and "Eng One" in tree
    assert not (await use(m1, "part_ways", agent_callsign="Eng One"))["ok"]

    left = await use(m1, "part_ways", agent_callsign="Sub Lead")
    assert left["ok"] and "still leading #inner," in left["result"], left
    assert "finished" not in left["result"]
    assert boss["mm_user_id"] not in hub.mm.members["inner"]
    m3_info = await bundle(hub, m3)
    assert m3_info["chat"]["coordinator"] == boss["mm_username"]
    assert m3_info["assignment"]["reports_to_character_id"] == boss["id"]
    assert (await use(m1, "part_ways", agent_callsign="Eng One"))["ok"]
    assert "m3 [FREE]" in (await use(m1, "list_machines"))["result"]


async def test_bad_requests_explain_themselves_and_leave_nothing_behind(hub):
    _, m1 = await boss_on(hub)
    await hub.character("Engineer", connect=False)
    await enroll(hub, "spare")
    offline = await enroll(hub, "asleep")
    hub.app.state.hub._connections.pop(offline.id)
    assert (await use(m1, "create_team_channel", name="x-team", goal="g"))["ok"]

    async def fails(expected: str, **args):
        result = await use(m1, "assign_card", **args)
        assert not result["ok"] and expected in result["result"], result
    await fails("card_name is required", machine_id="spare")
    await fails("no card is named", card_name="Nobody", machine_id="spare")
    await fails("Free machines: spare", card_name="Engineer", machine_id="asleep")
    await fails("Free machines: spare", card_name="Engineer", machine_id="m-boss")
    hub.mm.fail[r"/channels/[\w-]+/members"] = 500
    await fails("injected", card_name="Engineer", machine_id="spare")
    chars = (await hub.api.get("/api/characters")).json()
    assert not [c for c in chars if c["is_clone"]]

    await hub.api.post("/api/global-pause", json={"paused": True})
    assert "paused" in (await use(m1, "list_machines"))["result"]


async def test_two_requests_for_one_machine_dont_both_win(hub):
    _, m1 = await boss_on(hub)
    await hub.character("Engineer", connect=False)
    await enroll(hub, "spare")
    await use(m1, "create_team_channel", name="x-team", goal="g")
    results = await asyncio.gather(
        *(use(m1, "assign_card", card_name="Engineer", machine_id="spare") for _ in range(3))
    )
    assert sorted(r["ok"] for r in results) == [False, False, True]
    clones = [c for c in (await hub.api.get("/api/characters")).json() if c["is_clone"]]
    assert len(clones) == 1
    assert not hub.mm.disabled  # the others were refused before getting a bot account


async def test_a_character_that_is_not_a_clone_returns_to_the_phone_book(hub):
    _, m1 = await boss_on(hub)
    eng = await hub.character("Engineer")
    await enroll(hub, "spare")
    await use(m1, "create_team_channel", name="x-team", goal="g")
    joined = await use(m1, "assign_card", card_name="Engineer", machine_id="spare", clone="false")
    assert joined["ok"], joined
    left = await use(m1, "part_ways", agent_callsign=eng["mm_username"])
    assert left["ok"] and "Phone Book" in left["result"]
    char = (await hub.api.get(f"/api/characters/{eng['id']}")).json()
    assert char["status"] == "active" and char["active_machine_id"] is None
    assert not hub.mm.disabled


async def test_operator_part_ways(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    await enroll(hub, "spare")
    asg = (await hub.api.post(f"/api/teams/{team['id']}/assignments", json={
        "machine_id": "spare", "character_id": jarvis["id"], "clone": True})).json()
    assert "Part ways" in (await hub.api.get(f"/teams/{team['id']}")).text
    url = f"/api/assignments/{asg['id']}/part-ways"
    hub.mm.fail[r"/bots/\w+/disable"] = 500
    done = (await hub.api.post(url, json={"reason": "thanks"})).json()
    assert done["archived"] and "still enabled" in done["warning"]
    assert (await hub.api.post(url, json={})).status_code == 404


async def test_an_unresponsive_machine_does_not_hold_up_parting(hub, monkeypatch):
    monkeypatch.setattr(hub_module, "FAREWELL_SECONDS", 0.05)
    team, [(jarvis, _)] = await make_team(hub, "Jarvis")
    old = await enroll(hub, "old-spoke")
    asg = (await hub.api.post(f"/api/teams/{team['id']}/assignments", json={
        "machine_id": old.id, "character_id": jarvis["id"], "clone": True})).json()

    async def no_answer(raw):
        pass
    old.send_text = no_answer
    done = await hub.api.post(f"/api/assignments/{asg['id']}/part-ways", json={})
    assert done.json()["archived"]


async def test_a_database_from_the_previous_version_is_upgraded(tmp_path):
    path = str(tmp_path / "old.db")
    db = Database(path)
    await db.connect()
    await db.conn.execute("ALTER TABLE teams DROP COLUMN created_by_character_id")
    await db.conn.execute("INSERT INTO teams (id, name, created_at, updated_at) VALUES ('t', 'Old', 1, 1)")
    await db.conn.execute("PRAGMA user_version = 4")
    await db.conn.commit()
    await db.close()
    db = Database(path)
    await db.connect()
    try:
        team = await db.get_team("t")
        assert team.name == "Old" and team.created_by_character_id is None
    finally:
        await db.close()


# --- Acceptance: real Spokes ------------------------------------------------


@pytest.mark.parametrize("native", [True, False])
async def test_an_idea_becomes_a_project_and_wraps_up(tmp_path, monkeypatch, native):
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    prompts: dict[str, list[str]] = {"boss": [], "eng": []}
    offered: dict[str, set[str]] = {}

    def script(who: str, step: int, system: str) -> list[dict]:
        if who == "eng":
            lead = re.search(r"You report to @([A-Za-z0-9_.-]+)", system)[1]
            return [[_tool("bash", command="echo BUILT_$((40+2))")],
                    [_tool("send_chat", channel=f"@{lead}", message="it works"),
                     _tool("end_turn", status="done")]][min(step, 1)]
        steps = [
            [_tool("create_team_channel", name="project-x", goal="Build the idea"),
             _tool("list_phonebook"), _tool("list_machines")],
            [_tool("assign_card", card_name="Engineer", machine_id="box-eng",
                   team_channel="#project-x", custom_name="Eng One")],
            [_tool("end_turn", status="idle")],
            [_tool("part_ways", agent_callsign="Eng One", reason="Shipped")],
            [_tool("send_chat", message="Project X is finished.", channel="#big-ideas"),
             _tool("end_turn", status="done")],
        ]
        return steps[step] if step < len(steps) else [_tool("end_turn", status="done")]

    async def llm(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "mock"}]})
        body = json.loads(req.content)
        system = body["messages"][0]["content"]
        who = "eng" if "(Eng One" in system else "boss"
        offered[who] = {t["function"]["name"] for t in body.get("tools") or []}
        calls = script(who, len(prompts[who]), system)
        prompts[who].append(str(body["messages"]))
        message = {"role": "assistant", "content": "", "tool_calls": calls}
        if not native:
            plain = [{"tool": c["function"]["name"],
                      "arguments": json.loads(c["function"]["arguments"])} for c in calls]
            message = {"role": "assistant", "content": json.dumps({"tool_calls": plain})}
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": message}]})

    server = FakeMattermost()
    app = create_app(db_path=str(tmp_path / "h.db"), llm_transport=httpx.MockTransport(llm),
                     mm_transport=server.transport, mm_ws_factory=server.connect)
    port = _free_port()
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    running = asyncio.create_task(web.serve())
    spokes: list[subprocess.Popen] = []
    try:
        await until(lambda: web.started)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=15) as api:
            hub = Hub(app, api, server)
            enroll_token = (await api.get("/api/tokens")).json()[0]["raw_token"]
            for mid in ("box-boss", "box-eng"):
                spokes.append(subprocess.Popen(
                    [sys.executable, "-S", str(SPOKE_PATH), "--hub-url", str(api.base_url),
                     "--token", enroll_token, "--machine-id", mid, "--workdir", str(tmp_path),
                     "--state-file", str(tmp_path / f"{mid}.json")],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ))
            await until(lambda: len(app.state.hub.connected_machine_ids()) == 2, 15)

            card = await hub.character("Coordinator", connect=False)
            await api.patch(f"/api/characters/{card['id']}", json={"roles": ["swarm_manage"]})
            await hub.character("Engineer", connect=False)
            asg = (await api.post(f"/api/characters/{card['id']}/bind", json={
                "machine_id": "box-boss", "clone": True,
                "clone_name": "Coordinator-Clone-Boss"})).json()
            await hub.connected(asg["character_id"])
            boss = (await api.get(f"/api/characters/{asg['character_id']}")).json()
            assert boss["roles"] == ["swarm_manage"]
            server.add_channel("big-ideas", "u_dave")
            server.join("big-ideas", boss["mm_user_id"])
            server.post("big-ideas", "u_dave", f"@{boss['mm_username']} let's build a robot")

            def said(cid: str) -> list[str]:
                return [p["message"] for p in server.posts
                        if p["channel_id"] == cid and p["user_id"] != "u_dave"]
            await until(lambda: said("big-ideas"), 20)
            assert said("big-ideas") == ["Project X is finished."]
            # Boss stayed out of #project-x; eng checked in by DM, which is visible on /api/org
            assert boss["mm_user_id"] not in server.members["project-x"]
            org_data = (await api.get("/api/org")).json()
            assert any(
                dm["bot_to_bot"] and any("it works" in m["content"] for m in dm["messages"])
                for dm in org_data["dms"]
            )
            assert "BUILT_42" in prompts["eng"][1]
            assert "assign_card" in offered["boss"] and "assign_card" not in offered["eng"]

            async def archived():
                teams = (await api.get("/api/teams")).json()
                team = next(t for t in teams if t["mm_channel_name"] == "project-x")
                return await app.state.hub.db.list_team_archives(team["id"])
            [archive] = await until(archived)
            assert archive.reason == "Shipped"
            assert "BUILT_42" in str(archive.recent_events)
            gone = (await api.get(f"/api/characters/{archive.character_id}")).json()
            assert gone["status"] == "archived" and gone["mm_user_id"] in server.disabled
            machines = {m["id"]: m for m in (await api.get("/api/machines")).json()}
            assert machines["box-eng"]["current_assignment_id"] is None
            assert machines["box-boss"]["current_assignment_id"]
    finally:
        for p in spokes:
            p.terminate()
        for p in spokes:
            p.wait(timeout=5)
        web.should_exit = True
        await running


async def test_slice_b_org_graph_multilevel_report_channel_and_org_ui(hub):
    xo, m_xo = await boss_on(hub, "XO")
    other, m_other = await boss_on(hub, "OtherBoss")
    lead_card = await hub.character("TaskLead", connect=False)
    await hub.api.patch(f"/api/characters/{lead_card['id']}", json={"roles": ["swarm_manage"]})
    await hub.character("Worker", connect=False)
    m_lead, m_sub, m_worker = (
        await enroll(hub, "m-lead"),
        await enroll(hub, "m-sub"),
        await enroll(hub, "m-worker"),
    )

    # XO creates a standing direct-reports coordination channel (join_channel=True)
    # and a sub-team channel (default join_channel=False)
    assert (
        await use(
            m_xo,
            "create_team_channel",
            name="xo-direct-reports",
            goal="Direct check-ins",
            join_channel=True,
        )
    )["ok"]
    assert (
        await use(m_xo, "create_team_channel", name="bug-fixing-team", goal="Fix ISSUE-1234")
    )["ok"]
    assert xo["mm_user_id"] in hub.mm.members["xo-direct-reports"]
    assert xo["mm_user_id"] not in hub.mm.members["bug-fixing-team"]

    # XO hires Task-Boss into #bug-fixing-team with report_channel="#xo-direct-reports"
    hired = await use(
        m_xo,
        "assign_card",
        card_name="TaskLead",
        machine_id="m-lead",
        team_channel="#bug-fixing-team",
        custom_name="Bug Boss",
        report_channel="#xo-direct-reports",
    )
    assert hired["ok"], hired
    lead_bundle = await bundle(hub, m_lead)
    assert lead_bundle["chat"]["report_channel"] == "#xo-direct-reports"
    assert lead_bundle["chat"]["coordinator"] == xo["mm_username"]
    assert lead_bundle["assignment"]["reports_to_character_id"] == xo["id"]

    # Task-Boss creates #repro-team (join_channel=False) and hires Sub-Boss + Worker
    assert (
        await use(m_lead, "create_team_channel", name="repro-team", goal="Minimal repro")
    )["ok"]
    assert (
        await use(
            m_lead,
            "assign_card",
            card_name="Worker",
            machine_id="m-sub",
            team_channel="#repro-team",
            custom_name="Repro Eng",
        )
    )["ok"]
    assert (
        await use(
            m_lead,
            "assign_card",
            card_name="Worker",
            machine_id="m-worker",
            team_channel="#bug-fixing-team",
            custom_name="Fix Eng",
        )
    )["ok"]

    # Worker chatter in #bug-fixing-team and #repro-team never enters XO's inbox
    m_xo.wakes()
    assert (await m_worker.say("noise"))["ok"]
    await asyncio.sleep(0.05)
    assert m_xo.wakes() == []

    # XO walks the full 3-level org graph via inspect_org (including grandchild #repro-team)
    full_org = (await use(m_xo, "inspect_org"))["result"]
    assert "#bug-fixing-team" in full_org
    assert "#repro-team" in full_org
    assert "Bug Boss" in full_org and "via #xo-direct-reports" in full_org
    assert "Repro Eng" in full_org and "Fix Eng" in full_org

    # Drilling into a grandchild team works for XO, denied for unrelated sibling manager
    repro_only = await use(m_xo, "inspect_org", team_channel="#repro-team")
    assert repro_only["ok"] and "Repro Eng" in repro_only["result"]
    denied = await use(m_other, "inspect_org", team_channel="#bug-fixing-team")
    assert not denied["ok"] and "don't manage" in denied["result"]

    # Bot-to-bot DM check-in from Repro Eng -> Bug Boss appears on /api/org and /org
    lead_handle = lead_bundle["chat"]["handle"]
    assert (await m_sub.say("Repro script ready", f"@{lead_handle}"))["ok"]
    await until(
        lambda: hub.api.get("/api/org")
    )

    async def dm_visible():
        data = (await hub.api.get("/api/org")).json()
        return any(
            d["bot_to_bot"] and any("Repro script ready" in m["content"] for m in d["messages"])
            for d in data["dms"]
        )

    await until(dm_visible)
    org_json = (await hub.api.get("/api/org")).json()
    assert org_json["summary"]["active_members"] >= 5
    assert org_json["summary"]["bot_to_bot_dms"] >= 1

    org_html = (await hub.api.get("/org")).text
    assert "Org Chart" in org_html
    assert "#bug-fixing-team" in org_html
    assert "#repro-team" in org_html
    assert "#xo-direct-reports" in org_html
    assert "Repro script ready" in org_html
