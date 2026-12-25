"""Mattermost bridge and provisioning against an in-memory fake server."""

from __future__ import annotations

import asyncio
import json
import re
import time

import httpx
import pytest

import swarm_harness.mm_bridge as bridge_module
from fake_mattermost import ADMIN, URL, until
from swarm_harness.app import create_app
from swarm_harness.db import SCHEMA_VERSION, Database
from swarm_harness.mattermost import MattermostClient
from swarm_harness.mm_store import extract_mentions

# --- Provisioning -----------------------------------------------------------


async def test_provisioning_creates_a_working_bot_and_hides_its_token(hub):
    char = await hub.character("Jarvis")
    uid = char["mm_user_id"]
    assert re.fullmatch(r"jarvis-[0-9a-f]{4}", char["mm_username"])
    assert char["has_mm_token"] and uid in hub.mm.team_members and uid in hub.mm.avatars
    for url in ("/api/characters", "/api/config", "/api/mattermost/status", "/config", "/phonebook"):
        text = (await hub.api.get(url)).text
        assert "bot-secret" not in text and ADMIN not in text, url


async def test_provisioning_resumes_with_the_same_bot_after_a_failure(hub):
    char = await hub.character("Jarvis", connect=False)
    url = f"/api/characters/{char['id']}/mattermost"
    hub.mm.fail[r"/users/\w+/tokens"] = 500
    assert (await hub.api.post(url)).status_code == 502
    assert (await hub.api.post(url)).status_code == 200
    assert sum(1 for u in hub.mm.users.values() if u.get("is_bot")) == 1


async def test_archiving_disables_the_bot_and_survives_an_outage(hub):
    parent = await hub.character("Coordinator")
    ids = []
    for _ in range(2):
        clone = (await hub.api.post(f"/api/characters/{parent['id']}/clone", json={})).json()
        assert not clone["has_mm_token"] and clone["mm_user_id"] == ""
        ids.append((await hub.api.post(f"/api/characters/{clone['id']}/mattermost")).json())
        await hub.connected(clone["id"])
    first, second = ids

    res = (await hub.api.post(f"/api/characters/{first['id']}/archive", json={})).json()
    assert res["warning"] is None and hub.mm.disabled == {first["mm_user_id"]}
    await until(lambda: set(hub.bridge.status()) == {parent["id"], second["id"]})

    hub.mm.fail[r"/bots/\w+/disable"] = 503
    res = await hub.api.post(f"/api/characters/{second['id']}/archive", json={})
    assert res.status_code == 200 and second["mm_username"] in res.json()["warning"]


async def test_admin_token_is_never_sent_to_another_server(hub):
    cfg = (await hub.api.get("/api/config")).json()
    char = await hub.character("Jarvis", connect=False)
    await hub.api.put("/api/mattermost/admin-token", json={"token": "saved"})
    await hub.api.put("/api/config", json={**cfg, "mm_base_url": "http://evil:8065"})
    assert (await hub.api.get("/api/mattermost/status")).json()["has_admin_token"] is False
    resp = await hub.api.post(f"/api/characters/{char['id']}/mattermost")
    assert resp.status_code == 409 and "admin token" in resp.json()["detail"]
    await hub.api.put("/api/config", json=cfg)
    assert (await hub.api.get("/api/mattermost/status")).json()["has_admin_token"] is True


async def test_check_reports_problems(hub):
    assert (await hub.api.post("/api/mattermost/check")).json()["ok"] is True
    hub.mm.settings["EnableBotAccountCreation"] = "false"
    res = (await hub.api.post("/api/mattermost/check")).json()
    assert not res["ok"] and "bot account creation" in res["problems"][0]


async def test_admin_channel_calls(hub):
    client = hub.bridge.client
    chan = await client.create_channel(ADMIN, "t1", "projectx", "Project X", private=True)
    assert chan["type"] == "P"
    await client.add_user_to_channel(ADMIN, chan["id"], "u_dave")
    assert (await client.update_channel_header(ADMIN, chan["id"], "hi"))["header"] == "hi"
    dm = await client.create_direct_channel(ADMIN, "u_admin", "u_dave")
    assert dm["type"] == "D"


# --- Live events and unread tracking ----------------------------------------


async def test_live_posts_reach_every_member_once(hub):
    a, b = await hub.character("Alice"), await hub.character("Bob")
    hub.mm.add_channel("general", "u_dave")
    hub.mm.join("general", a["mm_user_id"])
    hub.mm.join("general", b["mm_user_id"])
    root = hub.mm.post("general", "u_dave", f"hello @{a['mm_username']}")
    hub.mm.post("general", a["mm_user_id"], "hi Dave", root_id=root["id"])
    hub.mm.post("general", "u_dave", "joined", type="system_join_channel")
    hub.mm.post("general", "u_dave", "Please add me", type="add_bot_teams_channels")

    await hub.expect_unread(b["id"], [f"hello @{a['mm_username']}", "hi Dave"])
    await hub.expect_unread(a["id"], [f"hello @{a['mm_username']}"])  # not its own post
    first, reply = await hub.store.list_unread(b["id"])
    assert first.mentions == [a["mm_username"]] and not first.is_bot and first.display_name == "Dave"
    assert reply.character_id == a["id"] and reply.is_bot
    assert reply.strand_id == f"thread:general:{root['id']}"

    # Reading only advances past what was shown, and only for that reader
    await hub.store.mark_seen(b["id"], [first])
    await hub.expect_unread(b["id"], ["hi Dave"])
    await hub.expect_unread(a["id"], [f"hello @{a['mm_username']}"])


async def test_a_first_dm_arrives_and_is_named(hub):
    a, b = await hub.character("Alice"), await hub.character("Bob")
    dm = hub.mm.add_channel("dm1", "u_dave", a["mm_user_id"], kind="D")
    hub.mm.post(dm, "u_dave", "psst")  # no membership event first
    await hub.expect_unread(a["id"], ["psst"])
    assert await hub.unread(b["id"]) == []
    assert [c.label for c in await hub.store.list_channels(a["id"])] == ["DM with Dave"]


async def test_edits_deletes_and_leaving(hub):
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave")
    hub.mm.join("general", a["mm_user_id"])
    one, two = hub.mm.post("general", "u_dave", "one"), hub.mm.post("general", "u_dave", "two")
    await hub.expect_unread(a["id"], ["one", "two"])
    hub.mm.emit("general", "post_edited", {"post": json.dumps({**one, "message": "ONE @x"})})
    hub.mm.emit("general", "post_deleted", {"post": json.dumps(two)})
    await hub.expect_unread(a["id"], ["ONE @x"])
    hub.mm.members["general"].discard(a["mm_user_id"])
    hub.mm.sockets[0].push("user_removed", {"channel_id": "general"})
    await hub.expect_unread(a["id"], [])


async def test_old_history_is_not_unread_on_joining(hub):
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave")
    now = hub.mm.clock
    hub.mm.clock = now - 3_600_000
    hub.mm.post("general", "u_dave", "ancient")
    hub.mm.clock = now
    hub.mm.post("general", "u_dave", "just now")
    hub.mm.join("general", a["mm_user_id"])
    await hub.expect_unread(a["id"], ["just now"])


# --- Nothing is dropped -----------------------------------------------------


async def test_posts_sent_while_disconnected_are_caught_up(hub):
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave")
    hub.mm.join("general", a["mm_user_id"])
    hub.mm.post("general", "u_dave", "before")
    await hub.expect_unread(a["id"], ["before"])
    hub.mm.drop_sockets()
    # More than one page, so catch-up has to walk back
    missed = [hub.mm.post("general", "u_dave", f"m{i}")["message"] for i in range(250)]
    await hub.connected(a["id"])

    async def all_there():
        return len(await hub.store.list_unread(a["id"], limit=999)) == 251
    await until(all_there)
    got = [m.content for m in await hub.store.list_unread(a["id"], limit=999)]
    assert got == ["before", *missed]


async def test_outage_after_seeing_an_empty_channel(hub):
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave")
    hub.mm.join("general", a["mm_user_id"])
    await until(lambda: hub.store.get_channel("general"))
    await until(lambda: hub.bridge.status()[a["id"]]["channels"] == 1)
    hub.mm.drop_sockets()
    for i in range(130):
        hub.mm.post("general", "u_dave", f"m{i}")

    async def all_there():
        return len(await hub.unread(a["id"])) == 130
    await until(all_there)


async def test_a_gap_in_the_live_feed_triggers_catch_up(hub):
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave")
    hub.mm.join("general", a["mm_user_id"])
    hub.mm.post("general", "u_dave", "one")
    await hub.expect_unread(a["id"], ["one"])
    hub.mm.post("general", "u_dave", "lost", lose=True)
    hub.mm.post("general", "u_dave", "three")
    await hub.expect_unread(a["id"], ["one", "lost", "three"])


async def test_a_post_that_arrives_late_is_still_unread(hub):
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave")
    hub.mm.join("general", a["mm_user_id"])
    late = hub.mm.post("general", "u_dave", "late", lose=True)
    # The newer post gets here, and is read, before the older one does
    for sock in hub.mm.sockets:
        sock.seq -= 1
    hub.mm.posts.remove(late)
    hub.mm.post("general", "u_dave", "newer")
    await hub.expect_unread(a["id"], ["newer"])
    await hub.store.mark_seen(a["id"], await hub.store.list_unread(a["id"]))
    hub.mm.posts.insert(0, late)
    hub.mm.emit("general", "posted", {"post": json.dumps(late)})
    await hub.expect_unread(a["id"], ["late"])


async def test_quiet_connections_resync_periodically(hub, monkeypatch):
    monkeypatch.setattr(bridge_module, "RESYNC_SECONDS", 0.05)
    a = await hub.character("Alice")
    hub.mm.add_channel("general", "u_dave", a["mm_user_id"])
    hub.mm.post("general", "u_dave", "silently lost", lose=True)
    await hub.expect_unread(a["id"], ["silently lost"])


async def test_rejected_token_is_reported_and_recovers(hub):
    a = await hub.character("Alice")
    hub.mm.disabled.add(a["mm_user_id"])
    hub.mm.drop_sockets()
    await until(lambda: "rejected" in hub.bridge.status()[a["id"]]["error"])
    await hub.api.post(f"/api/characters/{a['id']}/mattermost")  # re-enables the bot
    await hub.connected(a["id"])


async def test_shutdown_while_a_listener_is_still_closing(hub):
    a = await hub.character("Alice")
    hub.mm.close_delay = 0.2
    await hub.api.delete(f"/api/characters/{a['id']}")
    await until(lambda: not hub.mm.sockets)  # the supervisor is now waiting on the close
    # wait() rather than a timeout: a stop() that swallows cancellation would hide one
    stopping = asyncio.create_task(hub.bridge.stop())
    done, _ = await asyncio.wait({stopping}, timeout=2)
    if not done:
        stopping.cancel()
    assert done, "bridge did not stop"


# --- Units ------------------------------------------------------------------


def test_extract_mentions():
    text = "Hey @Alice and @bob_1, cc @alice! mail me@example.com, ping @charlie-bot and @dave."
    assert extract_mentions(text) == ["alice", "bob_1", "charlie-bot", "dave"]


async def test_no_network_use_without_connected_characters(tmp_path):
    def refuse(request):
        raise AssertionError("unexpected request")
    app = create_app(db_path=str(tmp_path / "q.db"), mm_transport=httpx.MockTransport(refuse))
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.05)
        assert app.state.mm_bridge.status() == {}


async def test_slice_1_database_upgrades_in_place(tmp_path):
    path = str(tmp_path / "v2.db")
    db = Database(path)
    await db.connect()
    keep = (await db.list_characters())[0].id
    for table in ("character_strand_state", "messages", "strands", "character_channels", "channels"):
        await db.conn.execute(f"DROP TABLE {table}")
    for column in ("mm_channel_id", "mm_channel_name", "created_by_character_id"):
        await db.conn.execute(f"ALTER TABLE teams DROP COLUMN {column}")
    await db.conn.execute("PRAGMA user_version = 2")
    await db.conn.commit()
    await db.close()
    await db.connect()
    try:
        assert await db.get_character(keep)
        await db.conn.execute("SELECT seq FROM messages")
        assert await db.list_teams() == []
        async with db.conn.execute("PRAGMA user_version") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION
    finally:
        await db.close()


async def test_v7_database_upgrades_in_place_to_v8(tmp_path):
    path = str(tmp_path / "v7.db")
    db = Database(path)
    await db.connect()
    keep = (await db.list_characters())[0].id
    for table in ("artifacts", "roles"):
        await db.conn.execute(f"DROP TABLE {table}")
    for table, col in (
        ("team_assignments", "reports_to_character_id"),
        ("team_assignments", "report_channel_id"),
        ("temp_machines", "reports_to_character_id"),
        ("temp_machines", "report_channel_id"),
        ("channels", "members_json"),
    ):
        await db.conn.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
    await db.conn.execute("PRAGMA user_version = 7")
    await db.conn.commit()
    await db.close()

    await db.connect()
    try:
        assert await db.get_character(keep)
        await db.conn.execute(
            "SELECT reports_to_character_id, report_channel_id FROM team_assignments"
        )
        await db.conn.execute(
            "SELECT reports_to_character_id, report_channel_id FROM temp_machines"
        )
        await db.conn.execute("SELECT members_json FROM channels")
        await db.conn.execute("SELECT id, team_id, path FROM artifacts")
        await db.conn.execute("SELECT id, display_name, tool_instructions_json FROM roles")
        async with db.conn.execute("PRAGMA user_version") as cur:
            assert (await cur.fetchone())[0] == SCHEMA_VERSION
    finally:
        await db.close()


async def test_mattermosts_default_channels_are_ignored(hub):
    square = hub.mm.add_channel("town-square", "u_dave")
    a = await hub.character("Alice")
    hub.mm.join(square, a["mm_user_id"])
    hub.mm.add_channel("general", "u_dave", a["mm_user_id"])
    syncs = []
    original = hub.bridge.sync_character
    hub.bridge.sync_character = lambda *args: syncs.append(1) or original(*args)
    for i in range(5):
        hub.mm.post(square, "u_dave", f"@{a['mm_username']} noise {i}")
    hub.mm.post("general", "u_dave", "real")
    await hub.expect_unread(a["id"], ["real"])
    assert [c.name for c in await hub.store.list_channels(a["id"])] == ["general"]
    assert len(syncs) <= 2  # noise there doesn't cost a full resync per post


async def test_a_failed_open_leaves_no_thread_behind(tmp_path):
    db = Database(str(tmp_path / "x.db"))
    await db.connect()
    await db.conn.execute("PRAGMA user_version = 1")
    await db.close()
    with pytest.raises(RuntimeError, match="schema version"):
        await db.connect()
    assert db._conn is None


async def test_thread_roots_do_not_cut_paging_short():
    """`posts` can include an old thread root; only `order` says how far back we are."""
    def handler(req):
        if req.url.params.get("before"):
            page = [{"id": "a", "create_at": 50}]
        else:
            page = [{"id": "c", "create_at": 90}, {"id": "b", "create_at": 80}]
        root = {"id": "root", "create_at": 1}
        return httpx.Response(200, json={"order": [p["id"] for p in page],
                                         "posts": {p["id"]: p for p in [*page, root]}})
    async with MattermostClient(URL, transport=httpx.MockTransport(handler)) as client:
        posts = await client.get_posts_after("t", "c", 10, per_page=2)
    assert [p["id"] for p in posts] == ["a", "b", "c"]
