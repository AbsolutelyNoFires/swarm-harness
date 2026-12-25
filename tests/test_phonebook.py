"""Phone Book: card round trips, direct binding, clone isolation, archival, and API safety."""

from __future__ import annotations

import io
import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from swarm_harness.app import create_app
from swarm_harness.db import Database
from swarm_harness.models import CharacterCreate, CharacterUpdate, TeamCreate
from swarm_harness.naming import THEMES, generate_clone_name, mm_handle

TOKEN = "super-secret-bot-token"


@pytest.fixture
def client(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "mock"}]})
        card = json.dumps({"name": "Eric", "description": "A chef", "chattiness": 0.8})
        return httpx.Response(200, json={"choices": [{"message": {"content": card}}]})

    app = create_app(
        db_path=str(tmp_path / "hub.db"), llm_transport=httpx.MockTransport(handler)
    )
    with TestClient(app) as c:
        yield c


@pytest.fixture
async def db(tmp_path):
    database = Database(str(tmp_path / "unit.db"))
    await database.connect()
    yield database
    await database.close()


def _png(color=(200, 30, 60), size=(80, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _create(client, **fields) -> dict:
    resp = client.post("/api/characters", json={"name": "Jarvis", **fields})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _enroll(client, name: str) -> tuple[str, dict[str, str]]:
    token = client.app.state.db
    tokens = client.portal.call(token.list_enrollment_tokens)
    resp = client.post(
        "/api/enroll",
        json={"enrollment_token": tokens[0].raw_token, "machine_id": name, "hostname": name},
    ).json()
    return resp["machine_id"], {"Authorization": f"Bearer {resp['machine_token']}"}


def _team(client, name="Ops") -> str:
    return client.post("/api/teams", json={"name": name}).json()["id"]


def _memories(client, character_id: str) -> dict[str, str]:
    mems = client.get(f"/api/characters/{character_id}").json()["memories"]
    return {m["key"]: m["value"] for m in mems}


# --- Naming -----------------------------------------------------------------


def test_clone_names_are_unique_even_when_a_theme_is_exhausted():
    taken: set[str] = set()
    for _ in range(len(THEMES["elements"]) * len(THEMES["birds"]) + 5):
        name = generate_clone_name(taken)
        assert name not in taken
        taken.add(name)
    with pytest.raises(ValueError, match="theme"):
        generate_clone_name(set(), theme="dinosaurs")


def test_mm_handles_are_valid_and_avoid_taken_ones(monkeypatch):
    suffixes = iter(["4f2a", "4f2a", "beef"])
    monkeypatch.setattr("swarm_harness.naming.secrets.token_hex", lambda n: next(suffixes))
    first = mm_handle("Boron-Alpine-Swift", set())
    assert first == "boron-alpine-swift-4f2a"
    assert mm_handle("Boron-Alpine-Swift", {first}) == "boron-alpine-swift-beef"
    monkeypatch.undo()
    assert mm_handle("42 ???", set()).startswith("agent-42-")
    assert len(mm_handle("x" * 120, set())) <= 64


# --- Direct bind & clone isolation ------------------------------------------


def test_direct_bind_keeps_memories_across_machines(client):
    jarvis = _create(client)["id"]
    laptop, laptop_auth = _enroll(client, "laptop")
    desktop, desktop_auth = _enroll(client, "desktop")
    team = _team(client)

    asg = client.post(
        f"/api/teams/{team}/assignments", json={"machine_id": laptop, "character_id": jarvis}
    ).json()
    client.post(
        "/api/spoke/memories",
        json={"action": "set", "key": "coffee", "value": "black"},
        headers=laptop_auth,
    )
    assert client.get(f"/api/characters/{jarvis}").json()["active_machine_id"] == laptop

    # 1:1 with a machine: a second binding is refused and points at cloning
    second = client.post(
        f"/api/teams/{team}/assignments", json={"machine_id": desktop, "character_id": jarvis}
    )
    assert second.status_code == 400 and "clone" in second.json()["detail"]

    client.delete(f"/api/assignments/{asg['id']}")
    assert client.get(f"/api/characters/{jarvis}").json()["active_machine_id"] is None
    client.post(
        f"/api/teams/{team}/assignments", json={"machine_id": desktop, "character_id": jarvis}
    )
    bundle = client.get("/api/spoke/bundle", headers=desktop_auth).json()
    assert [(m["key"], m["value"]) for m in bundle["memories"]["agent"]] == [("coffee", "black")]


def test_clone_is_an_isolated_snapshot(client):
    parent = _create(
        client,
        system_prompt="Coordinate.",
        roles=["swarm_manage"],
        skills=[{"name": "Plan", "content": "- think"}],
        mm_username="jarvis",
        mm_user_id="u1",
        mm_bot_token=TOKEN,
    )
    client.put(f"/api/characters/{parent['id']}/avatar", content=_png())
    client.post(
        "/api/memories", json={"owner_id": parent["id"], "key": "k", "value": "original"}
    )
    clone = client.post(
        f"/api/characters/{parent['id']}/clone", json={"note": "for project x"}
    ).json()

    assert clone["is_clone"] and clone["parent_character_id"] == parent["id"]
    assert clone["roles"] == ["swarm_manage"] and clone["skills"] == parent["skills"]
    assert clone["system_prompt"] == "Coordinate."
    assert clone["mm_username"] not in ("", "jarvis")
    assert clone["mm_user_id"] == "" and clone["has_mm_token"] is False
    same = [client.get(f"/avatars/{i}.png").content for i in (parent["id"], clone["id"])]
    assert same[0] == same[1]

    # Writes on either side stay on that side
    client.post("/api/memories", json={"owner_id": clone["id"], "key": "k", "value": "cloned"})
    client.post("/api/memories", json={"owner_id": parent["id"], "key": "new", "value": "x"})
    assert _memories(client, parent["id"]) == {"k": "original", "new": "x"}
    assert _memories(client, clone["id"]) == {"k": "cloned"}

    # Deleting the parent leaves the clone and its avatar working
    assert client.delete(f"/api/characters/{parent['id']}").status_code == 200
    survivor = client.get(f"/api/characters/{clone['id']}").json()
    assert survivor["parent_character_id"] is None
    assert client.get(f"/avatars/{clone['id']}.png").content == same[1]


def test_assigning_with_clone_forks_and_cleans_up_on_failure(client):
    card = _create(client)["id"]
    machine, _ = _enroll(client, "vm")
    team = _team(client)
    body = {"machine_id": machine, "character_id": card, "clone": True, "clone_name": "Boss"}
    asg = client.post(f"/api/teams/{team}/assignments", json=body).json()
    assert asg["character_id"] != card and asg["character_name"] == "Boss"

    count = len(client.get("/api/characters").json())
    body["clone_name"] = "Second"
    assert client.post(f"/api/teams/{team}/assignments", json=body).status_code == 400
    assert len(client.get("/api/characters").json()) == count


# --- Archive ----------------------------------------------------------------


def test_archiving_a_live_clone_frees_its_machine_and_freezes_it(client):
    parent = _create(client)["id"]
    machine, auth = _enroll(client, "vm")
    team = _team(client)
    clone = client.post(
        f"/api/teams/{team}/assignments",
        json={"machine_id": machine, "character_id": parent, "clone": True, "callsign": "boss"},
    ).json()
    cid = clone["character_id"]
    client.post(
        "/api/spoke/memories", json={"action": "set", "key": "k", "value": "v"}, headers=auth
    )
    client.post(
        "/api/spoke/events",
        json={"assignment_id": clone["id"], "event_type": "bash", "payload": {"cmd": "ls"}},
        headers=auth,
    )

    archive = client.post(f"/api/characters/{cid}/archive", json={"reason": "done"}).json()
    assert (archive["callsign"], archive["machine_id"], archive["team_id"]) == (
        "boss", machine, team,
    )
    assert archive["reason"] == "done"
    assert [(m["key"], m["value"]) for m in archive["memories"]] == [("k", "v")]
    assert archive["recent_events"][0]["payload"] == {"cmd": "ls"}
    assert client.get("/api/spoke/bundle", headers=auth).json() == {"assignment": None}

    # Read-only from here on
    mem_id = client.get(f"/api/characters/{cid}").json()["memories"][0]["id"]
    refused = [
        client.post("/api/memories", json={"owner_id": cid, "key": "k", "value": "no"}),
        client.delete(f"/api/memories/{mem_id}"),
        client.patch(f"/api/characters/{cid}", json={"name": "Zombie"}),
        client.put(f"/api/characters/{cid}/avatar", content=_png()),
        client.post(f"/api/characters/{cid}/clone", json={}),
        client.post(f"/api/characters/{cid}/archive", json={}),
    ]
    assert [r.status_code for r in refused] == [409] * len(refused)
    again = {"machine_id": machine, "character_id": cid}
    assert client.post(f"/api/teams/{team}/assignments", json=again).status_code == 400

    assert cid not in [c["id"] for c in client.get("/api/characters").json()]
    assert cid in [
        c["id"] for c in client.get("/api/characters?include_archived=true").json()
    ]
    assert client.get("/clones").status_code == 200


def test_only_clones_can_be_archived(client):
    card = _create(client)["id"]
    assert client.post(f"/api/characters/{card}/archive", json={}).status_code == 409


# --- Import / export --------------------------------------------------------


def test_sillytavern_png_round_trip_never_grants_roles_or_leaks_secrets(client):
    src = _create(
        client,
        role_title="Butler",
        system_prompt="Run the house.",
        card_description="Polite. {{char}} serves {{user}}.",
        skills=[{"name": "Tea", "content": "- boil"}],
        roles=["swarm_manage"],
        tags=["home"],
        chattiness=0.9,
        enabled=False,
        mm_username="jarvis",
        mm_bot_token=TOKEN,
    )
    client.put(f"/api/characters/{src['id']}/avatar", content=_png(size=(90, 70)))
    client.post("/api/memories", json={"owner_id": src["id"], "key": "k", "value": "private"})

    png = client.get(f"/api/characters/{src['id']}/export?format=png")
    card = client.get(f"/api/characters/{src['id']}/export?format=card").text
    assert TOKEN not in card and "private" not in card

    for resp in (
        client.post("/api/characters/import", files={"file": ("j.png", png.content)}),
        client.post("/api/characters/import", content=png.content),
        client.post("/api/characters/import", content=card),
    ):
        assert resp.status_code == 200, resp.text
        got = resp.json()
        for key in ("name", "role_title", "system_prompt", "card_description", "skills",
                    "tags", "chattiness", "enabled"):
            assert got[key] == src[key], key
        assert got["roles"] == [] and got["requested_roles"] == ["swarm_manage"]
        assert got["mm_username"] == "" and got["has_mm_token"] is False
        assert _memories(client, got["id"]) == {}

    imported = client.post("/api/characters/import", content=png.content).json()
    with Image.open(io.BytesIO(client.get(f"/avatars/{imported['id']}.png").content)) as img:
        assert img.size == (90, 70)


def test_bundle_backup_restores_memories(client):
    src = _create(client, system_prompt="Hi", mm_username="jarvis", mm_bot_token=TOKEN)
    client.post("/api/memories", json={"owner_id": src["id"], "key": "k", "value": "v"})
    bundle = client.get(f"/api/characters/{src['id']}/export")
    assert TOKEN not in bundle.text and "mm_username" not in bundle.text
    got = client.post("/api/characters/import", content=bundle.content).json()
    assert got["system_prompt"] == "Hi" and _memories(client, got["id"]) == {"k": "v"}


def test_import_skips_malformed_extension_values_and_rejects_junk(client):
    card = {
        "name": "Odd",
        "extensions": {
            "swarm_harness": {"chattiness": 99, "skills": "nope", "roles": ["root", {}],
                              "role_title": "Kept"},
        },
    }
    got = client.post("/api/characters/import", json=card).json()
    assert got["chattiness"] == 0.5 and got["skills"] == [] and got["role_title"] == "Kept"
    assert got["requested_roles"] == []
    for junk in (b"", b"garbage", b"[]", b"\x89PNG\r\n\x1a\nbroken"):
        assert client.post("/api/characters/import", content=junk).status_code == 400


# --- API safety & pages -----------------------------------------------------


def test_bot_token_is_stored_but_never_returned(client):
    char = _create(client, mm_bot_token=TOKEN)
    machine, auth = _enroll(client, "vm")
    team = _team(client)
    client.post(
        f"/api/teams/{team}/assignments", json={"machine_id": machine, "character_id": char["id"]}
    )
    # An unrelated edit must not wipe it
    client.patch(f"/api/characters/{char['id']}", json={"role_title": "x"})
    stored = client.portal.call(client.app.state.db.get_character, char["id"])
    assert stored.mm_bot_token == TOKEN and TOKEN not in repr(stored)
    for url in ("/api/characters", f"/api/characters/{char['id']}", "/phonebook",
                f"/teams/{team}", "/api/spoke/bundle"):
        resp = client.get(url, headers=auth)
        assert resp.status_code == 200 and TOKEN not in resp.text, url


def test_patch_validation(client):
    cid = _create(client, default_temperature=0.3)["id"]
    url = f"/api/characters/{cid}"
    assert client.patch(url, json={"chattiness": 7}).status_code == 422
    assert client.patch(url, json={"roles": ["root"]}).status_code == 422
    assert client.patch(url, json={"is_clone": True}).status_code == 422
    assert client.patch(url, json={"default_temperature": None}).json()["default_temperature"] is None


def test_generate_returns_an_unsaved_draft(client):
    before = len(client.get("/api/characters").json())
    draft = client.post("/api/characters/generate", json={"prompt": "a chef"}).json()
    assert draft["name"] == "Eric" and draft["chattiness"] == 0.8
    assert len(client.get("/api/characters").json()) == before


def test_pages_escape_hostile_card_text(client):
    evil = "');alert(1)//<script>alert(2)</script>"
    cid = _create(client, name=evil)["id"]
    client.post(f"/api/characters/{cid}/clone", json={"name": evil + "2"})
    for url in ("/phonebook", "/clones"):
        assert "<script>alert(2)" not in client.get(url).text
    assert client.get("/personalities", follow_redirects=False).headers["location"] == "/phonebook"


# --- Database ---------------------------------------------------------------


async def test_card_only_character_gets_a_usable_prompt(db):
    char = await db.create_character(
        CharacterCreate(name="Eric", card_description="{{char}} cooks for {{user}}.")
    )
    assert char.persona_prompt == "About you: Eric cooks for the operator."
    bare = await db.create_character(CharacterCreate(name="Bo"))
    assert bare.persona_prompt == "You are Bo."


async def test_database_enforces_one_active_machine_per_character(db):
    char = await db.create_character(CharacterCreate(name="Solo"))
    team = await db.create_team(TeamCreate(name="T"))
    for mid in ("m1", "m2"):
        await db.register_or_update_machine(machine_id=mid, hostname=mid)
    await db.create_assignment(team_id=team.id, machine_id="m1", character_id=char.id)
    with pytest.raises(sqlite3.IntegrityError):
        await db.conn.execute(
            "INSERT INTO team_assignments (id, team_id, machine_id, character_id, callsign, assigned_at)"
            " VALUES ('x', ?, 'm2', ?, 'c', 0)",
            (team.id, char.id),
        )


async def test_update_roundtrips_and_starters_stay_out_of_idle_chat(db):
    starters = await db.list_characters()
    assert starters and not any(c.enabled for c in starters)
    updated = await db.update_character(starters[0].id, CharacterUpdate(enabled=True, energy=80))
    assert updated.enabled and updated.energy == 80 and updated.skills == starters[0].skills


async def test_reopening_works_and_old_schema_is_refused(tmp_path):
    path = str(tmp_path / "v.db")
    for _ in range(2):
        database = Database(path)
        await database.connect()
        await database.close()
    old = sqlite3.connect(tmp_path / "old.db")
    old.execute("CREATE TABLE config (key TEXT)")
    old.close()
    with pytest.raises(RuntimeError, match="schema version 0"):
        await Database(str(tmp_path / "old.db")).connect()
