"""Idle chat among machineless characters (Slice 4)."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

import swarm_harness.lounge as lounge_module
from fake_mattermost import ADMIN, FakeMattermost, Hub, until
from swarm_harness.app import create_app
from swarm_harness.llm_proxy import GPUTurnScheduler
from swarm_harness.lounge import hotness
from swarm_harness.lounge_context import clean_reply, parse_choice
from swarm_harness.models import Character, Message
from test_machine_bound import enroll


class FakeLLM:
    """Always picks the first conversation unless told otherwise."""

    def __init__(self) -> None:
        self.choice = "1"
        self.reply = "Fresh basil, always."
        self.prompts: list[tuple[str, list[dict]]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.status = 200

    async def handle(self, req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "mock"}]})
        messages = json.loads(req.content)["messages"]
        kind = "triage" if "glancing at your chat app" in messages[0]["content"] else "reply"
        self.prompts.append((kind, messages))
        if gate := self.gates.get(kind):
            await gate.wait()
        text = self.choice if kind == "triage" else self.reply
        body = {"model": "mock", "choices": [{"message": {"role": "assistant", "content": text}}]}
        return httpx.Response(self.status, json=body)

    def last(self, kind: str) -> str:
        return next(str(m) for k, m in reversed(self.prompts) if k == kind)


@pytest.fixture
async def hub(tmp_path, monkeypatch):
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setattr(lounge_module, "TICK_SECONDS", 3600)  # tests take turns themselves
    server, llm = FakeMattermost(), FakeLLM()
    app = create_app(
        db_path=str(tmp_path / "h.db"),
        llm_transport=httpx.MockTransport(llm.handle),
        mm_transport=server.transport,
        mm_ws_factory=server.connect,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://t"
        ) as api:
            hub = Hub(app, api, server)
            hub.llm, hub.lounge = llm, app.state.lounge
            resp = await api.patch(
                "/api/lounge/settings",
                json={"lounge_enabled": True, "lounge_quiet_seconds": 0, "lounge_min_gap_seconds": 0},
            )
            assert resp.status_code == 200
            yield hub


async def chef(hub, name="Eric", *channels, **fields) -> dict:
    char = await hub.character(name)
    body = {"energy": 100, "reply_cooldown_seconds": 0, "card_personality": "A grumpy chef", **fields}
    assert (await hub.api.patch(f"/api/characters/{char['id']}", json=body)).status_code == 200
    for cid in channels or ("general",):
        if cid not in hub.mm.channels:
            hub.mm.add_channel(cid, "u_dave")
        hub.mm.join(cid, char["mm_user_id"])
    return char


def posts_by(hub, char) -> list[str]:
    return [p["message"] for p in hub.mm.posts if p["user_id"] == char["mm_user_id"]]


async def turn(hub, character_id=None) -> dict:
    resp = await hub.api.post("/api/lounge/turn", json={"character_id": character_id})
    return resp.json()


# --- Acceptance -------------------------------------------------------------


async def test_chats_when_idle_and_yields_to_machine_work(hub):
    eric = await chef(hub)
    hub.mm.post("general", "u_dave", "what goes on a pizza?")
    await hub.expect_unread(eric["id"], ["what goes on a pizza?"])
    await hub.lounge.tick()
    assert posts_by(hub, eric) == ["Fresh basil, always."]
    assert await hub.unread(eric["id"]) == []

    # A Spoke holding the GPU keeps him quiet
    jarvis = await hub.character("Jarvis")
    machine = await enroll(hub, "laptop")
    asg = await hub.api.post(f"/api/characters/{jarvis['id']}/bind", json={"machine_id": "laptop"})
    assert asg.status_code == 200
    hub.mm.post("general", "u_dave", "and a calzone?")
    await hub.expect_unread(eric["id"], ["and a calzone?"])
    assert (await machine.step(turn="work"))["status"] == "go"
    calls = len(hub.llm.prompts)
    assert (await turn(hub, eric["id"]))["action"] == "busy"
    await machine.call("turns/work/release", {"ack": None})

    # Work that arrives while he is choosing goes first; his turn is dropped, not lost
    hub.llm.gates["triage"] = asyncio.Event()
    chatting = asyncio.create_task(turn(hub, eric["id"]))
    await until(lambda: len(hub.llm.prompts) == calls + 1)
    working = asyncio.create_task(machine.step(turn="work2"))
    await until(lambda: hub.app.state.scheduler.has_waiting)
    hub.llm.gates.pop("triage").set()
    assert (await chatting)["action"] == "yielded"
    assert (await working)["status"] == "go"
    assert [k for k, _ in hub.llm.prompts[calls:]] == ["triage"]
    assert await hub.unread(eric["id"]) == ["and a calzone?"]

    # Work drains, chat resumes
    await machine.call("turns/work2/release", {"ack": None})
    assert (await turn(hub, eric["id"]))["action"] == "replied"
    assert len(posts_by(hub, eric)) == 2

    # On a machine he leaves the Lounge at once, and returns when unbound
    await enroll(hub, "stove")
    asg = await hub.api.post(f"/api/characters/{eric['id']}/bind", json={"machine_id": "stove"})
    assert [c.name for c in await hub.lounge.candidates()] == []
    assert (await turn(hub, eric["id"]))["action"] == "unavailable"
    await hub.api.delete(f"/api/assignments/{asg.json()['id']}")
    assert "Eric" in [c.name for c in await hub.lounge.candidates()]


async def test_binding_mid_turn_stops_the_post(hub):
    eric = await chef(hub)
    hub.mm.post("general", "u_dave", "hello?")
    await hub.expect_unread(eric["id"], ["hello?"])
    hub.llm.gates["reply"] = asyncio.Event()
    chatting = asyncio.create_task(turn(hub))
    await until(lambda: hub.llm.prompts and hub.llm.prompts[-1][0] == "reply")
    await enroll(hub, "stove")
    await hub.api.post(f"/api/characters/{eric['id']}/bind", json={"machine_id": "stove"})
    hub.llm.gates["reply"].set()
    assert (await chatting)["action"] == "skipped"
    assert posts_by(hub, eric) == []


# --- Who talks, and when ----------------------------------------------------


async def test_clones_and_switched_off_characters_stay_out(hub):
    eric = await chef(hub)
    clone = (await hub.api.post(f"/api/characters/{eric['id']}/clone", json={})).json()
    await hub.api.post(f"/api/characters/{clone['id']}/mattermost")
    assert [c.id for c in await hub.lounge.candidates()] == [eric["id"]]
    assert (await turn(hub, clone["id"]))["action"] == "unavailable"
    await hub.api.patch(f"/api/characters/{eric['id']}", json={"enabled": False})
    assert await hub.lounge.candidates() == []


async def test_energy_is_spent_recharged_and_topped_up_by_mentions(hub):
    eric = await chef(hub, energy=100, energy_threshold=60)
    hub.mm.post("general", "u_dave", "one")
    await hub.expect_unread(eric["id"], ["one"])
    assert (await turn(hub))["action"] == "replied"  # 100 -> 55
    hub.mm.post("general", "u_dave", "two")
    await hub.expect_unread(eric["id"], ["two"])
    assert (await turn(hub))["action"] == "idle"
    hub.mm.post("general", "u_dave", f"@{eric['mm_username']} three")
    await hub.expect_unread(eric["id"], ["two", f"@{eric['mm_username']} three"])
    assert (await turn(hub))["action"] == "replied"  # 55 -> 10
    char = (await hub.api.get(f"/api/characters/{eric['id']}")).json()
    assert char["energy"] == 10 and char["last_spoke_at"]

    hub.lounge._last_tick -= 600
    await hub.lounge.tick()
    [status] = [c for c in (await hub.lounge.status())["characters"] if c["name"] == "Eric"]
    assert status["energy"] == pytest.approx(10 + 12 * 10 * 0.6, abs=0.5)


async def test_doing_nothing_leaves_messages_on_read(hub):
    eric = await chef(hub)
    hub.llm.choice = "0"
    hub.mm.post("general", "u_dave", "anyone?")
    await hub.expect_unread(eric["id"], ["anyone?"])
    assert (await turn(hub))["action"] == "skipped"
    assert await hub.unread(eric["id"]) == [] and posts_by(hub, eric) == []


async def test_nobody_answers_themselves(hub):
    eric = await chef(hub)
    hub.mm.post("general", "u_dave", "hi")
    await hub.expect_unread(eric["id"], ["hi"])
    assert (await turn(hub))["action"] == "replied"
    assert (await turn(hub))["action"] == "idle"


async def test_switches_and_settings(hub):
    eric = await chef(hub)
    hub.mm.post("general", "u_dave", "hi")
    await hub.expect_unread(eric["id"], ["hi"])
    url = "/api/lounge/settings"
    for off in ({"lounge_enabled": False}, {"lounge_activity": 0}):
        await hub.api.patch(url, json=off)
        await hub.lounge.tick()
        assert hub.llm.prompts == []
        await hub.api.patch(url, json={"lounge_enabled": True, "lounge_activity": 1})
    await hub.api.post("/api/global-pause", json={"paused": True})
    await hub.lounge.tick()
    assert (await turn(hub, eric["id"]))["action"] == "paused" and hub.llm.prompts == []
    assert (await hub.api.patch(url, json={"lounge_activity": 9})).status_code == 422

    # The Config page knows nothing about these and must not reset them
    await hub.api.patch(url, json={"lounge_activity": 1.5})
    cfg = (await hub.api.get("/api/config")).json()
    partial = {k: v for k, v in cfg.items() if not k.startswith("lounge_")}
    await hub.api.put("/api/config", json={**partial, "max_tokens": 999})
    cfg = (await hub.api.get("/api/config")).json()
    assert cfg["lounge_activity"] == 1.5 and cfg["lounge_enabled"] and cfg["max_tokens"] == 999
    assert (await hub.api.get("/lounge")).status_code == 200


async def test_an_llm_outage_backs_off_and_loses_nothing(hub):
    eric = await chef(hub)
    hub.mm.post("general", "u_dave", "hi")
    await hub.expect_unread(eric["id"], ["hi"])
    hub.llm.status = 500
    await hub.lounge.tick()
    await hub.lounge.tick()
    assert len(hub.llm.prompts) == 1
    assert hub.lounge.events[0]["action"] == "error"
    assert not hub.app.state.scheduler.get_status().active_leases
    hub.llm.status = 200
    hub.lounge._retry_at = 0
    await hub.lounge.tick()
    assert posts_by(hub, eric) == ["Fresh basil, always."]


# --- What they see ----------------------------------------------------------


async def test_private_chats_never_reach_other_conversations(hub):
    eric = await chef(hub, "Eric", "general", "cooking")
    dm = hub.mm.add_channel("dm1", "u_dave", eric["mm_user_id"], kind="D")
    hub.mm.post(dm, "u_dave", "SECRET surprise party")
    hub.mm.post("cooking", "u_dave", "PUBLIC stew talk")
    hub.mm.post("general", "u_dave", f"@{eric['mm_username']} @{eric['mm_username']} hey")

    async def arrived():
        return len(await hub.unread(eric["id"])) == 3
    await until(arrived)
    triage_options = await hub.lounge._conversations(
        await hub.app.state.db.get_character(eric["id"]), await hub.lounge._board()
    )
    names = [c.channel.name for c in triage_options]
    hub.llm.choice = str(names.index("general") + 1)
    assert (await turn(hub))["where"] == "#general"
    prompt = hub.llm.last("reply")
    assert "PUBLIC stew talk" in prompt and "SECRET" not in prompt
    # Only the conversation he answered counts as read
    assert len(await hub.unread(eric["id"])) == 2


async def test_thread_replies_stay_in_the_thread_and_include_its_start(hub):
    eric = await chef(hub)
    root = hub.mm.post("general", "u_dave", "THE ROOT")
    hub.mm.post("general", "u_dave", "in thread", root_id=root["id"])
    await hub.expect_unread(eric["id"], ["THE ROOT", "in thread"])
    options = await hub.lounge._conversations(
        await hub.app.state.db.get_character(eric["id"]), await hub.lounge._board()
    )
    kinds = [c.strand.strand_type for c in options]
    hub.llm.choice = str(kinds.index("thread") + 1)
    await turn(hub)
    assert hub.mm.posts[-1]["root_id"] == root["id"]
    assert "THE ROOT" in hub.llm.last("reply")


# --- Units ------------------------------------------------------------------


async def test_idle_slot_needs_a_quiet_gpu():
    s = GPUTurnScheduler()
    assert await s.try_acquire_idle("a", callsign="a", quiet_seconds=60)  # nothing ran yet
    assert not await s.try_acquire_idle("b", callsign="b")
    await s.release_turn("a")
    assert await s.try_acquire_idle("b", callsign="b", quiet_seconds=60)  # chat isn't work
    await s.release_turn("b")
    await s.request_turn(turn_id="work", timeout=0)
    assert not await s.try_acquire_idle("c", callsign="c")
    await s.release_turn("work")
    assert not await s.try_acquire_idle("c", callsign="c", quiet_seconds=60)
    assert await s.try_acquire_idle("c", callsign="c")


def _msg(age: float, now: float, *, bot: bool) -> Message:
    return Message(mm_post_id="p", strand_id="s", mm_channel_id="c", user_id="u", content="x",
                   is_bot=bot, create_at_ms=int((now - age) * 1000))


def test_hotness_cools_with_time_and_bot_chains():
    now = time.time()
    human = hotness([_msg(0, now, bot=False)], now)
    assert hotness([_msg(1800, now, bot=False)], now) == pytest.approx(human / 2, rel=0.01)
    chain = [_msg(0, now, bot=False)]
    values = []
    for _ in range(8):
        chain.append(_msg(0, now, bot=True))
        values.append(hotness(chain, now))
    assert values == sorted(values, reverse=True) and values[-1] < 0.5


@pytest.mark.parametrize(("text", "expected"), [
    ("2", 2), ("#2", 2), (" 2. ", 2), ("**2**", 2), ("2 - write in #general", 2), ("0", 0),
    ("I'd go with\n3", 3), ("I'll choose option 2.", 2), ("9", 0), ("-1", 0), ("", 0),
    ("nothing for me", 0),
])
def test_parse_choice(text, expected):
    assert parse_choice(text, 3) == expected


def test_clean_reply():
    char = Character(id="c", name="Eric", mm_username="eric-1a2b", created_at=0, updated_at=0)
    for raw in ("Eric: hi", "**Eric:** hi", "[Eric]: hi", "@eric-1a2b: hi", "hi\nDave: hello\nEric: x"):
        assert clean_reply(raw, char, {"Dave", "Eric"}) == "hi"
    assert clean_reply("Two things:\n1: a\nb", char, {"Dave"}) == "Two things:\n1: a\nb"
