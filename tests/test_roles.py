"""Roles -> Tools -> Instructions registry and /roles Web UI tests (Slice D)."""

from __future__ import annotations

from swarm_harness.spoke.swarm_spoke import ContextManager
from test_coordinator import boss_on, bundle
from test_machine_bound import make_team
from test_spoke_unit import _FakeHub, _call, _sample_bundle


async def test_builtin_roles_seeded_and_rendered_on_ui(hub):
    roles = (await hub.api.get("/api/roles")).json()
    ids = [r["id"] for r in roles]
    assert ids == ["base_agent", "team_artifacts", "swarm_manage"]
    by_id = {r["id"]: r for r in roles}
    assert by_id["base_agent"]["applies_to_all"] is True
    assert by_id["base_agent"]["tools"] == ["bash", "memory", "send_chat", "end_turn"]
    assert by_id["team_artifacts"]["tools"] == [
        "artifact_list",
        "artifact_put",
        "artifact_get",
        "artifact_delete",
    ]
    assert "inspect_org" in by_id["swarm_manage"]["tools"]
    assert by_id["swarm_manage"]["dynamic_facts"]

    # Starter characters include team_artifacts by default
    chars = (await hub.api.get("/api/characters")).json()
    assert any("team_artifacts" in c["roles"] for c in chars)

    # /roles and /phonebook HTML render properly with deep links
    roles_html = (await hub.api.get("/roles")).text
    assert "Machine Operator" in roles_html
    assert "Team Artifacts" in roles_html
    assert "Swarm Manager" in roles_html
    assert "Dynamic Hub Context" in roles_html

    pb_html = (await hub.api.get("/phonebook")).text
    assert "/roles#team_artifacts" in pb_html
    assert "/roles#swarm_manage" in pb_html


async def test_editing_and_resetting_roles_refreshes_affected_spokes(hub):
    boss, m_boss = await boss_on(hub, "Boss")
    _, [(worker, m_worker)] = await make_team(hub, "Worker")
    m_boss.frames.clear()
    m_worker.frames.clear()

    # Edit swarm_manage -> refreshes boss, NOT worker
    resp = await hub.api.put(
        "/api/roles/swarm_manage",
        json={
            "instructions": "- Custom manager policy: always delegate first.",
            "tool_instructions": {
                "inspect_org": "Custom inspect_org prompt for managers.",
            },
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["refreshed_spokes"] == 1
    assert [f["type"] for f in m_boss.frames] == ["refresh"]
    assert m_worker.frames == []

    # Boss bundle reflects both custom role instructions and custom tool description
    boss_bundle = await bundle(hub, m_boss)
    assert any("Custom manager policy" in line for line in boss_bundle["role_instructions"])
    inspect_tool = next(
        t for t in boss_bundle["extra_tools"] if t["function"]["name"] == "inspect_org"
    )
    assert inspect_tool["function"]["description"] == "Custom inspect_org prompt for managers."

    # Edit base_agent -> applies_to_all=True refreshes BOTH boss and worker
    m_boss.frames.clear()
    m_worker.frames.clear()
    resp_base = await hub.api.put(
        "/api/roles/base_agent",
        json={
            "instructions": "- Custom root rule: install jq when needed.",
            "tool_instructions": {"bash": "Custom bash description from /roles."},
        },
    )
    assert resp_base.status_code == 200
    assert resp_base.json()["refreshed_spokes"] == 2
    assert [f["type"] for f in m_boss.frames] == ["refresh"]
    assert [f["type"] for f in m_worker.frames] == ["refresh"]

    worker_bundle = await bundle(hub, m_worker)
    assert any("Custom root rule" in line for line in worker_bundle["role_instructions"])
    assert worker_bundle["base_tool_instructions"]["bash"] == "Custom bash description from /roles."

    # Reset restores built-in defaults and refreshes affected Spokes again
    m_boss.frames.clear()
    reset_resp = await hub.api.post("/api/roles/swarm_manage/reset")
    assert reset_resp.status_code == 200
    assert [f["type"] for f in m_boss.frames] == ["refresh"]
    boss_bundle_after = await bundle(hub, m_boss)
    assert not any("Custom manager policy" in line for line in boss_bundle_after["role_instructions"])
    assert any("Delegation-first" in line for line in boss_bundle_after["role_instructions"])


def test_spoke_applies_base_tool_instruction_overrides(tmp_path):
    hub = _FakeHub(tmp_path)
    hub.bundle["base_tool_instructions"] = {"bash": "CUSTOM_BASH_FROM_ROLES"}
    hub.bundle["runtime_config"]["uses_native_tools"] = False
    ctx = ContextManager()
    ctx.start_epoch(hub.bundle, cwd="/root")
    assert "CUSTOM_BASH_FROM_ROLES" in ctx.messages[0]["content"]

    # Also verify native tools payload carries the override
    captured_tools: list = []
    orig_handle = hub.handle

    def spy(method, path, body=None, **kw):
        if path == "/v1/chat/completions":
            captured_tools.append(body["tools"])
        return orig_handle(method, path, body, **kw)

    hub.daemon.http.request_json = spy  # type: ignore[method-assign]
    hub.daemon._on_hub_frame({"type": "assign", "bundle": hub.bundle})
    hub.replies = [_call("end_turn")]
    hub.turn()
    bash_tool = next(t for t in captured_tools[0] if t["function"]["name"] == "bash")
    assert bash_tool["function"]["description"] == "CUSTOM_BASH_FROM_ROLES"
