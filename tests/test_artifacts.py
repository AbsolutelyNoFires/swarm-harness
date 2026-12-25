"""Canonical team file store (/<team-slug>/<path>) & team_artifacts role tests (Slice C)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import uvicorn

from fake_mattermost import FakeMattermost, Hub, until
from swarm_harness.app import create_app
from swarm_harness.artifacts import MAX_ARTIFACT_BYTES, validate_rel_path
from swarm_harness.spoke.swarm_spoke import SpokeDaemon
from test_coordinator import boss_on, bundle, use
from test_end_to_end import _free_port
from test_machine_bound import Machine, enroll, make_team


def test_validate_rel_path_rejects_traversal_and_bad_chars():
    assert validate_rel_path("src/app.py") == "src/app.py"
    assert validate_rel_path("reports/2026-12-24_digest.md") == "reports/2026-12-24_digest.md"
    for bad in ("", "../secret", "a/../b", "a/./b", ".hidden", "a\\b", "foo/", "bad space.txt"):
        with pytest.raises(ValueError):
            validate_rel_path(bad)


async def test_role_gating_and_crud_lifecycle(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    slug = team["mm_channel_name"]

    # Without team_artifacts role, both /api/spoke/tool and /api/spoke/artifacts deny access
    denied_tool = await use(m1, "artifact_list")
    assert not denied_tool["ok"] and "role" in denied_tool["result"]
    denied_http = await hub.api.post(
        "/api/spoke/artifacts",
        params={"path": "notes.txt"},
        content=b"hello",
        headers=m1.auth,
    )
    assert denied_http.status_code == 403

    # Grant team_artifacts role
    await hub.api.patch(f"/api/characters/{jarvis['id']}", json={"roles": ["team_artifacts"]})
    info = await bundle(hub, m1)
    names = {t["function"]["name"] for t in info["extra_tools"]}
    assert {"artifact_list", "artifact_put", "artifact_get", "artifact_delete"} <= names

    # Put rev 1 & rev 2 via /api/spoke/tool inline content
    put1 = await use(m1, "artifact_put", path="docs/plan.md", content="# v1", description="Draft")
    assert put1["ok"] and f"/{slug}/docs/plan.md" in put1["result"] and "rev 1" in put1["result"]
    put2 = await use(m1, "artifact_put", path="docs/plan.md", content="# v2 updated")
    assert put2["ok"] and "rev 2" in put2["result"]

    # List & inline get
    listed = await use(m1, "artifact_list")
    assert listed["ok"] and f"/{slug}/docs/plan.md" in listed["result"] and "rev 2" in listed["result"]
    got = await use(m1, "artifact_get", path="docs/plan.md")
    assert got["ok"] and "# v2 updated" in got["result"]

    # Delete
    deleted = await use(m1, "artifact_delete", path="docs/plan.md")
    assert deleted["ok"]
    missing = await use(m1, "artifact_get", path="docs/plan.md")
    assert not missing["ok"] and "not found" in missing["result"].lower()


async def test_org_graph_cross_team_pull_and_sibling_denial(hub):
    xo, m_xo = await boss_on(hub, "XO")
    other, m_other = await boss_on(hub, "OtherBoss")
    await hub.api.patch(f"/api/characters/{xo['id']}", json={"roles": ["swarm_manage", "team_artifacts"]})
    await hub.api.patch(f"/api/characters/{other['id']}", json={"roles": ["swarm_manage", "team_artifacts"]})

    lead_card = await hub.character("Lead", connect=False)
    await hub.api.patch(
        f"/api/characters/{lead_card['id']}", json={"roles": ["swarm_manage", "team_artifacts"]}
    )
    eng_card = await hub.character("Eng", connect=False)
    await hub.api.patch(f"/api/characters/{eng_card['id']}", json={"roles": ["team_artifacts"]})

    m_lead, m_eng = await enroll(hub, "m-lead"), await enroll(hub, "m-eng")
    assert (await use(m_xo, "create_team_channel", name="bug-team", goal="Fix bug"))["ok"]
    assert (
        await use(
            m_xo,
            "assign_card",
            card_name="Lead",
            machine_id="m-lead",
            team_channel="#bug-team",
            custom_name="Bug Boss",
        )
    )["ok"]
    assert (await use(m_lead, "create_team_channel", name="repro-team", goal="Repro"))["ok"]
    assert (
        await use(
            m_lead,
            "assign_card",
            card_name="Eng",
            machine_id="m-eng",
            team_channel="#repro-team",
            custom_name="Repro Eng",
        )
    )["ok"]

    # Repro Eng saves app.py to its own team store (/repro-team/src/app.py)
    put = await use(m_eng, "artifact_put", path="src/app.py", content="print('fixed')")
    assert put["ok"] and "/repro-team/src/app.py" in put["result"]

    # Direct manager (Bug Boss) AND grandparent manager (XO) can list & pull /repro-team/src/app.py
    for mgr in (m_lead, m_xo):
        lst = await use(mgr, "artifact_list", path="/repro-team")
        assert lst["ok"] and "/repro-team/src/app.py" in lst["result"]
        pulled = await use(mgr, "artifact_get", path="/repro-team/src/app.py")
        assert pulled["ok"] and "print('fixed')" in pulled["result"]

    # Sibling manager (OtherBoss) is denied (both via tool and raw HTTP download)
    denied_tool = await use(m_other, "artifact_get", path="/repro-team/src/app.py")
    assert not denied_tool["ok"] and "not in your managed org subtree" in denied_tool["result"]
    denied_dl = await hub.api.get(
        "/api/spoke/artifacts/download",
        params={"path": "/repro-team/src/app.py"},
        headers=m_other.auth,
    )
    assert denied_dl.status_code == 403

    # Worker without swarm_manage cannot reach parent team's store
    assert (await use(m_lead, "artifact_put", path="secret.txt", content="top secret"))["ok"]
    worker_denied = await use(m_eng, "artifact_get", path="/bug-team/secret.txt")
    assert not worker_denied["ok"] and "Access denied" in worker_denied["result"]

    # inspect_org surfaces the canonical artifact path in XO's org tree
    org_text = (await use(m_xo, "inspect_org"))["result"]
    assert "/repro-team/src/app.py" in org_text


async def test_csp_sandbox_headers_size_cap_and_dissolve_survival(hub):
    team, [(jarvis, m1)] = await make_team(hub, "Jarvis")
    await hub.api.patch(f"/api/characters/{jarvis['id']}", json={"roles": ["team_artifacts"]})
    slug = team["mm_channel_name"]

    # Upload HTML game via raw Spoke binary endpoint
    html_bytes = b"<!doctype html><html><body><script>console.log('snake')</script></body></html>"
    up = await hub.api.post(
        "/api/spoke/artifacts",
        params={"path": "snake.html", "description": "Playable snake"},
        content=html_bytes,
        headers={**m1.auth, "Content-Type": "application/octet-stream"},
    )
    assert up.status_code == 200, up.text
    art = up.json()
    assert art["canonical_path"] == f"/{slug}/snake.html"

    # Browser preview of HTML gets strict sandbox CSP + nosniff
    preview = await hub.api.get(f"/artifacts/{slug}/snake.html")
    assert preview.status_code == 200
    assert preview.content == html_bytes
    assert preview.headers["content-security-policy"] == "sandbox allow-scripts"
    assert preview.headers["x-content-type-options"] == "nosniff"

    # ?download=1 forces attachment download without inline rendering
    dl = await hub.api.get(f"/artifacts/{slug}/snake.html?download=1")
    assert dl.status_code == 200
    assert 'attachment; filename="snake.html"' in dl.headers["content-disposition"]

    # Plain python file does NOT get HTML sandbox CSP
    up_py = await hub.api.post(
        f"/api/teams/{team['id']}/artifacts",
        json={"path": "script.py", "content": "print(1)", "description": "helper"},
    )
    assert up_py.status_code == 200
    py_resp = await hub.api.get(f"/artifacts/{slug}/script.py")
    assert py_resp.status_code == 200 and "content-security-policy" not in py_resp.headers

    # Path traversal and oversized payloads rejected
    bad_path = await hub.api.post(
        "/api/spoke/artifacts",
        params={"path": "../escape.txt"},
        content=b"nope",
        headers=m1.auth,
    )
    assert bad_path.status_code == 400
    too_big = await hub.api.post(
        "/api/spoke/artifacts",
        params={"path": "huge.bin"},
        content=b"x" * (MAX_ARTIFACT_BYTES + 1),
        headers=m1.auth,
    )
    assert too_big.status_code == 413

    # Team page and /org both list the artifact
    team_html = (await hub.api.get(f"/teams/{team['id']}")).text
    assert f"/{slug}/snake.html" in team_html
    org_html = (await hub.api.get("/org")).text
    assert f"/{slug}/snake.html" in org_html

    # Artifacts survive team dissolve!
    await hub.api.post(f"/api/teams/{team['id']}/dissolve")
    after_dissolve = await hub.api.get(f"/artifacts/{slug}/snake.html")
    assert after_dissolve.status_code == 200 and after_dissolve.content == html_bytes

    # Artifacts are deleted from disk + DB on team delete
    art_dir = hub.app.state.artifact_store.root_dir / team["id"]
    assert art_dir.exists()
    await hub.api.delete(f"/api/teams/{team['id']}")
    assert not art_dir.exists()
    assert (await hub.api.get(f"/artifacts/{slug}/snake.html")).status_code == 404


async def test_spoke_zero_token_file_path_streaming(tmp_path):
    """SpokeDaemon._exec_artifact_put and _exec_artifact_get stream local files with 0 LLM tokens."""
    server = FakeMattermost()
    app = create_app(
        db_path=str(tmp_path / "art.db"),
        mm_transport=server.transport,
        mm_ws_factory=server.connect,
    )
    port = _free_port()
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    running = asyncio.create_task(web.serve())
    try:
        await until(lambda: web.started)
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base, timeout=15) as api:
            hub = Hub(app, api, server)
            enroll_tok = (await api.get("/api/tokens")).json()[0]["raw_token"]
            enr = (
                await api.post(
                    "/api/enroll",
                    json={"enrollment_token": enroll_tok, "machine_id": "m-art", "hostname": "art-box"},
                )
            ).json()
            char = await hub.character("ArtBot", connect=False)
            await api.patch(f"/api/characters/{char['id']}", json={"roles": ["team_artifacts"]})
            team = (await api.post("/api/teams", json={"name": "Snake Team", "goal": "Build"})).json()
            await api.post(
                f"/api/teams/{team['id']}/assignments",
                json={"machine_id": "m-art", "character_id": char["id"]},
            )
            await api.post(f"/api/teams/{team['id']}/start")

            daemon = SpokeDaemon(
                hub_url=base,
                machine_id="m-art",
                machine_token=enr["machine_token"],
                workdir=str(tmp_path),
            )

            # Write a 40 KB local file and upload via file_path (0 tokens!)
            big_payload = ("SNAKE_LINE_DATA_" + "Z" * 80 + "\n") * 400
            src_file = tmp_path / "local_snake.html"
            src_file.write_text(big_payload, encoding="utf-8")

            put_out = await asyncio.to_thread(
                daemon._exec_artifact_put,
                {"path": "dist/snake.html", "file_path": "local_snake.html", "description": "Big build"},
                turn_id="t1",
            )
            assert "Saved /snake-team/dist/snake.html" in put_out
            assert "SNAKE_LINE_DATA_" not in put_out  # zero file bytes leaked to LLM

            # Without file_path, a >16 KB file refuses inline dump and instructs file_path
            inline_out = await asyncio.to_thread(
                daemon._exec_artifact_get,
                {"path": "dist/snake.html"},
                turn_id="t1",
            )
            assert "exceeds inline display" in inline_out and "file_path" in inline_out
            assert "SNAKE_LINE_DATA_" not in inline_out

            # With file_path, Spoke downloads straight to local disk (0 tokens!)
            dst_file = tmp_path / "pulled" / "snake_copy.html"
            get_out = await asyncio.to_thread(
                daemon._exec_artifact_get,
                {"path": "/snake-team/dist/snake.html", "file_path": str(dst_file)},
                turn_id="t1",
            )
            assert "Downloaded /snake-team/dist/snake.html" in get_out
            assert "SNAKE_LINE_DATA_" not in get_out
            assert dst_file.read_text(encoding="utf-8") == big_payload
    finally:
        web.should_exit = True
        await running
