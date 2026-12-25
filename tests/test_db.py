"""Unit tests for SQLite WAL Database layer."""

from __future__ import annotations

import pytest

from swarm_harness.db import Database
from swarm_harness.models import CharacterCreate, Skill, TeamCreate


@pytest.mark.asyncio
async def test_db_seeds_and_character_memory_portability(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    await db.connect()
    try:
        # Starter characters & default pool token should be seeded
        pers_list = await db.list_characters()
        assert len(pers_list) >= 4
        tokens = await db.list_enrollment_tokens()
        assert len(tokens) == 1
        assert not tokens[0].revoked

        # Create custom character + memories
        pers = await db.create_character(
            CharacterCreate(
                name="Dotnet Repro Specialist",
                role_title="CLR Debugger",
                system_prompt="You debug .NET crashes.",
                skills=[Skill(name="Dump Analysis", content="Run dotnet-dump")],
                tags=["dotnet"],
            )
        )
        await db.upsert_memory("character", pers.id, "sdk_path", "/usr/share/dotnet")

        # Enroll two VMs
        m1, tok1 = await db.register_or_update_machine(
            machine_id="vm-01", hostname="vm-01", label="Debug VM 1", tags=["dotnet"]
        )
        m2, tok2 = await db.register_or_update_machine(
            machine_id="vm-02", hostname="vm-02", label="Debug VM 2", tags=["dotnet"]
        )
        assert (await db.authenticate_machine(tok1)).id == m1.id
        assert (await db.authenticate_machine("wrong")) is None

        # Create team, assign pers -> vm-01, save memory, dissolve, delete vm-01, assign pers -> vm-02
        team = await db.create_team(
            TeamCreate(name="ISSUE-1234", goal="Reproduce crash", mode="mission")
        )
        asg1 = await db.create_assignment(
            team_id=team.id, machine_id=m1.id, character_id=pers.id
        )
        assert asg1.callsign == "dotnet-repro-specialist"
        await db.upsert_memory(
            "character", pers.id, "repro_flag", "--gc-stress", updated_by_machine_id=m1.id
        )

        # Dissolve team & destroy vm-01
        released = await db.dissolve_team_assignments(team.id)
        assert len(released) == 1
        assert await db.delete_machine(m1.id)

        # Memories MUST survive vm-01 destruction and follow character to vm-02!
        mems = await db.list_memories("character", pers.id)
        kv = {m.key: m.value for m in mems}
        assert kv["sdk_path"] == "/usr/share/dotnet"
        assert kv["repro_flag"] == "--gc-stress"

        team2 = await db.create_team(TeamCreate(name="Followup", goal="Verify patch"))
        asg2 = await db.create_assignment(
            team_id=team2.id, machine_id=m2.id, character_id=pers.id, callsign="repro-v2"
        )
        assert asg2.machine_id == m2.id
        assert asg2.callsign == "repro-v2"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_enrollment_token_limits_and_revocation(tmp_path):
    db = Database(str(tmp_path / "tok.db"))
    await db.connect()
    try:
        tok = await db.create_enrollment_token(
            label="Limited", default_tags=["home"], max_uses=2
        )
        assert tok.raw_token is not None
        assert await db.validate_and_consume_enrollment_token(tok.raw_token) is not None
        assert await db.validate_and_consume_enrollment_token(tok.raw_token) is not None
        # Third use should be rejected
        assert await db.validate_and_consume_enrollment_token(tok.raw_token) is None

        tok2 = await db.create_enrollment_token(label="Revocable")
        assert tok2.raw_token is not None
        assert await db.revoke_enrollment_token(tok2.id)
        assert await db.validate_and_consume_enrollment_token(tok2.raw_token) is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_team_seq_and_transcript_export(tmp_path):
    db = Database(str(tmp_path / "chat.db"))
    await db.connect()
    try:
        t1 = await db.create_team(TeamCreate(name="Team Alpha", goal="Goal A"))
        t2 = await db.create_team(TeamCreate(name="Team Beta", goal="Goal B"))
        m1 = await db.append_chat_message(
            team_id=t1.id, sender_type="operator", sender_name="operator", content="Hello A1"
        )
        m2 = await db.append_chat_message(
            team_id=t2.id, sender_type="operator", sender_name="operator", content="Hello B1"
        )
        m3 = await db.append_chat_message(
            team_id=t1.id, sender_type="agent", sender_name="alpha-1", content="Ack A2"
        )
        assert m1.team_seq == 1
        assert m2.team_seq == 1
        assert m3.team_seq == 2

        md = await db.export_team_transcript_markdown(t1.id)
        assert "Team Alpha" in md
        assert "Hello A1" in md
        assert "Ack A2" in md
        assert "Hello B1" not in md
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_callsign_word_boundary_and_machine_suffix_on_collision(tmp_path):
    db = Database(str(tmp_path / "cs.db"))
    await db.connect()
    try:
        # Same-named cards still need distinct callsigns within a team
        p1, p2, p3 = [
            await db.create_character(
                CharacterCreate(
                    name="Generalist Operator",
                    system_prompt="Operate Linux machines.",
                )
            )
            for _ in range(3)
        ]
        m1, _ = await db.register_or_update_machine(
            machine_id="m_oxn", hostname="oxn", label="oxn"
        )
        m2, _ = await db.register_or_update_machine(
            machine_id="m_hsc", hostname="hsc", label="hsc"
        )
        m3, _ = await db.register_or_update_machine(
            machine_id="m_hsc2", hostname="hsc", label="hsc"
        )
        team = await db.create_team(TeamCreate(name="Fleet", goal="Setup"))

        a1 = await db.create_assignment(team_id=team.id, machine_id=m1.id, character_id=p1.id)
        a2 = await db.create_assignment(team_id=team.id, machine_id=m2.id, character_id=p2.id)
        a3 = await db.create_assignment(team_id=team.id, machine_id=m3.id, character_id=p3.id)

        assert a1.callsign == "generalist-operator"
        assert a2.callsign == "generalist-operator-hsc"
        assert a3.callsign == "generalist-operator-2"
    finally:
        await db.close()
