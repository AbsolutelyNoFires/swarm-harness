"""Unified Org Graph: single hierarchy model shared by `inspect_org`, artifacts, and `/org` UI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from swarm_harness.db import Database
from swarm_harness.mm_store import MessageStore
from swarm_harness.models import Character, Team, TeamAssignment, TempMachine
from swarm_harness.team_chat import channel_slug


def team_slug(team: Team) -> str:
    """Canonical URL/path slug for a team (Mattermost channel slug or slugified team name)."""
    return (team.mm_channel_name or channel_slug(team.name) or team.id).strip().lower()


def _team_label(team: Team) -> str:
    return f"#{team.mm_channel_name}" if team.mm_channel_id else team.name


def _char_handle(char: Character | None, fallback: str = "") -> str:
    if char is None:
        return fallback
    return char.mm_username or fallback or char.name


def _fmt_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


async def _load_artifacts_by_team(db: Database) -> dict[str, list[dict[str, Any]]]:
    """Read team artifacts directly from SQLite so org_graph works before/with Slice C."""
    by_team: dict[str, list[dict[str, Any]]] = {}
    async with db.conn.execute(
        """
        SELECT id, team_id, path, content_type, size_bytes, revision, description,
               uploaded_by_character_id, uploaded_by_callsign, updated_at
        FROM artifacts
        ORDER BY path ASC
        """
    ) as cur:
        rows = await cur.fetchall()
    for row in rows:
        by_team.setdefault(row["team_id"], []).append(
            {
                "id": row["id"],
                "team_id": row["team_id"],
                "path": row["path"],
                "content_type": row["content_type"],
                "size_bytes": row["size_bytes"],
                "revision": row["revision"],
                "description": row["description"],
                "uploaded_by_character_id": row["uploaded_by_character_id"],
                "uploaded_by_callsign": row["uploaded_by_callsign"],
                "updated_at": row["updated_at"],
            }
        )
    return by_team


async def _load_channel_labels(db: Database) -> dict[str, str]:
    labels: dict[str, str] = {}
    async with db.conn.execute(
        "SELECT mm_channel_id, name, display_name, channel_type FROM channels"
    ) as cur:
        for row in await cur.fetchall():
            if row["channel_type"] in ("D", "G"):
                labels[row["mm_channel_id"]] = row["display_name"] or "DM"
            else:
                labels[row["mm_channel_id"]] = f"#{row['name'] or row['mm_channel_id']}"
    return labels


async def _load_recent_dms(
    db: Database, store: MessageStore, *, limit_strands: int = 30, limit_messages: int = 12
) -> list[dict[str, Any]]:
    """Mirrored Mattermost DM/GM conversations (including bot-to-bot DMs hidden from MM admin UI)."""
    async with db.conn.execute(
        """
        SELECT s.strand_id, s.mm_channel_id, s.strand_type, s.title, s.last_activity_at,
               c.display_name, c.members_json
        FROM strands s
        JOIN channels c ON c.mm_channel_id = s.mm_channel_id
        WHERE s.strand_type IN ('dm', 'gm')
        ORDER BY s.last_activity_at DESC
        LIMIT ?
        """,
        (limit_strands,),
    ) as cur:
        strand_rows = await cur.fetchall()

    dms: list[dict[str, Any]] = []
    for row in strand_rows:
        msgs = await store.strand_messages(row["strand_id"], limit=limit_messages)
        if not msgs:
            continue
        participants: list[str] = []
        seen_p: set[str] = set()
        bot_flags: dict[str, bool] = {}
        for m in msgs:
            uname = m.username or m.display_name or m.user_id
            if uname and uname not in seen_p:
                seen_p.add(uname)
                participants.append(uname)
            if uname:
                bot_flags[uname] = m.is_bot
        bot_to_bot = bool(bot_flags) and all(bot_flags.values())
        dms.append(
            {
                "strand_id": row["strand_id"],
                "channel_id": row["mm_channel_id"],
                "strand_type": row["strand_type"],
                "title": row["title"] or row["display_name"] or "Direct message",
                "participants": participants,
                "bot_to_bot": bot_to_bot,
                "last_activity_at": row["last_activity_at"],
                "messages": [
                    {
                        "seq": m.seq,
                        "username": m.username,
                        "display_name": m.display_name,
                        "is_bot": m.is_bot,
                        "content": m.content,
                        "create_at_ms": m.create_at_ms,
                    }
                    for m in msgs
                ],
            }
        )
    return dms


async def descendant_team_ids(
    db: Database,
    character_id: str,
    *,
    include_own: bool = True,
    include_dissolved: bool = False,
) -> set[str]:
    """Return every team ID in a character's org subtree (own team + descendant teams).

    Used by both `inspect_org` and `team_artifacts` cross-team authorization so the
    two subsystems always agree on who manages whom.
    """
    all_teams = await db.list_teams()
    teams_by_id = {
        t.id: t for t in all_teams if include_dissolved or t.status != "dissolved"
    }
    assignments = await db.list_active_assignments()
    pending = [tm for tm in await db.list_temp_machines() if tm.status == "pending"]

    seen_chars: set[str] = {character_id}
    managed_teams: set[str] = set()

    if include_own:
        for asg in assignments:
            if asg.character_id == character_id and asg.team_id in teams_by_id:
                managed_teams.add(asg.team_id)

    changed = True
    while changed:
        changed = False
        for t in teams_by_id.values():
            if t.created_by_character_id in seen_chars and t.id not in managed_teams:
                managed_teams.add(t.id)
                changed = True
        for asg in assignments:
            team = teams_by_id.get(asg.team_id)
            in_managed_subteam = bool(team and team.created_by_character_id in seen_chars)
            reports_here = asg.reports_to_character_id in seen_chars
            if in_managed_subteam or reports_here:
                if asg.character_id not in seen_chars:
                    seen_chars.add(asg.character_id)
                    changed = True
                if asg.team_id in teams_by_id and asg.team_id not in managed_teams:
                    managed_teams.add(asg.team_id)
                    changed = True
        for tm in pending:
            team = teams_by_id.get(tm.team_id)
            in_managed_subteam = bool(team and team.created_by_character_id in seen_chars)
            reports_here = tm.reports_to_character_id in seen_chars
            if in_managed_subteam or reports_here:
                if tm.character_id not in seen_chars:
                    seen_chars.add(tm.character_id)
                    changed = True
                if tm.team_id in teams_by_id and tm.team_id not in managed_teams:
                    managed_teams.add(tm.team_id)
                    changed = True

    return managed_teams


async def build_org_snapshot(
    db: Database,
    store: MessageStore,
    is_connected: Callable[[str], bool],
    *,
    include_dissolved_with_artifacts: bool = True,
) -> dict[str, Any]:
    """Build the unified Org Graph snapshot for `/api/org`, `/org`, and `inspect_org`."""
    all_teams = await db.list_teams()
    all_chars = {c.id: c for c in await db.list_characters(status=None)}
    all_machines = {m.id: m for m in await db.list_machines()}
    assignments = await db.list_active_assignments()
    pending = [tm for tm in await db.list_temp_machines() if tm.status == "pending"]
    artifacts_by_team = await _load_artifacts_by_team(db)
    channel_labels = await _load_channel_labels(db)

    asgs_by_team: dict[str, list[TeamAssignment]] = {}
    asg_by_char: dict[str, TeamAssignment] = {}
    for asg in assignments:
        asgs_by_team.setdefault(asg.team_id, []).append(asg)
        asg_by_char[asg.character_id] = asg

    pending_by_team: dict[str, list[TempMachine]] = {}
    for tm in pending:
        pending_by_team.setdefault(tm.team_id, []).append(tm)

    # Map character_id -> teams created by that character (non-dissolved, non-solo)
    sub_teams_by_creator: dict[str, list[str]] = {}
    visible_teams: list[Team] = []
    for t in all_teams:
        has_arts = bool(artifacts_by_team.get(t.id))
        if t.status == "dissolved" and not (include_dissolved_with_artifacts and has_arts):
            continue
        visible_teams.append(t)
        if t.created_by_character_id and t.status != "dissolved" and not t.config.solo:
            sub_teams_by_creator.setdefault(t.created_by_character_id, []).append(t.id)

    teams_by_id: dict[str, dict[str, Any]] = {}
    for t in visible_teams:
        slug = team_slug(t)
        creator = all_chars.get(t.created_by_character_id or "")
        team_artifacts = []
        for art in artifacts_by_team.get(t.id, []):
            canon = f"/{slug}/{art['path']}"
            team_artifacts.append(
                {
                    **art,
                    "canonical_path": canon,
                    "url": f"/artifacts{canon}",
                    "size_human": _fmt_size(art["size_bytes"]),
                }
            )

        member_nodes: list[dict[str, Any]] = []
        for m in asgs_by_team.get(t.id, []):
            char = all_chars.get(m.character_id)
            mach = all_machines.get(m.machine_id)
            boss_id = m.reports_to_character_id or (
                t.created_by_character_id if t.created_by_character_id != m.character_id else None
            )
            boss = all_chars.get(boss_id or "")
            rc_label = channel_labels.get(m.report_channel_id, "")
            if not rc_label and m.report_channel_id:
                rc_team = next((x for x in all_teams if x.mm_channel_id == m.report_channel_id), None)
                if rc_team:
                    rc_label = _team_label(rc_team)
            live_state = m.agent_state if is_connected(m.machine_id) else "offline"
            member_nodes.append(
                {
                    "assignment_id": m.id,
                    "character_id": m.character_id,
                    "name": m.character_name,
                    "handle": m.mm_username or m.callsign,
                    "callsign": m.callsign,
                    "role_title": m.character_role,
                    "roles": list(char.roles) if char else [],
                    "is_clone": m.is_clone,
                    "machine_id": m.machine_id,
                    "machine_label": m.machine_label or m.machine_hostname,
                    "machine_lifecycle": mach.lifecycle if mach else "persistent",
                    "agent_state": live_state,
                    "local_note": m.local_note,
                    "reports_to_character_id": boss_id,
                    "reports_to_handle": _char_handle(boss) if boss else "",
                    "reports_to_name": boss.name if boss else "",
                    "report_channel_id": m.report_channel_id,
                    "report_channel": rc_label,
                    "sub_team_ids": list(sub_teams_by_creator.get(m.character_id, [])),
                }
            )

        pending_nodes: list[dict[str, Any]] = []
        for tm in pending_by_team.get(t.id, []):
            boss_id = tm.reports_to_character_id or t.created_by_character_id
            boss = all_chars.get(boss_id or "")
            rc_label = channel_labels.get(tm.report_channel_id, "")
            pending_nodes.append(
                {
                    "temp_id": tm.id,
                    "hostname": tm.hostname,
                    "vmid": tm.vmid,
                    "character_id": tm.character_id,
                    "character_name": tm.character_name,
                    "status": tm.status,
                    "reports_to_character_id": boss_id,
                    "reports_to_handle": _char_handle(boss) if boss else "",
                    "report_channel": rc_label,
                    "note": tm.note,
                }
            )

        teams_by_id[t.id] = {
            "id": t.id,
            "name": t.name,
            "slug": slug,
            "channel": _team_label(t),
            "mm_channel_id": t.mm_channel_id,
            "mm_channel_name": t.mm_channel_name,
            "goal": t.goal,
            "status": t.status,
            "solo": t.config.solo,
            "created_by_character_id": t.created_by_character_id,
            "created_by_handle": _char_handle(creator) if creator else "",
            "created_by_name": creator.name if creator else "",
            "members": member_nodes,
            "pending_spawns": pending_nodes,
            "artifacts": team_artifacts,
        }

    # Build nested tree roots: teams whose creator is not an active member of another visible team
    active_member_char_ids = set(asg_by_char.keys())
    child_team_ids: set[str] = set()
    for tid, node in teams_by_id.items():
        creator_id = node["created_by_character_id"]
        if creator_id and creator_id in active_member_char_ids:
            parent_asg = asg_by_char[creator_id]
            if parent_asg.team_id != tid and parent_asg.team_id in teams_by_id:
                child_team_ids.add(tid)

    def _expand_team(tid: str, seen: set[str]) -> dict[str, Any]:
        node = dict(teams_by_id[tid])
        seen_next = seen | {tid}
        expanded_members = []
        for m in node["members"]:
            m_copy = dict(m)
            m_copy["sub_teams"] = [
                _expand_team(sub_id, seen_next)
                for sub_id in m["sub_team_ids"]
                if sub_id in teams_by_id and sub_id not in seen_next
            ]
            expanded_members.append(m_copy)
        node["members"] = expanded_members
        return node

    roots = [
        _expand_team(tid, set())
        for tid in teams_by_id
        if tid not in child_team_ids
    ]

    dms = await _load_recent_dms(db, store)
    total_artifacts = sum(len(t["artifacts"]) for t in teams_by_id.values())

    return {
        "roots": roots,
        "teams": list(teams_by_id.values()),
        "dms": dms,
        "summary": {
            "active_teams": sum(1 for t in teams_by_id.values() if t["status"] == "active"),
            "active_members": len(assignments),
            "pending_spawns": len(pending),
            "total_artifacts": total_artifacts,
            "dm_threads": len(dms),
            "bot_to_bot_dms": sum(1 for d in dms if d["bot_to_bot"]),
        },
    }


async def format_org_text(
    db: Database,
    store: MessageStore,
    is_connected: Callable[[str], bool],
    char: Character,
    asg: TeamAssignment,
    *,
    team_channel: str = "",
) -> str:
    """Render a manager's own team + descendant org tree for the `inspect_org` tool."""
    allowed_ids = await descendant_team_ids(db, char.id, include_own=True, include_dissolved=False)
    snapshot = await build_org_snapshot(
        db, store, is_connected, include_dissolved_with_artifacts=False
    )
    teams_by_id = {t["id"]: t for t in snapshot["teams"] if t["id"] in allowed_ids}
    if not teams_by_id:
        return "You manage no teams yet."

    def _render_team(tid: str, indent: int, visited: set[str]) -> list[str]:
        if tid in visited or tid not in teams_by_id:
            return []
        visited.add(tid)
        t = teams_by_id[tid]
        pad = "  " * indent
        own_tag = " (your team)" if tid == asg.team_id else ""
        creator_part = f", created by @{t['created_by_handle']}" if t["created_by_handle"] else ""
        goal_part = f" — Goal: {t['goal'][:140]}" if t["goal"] else ""
        lines = [f"{pad}- {t['channel']} [{t['status']}{creator_part}]{own_tag}{goal_part}"]
        if t["members"]:
            for m in t["members"]:
                you = " [YOU]" if m["assignment_id"] == asg.id else ""
                coord = " [COORDINATOR]" if "swarm_manage" in m["roles"] else ""
                report_bits = []
                if m["reports_to_handle"]:
                    via = f" via {m['report_channel']}" if m["report_channel"] else ""
                    report_bits.append(f"reports to @{m['reports_to_handle']}{via}")
                extra = f"; {', '.join(report_bits)}" if report_bits else ""
                lines.append(
                    f"{pad}  * @{m['handle']}{you}{coord}: {m['name']} on {m['machine_label']} "
                    f"[{m['agent_state']}{extra}]"
                )
                for sub_id in m["sub_team_ids"]:
                    if sub_id in teams_by_id and sub_id not in visited:
                        lines.extend(_render_team(sub_id, indent + 2, visited))
        else:
            lines.append(f"{pad}  * (no active members)")
        for p in t["pending_spawns"]:
            via = f" via {p['report_channel']}" if p["report_channel"] else ""
            boss = f", reports to @{p['reports_to_handle']}{via}" if p["reports_to_handle"] else ""
            lines.append(
                f"{pad}  * {p['character_name']}: waiting for temporary machine {p['hostname']} ({p['status']}{boss})"
            )
        if t["artifacts"]:
            art_list = ", ".join(
                f"{a['canonical_path']} ({a['size_human']}, rev {a['revision']})"
                for a in t["artifacts"][:20]
            )
            more = f" (+{len(t['artifacts']) - 20} more)" if len(t["artifacts"]) > 20 else ""
            lines.append(f"{pad}  Files: {art_list}{more}")
        return lines

    wanted = team_channel.strip().lstrip("#").lower()
    if wanted:
        matches = [
            t
            for t in teams_by_id.values()
            if wanted in (t["slug"], t["mm_channel_name"].lower(), t["name"].lower())
        ]
        if len(matches) != 1:
            known = ", ".join(t["channel"] for t in teams_by_id.values())
            raise ValueError(f"you don't manage '{wanted}'. Teams in your org: {known}")
        return "\n".join(_render_team(matches[0]["id"], 0, set()))

    # Render own team (if not solo) and all top-level teams created by this character
    lines: list[str] = []
    visited: set[str] = set()
    own = teams_by_id.get(asg.team_id)
    if own and not own["solo"]:
        lines.extend(_render_team(own["id"], 0, visited))
    direct_created = [
        t["id"]
        for t in teams_by_id.values()
        if t["created_by_character_id"] == char.id and t["id"] not in visited
    ]
    for tid in direct_created:
        lines.extend(_render_team(tid, 0, visited))
    # Any remaining reachable teams (e.g. via direct reports in another team)
    for tid in list(teams_by_id.keys()):
        if tid not in visited and not teams_by_id[tid]["solo"]:
            lines.extend(_render_team(tid, 0, visited))
    return "\n".join(lines) or "You manage no teams yet."
