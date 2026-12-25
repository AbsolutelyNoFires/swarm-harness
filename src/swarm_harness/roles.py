"""Built-in Role Registry: Roles own Tools, and Tools own editable Instructions."""

from __future__ import annotations

from typing import Any

from swarm_harness.config import HubConfig

ROLE_ORDER: tuple[str, ...] = ("base_agent", "team_artifacts", "swarm_manage")

BUILTIN_ROLES: dict[str, dict[str, Any]] = {
    "base_agent": {
        "id": "base_agent",
        "display_name": "Machine Operator",
        "description": "Always active on every machine-bound Spoke: shell execution, durable memories, chat, and turn control.",
        "is_builtin": True,
        "applies_to_all": True,
        "tools": ["bash", "memory", "send_chat", "end_turn"],
        "instructions": "\n".join(
            [
                "- You run as `root` on your assigned machine and own its local files, services, and packages (install packages like `cron`, `nodejs`, `python3-pip`, etc. as needed).",
                "- Chat & `@mention` etiquette: only `@mention` someone when you need them to take action. Do not reply to pure acknowledgments or thank-yous — call `end_turn` instead.",
                "- For large files or long chat posts, write or send in manageable chunks rather than one giant tool call so you do not hit output token limits.",
                "- Scheduling: `end_turn(wake_after_seconds=...)` holds a single wake timer. For recurring schedules on persistent machines, install `cron` or a `systemd` timer that runs `python3 /opt/swarm-spoke/swarm_spoke.py --wake \"Your reminder\"` so the Hub wakes you on schedule.",
            ]
        ),
        "tool_instructions": {
            "bash": (
                "Execute a real bash command on this machine (/bin/bash -lc). You run as root and "
                "can install packages, edit files, and configure services or cron. Returns exit code, "
                "stdout, and stderr."
            ),
            "memory": (
                "Read, write, or delete persistent key-value memories stored on the Hub "
                "(survives VM teardown). scope='agent' is portable character memory "
                "(follows you to your next machine; prefix keys with the hostname if "
                "machine-specific); scope='team' is shared across the current team."
            ),
            "send_chat": (
                "Post a message as yourself. Without `channel` it goes to your team's channel. "
                "Use @name only when you need someone specific to act or wake up."
            ),
            "end_turn": (
                "Finish your current turn and release the GPU for teammates. "
                "Use status='done' if your assigned work is complete (only @mentions or "
                "operator messages will wake you), 'waiting' while awaiting underlings/timers, "
                "'idle' to remain responsive to team chat, or set wake_after_seconds (5 to 86400s) "
                "for a one-shot follow-up wake."
            ),
        },
    },
    "team_artifacts": {
        "id": "team_artifacts",
        "display_name": "Team Artifacts",
        "description": "Access the Hub's canonical team file store (/<team-slug>/<path>) with zero-token disk streaming.",
        "is_builtin": True,
        "applies_to_all": False,
        "tools": ["artifact_list", "artifact_put", "artifact_get", "artifact_delete"],
        "instructions": "\n".join(
            [
                "- Store deliverables, scripts, HTML apps, and reports in the Hub team file store (`/<team-slug>/<path>`) instead of pasting large blobs into chat.",
                "- Always prefer `file_path` on `artifact_put` and `artifact_get` so files stream straight between local disk and the Hub using zero LLM context tokens.",
                "- After saving a deliverable, pass its canonical path (e.g. `/bug-fixing-team/app.py`) in chat or to your boss so teammates, managers, or the operator can fetch or preview it directly.",
                "- If you also hold `swarm_manage`, you can list and pull artifacts from any descendant team in your org subtree via `/<sub-team-slug>/<path>`.",
            ]
        ),
        "tool_instructions": {
            "artifact_list": (
                "List files in your team's file store (or in a descendant team you manage via '/<team-slug>'). "
                "Returns canonical paths, sizes, revisions, and preview URLs."
            ),
            "artifact_put": (
                "Save or overwrite a file in the team file store (/<team-slug>/<path>). "
                "Prefer file_path to upload directly from local disk using zero LLM tokens; "
                "use content only for short inline text."
            ),
            "artifact_get": (
                "Fetch a file from your team store or from a managed sub-team (/<sub-team-slug>/<path>). "
                "Pass file_path to save directly to local disk (zero LLM tokens), or omit file_path to "
                "read short UTF-8 text inline (up to 16,000 chars)."
            ),
            "artifact_delete": "Delete a file from your team's file store (or a managed sub-team).",
        },
    },
    "swarm_manage": {
        "id": "swarm_manage",
        "display_name": "Swarm Manager",
        "description": "Create teams, walk the org graph, staff persistent or temporary machines, and release members.",
        "is_builtin": True,
        "applies_to_all": False,
        "tools": [
            "create_team_channel",
            "inspect_org",
            "list_phonebook",
            "list_machines",
            "assign_card",
            "spawn_member",
            "part_ways",
        ],
        "instructions": "\n".join(
            [
                "- Delegation-first rule: break substantial work into focused teams led by a team boss or specialists rather than doing the work solo on your own machine (`[yours]`). Never try to assign teammates to `[yours]`.",
                "- Keep your own context clean: `create_team_channel(name, goal)` defaults to `join_channel=False` so you stay out of sub-team worker chatter. Monitor your entire org subtree (teams, nested sub-teams, member states, pending spawns, and team files) using `inspect_org()`.",
                "- For transparent boss-underling reporting, optionally create a standing coordination channel (e.g. `#xo-direct-reports` with `join_channel=True`) and pass `report_channel` when staffing team leads; otherwise underlings check in by DM.",
                "- After staffing a team, call `end_turn(status='waiting')` so the GPU is free for them to work. Do not poll or redo their assigned job yourself while waiting.",
                "- Temporary machines and every local file on them are destroyed immediately on `part_ways`. Always verify deliverables are saved in the team file store (or pulled via `artifact_get`) before parting ways.",
            ]
        ),
        "tool_instructions": {
            "create_team_channel": (
                "Start a team with its own new Mattermost channel (the human administrator is added "
                "automatically). By default you stay OUT of sub-team chatter (join_channel=false) "
                "and monitor teams via inspect_org plus direct reports or a coordination channel."
            ),
            "inspect_org": (
                "Walk your org graph: inspect your teams, nested sub-teams created by your underlings, "
                "each member's live state and reporting line, pending machines, and team artifact paths."
            ),
            "list_phonebook": "List the character cards you can assign or clone.",
            "list_machines": "List machines, and which are free.",
            "assign_card": (
                "Put a character on a free machine as a team member reporting to you. "
                "It starts work right away."
            ),
            "spawn_member": (
                "Add a clone of a card on a new temporary machine reporting to you. Use it when no "
                "suitable machine is free. It takes a few minutes and starts work by itself; end your "
                "turn meanwhile. The machine and all files on it are destroyed when you part ways."
            ),
            "part_ways": (
                "Release a direct team member once its work is finished and deliverables are secured, "
                "freeing its machine. A clone is archived for good, and you inherit any open sub-teams "
                "or direct reports it leaves behind."
            ),
        },
    },
}


def dynamic_facts_for_role(role_id: str, cfg: HubConfig) -> list[str]:
    """Read-only Hub facts appended dynamically at prompt build time and previewed on /roles."""
    if role_id == "swarm_manage":
        if cfg.can_spawn:
            return [
                f"Temporary machine spawning is ENABLED: use `spawn_member` for fresh containers "
                f"(up to {cfg.max_temp_machines} active at once; destroyed on `part_ways`), or "
                "`assign_card` for `[FREE]` persistent machines."
            ]
        return [
            "Temporary machine spawning is currently DISABLED in Hub Config; staff teams with "
            "`assign_card` onto `[FREE]` persistent machines from `list_machines`."
        ]
    return []
