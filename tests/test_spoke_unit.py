"""Unit tests for the zero-dependency Python Spoke harness (swarm_spoke.py)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

from swarm_harness.spoke.swarm_spoke import ContextManager, LocalShellRunner

SPOKE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "swarm_harness" / "spoke" / "swarm_spoke.py"
)


def _sample_bundle() -> dict:
    return {
        "assignment": {
            "id": "asg_1",
            "team_id": "team_1",
            "callsign": "debugger-1",
            "local_note": "Check memory leaks",
            "last_chat_seq": 0,
        },
        "team": {
            "id": "team_1",
            "name": "ISSUE-1234",
            "goal": "Reproduce and fix crash",
            "mode": "mission",
            "status": "active",
        },
        "personality": {
            "id": "per_1",
            "name": "Systems Debugger",
            "role_title": "Root-Cause Engineer",
            "system_prompt": "You debug Linux processes methodically.",
            "skills": [{"name": "Triage", "content": "Check dmesg and logs."}],
        },
        "machine": {
            "id": "mach_1",
            "hostname": "vm-debug-01",
            "label": "Debug VM 01",
            "description": ".NET 8 sandbox VM",
            "os_info": "Linux 6.8",
            "arch": "x86_64",
        },
        "topology": [
            {
                "callsign": "debugger-1",
                "personality_name": "Systems Debugger",
                "personality_role": "Root-Cause Engineer",
                "machine_hostname": "vm-debug-01",
                "machine_label": "Debug VM 01",
                "machine_description": ".NET 8 sandbox VM",
                "is_self": True,
            },
            {
                "callsign": "engineer-1",
                "personality_name": "Software Engineer",
                "personality_role": "Patch Author",
                "machine_hostname": "vm-debug-02",
                "machine_label": "Debug VM 02",
                "machine_description": "Build VM",
                "is_self": False,
            },
        ],
        "memories": {
            "agent": [{"key": "repo_dir", "value": "/opt/app"}],
            "team": [{"key": "issue_id", "value": "ISSUE-1234"}],
        },
        "chat_history": [
            {
                "team_seq": 1,
                "sender_type": "operator",
                "sender_name": "operator",
                "content": "Start reproducing ISSUE-1234.",
            }
        ],
        "runtime_config": {
            "llm_tool_mode": "auto",
            "context_window": 4096,
            "compaction_threshold": 0.75,
        },
    }


def test_spoke_zero_third_party_dependencies():
    """Verify swarm_spoke.py imports cleanly using ONLY Python stdlib (-S disables site-packages)."""
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            f"import importlib.util; spec = importlib.util.spec_from_file_location('spoke', {str(SPOKE_PATH)!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); print('STDLIB_OK')",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "STDLIB_OK" in proc.stdout


def test_context_manager_prefix_stability_and_compaction():
    ctx = ContextManager()
    bundle = _sample_bundle()
    ctx.start_epoch(bundle, cwd="/tmp")

    assert ctx.epoch == 1
    assert ctx.last_chat_seq == 1
    assert len(ctx.messages) == 2
    assert ctx.messages[0]["role"] == "system"
    assert "Systems Debugger" in ctx.messages[0]["content"]
    assert "/opt/app" in ctx.messages[0]["content"]
    assert "@engineer-1" in ctx.messages[0]["content"]

    # Snapshot exact prefix before step 1, step 2, and Turn 2 delta
    prefix_turn1 = copy.deepcopy(ctx.messages)

    ctx.append_assistant("", [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}])
    ctx.append_tool_result("c1", "bash", "Exit code: 0\nfile.txt")
    ctx.record_action_summary("bash `ls` -> exit 0")

    # Byte-for-byte prefix MUST remain untouched across tool steps (KV-cache hit!)
    assert ctx.messages[:2] == prefix_turn1

    prefix_after_turn1 = copy.deepcopy(ctx.messages)
    appended = ctx.append_swarm_update(
        [
            {"team_seq": 1, "sender_type": "operator", "sender_name": "operator", "content": "old dup"},
            {"team_seq": 2, "sender_type": "agent", "sender_name": "engineer-1", "content": "@debugger-1 did it crash?"},
        ],
        reason="mention",
    )
    assert appended is True
    assert ctx.last_chat_seq == 2
    # Byte-for-byte prefix MUST remain untouched across Turn 1 -> Turn 2!
    assert ctx.messages[:4] == prefix_after_turn1
    assert "old dup" not in ctx.messages[-1]["content"]
    assert "did it crash?" in ctx.messages[-1]["content"]

    # Trigger Epoch compaction when token estimate crosses threshold
    ctx.append_tool_result("c_big", "bash", "X" * 16000)
    assert ctx.needs_compaction(context_window=4096, threshold=0.75) is True

    digest = ctx.build_compaction_digest()
    ctx.start_epoch(bundle, cwd="/tmp", prior_digest=digest)
    assert ctx.epoch == 2
    assert len(ctx.messages) == 2
    assert "previous_epoch_digest" in ctx.messages[1]["content"]
    assert "bash `ls`" in ctx.messages[1]["content"]


def test_local_shell_runner_execution_cwd_timeout_and_truncation(tmp_path):
    runner = LocalShellRunner(initial_cwd=str(tmp_path), max_inline_chars=300)

    res = runner.run("echo hello_swarm && pwd")
    assert res["exit_code"] == 0
    assert "hello_swarm" in res["stdout"]
    assert str(tmp_path) in res["stdout"]

    # Switch workdir persistently
    sub = tmp_path / "subdir"
    sub.mkdir()
    res2 = runner.run("pwd", workdir=str(sub))
    assert res2["exit_code"] == 0
    assert runner.cwd == str(sub)

    # Timeout cleans up process cleanly
    res_to = runner.run("sleep 10", timeout_seconds=1)
    assert res_to["timed_out"] is True
    assert res_to["exit_code"] == 124

    # Huge output gets head+tail truncated inline
    res_big = runner.run("python3 -c 'print(\"A\"*200 + \"B\"*500 + \"C\"*200)'")
    assert "[truncated" in res_big["inline_text"]
    assert "AAA" in res_big["inline_text"]
    assert "CCC" in res_big["inline_text"]
