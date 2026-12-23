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


def test_context_manager_actual_token_tracking_mid_turn_and_memory_origin():
    bundle = _sample_bundle()
    bundle["memories"]["agent"] = [
        {
            "key": "local_fact",
            "value": "recorded here",
            "updated_by_machine_id": "mach_1",
            "updated_by_machine_label": "Debug VM 01",
        },
        {
            "key": "remote_fact",
            "value": "recorded elsewhere",
            "updated_by_machine_id": "mach_other",
            "updated_by_machine_label": "oracle",
        },
    ]
    ctx = ContextManager()
    ctx.start_epoch(bundle, cwd="/tmp")

    sys_prompt = ctx.messages[0]["content"]
    assert "- local_fact: recorded here" in sys_prompt
    assert "- remote_fact [recorded on oracle]: recorded elsewhere" in sys_prompt

    # Actual upstream prompt tokens override heuristic and add deltas cleanly
    ctx.record_usage(5000)
    assert ctx.estimate_tokens() == 5000
    ctx.append_assistant(
        "",
        [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}],
    )
    ctx.append_tool_result("c1", "bash", "Exit code: 0\nok")
    assert ctx.estimate_tokens() > 5000

    # Mid-turn chat attaches onto last tool result without breaking tool role
    mid = ctx.format_mid_turn_update(
        [
            {"team_seq": 1, "sender_type": "operator", "sender_name": "operator", "content": "already seen"},
            {"team_seq": 2, "sender_type": "agent", "sender_name": "engineer-1", "content": "Port 8080 open now"},
        ]
    )
    assert "already seen" not in mid
    assert "Port 8080 open now" in mid
    assert ctx.last_chat_seq == 2
    assert ctx.append_to_last_tool_result(mid) is True
    assert ctx.messages[-1]["role"] == "tool"
    assert '<swarm_update reason="mid_turn"' in ctx.messages[-1]["content"]


def test_spoke_run_turn_mid_turn_chat_and_final_step_notice(tmp_path):
    from swarm_harness.spoke.swarm_spoke import SpokeDaemon

    daemon = SpokeDaemon(
        hub_url="http://127.0.0.1:8780",
        machine_id="mach_1",
        machine_token="tok_1",
        workdir=str(tmp_path),
    )
    bundle = _sample_bundle()
    bundle["runtime_config"]["max_steps_per_turn"] = 2
    bundle["runtime_config"]["context_window"] = 32768
    daemon._on_hub_frame({"type": "assign", "bundle": bundle})

    captured_requests: list[dict] = []

    def fake_request_json(method, path, body=None, **_kwargs):
        if path == "/v1/chat/completions":
            step = len(captured_requests) + 1
            captured_requests.append(copy.deepcopy(body))
            if step == 1:
                # Simulate a teammate message arriving mid-turn while step 1 tool runs
                daemon._on_hub_frame(
                    {
                        "type": "wake",
                        "assignment_id": "asg_1",
                        "reason": "mention",
                        "priority": "high",
                        "messages": [
                            {
                                "team_seq": 2,
                                "sender_type": "agent",
                                "sender_name": "engineer-1",
                                "content": "@debugger-1 check port 443 instead",
                            }
                        ],
                    }
                )
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "bash",
                                            "arguments": '{"command": "echo step1"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "x_swarm_meta": {"prompt_tokens": 1200},
                }
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "end_turn",
                                        "arguments": '{"status": "idle"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "x_swarm_meta": {"prompt_tokens": 1400},
            }
        return {}

    daemon.http.request_json = fake_request_json  # type: ignore[method-assign]
    daemon._run_turn(reason="team_start", priority="normal")

    assert len(captured_requests) == 2
    step2_last_msg = captured_requests[1]["messages"][-1]
    assert step2_last_msg["role"] == "tool"
    assert "check port 443 instead" in step2_last_msg["content"]
    assert "final step in this turn" in step2_last_msg["content"]
    assert daemon.ctx.last_chat_seq == 2
    # Subsequent wake with no new seq should be skipped cleanly (no redundant LLM call)
    daemon._run_turn(reason="mention", priority="high")
    assert len(captured_requests) == 2
