"""Unit tests for the zero-dependency Python Spoke harness (swarm_spoke.py)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from swarm_harness.spoke.swarm_spoke import ContextManager, LocalShellRunner, SpokeDaemon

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
        "character": {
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
                "character_name": "Systems Debugger",
                "character_role": "Root-Cause Engineer",
                "machine_hostname": "vm-debug-01",
                "machine_label": "Debug VM 01",
                "machine_description": ".NET 8 sandbox VM",
                "is_self": True,
            },
            {
                "callsign": "engineer-1",
                "character_name": "Software Engineer",
                "character_role": "Patch Author",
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
        "history": [
            {"channel": "team chat", "lines": ["@operator (human): Start reproducing ISSUE-1234."]}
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
    assert len(ctx.messages) == 2
    assert "Start reproducing ISSUE-1234." in ctx.messages[1]["content"]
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
    ctx.append_update(
        [{"channel": "#proj", "reply_to": "", "lines": ["@engineer-1: @debugger-1 did it crash?"]}],
        reason="mention",
    )
    # Byte-for-byte prefix MUST remain untouched across Turn 1 -> Turn 2!
    assert ctx.messages[:4] == prefix_after_turn1
    assert ctx.messages[-1]["role"] == "user"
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
    ctx.append_update(
        [{"channel": "DM with Dave", "reply_to": "@dave", "skipped": 3, "lines": ["@dave (human): hi"]}]
    )
    assert ctx.messages[-1]["role"] == "tool"
    assert (
        '<swarm_update channel="DM with Dave" reply_with_channel="@dave">\n'
        "[3 other unread messages here are not shown]\n@dave (human): hi\n</swarm_update>"
    ) in ctx.messages[-1]["content"]


class _FakeHub:
    """Plays the Hub's side of a SpokeDaemon's HTTP calls."""

    def __init__(self, tmp_path, **runtime) -> None:
        self.daemon = SpokeDaemon(
            hub_url="http://127.0.0.1:8780",
            machine_id="mach_1",
            machine_token="tok_1",
            workdir=str(tmp_path),
        )
        self.daemon.http.request_json = self.handle  # type: ignore[method-assign]
        self.bundle = _sample_bundle()
        self.bundle["runtime_config"].update({"context_window": 32768, **runtime})
        self.daemon._on_hub_frame({"type": "assign", "bundle": self.bundle})
        self.steps: list = []  # replies to "may I run?", then "go" with nothing new
        self.replies: list = []  # assistant messages, or exceptions
        self.prompts: list[list[dict]] = []
        self.acks: list = []
        self.chats: list[dict] = []

    def handle(self, method, path, body=None, **_):
        if path.endswith("/step"):
            self.acks.append(body["ack"])
            return self.steps.pop(0) if self.steps else {"status": "go", "inbox": {}}
        if path.endswith("/release"):
            self.acks.append(body["ack"])
        elif path == "/v1/chat/completions":
            self.prompts.append(copy.deepcopy(body["messages"]))
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            reply = dict(reply)
            finish_reason = reply.pop("finish_reason", "stop")
            return {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "", **reply},
                        "finish_reason": finish_reason,
                    }
                ]
            }
        elif path == "/api/spoke/bundle":
            return self.bundle
        elif path == "/api/spoke/chat":
            self.chats.append(body)
            return {"ok": True, "posted_to": body["channel"] or "team chat"}
        return {}

    def turn(self, reason="team_start", priority="normal", note=""):
        self.daemon._run_turn([{"reason": reason, "priority": priority, "note": note}])


def _go(text: str, seq: int, *, reply_to=None, urgent=False, channel="#proj") -> dict:
    return {
        "status": "go",
        "inbox": {
            "blocks": [{"channel": channel, "reply_to": reply_to or "", "lines": [text]}],
            "reply_to": reply_to,
            "urgent": urgent,
            "ack": {"assignment_id": "asg_1", "seen": {"hub": seq}},
        },
    }


def _call(name: str, **args) -> dict:
    fn = {"name": name, "arguments": json.dumps(args)}
    return {"tool_calls": [{"id": f"c_{name}", "type": "function", "function": fn}]}


def test_messages_arriving_mid_turn_and_final_step_notice(tmp_path):
    hub = _FakeHub(tmp_path, max_steps_per_turn=2)
    hub.steps = [_go("first", 1), _go("check port 443 instead", 2)]
    hub.replies = [_call("bash", command="echo step1"), _call("end_turn", status="idle")]
    hub.turn()
    one, two = hub.prompts
    assert "first" in one[-1]["content"]
    assert two[: len(one)] == one  # append-only, so the KV cache stays warm
    assert two[-1]["role"] == "tool" and "check port 443 instead" in two[-1]["content"]
    assert "final step in this turn" in two[-1]["content"]
    # Each batch is confirmed exactly once, only after it is in the context
    assert [a and a["seen"]["hub"] for a in hub.acks] == [None, 1, 2]

    # A chat wake with nothing left to read makes no LLM call; a timer does
    hub.turn("mention", "high")
    assert len(hub.prompts) == 2
    hub.replies = [_call("end_turn")]
    hub.turn("self_timer")
    assert "Wake signal: self_timer" in hub.prompts[2][-1]["content"]
    assert hub.prompts[2][: len(two)] == two


def test_a_long_queue_is_polled_and_stop_ends_the_turn(tmp_path):
    hub = _FakeHub(tmp_path)
    hub.steps = [{"status": "wait"}, {"status": "wait"}, _go("hello", 1)]
    hub.replies = [_call("end_turn")]
    hub.turn()
    assert len(hub.prompts) == 1 and "hello" in hub.prompts[0][-1]["content"]
    hub.steps = [{"status": "stop"}]
    hub.turn()
    assert len(hub.prompts) == 1


def test_a_failed_llm_call_does_not_lose_the_message(tmp_path):
    hub = _FakeHub(tmp_path)
    hub.steps = [_go("please help", 1)]
    hub.replies = [RuntimeError("LLM down"), _call("end_turn")]
    with pytest.raises(RuntimeError):
        hub.turn("direct_message", "high")
    hub.turn("mention", "high")  # nothing unread any more, but this one was never answered
    assert len(hub.prompts) == 2
    assert str(hub.prompts[1]).count("please help") == 1


def test_plain_replies_go_back_to_whoever_asked(tmp_path):
    hub = _FakeHub(tmp_path)
    hub.steps = [
        _go("@dave (human): psst", 1, reply_to="@dave", urgent=True, channel="DM with Dave"),
        _go("@bob: chatter", 2, reply_to=""),
    ]
    hub.replies = [_call("bash", command="true"), {"content": "secret answer"}]
    hub.turn("direct_message", "high")
    assert hub.chats == [{"content": "secret answer", "channel": "@dave"}]


def test_nudge_note_and_no_tool_cap(tmp_path):
    hub = _FakeHub(tmp_path, max_auto_replies_without_tool=1)
    hub.replies = [{"content": "ok"}, {"content": "ok"}]
    hub.turn("operator_nudge", "high", "look at the disk")
    assert "[Operator, via the Hub] look at the disk" in hub.prompts[0][-1]["content"]
    hub.steps = [_go("chatter", 1)]
    hub.turn("new_chat")
    assert len(hub.prompts) == 1  # capped
    hub.turn("mention", "high")
    assert len(hub.prompts) == 2


def test_an_empty_wake_leaves_a_finished_agent_done(tmp_path):
    hub = _FakeHub(tmp_path)
    states: list[str] = []
    hub.daemon._emit_state = lambda _asg, state, _detail="": states.append(state)
    hub.replies = [_call("end_turn", status="done")]
    hub.turn()
    hub.turn("mention", "high")  # already read during the last turn
    assert states[-1] == "done" and len(hub.prompts) == 1


def test_reconnecting_after_the_team_moved_rebuilds_the_prompt(tmp_path):
    hub = _FakeHub(tmp_path)
    hub.replies = [_call("end_turn"), _call("end_turn")]
    hub.turn()
    chat = {"handle": "debugger-ab12", "team_channel": "#proj", "on_mattermost": True}
    hub.bundle = {**hub.bundle, "chat": chat}
    hub.daemon._on_hub_frame({"type": "assign", "bundle": hub.bundle})
    hub.turn("mention", "high")
    assert len(hub.prompts) == 1  # not worth a turn by itself
    hub.turn("self_timer")
    assert "You are @debugger-ab12" in hub.prompts[1][0]["content"]


def test_truncated_tool_call_reports_error_instead_of_running_empty(tmp_path):
    hub = _FakeHub(tmp_path)
    hub.replies = [
        {
            "finish_reason": "length",
            "tool_calls": [
                {
                    "id": "c_trunc",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "echo hi'},
                }
            ],
        },
        _call("end_turn", status="idle"),
    ]
    hub.turn()
    assert len(hub.prompts) == 2
    tool_msg = hub.prompts[1][-1]
    assert tool_msg["role"] == "tool"
    assert "hit max_tokens" in tool_msg["content"]
    assert "did NOT run" in tool_msg["content"]


def test_native_tools_omit_duplicate_json_docs_and_include_role_guidelines():
    bundle = _sample_bundle()
    bundle["role_instructions"] = ["- Use spawn_member for temporary machines."]
    bundle["runtime_config"]["uses_native_tools"] = True
    ctx = ContextManager()
    ctx.start_epoch(bundle, cwd="/tmp")
    sys_prompt = ctx.messages[0]["content"]
    assert "### Role Guidelines" in sys_prompt
    assert "spawn_member" in sys_prompt
    assert "To invoke tools (when not using native function calls)" not in sys_prompt

    bundle["runtime_config"]["uses_native_tools"] = False
    ctx2 = ContextManager()
    ctx2.start_epoch(bundle, cwd="/tmp")
    assert "To invoke tools (when not using native function calls)" in ctx2.messages[0]["content"]


def test_wake_after_seconds_allows_24h_and_persists_in_state_file(tmp_path):
    state = tmp_path / "state.json"
    daemon = SpokeDaemon(
        hub_url="http://127.0.0.1:8780",
        machine_id="mach_1",
        machine_token="tok_1",
        state_file=str(state),
        workdir=str(tmp_path),
    )
    bundle = _sample_bundle()
    daemon._on_hub_frame({"type": "assign", "bundle": bundle})
    try:
        actual = daemon._schedule_self_wake(86400, "asg_1", daemon._assignment_gen)
        assert actual == 86400
        saved = json.loads(state.read_text(encoding="utf-8"))
        assert saved["wake_assignment_id"] == "asg_1"
        assert saved["wake_at"] > 0
    finally:
        daemon._cancel_self_wake(clear_persisted=True)
    saved_after = json.loads(state.read_text(encoding="utf-8"))
    assert "wake_at" not in saved_after


def test_bot_dm_and_scheduled_wake_bypass_no_tool_cap(tmp_path):
    hub = _FakeHub(tmp_path, max_auto_replies_without_tool=1)
    hub.replies = [
        _call("end_turn"),
        _call("end_turn"),
        _call("end_turn"),
    ]
    # First turn with no action tool hits the cap (consecutive = 1)
    hub.steps = [_go("@peer: hi", 1)]
    hub.turn("new_chat")
    assert len(hub.prompts) == 1
    # Regular new_chat is now capped
    hub.steps = [_go("@peer: chatter", 2)]
    hub.turn("new_chat")
    assert len(hub.prompts) == 1
    # Bot-to-bot DM (normal priority, direct_message reason) bypasses the chatter cap
    hub.steps = [_go("@boss: status?", 3, reply_to="@boss", channel="DM with Boss")]
    hub.turn("direct_message", "normal")
    assert len(hub.prompts) == 2
    # Scheduled cron wake bypasses the cap even with no unread chat, and labels note cleanly
    hub.steps = []
    hub.turn("scheduled_wake", "normal", note="Run daily AI digest")
    assert len(hub.prompts) == 3
    last_user = hub.prompts[2][-1]["content"]
    assert "[Scheduled wake] Run daily AI digest" in last_user
    assert "[Operator, via the Hub]" not in last_user


def test_channel_members_rendered_in_block_0():
    bundle = _sample_bundle()
    bundle["chat"] = {
        "handle": "xo-1234",
        "team_channel": "#xo-command",
        "has_team_chat": True,
        "on_mattermost": True,
        "channels": ["#xo-command", "#daily-ai-papers"],
        "channel_members": {
            "#xo-command": ["administrator", "xo-1234"],
            "#daily-ai-papers": ["administrator", "xo-1234"],
        },
    }
    ctx = ContextManager()
    ctx.start_epoch(bundle, cwd="/root")
    sys_prompt = ctx.messages[0]["content"]
    assert "#xo-command` on Mattermost (members: @administrator, @xo-1234)" in sys_prompt
    assert "#daily-ai-papers (members: @administrator, @xo-1234)" in sys_prompt
