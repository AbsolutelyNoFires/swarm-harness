#!/usr/bin/env python3
"""Swarm Harness Spoke — Single-file, zero-dependency Python 3.9+ machine agent harness.

Runs directly on target VMs, containers, or smart-home devices with real shell access.
Connects outbound to the Swarm Hub over WebSocket, drives its own minimal local agentic
loop (bash, memory, send_chat, end_turn), and proxies LLM calls through the Hub so
transcripts, thinking traces, and sequential local-GPU KV-cache scheduling are owned
centrally by the remote operator.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import queue
import random
import re
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

SPOKE_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a real bash command on this machine (/bin/bash -lc). "
                "Returns exit code, stdout, and stderr."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 120, max 600).",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional working directory to switch into before running.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": (
                "Read, write, or delete persistent key-value memories stored on the Hub "
                "(survives VM teardown). scope='agent' is portable character memory "
                "(follows you to your next machine; prefix keys with the hostname if "
                "machine-specific); scope='team' is shared across the current team."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "set", "delete"],
                    },
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "scope": {
                        "type": "string",
                        "enum": ["agent", "team"],
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_chat",
            "description": (
                "Post a message as yourself. Without `channel` it goes to your team's channel. "
                "Use @name to directly alert/wake someone."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Concise, actionable message.",
                    },
                    "channel": {
                        "type": "string",
                        "description": (
                            "Where to post instead: '#channel', '@username' for a direct "
                            "message, or the reply_with_channel value of a <swarm_update>."
                        ),
                    },
                },
                "required": ["message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "end_turn",
            "description": (
                "Finish your current turn and release the GPU for teammates. "
                "Use status='done' if your assigned work is complete (only @mentions or "
                "operator messages will wake you), 'idle' to remain responsive to team chat, "
                "or set wake_after_seconds to schedule a follow-up check."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["idle", "waiting", "done"],
                    },
                    "summary": {"type": "string"},
                    "wake_after_seconds": {
                        "type": "integer",
                        "description": (
                            "Optional seconds until self-wake (5 to 86400, up to 24h; "
                            "persisted on this machine while assigned)."
                        ),
                    },
                },
            },
        },
    },
]

_TOOL_PROMPT_DOCS = """Available tools:
1. bash(command, timeout_seconds=120, workdir=None) — run a real bash command on this machine.
2. memory(action="list"|"set"|"delete", key="", value="", scope="agent"|"team") — manage durable Hub-synced memories.
3. send_chat(message, channel=None) — post to your team's channel, or to "#channel" / "@username" (use @name to mention people).
4. end_turn(status="idle"|"waiting"|"done", summary="", wake_after_seconds=None) — end this turn and release the GPU (wake_after_seconds: 5–86400s, up to 24h).

To invoke tools (when not using native function calls), output a JSON object:
{"tool": "bash", "arguments": {"command": "uname -a"}}
or multiple calls:
{"tool_calls": [{"tool": "send_chat", "arguments": {"message": "Done!"}}, {"tool": "end_turn", "arguments": {"status": "done"}}]}"""



def _spoke_tools_with_overrides(overrides: dict[str, str] | None) -> list[dict[str, Any]]:
    """Apply Hub /roles custom tool instructions onto the base Spoke tool schemas."""
    if not overrides:
        return SPOKE_TOOLS_SCHEMA
    out: list[dict[str, Any]] = []
    for tool in SPOKE_TOOLS_SCHEMA:
        fn = tool["function"]
        custom = overrides.get(fn["name"])
        if custom:
            out.append({**tool, "function": {**fn, "description": str(custom)}})
        else:
            out.append(tool)
    return out


def _base_tool_docs(overrides: dict[str, str] | None) -> str:
    if not overrides:
        return _TOOL_PROMPT_DOCS
    lines = ["Available tools:"]
    for idx, tool in enumerate(_spoke_tools_with_overrides(overrides), 1):
        fn = tool["function"]
        lines.append(f"{idx}. {fn['name']} — {fn.get('description', '')}")
    lines.append(
        '\nTo invoke tools (when not using native function calls), output a JSON object:\n'
        '{"tool": "bash", "arguments": {"command": "uname -a"}}\n'
        'or multiple calls:\n'
        '{"tool_calls": [{"tool": "send_chat", "arguments": {"message": "Done!"}}, {"tool": "end_turn", "arguments": {"status": "done"}}]}'
    )
    return "\n".join(lines)


def _extra_tool_docs(tools: list[dict[str, Any]]) -> str:
    """Describe the Hub's role tools for models that call tools by writing JSON."""
    lines = ["More tools, for your role:"]
    for fn in (t["function"] for t in tools):
        params = fn.get("parameters") or {}
        required = params.get("required") or []
        lines.append(f"- {fn['name']}: {fn.get('description', '')}")
        for name, spec in (params.get("properties") or {}).items():
            need = "required" if name in required else "optional"
            lines.append(f"    {name} ({spec.get('type', 'string')}, {need}): {spec.get('description', '')}")
    return "\n".join(lines)


_THINK_STRIP_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    sys.stderr.write(f"[{ts}] [swarm-spoke] {msg}\n")
    sys.stderr.flush()


def _derive_machine_id(hostname: str) -> str:
    """Derive a stable per-VM machine_id from /etc/machine-id + hostname."""
    parts = [hostname]
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            content = Path(path).read_text(encoding="utf-8").strip()
            if content:
                parts.append(content)
                break
        except OSError:
            pass
    if len(parts) == 1:
        parts.append(str(uuid.getnode()))
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"mach_{digest}"


# ----------------------------------------------------------------------
# Zero-Dependency RFC 6455 WebSocket Client
# ----------------------------------------------------------------------


class WSClosedError(Exception):
    pass


class MiniWSClient:
    """Minimal, thread-safe RFC 6455 WebSocket client using only Python stdlib."""

    _GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, url: str, headers: dict[str, str] | None = None, timeout: float = 15.0) -> None:
        self.url = url
        self.headers = headers or {}
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._buf = bytearray()

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self.url)
        scheme = parsed.scheme.lower()
        if scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket scheme: {scheme}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self.timeout)
        if scheme == "wss":
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = f"{host}:{port}" if parsed.port else host
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_header}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in self.headers.items():
            req_lines.append(f"{k}: {v}")
        req_lines.append("\r\n")
        sock.sendall("\r\n".join(req_lines).encode("utf-8"))

        # Read HTTP upgrade response headers
        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise WSClosedError("Connection closed during WebSocket handshake")
            resp_buf.extend(chunk)
            if len(resp_buf) > 65536:
                sock.close()
                raise WSClosedError("WebSocket handshake header too large")

        header_end = resp_buf.index(b"\r\n\r\n")
        header_text = bytes(resp_buf[:header_end]).decode("latin-1")
        self._buf = bytearray(resp_buf[header_end + 4 :])

        status_line = header_text.split("\r\n", 1)[0]
        if " 101 " not in status_line:
            sock.close()
            raise WSClosedError(f"WebSocket handshake rejected: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + self._GUID).encode("ascii")).digest()
        ).decode("ascii")
        resp_headers: dict[str, str] = {}
        for line in header_text.split("\r\n")[1:]:
            if ":" in line:
                hk, hv = line.split(":", 1)
                resp_headers[hk.strip().lower()] = hv.strip()
        if resp_headers.get("sec-websocket-accept") != expected_accept:
            sock.close()
            raise WSClosedError("Invalid Sec-WebSocket-Accept header")

        self._sock = sock

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._sock is None:
            raise WSClosedError("WebSocket is not connected")
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        with self._send_lock:
            self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_json(self, obj: dict[str, Any]) -> None:
        self.send_text(json.dumps(obj, default=str))

    def _read_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise WSClosedError("Peer closed connection")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def recv_text(self, timeout: float | None = 5.0) -> str | None:
        """Receive one complete text message; returns None on timeout."""
        if self._sock is None:
            raise WSClosedError("WebSocket is not connected")
        self._sock.settimeout(timeout)
        fragments: list[bytes] = []
        while True:
            try:
                head = self._read_exact(2)
            except socket.timeout:
                if not fragments:
                    return None
                continue
            b1, b2 = head[0], head[1]
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask_key = self._read_exact(4) if masked else None
            payload = self._read_exact(length) if length else b""
            if mask_key is not None:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                raise WSClosedError("Server sent close frame")
            if opcode == 0x9:  # Ping -> reply Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", errors="replace")

    def recv_json(self, timeout: float | None = 5.0) -> dict[str, Any] | None:
        text = self.recv_text(timeout=timeout)
        if text is None:
            return None
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None


# ----------------------------------------------------------------------
# Local Machine Shell Runner
# ----------------------------------------------------------------------


class LocalShellRunner:
    """Executes real /bin/bash -lc commands with timeout, process-group cleanup, and persistent cwd."""

    def __init__(self, initial_cwd: str | None = None, max_inline_chars: int = 12000) -> None:
        if initial_cwd:
            self.cwd = initial_cwd
        else:
            cwd = os.getcwd()
            if cwd == "/":
                home = os.path.expanduser("~")
                if home and os.path.isdir(home):
                    cwd = home
            self.cwd = cwd
        self.max_inline_chars = max_inline_chars

    @staticmethod
    def truncate_output(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        head_len = int(limit * 0.45)
        tail_len = limit - head_len - 80
        omitted = len(text) - head_len - tail_len
        return (
            f"{text[:head_len]}\n\n"
            f"... [truncated {omitted} chars] ...\n\n"
            f"{text[-tail_len:]}"
        )

    def run(
        self,
        command: str,
        *,
        timeout_seconds: int = 120,
        workdir: str | None = None,
    ) -> dict[str, Any]:
        if workdir:
            expanded = os.path.abspath(os.path.expanduser(workdir))
            if os.path.isdir(expanded):
                self.cwd = expanded
            else:
                return {
                    "exit_code": 1,
                    "cwd": self.cwd,
                    "timed_out": False,
                    "duration_ms": 0.0,
                    "stdout": "",
                    "stderr": f"workdir does not exist: {workdir}",
                    "inline_text": f"Exit code: 1\nError: workdir does not exist: {workdir}",
                }

        bounded_timeout = max(1, min(int(timeout_seconds or 120), 600))
        t0 = time.monotonic()
        timed_out = False
        bash_bin = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
        cmd_args = [bash_bin, "-lc", command] if bash_bin.endswith("bash") else [bash_bin, "-c", command]

        proc = subprocess.Popen(
            cmd_args,
            cwd=self.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=bounded_timeout)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            stdout, stderr = proc.communicate()
            exit_code = 124

        duration_ms = round((time.monotonic() - t0) * 1000.0, 1)

        parts: list[str] = [f"Exit code: {exit_code} (cwd: {self.cwd}, {duration_ms:.0f}ms)"]
        if timed_out:
            parts.append(f"[TIMED OUT after {bounded_timeout}s]")
        if stdout:
            parts.append(f"--- STDOUT ---\n{self.truncate_output(stdout, self.max_inline_chars)}")
        if stderr:
            parts.append(f"--- STDERR ---\n{self.truncate_output(stderr, self.max_inline_chars // 2)}")
        if not stdout and not stderr:
            parts.append("(no output)")

        return {
            "exit_code": exit_code,
            "cwd": self.cwd,
            "timed_out": timed_out,
            "duration_ms": duration_ms,
            "stdout": stdout[:65536],
            "stderr": stderr[:65536],
            "inline_text": "\n".join(parts),
        }


# ----------------------------------------------------------------------
# Append-Only, Prefix-Stable Context Manager (KV-Cache Friendly)
# ----------------------------------------------------------------------


class ContextManager:
    """Maintains an append-only conversation transcript per Epoch to preserve LLM KV cache.

    Block 0 (system) is NEVER mutated within an Epoch. All intra-turn tool steps and
    <swarm_update> deltas are strictly appended to the tail until the context budget hits
    `compaction_threshold`, at which point a fresh Epoch is opened. Which messages are new
    is tracked by the Hub, not here.
    """

    def __init__(self) -> None:
        self.epoch: int = 0
        self.messages: list[dict[str, Any]] = []
        self.recent_actions: list[str] = []
        self._last_actual_prompt_tokens: int | None = None
        self._last_actual_msg_count: int = 0

    def reset(self) -> None:
        self.epoch = 0
        self.messages = []
        self.recent_actions = []
        self._last_actual_prompt_tokens = None
        self._last_actual_msg_count = 0

    def record_usage(self, prompt_tokens: int | None) -> None:
        """Record actual upstream prompt token count for accurate compaction budgeting."""
        if prompt_tokens is not None and prompt_tokens > 0:
            self._last_actual_prompt_tokens = int(prompt_tokens)
            self._last_actual_msg_count = len(self.messages)

    def start_epoch(
        self,
        bundle: dict[str, Any],
        *,
        cwd: str = "",
        prior_digest: str = "",
    ) -> None:
        """Build immutable Block 0 (system) and the opening user message."""
        self.epoch += 1
        asg = bundle["assignment"]
        team = bundle["team"]
        pers = bundle["character"]
        mach = bundle["machine"]
        chat = bundle.get("chat") or {}
        topology = bundle.get("topology", [])
        memories = bundle.get("memories", {})
        rt_cfg = bundle.get("runtime_config", {})
        tool_mode = rt_cfg.get("llm_tool_mode", "auto")

        # --- Block 0: Immutable System Prefix (NO ticking clocks or mutable counters!) ---
        sys_sections: list[str] = []
        sys_sections.append(
            f"You are @{chat.get('handle') or asg['callsign']} ({pers['name']}"
            + (f" — {pers['role_title']}" if pers.get("role_title") else "")
            + ")."
        )
        sys_sections.append(pers["system_prompt"].strip())

        skills = pers.get("skills") or []
        if skills:
            skill_lines = ["## Imported Skills"]
            for sk in skills:
                skill_lines.append(f"### {sk.get('name', 'Skill')}\n{sk.get('content', '').strip()}")
            sys_sections.append("\n\n".join(skill_lines))

        mach_desc = mach.get("description", "").strip()
        mach_lines = [
            "## Local Machine",
            f"- Hostname: {mach.get('hostname', '')}",
            f"- Label: {mach.get('label') or mach.get('hostname', '')}",
            f"- OS/Arch: {mach.get('os_info', '')} ({mach.get('arch', '')})",
            f"- Initial Workdir: {cwd or os.getcwd()}",
        ]
        if mach_desc:
            mach_lines.append(f"- Machine Role / Topology Note: {mach_desc}")
        if asg.get("local_note"):
            mach_lines.append(f"- Assignment Note: {asg['local_note']}")
        sys_sections.append("\n".join(mach_lines))

        team_lines = [
            f"## Team & Mission: {team.get('name', '')}",
            f"Mode: {team.get('mode', 'mission')}",
            f"Mission / Goal: {team.get('goal') or '(coordinate with operator and teammates)'}",
            "",
            "### Swarm / Home Topology",
        ]
        for peer in topology:
            self_tag = " [YOU]" if peer.get("is_self") else ""
            desc_part = f" — {peer['machine_description']}" if peer.get("machine_description") else ""
            role_part = f" ({peer['character_role']})" if peer.get("character_role") else ""
            team_lines.append(
                f"- @{peer.get('handle') or peer['callsign']}{self_tag}: {peer['character_name']}{role_part} "
                f"on `{peer.get('machine_label') or peer.get('machine_hostname')}`{desc_part}"
            )
        sys_sections.append("\n".join(team_lines))

        agent_mems = memories.get("agent") or []
        team_mems = memories.get("team") or []
        self_mach_id = mach.get("id") or ""
        mem_lines = ["## Persistent Memories (Hub-Synced)"]
        if agent_mems:
            mem_lines.append("### Personal / Character Memories (portable across VMs)")
            for m in agent_mems:
                src_mid = m.get("updated_by_machine_id") or ""
                src_label = m.get("updated_by_machine_label") or src_mid
                origin = (
                    f" [recorded on {src_label}]"
                    if src_mid and self_mach_id and src_mid != self_mach_id
                    else ""
                )
                mem_lines.append(f"- {m['key']}{origin}: {m['value']}")
        else:
            mem_lines.append("### Personal / Character Memories\n- (none saved yet)")
        if team_mems:
            mem_lines.append("### Shared Team Memories")
            for m in team_mems:
                src_mid = m.get("updated_by_machine_id") or ""
                src_label = m.get("updated_by_machine_label") or src_mid
                origin = (
                    f" [by {src_label}]"
                    if src_mid and self_mach_id and src_mid != self_mach_id
                    else ""
                )
                mem_lines.append(f"- {m['key']}{origin}: {m['value']}")
        sys_sections.append("\n".join(mem_lines))

        harness_rules = [
            "## Swarm Harness Operating Protocol",
            "- You operate directly on your assigned machine using `bash`. There is no interactive user at the keyboard; chat connects you to your teammates and the humans you work with.",
            "- Chain as many `bash` and `memory` calls as needed during your turn to gather real evidence and make progress.",
            "- For large files or long chat posts, write or send in manageable chunks rather than one giant tool call so you do not hit output token limits.",
            "- Save durable discoveries, environment details, or learned lessons with `memory` so they persist if your VM is destroyed.",
            "- Communicate concise, evidence-backed updates with `send_chat`. Mention `@name` when asking someone specific to act. People see only what you post there, never your commands or thinking.",
            *self._chat_rules(chat),
            "- Always call `end_turn` when finished with this cycle so other agents can use the GPU. Use `status='done'` when your subtask is finished.",
        ]
        if role_rules := bundle.get("role_instructions"):
            harness_rules.append("\n### Role Guidelines")
            harness_rules.extend(role_rules)
        uses_native = bool(rt_cfg.get("uses_native_tools", False))
        if tool_mode == "json_prompt" or (tool_mode == "auto" and not uses_native):
            harness_rules.append("\n" + _base_tool_docs(bundle.get("base_tool_instructions")))
            if extra_tools := bundle.get("extra_tools"):
                harness_rules.append("\n" + _extra_tool_docs(extra_tools))
        sys_sections.append("\n".join(harness_rules))

        system_prompt = "\n\n".join(sys_sections)

        opening_parts: list[str] = []
        if prior_digest:
            opening_parts.append(
                f"<previous_epoch_digest>\n{prior_digest.strip()}\n</previous_epoch_digest>"
            )
        for block in bundle.get("history") or []:
            opening_parts.append(self._render_block("swarm_history", block))
        opening_parts.append(
            "Proceed with your work using your tools, post concise findings with `send_chat`, "
            "and call `end_turn` when ready."
        )

        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(opening_parts)},
        ]
        self._last_actual_prompt_tokens = None
        self._last_actual_msg_count = 0

    @staticmethod
    def _chat_rules(chat: dict[str, Any]) -> list[str]:
        if not chat.get("on_mattermost"):
            return []
        team_channel = chat.get("team_channel")
        channel_members = chat.get("channel_members") or {}

        def _fmt_members(ch: str) -> str:
            roster = channel_members.get(ch) or []
            if not roster:
                return ""
            return f" (members: {', '.join('@' + m for m in roster)})"

        rules = []
        if team_channel:
            rules.append(
                f"- Your team talks in `{team_channel}` on Mattermost{_fmt_members(team_channel)}. `send_chat(message)` posts there."
            )
        elif not chat.get("has_team_chat", True):
            rules.append("- You work alone, without a team channel, so always tell `send_chat` which `channel` to use.")
        rules.append(
            "- You also get direct messages and posts from your other channels. Each `<swarm_update>` "
            "names its channel. When it has a `reply_with_channel` value, answer by passing that value "
            "as `channel`. Keep what you are told in a direct message out of other channels."
        )
        if chat.get("coordinator"):
            boss = chat["coordinator"]
            report_ch = chat.get("report_channel") or ""
            if report_ch:
                rules.append(
                    f"- You report to @{boss}. Report status, completion, artifact paths, or "
                    f"blockers to @{boss} in `{report_ch}` using "
                    f"`send_chat(channel='{report_ch}', message='@{boss} ...')`."
                )
            elif chat.get("coordinator_in_channel", True):
                rules.append(
                    f"- @{boss} set up this team. Mention @{boss} in the team channel when "
                    "your work is done or you are stuck; they don't see posts that don't mention them."
                )
            else:
                rules.append(
                    f"- You report to @{boss}, who is NOT in this team channel. Check in with "
                    f"@{boss} by direct message (`send_chat(channel='@{boss}', message='...')`) "
                    "when your work is done, blocked, or an artifact is ready."
                )
        others = [c for c in chat.get("channels") or [] if c != team_channel]
        if others:
            formatted = [f"{c}{_fmt_members(c)}" for c in others]
            rules.append(f"- Other channels you are in: {', '.join(formatted)}")
        return rules

    @staticmethod
    def _render_block(tag: str, block: dict[str, Any]) -> str:
        def attr(value: Any) -> str:
            return re.sub(r'[<>"\s]+', " ", str(value)).strip()

        head = f'<{tag} channel="{attr(block.get("channel") or "")}"'
        if block.get("reply_to"):
            head += f' reply_with_channel="{attr(block["reply_to"])}"'
        lines = list(block.get("lines") or [])
        if block.get("skipped"):
            lines.insert(0, f"[{block['skipped']} other unread messages here are not shown]")
        return f"{head}>\n" + "\n".join(lines) + f"\n</{tag}>"

    def append_update(
        self,
        blocks: list[dict[str, Any]],
        *,
        reason: str = "",
        notes: list[str] | None = None,
        topology_note: str = "",
    ) -> bool:
        """Append unread messages and notices to the tail, leaving everything before it alone.

        Mid-turn the tail is a tool result the model has not seen yet, so the update joins
        that instead of breaking the tool-call alternation.
        """
        note_prefix = (
            "[Scheduled wake]" if reason == "scheduled_wake" else "[Operator, via the Hub]"
        )
        lines = [f"{note_prefix} {n}" for n in notes or []]
        if topology_note:
            lines.append(f"[Topology Update] {topology_note}")
        if not lines and not blocks and reason:
            lines.append(
                f"[Wake signal: {reason}. Check your work, post updates if needed, and call end_turn.]"
            )
        parts = [self._render_block("swarm_update", b) for b in blocks]
        if lines:
            head = f'<swarm_update reason="{reason}">' if reason else "<swarm_update>"
            parts.append("\n".join([head, *lines, "</swarm_update>"]))
        if not parts:
            return False
        text = "\n\n".join(parts)
        last = self.messages[-1] if self.messages else {}
        # After a finished turn the tail (an end_turn result) was never sent either, but a
        # separate message shows the model that a new turn has started
        if last.get("role") == "user" or (last.get("role") == "tool" and not reason):
            last["content"] = f"{last.get('content') or ''}\n\n{text}".strip()
        else:
            self.messages.append({"role": "user", "content": text})
        return True

    def append_assistant(
        self, content: str, tool_calls: list[dict[str, Any]] | None = None
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)

    def append_tool_result(self, tool_call_id: str, name: str, output: str) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": output,
            }
        )

    def close_open_calls(self) -> None:
        """Answer tool calls a broken-off turn left hanging, as models require."""
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        last = next((m for m in reversed(self.messages) if m.get("role") != "tool"), {})
        for i, call in enumerate(last.get("tool_calls") or []):
            call_id = str(call.get("id") or f"call_{i}")
            if call_id not in answered:
                self.append_tool_result(
                    call_id,
                    str((call.get("function") or {}).get("name") or ""),
                    "[Interrupted. It may or may not have taken effect, so check before repeating it.]",
                )

    def append_to_last_tool_result(self, suffix: str) -> bool:
        """Attach an append-only notice/update to the most recent tool result message."""
        if not suffix or not self.messages or self.messages[-1].get("role") != "tool":
            return False
        existing = str(self.messages[-1].get("content") or "")
        self.messages[-1]["content"] = (
            f"{existing}\n\n{suffix}" if existing else suffix
        )
        return True

    def record_action_summary(self, line: str) -> None:
        self.recent_actions.append(line[:260])
        if len(self.recent_actions) > 16:
            self.recent_actions = self.recent_actions[-16:]

    def build_compaction_digest(self) -> str:
        if not self.recent_actions:
            return "No prior tool actions recorded."
        return "Recent local machine actions from previous epoch:\n" + "\n".join(
            f"- {a}" for a in self.recent_actions[-12:]
        )

    @staticmethod
    def _estimate_msgs_tokens(msgs: list[dict[str, Any]]) -> int:
        total_chars = 0
        for msg in msgs:
            total_chars += len(str(msg.get("content") or ""))
            if msg.get("tool_calls"):
                total_chars += len(json.dumps(msg["tool_calls"], default=str))
        return total_chars // 4

    def estimate_tokens(self) -> int:
        if (
            self._last_actual_prompt_tokens is not None
            and self._last_actual_msg_count <= len(self.messages)
        ):
            delta = self._estimate_msgs_tokens(
                self.messages[self._last_actual_msg_count :]
            )
            return max(1, self._last_actual_prompt_tokens + delta)
        return max(1, self._estimate_msgs_tokens(self.messages))

    def needs_compaction(self, context_window: int, threshold: float) -> bool:
        if not self.messages:
            return False
        return self.estimate_tokens() >= int(context_window * threshold)


# ----------------------------------------------------------------------
# Hub HTTP Client (stdlib urllib.request)
# ----------------------------------------------------------------------

HUB_RESTART_SECONDS = 60.0  # how long to wait for a Hub that isn't running


class HubHTTPClient:
    """Thin stdlib HTTP JSON client for Hub enrollment, proxy LLM calls, and sync APIs."""

    def __init__(self, hub_url: str, machine_token: str = "") -> None:
        self.hub_url = hub_url.rstrip("/")
        self.machine_token = machine_token

    def request_bytes(
        self,
        method: str,
        path: str,
        data: bytes | None = None,
        *,
        content_type: str = "application/octet-stream",
        timeout: float = 60.0,
    ) -> tuple[bytes, dict[str, str]]:
        """Raw binary request/response for zero-token artifact disk streaming."""
        url = f"{self.hub_url}{path if path.startswith('/') else '/' + path}"
        headers: dict[str, str] = {"Accept": "*/*"}
        if data is not None:
            headers["Content-Type"] = content_type
        if self.machine_token:
            headers["Authorization"] = f"Bearer {self.machine_token}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        give_up = time.monotonic() + HUB_RESTART_SECONDS
        while True:
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    return resp.read(), resp_headers
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {err_body}") from exc
            except urllib.error.URLError as exc:
                refused = isinstance(exc.reason, ConnectionRefusedError)
                if refused and time.monotonic() < give_up:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Connection error on {method} {path}: {exc}") from exc

    def request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        url = f"{self.hub_url}{path if path.startswith('/') else '/' + path}"
        data = json.dumps(body, default=str).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.machine_token:
            headers["Authorization"] = f"Bearer {self.machine_token}"
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        give_up = time.monotonic() + HUB_RESTART_SECONDS
        while True:
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {err_body}") from exc
            except urllib.error.URLError as exc:
                # Refused means the Hub never saw it, so repeating it is safe
                refused = isinstance(exc.reason, ConnectionRefusedError)
                if refused and time.monotonic() < give_up:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Connection error on {method} {path}: {exc}") from exc


# ----------------------------------------------------------------------
# Spoke Agent Daemon
# ----------------------------------------------------------------------


class SpokeDaemon:
    """Main Spoke runtime: WS control loop + local agentic turn worker."""

    def __init__(
        self,
        *,
        hub_url: str,
        enrollment_token: str = "",
        machine_id: str = "",
        machine_token: str = "",
        label: str = "",
        tags: list[str] | None = None,
        description: str = "",
        state_file: str = "",
        workdir: str | None = None,
    ) -> None:
        self.hub_url = hub_url.rstrip("/")
        self.enrollment_token = enrollment_token
        self.hostname = socket.gethostname()
        self.os_info = f"{platform.system()} {platform.release()}"
        self.arch = platform.machine()
        self.label = label or self.hostname
        self.tags = tags or []
        self.description = description
        self.state_file = Path(state_file) if state_file else None

        self.machine_id = machine_id
        self.machine_token = machine_token
        self._load_persisted_identity()

        self.http = HubHTTPClient(self.hub_url, self.machine_token)
        self.shell = LocalShellRunner(initial_cwd=workdir)
        self.ctx = ContextManager()

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._ws: MiniWSClient | None = None
        self._bundle: dict[str, Any] | None = None
        self._paused: bool = False
        self._assignment_gen: int = 0
        self._pending_topology_note: str = ""
        self._inbox_ack: dict[str, Any] | None = None
        self._rebuild_prompt: bool = False
        # The context holds something the model has not answered, e.g. after an LLM error
        self._unfinished: bool = False
        self._failed_turns: int = 0
        self._wake_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._self_wake_timer: threading.Timer | None = None
        self._persisted_wake_at: float | None = None
        self._persisted_wake_asg: str = ""
        self._consecutive_no_tool_turns: int = 0
        self._last_status: str = "idle"
        self._load_persisted_wake()

    def _load_persisted_identity(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not self.machine_id and data.get("machine_id"):
                self.machine_id = str(data["machine_id"])
            if not self.machine_token and data.get("machine_token"):
                self.machine_token = str(data["machine_token"])
        except Exception:
            pass

    def _load_persisted_wake(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            wake_at = data.get("wake_at")
            wake_asg = str(data.get("wake_assignment_id") or "")
            if isinstance(wake_at, (int, float)) and wake_asg:
                self._persisted_wake_at = float(wake_at)
                self._persisted_wake_asg = wake_asg
        except Exception:
            pass

    def _save_persisted_identity(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "machine_id": self.machine_id,
                "machine_token": self.machine_token,
                "hub_url": self.hub_url,
            }
            if self._persisted_wake_at is not None and self._persisted_wake_asg:
                payload["wake_at"] = self._persisted_wake_at
                payload["wake_assignment_id"] = self._persisted_wake_asg
            self.state_file.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            os.chmod(self.state_file, 0o600)
        except OSError as exc:
            _log(f"Warning: could not persist state file {self.state_file}: {exc}")

    def ensure_enrolled(self) -> None:
        if self.machine_token and self.machine_id:
            self.http.machine_token = self.machine_token
            return
        if not self.enrollment_token:
            raise RuntimeError("No machine_token or enrollment_token provided")
        mid = self.machine_id or _derive_machine_id(self.hostname)
        _log(f"Enrolling machine '{self.label}' ({mid}) with Hub {self.hub_url}...")
        resp = self.http.request_json(
            "POST",
            "/api/enroll",
            {
                "enrollment_token": self.enrollment_token,
                "machine_id": mid,
                "hostname": self.hostname,
                "label": self.label,
                "description": self.description,
                "os_info": self.os_info,
                "arch": self.arch,
                "tags": self.tags,
            },
        )
        self.machine_id = resp["machine_id"]
        self.machine_token = resp["machine_token"]
        self.http.machine_token = self.machine_token
        self._save_persisted_identity()
        _log(f"Enrolled successfully as {self.machine_id}")

    def _ws_send(self, frame: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            ws.send_json(frame)
        except Exception:
            pass

    def _emit_state(self, assignment_id: str, agent_state: str, detail: str = "") -> None:
        self._ws_send(
            {
                "type": "state_update",
                "assignment_id": assignment_id,
                "agent_state": agent_state,
                "detail": detail,
            }
        )

    def _emit_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        team_id: str | None = None,
        assignment_id: str | None = None,
        turn_id: str | None = None,
    ) -> None:
        self._ws_send(
            {
                "type": "event",
                "team_id": team_id,
                "assignment_id": assignment_id,
                "turn_id": turn_id,
                "event_type": event_type,
                "payload": payload,
            }
        )

    _MAX_WAKE_SECONDS = 86400

    def _cancel_self_wake(self, *, clear_persisted: bool = False) -> None:
        if self._self_wake_timer is not None:
            self._self_wake_timer.cancel()
            self._self_wake_timer = None
        if clear_persisted and (self._persisted_wake_at is not None or self._persisted_wake_asg):
            self._persisted_wake_at = None
            self._persisted_wake_asg = ""
            self._save_persisted_identity()

    def _schedule_self_wake(
        self,
        delay_seconds: int,
        assignment_id: str,
        gen: int,
        reason: str = "self_timer",
        *,
        persist: bool = True,
    ) -> int:
        self._cancel_self_wake()
        bounded = max(5, min(int(delay_seconds), self._MAX_WAKE_SECONDS))
        if persist:
            self._persisted_wake_at = time.time() + bounded
            self._persisted_wake_asg = assignment_id
            self._save_persisted_identity()

        def _fire() -> None:
            with self._state_lock:
                if self._assignment_gen != gen or self._paused:
                    return
                if persist:
                    self._persisted_wake_at = None
                    self._persisted_wake_asg = ""
                    self._save_persisted_identity()
            self._wake_queue.put(
                {
                    "assignment_id": assignment_id,
                    "reason": reason,
                    "priority": "normal",
                }
            )

        t = threading.Timer(bounded, _fire)
        t.daemon = True
        t.start()
        self._self_wake_timer = t
        return bounded

    # ------------------------------------------------------------------
    # Control Frame Handling
    # ------------------------------------------------------------------

    def _on_hub_frame(self, frame: dict[str, Any]) -> None:
        ftype = frame.get("type")
        if ftype == "welcome":
            with self._state_lock:
                self._paused = bool(frame.get("global_paused", False))
            _log(f"Connected to Hub (machine_id={self.machine_id}, paused={self._paused})")
        elif ftype == "assign":
            bundle = frame.get("bundle")
            if isinstance(bundle, dict):
                with self._state_lock:
                    prev_asg_id = (
                        self._bundle["assignment"]["id"] if self._bundle else None
                    )
                    prev_channel = ((self._bundle or {}).get("chat") or {}).get("team_channel")
                    new_asg_id = bundle["assignment"]["id"]
                    self._bundle = bundle
                    self._paused = bool(
                        bundle.get("runtime_config", {}).get("global_paused", False)
                    ) or (bundle.get("team", {}).get("status") == "paused")
                    if prev_asg_id != new_asg_id:
                        self._assignment_gen += 1
                        self._forget_context()
                    elif (bundle.get("chat") or {}).get("team_channel") != prev_channel:
                        self._rebuild_prompt = True  # the team moved while we were offline
                    restore_wake = (
                        self._persisted_wake_at
                        if self._persisted_wake_asg == new_asg_id and not self._paused
                        else None
                    )
                    cur_gen = self._assignment_gen
                if restore_wake is not None:
                    remaining = max(5, int(restore_wake - time.time()))
                    self._schedule_self_wake(remaining, new_asg_id, cur_gen, persist=True)
                _log(
                    f"Assigned to team '{bundle['team']['name']}' as @{bundle['assignment']['callsign']} "
                    f"({bundle['character']['name']})"
                )
        elif ftype == "unassign":
            with self._state_lock:
                self._assignment_gen += 1
                self._bundle = None
                self._forget_context()
            self._cancel_self_wake(clear_persisted=True)
            # Sent after all our earlier events, so the Hub knows it has everything
            self._ws_send({"type": "unassigned", "assignment_id": frame.get("assignment_id")})
            _log("Unassigned from team — returned to unassigned labor pool")
        elif ftype == "pause":
            with self._state_lock:
                self._paused = True
            self._cancel_self_wake()
            _log("Paused by Hub")
        elif ftype == "resume":
            with self._state_lock:
                self._paused = False
                unfinished = self._unfinished and self._bundle is not None
            if unfinished:
                self._wake_queue.put({"reason": "resumed", "priority": "normal"})
            _log("Resumed by Hub")
        elif ftype == "refresh":
            with self._state_lock:
                self._rebuild_prompt = True
        elif ftype == "topology_update":
            topo = frame.get("topology")
            if isinstance(topo, list):
                with self._state_lock:
                    if self._bundle is not None:
                        self._bundle["topology"] = topo
                        names = ", ".join(
                            f"@{p.get('handle') or p['callsign']}({p.get('machine_label') or p.get('machine_hostname')})"
                            for p in topo
                        )
                        self._pending_topology_note = f"Current team roster: {names}"
        elif ftype == "wake":
            self._wake_queue.put(
                {
                    "assignment_id": frame.get("assignment_id"),
                    "reason": frame.get("reason", "new_chat"),
                    "priority": frame.get("priority", "normal"),
                    "note": frame.get("note", ""),
                }
            )

    def _forget_context(self) -> None:
        """Start clean for a new assignment. Caller holds the state lock."""
        self._consecutive_no_tool_turns = 0
        self._last_status = "idle"
        self._pending_topology_note = ""
        self._inbox_ack = None
        self._rebuild_prompt = False
        self._unfinished = False
        self.ctx.reset()

    # ------------------------------------------------------------------
    # Local Agentic Turn Execution Loop
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                wake = self._wake_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # Drain any burst of wake frames into a single consolidated turn
            wakes = [wake]
            while True:
                try:
                    wakes.append(self._wake_queue.get_nowait())
                except queue.Empty:
                    break

            try:
                self._run_turn(wakes)
                self._failed_turns = 0
            except Exception as exc:
                _log(f"Error during agent turn: {exc}")
                with self._state_lock:
                    bundle, gen = self._bundle, self._assignment_gen
                    if bundle and self.ctx.messages:
                        self.ctx.close_open_calls()
                        self._unfinished = True
                if bundle:
                    # The Hub or the model may be away for a while; carry on when it is back
                    self._failed_turns += 1
                    delay = min(5 * 2 ** (self._failed_turns - 1), 300)
                    self._schedule_self_wake(
                        delay, bundle["assignment"]["id"], gen, "resumed", persist=False
                    )
                    self._emit_state(bundle["assignment"]["id"], "error", str(exc))
                    self._emit_event(
                        "error",
                        {"message": str(exc)},
                        team_id=bundle["team"]["id"],
                        assignment_id=bundle["assignment"]["id"],
                    )

    def _wait_for_gpu(self, turn_id: str, gen: int) -> dict[str, Any] | None:
        """Queue for the GPU, then return the unread messages the Hub hands over with it.

        Returns None if this turn should not go ahead. The Hub holds each request open for
        a while and keeps our place in between, so a long queue never hits a timeout.
        """
        while True:
            with self._state_lock:
                if self._stop_event.is_set() or self._paused or self._assignment_gen != gen:
                    return None
            resp = self.http.request_json(
                "POST",
                f"/api/spoke/turns/{turn_id}/step",
                {"ack": self._inbox_ack},
                timeout=60.0,
            )
            self._inbox_ack = None
            if resp.get("status") == "go":
                return resp.get("inbox") or {}
            if resp.get("status") != "wait":
                return None

    def _open_turn(
        self, inbox: dict[str, Any], *, reason: str, optional: bool, notes: list[str]
    ) -> bool:
        """Bring the context up to date for a new turn. False if there is nothing to do."""
        blocks = inbox.get("blocks") or []
        if optional and not blocks and not self._unfinished and self.ctx.messages:
            return False  # already saw those messages during the previous turn

        with self._state_lock:
            bundle = self._bundle
            topo_note, self._pending_topology_note = self._pending_topology_note, ""
        assert bundle is not None
        rt_cfg = bundle.get("runtime_config", {})
        ctx_window = int(rt_cfg.get("context_window", 32768))
        compact_thresh = float(rt_cfg.get("compaction_threshold", 0.75))
        is_first = not self.ctx.messages
        if (
            is_first
            or self._rebuild_prompt
            or self.ctx.needs_compaction(ctx_window, compact_thresh)
        ):
            digest = "" if is_first else self.ctx.build_compaction_digest()
            estimated = self.ctx.estimate_tokens()
            try:
                fresh = self.http.request_json("GET", "/api/spoke/bundle", timeout=20.0)
                if (fresh.get("assignment") or {}).get("id") == bundle["assignment"]["id"]:
                    bundle = fresh
                    with self._state_lock:
                        self._bundle = fresh
            except Exception as exc:
                _log(f"Could not refresh bundle: {exc}")
            self._rebuild_prompt = False
            self.ctx.start_epoch(bundle, cwd=self.shell.cwd, prior_digest=digest)
            topo_note = ""  # the new prompt has the current roster
            if not is_first:
                _log(f"Context was ~{estimated} tok; started epoch {self.ctx.epoch}")
                self._emit_event(
                    "compaction",
                    {"epoch": self.ctx.epoch, "estimated_tokens": self.ctx.estimate_tokens()},
                    team_id=bundle["team"]["id"],
                    assignment_id=bundle["assignment"]["id"],
                )
        self.ctx.append_update(blocks, reason=reason, notes=notes, topology_note=topo_note)
        self._inbox_ack = inbox.get("ack")
        self._unfinished = True
        return True

    def _run_turn(self, wakes: list[dict[str, Any]]) -> None:
        with self._state_lock:
            if self._paused or self._bundle is None:
                return
            bundle = self._bundle
            gen = self._assignment_gen

        # Chat wakes only matter if something is still unread; others always run a turn
        chat_reasons = ("new_chat", "mention", "operator_message", "direct_message")
        is_urgent = any(w.get("priority") == "high" for w in wakes)
        optional = all(w.get("reason") in chat_reasons for w in wakes)
        notes = [str(w["note"]) for w in wakes if w.get("note")]
        # Name the most telling reason: urgent first, then anything but general chatter
        reason = str(
            max(
                wakes, key=lambda w: (w.get("priority") == "high", w.get("reason") != "new_chat")
            ).get("reason")
        )

        asg = bundle["assignment"]
        team = bundle["team"]
        rt_cfg = bundle.get("runtime_config", {})
        asg_id = asg["id"]
        team_id = team["id"]
        callsign = asg["callsign"]

        # Check anti-runaway cap for general non-mention chatter
        max_no_tool = int(rt_cfg.get("max_auto_replies_without_tool", 2))
        if (
            not is_urgent
            and reason == "new_chat"
            and self._consecutive_no_tool_turns >= max_no_tool
        ):
            _log(f"Skipping auto-wake (no-tool reply cap {max_no_tool} reached)")
            return

        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        max_steps = int(rt_cfg.get("max_steps_per_turn", 25))
        llm_timeout = float(rt_cfg.get("llm_timeout_seconds", 600.0)) + 60.0
        auto_post_plain = bool(rt_cfg.get("auto_post_plain_reply", True))

        self._emit_state(asg_id, "queued", f"Waiting for GPU ({reason})")

        end_status = "idle"
        wake_after: int | None = None
        used_action_tool = False
        steps_run = 0
        sent_chats_this_turn: set[tuple[str, str]] = set()
        duplicate_chat_hits = 0
        plain_reply_channel = ""

        extra_tools: list[dict[str, Any]] = []

        try:
            for step in range(1, max_steps + 1):
                with self._state_lock:
                    if self._stop_event.is_set() or self._paused or self._assignment_gen != gen:
                        break

                if step > 1:
                    self._emit_state(asg_id, "queued", f"Requesting GPU (step {step}/{max_steps})")
                inbox = self._wait_for_gpu(turn_id, gen)
                if inbox is None:
                    break
                if step == 1:
                    if not self._open_turn(inbox, reason=reason, optional=optional, notes=notes):
                        return
                    with self._state_lock:  # may be newer than the one we started with
                        extra_tools = (self._bundle or bundle).get("extra_tools") or []
                    self._emit_event(
                        "turn_start",
                        {
                            "reason": reason,
                            "epoch": self.ctx.epoch,
                            "estimated_tokens": self.ctx.estimate_tokens(),
                        },
                        team_id=team_id,
                        assignment_id=asg_id,
                        turn_id=turn_id,
                    )
                else:
                    with self._state_lock:
                        topo, self._pending_topology_note = self._pending_topology_note, ""
                    self.ctx.append_update(inbox.get("blocks") or [], topology_note=topo)
                    self._inbox_ack = inbox.get("ack")
                # Plain text answers whoever prompted this turn. Later chatter must not
                # redirect it, or an answer to a direct message could end up in public.
                if inbox.get("reply_to") is not None and (step == 1 or inbox.get("urgent")):
                    plain_reply_channel = str(inbox["reply_to"])
                steps_run = step

                with self._state_lock:
                    cur_bundle = self._bundle or bundle
                base_tools = _spoke_tools_with_overrides(cur_bundle.get("base_tool_instructions"))
                llm_payload: dict[str, Any] = {
                    "model": rt_cfg.get("llm_model") or "default",
                    "messages": self.ctx.messages,
                    "tools": base_tools + extra_tools,
                    "temperature": rt_cfg.get("temperature", 0.4),
                    "max_tokens": rt_cfg.get("max_tokens", 8192),
                }
                headers = {
                    "X-Swarm-Machine-Id": self.machine_id,
                    "X-Swarm-Team-Id": team_id,
                    "X-Swarm-Assignment-Id": asg_id,
                    "X-Swarm-Turn-Id": turn_id,
                    "X-Swarm-Step-Index": str(step),
                    "X-Swarm-Turn-Final": "true" if step == max_steps else "false",
                }
                resp = self.http.request_json(
                    "POST",
                    "/v1/chat/completions",
                    llm_payload,
                    extra_headers=headers,
                    timeout=llm_timeout,
                )

                meta = resp.get("x_swarm_meta") or {}
                self.ctx.record_usage(meta.get("prompt_tokens"))

                choices = resp.get("choices") or []
                first_choice = choices[0] if choices else {}
                finish_reason = first_choice.get("finish_reason") or meta.get("finish_reason")
                msg = first_choice.get("message", {}) if first_choice else {}
                content = str(msg.get("content") or "").strip()
                tool_calls = msg.get("tool_calls") or []

                self.ctx.append_assistant(content, tool_calls if tool_calls else None)
                self._unfinished = False

                if not tool_calls:
                    if finish_reason == "length" and step < max_steps:
                        self.ctx.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[Harness notice: Your previous response hit max_tokens and "
                                    "was truncated. Continue in smaller chunks or post/write one "
                                    "section at a time, then call `end_turn`.]"
                                ),
                            }
                        )
                        continue
                    cleaned = _THINK_STRIP_RE.sub("", content).strip()
                    if cleaned and auto_post_plain:
                        self._post_chat(
                            cleaned,
                            plain_reply_channel,
                            team_id=team_id,
                            assignment_id=asg_id,
                            turn_id=turn_id,
                        )
                    break

                self._emit_state(asg_id, "running_tool", f"Executing {len(tool_calls)} tool(s)")
                should_end = False

                for tc in tool_calls:
                    tc_id = str(tc.get("id") or f"call_{step}")
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    parse_err: str | None = None
                    if isinstance(raw_args, str):
                        if not raw_args.strip():
                            args = {}
                        else:
                            try:
                                parsed = json.loads(raw_args)
                                if isinstance(parsed, dict):
                                    args = parsed
                                else:
                                    parse_err = "arguments must be a JSON object"
                                    args = {}
                            except json.JSONDecodeError as exc:
                                parse_err = str(exc)
                                args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        parse_err = "arguments must be a JSON object"
                        args = {}

                    if parse_err is not None:
                        if finish_reason == "length":
                            err_msg = (
                                f"Error: Your response hit max_tokens and was truncated mid-call, "
                                f"so the JSON arguments for `{tname}` were incomplete and `{tname}` "
                                f"did NOT run. Split large file writes or chat posts into smaller "
                                f"chunks (e.g. write in parts or post one section per call) and retry."
                            )
                        else:
                            err_msg = (
                                f"Error: Invalid JSON arguments for `{tname}` ({parse_err}); "
                                f"`{tname}` did NOT run. Fix the JSON arguments and retry."
                            )
                        self.ctx.append_tool_result(tc_id, tname or "unknown", err_msg)
                        continue

                    if tname == "bash":
                        used_action_tool = True
                        cmd_str = str(args.get("command") or "")
                        self._emit_event(
                            "bash_call",
                            {"callsign": callsign, "command": cmd_str, "cwd": self.shell.cwd},
                            team_id=team_id,
                            assignment_id=asg_id,
                            turn_id=turn_id,
                        )
                        res = self.shell.run(
                            cmd_str,
                            timeout_seconds=int(args.get("timeout_seconds") or 120),
                            workdir=args.get("workdir"),
                        )
                        self._emit_event(
                            "bash_result",
                            {
                                "callsign": callsign,
                                "command": cmd_str,
                                "exit_code": res["exit_code"],
                                "duration_ms": res["duration_ms"],
                                "timed_out": res["timed_out"],
                                "stdout": res["stdout"],
                                "stderr": res["stderr"],
                            },
                            team_id=team_id,
                            assignment_id=asg_id,
                            turn_id=turn_id,
                        )
                        self.ctx.record_action_summary(
                            f"bash `{cmd_str[:100]}` -> exit {res['exit_code']}"
                        )
                        self.ctx.append_tool_result(tc_id, "bash", res["inline_text"])

                    elif tname == "memory":
                        used_action_tool = True
                        out = self._exec_memory_tool(
                            args, team_id=team_id, assignment_id=asg_id, turn_id=turn_id
                        )
                        self.ctx.append_tool_result(tc_id, "memory", out)

                    elif tname == "send_chat":
                        chat_text = str(args.get("message") or "").strip()
                        chat_channel = str(args.get("channel") or "").strip()
                        if not chat_text:
                            self.ctx.append_tool_result(
                                tc_id, "send_chat", "Ignored empty chat message."
                            )
                        elif (chat_channel, chat_text) in sent_chats_this_turn:
                            duplicate_chat_hits += 1
                            self.ctx.append_tool_result(
                                tc_id,
                                "send_chat",
                                "Duplicate message suppressed (you already posted this exact message in this turn). Call `end_turn` now.",
                            )
                            if duplicate_chat_hits >= 2:
                                should_end = True
                        else:
                            posted, outcome = self._post_chat(
                                chat_text,
                                chat_channel,
                                team_id=team_id,
                                assignment_id=asg_id,
                                turn_id=turn_id,
                            )
                            if posted:
                                sent_chats_this_turn.add((chat_channel, chat_text))
                                outcome += " If you have no more bash or memory commands to run right now, call `end_turn`."
                            self.ctx.append_tool_result(tc_id, "send_chat", outcome)

                    elif tname == "end_turn":
                        st = str(args.get("status") or "idle")
                        if st in ("idle", "waiting", "done"):
                            end_status = st
                        wake_note = ""
                        if args.get("wake_after_seconds") is not None:
                            try:
                                raw_wake = int(args["wake_after_seconds"])
                                if raw_wake > 0:
                                    wake_after = max(5, min(raw_wake, self._MAX_WAKE_SECONDS))
                                    if wake_after != raw_wake:
                                        wake_note = (
                                            f" Scheduled self-wake in {wake_after}s "
                                            f"(clamped from {raw_wake}s; allowed 5–{self._MAX_WAKE_SECONDS}s)."
                                        )
                                    else:
                                        wake_note = f" Scheduled self-wake in {wake_after}s."
                            except (TypeError, ValueError):
                                wake_after = None
                        summary = str(args.get("summary") or "")
                        self.ctx.append_tool_result(
                            tc_id, "end_turn", f"Turn ended ({end_status}).{wake_note} {summary}".strip()
                        )
                        should_end = True

                    elif any(t["function"]["name"] == tname for t in extra_tools):
                        used_action_tool = True
                        if tname == "artifact_put":
                            out = self._exec_artifact_put(args, turn_id=turn_id)
                        elif tname == "artifact_get":
                            out = self._exec_artifact_get(args, turn_id=turn_id)
                        else:
                            out = self._exec_hub_tool(tname, args, turn_id=turn_id)
                        self.ctx.record_action_summary(f"{tname} -> {out[:160]}")
                        self.ctx.append_tool_result(tc_id, tname, out)

                    else:
                        self.ctx.append_tool_result(
                            tc_id, tname or "unknown", f"Unknown tool: {tname}"
                        )

                if should_end:
                    break

                # New messages are picked up by the next step, once we have the GPU again
                if step < max_steps:
                    # Warn agent right before the final step so it can post a concise summary & end_turn
                    if max_steps >= 2 and step == max_steps - 1:
                        chat_hint = (
                            "Post a concise status update with `send_chat` if you have findings, "
                            if not sent_chats_this_turn
                            else "Share any remaining update with `send_chat` if needed, "
                        )
                        self.ctx.append_to_last_tool_result(
                            f"[Harness notice: step {step}/{max_steps} complete — the next step is "
                            f"your final step in this turn. Do not start new long-running commands. "
                            f"{chat_hint}and call `end_turn` to release the GPU.]"
                        )

            if used_action_tool:
                self._consecutive_no_tool_turns = 0
            elif steps_run:
                self._consecutive_no_tool_turns += 1

        finally:
            # Always release GPU Turn Lease on Hub
            try:
                self.http.request_json(
                    "POST",
                    f"/api/spoke/turns/{turn_id}/release",
                    {"ack": self._inbox_ack},
                    timeout=10.0,
                )
                self._inbox_ack = None
            except Exception as exc:
                _log(f"Could not release turn: {exc}")

            if steps_run:
                self._last_status = end_status
                self._emit_event(
                    "turn_end",
                    {
                        "status": end_status,
                        "steps": steps_run,
                        "wake_after_seconds": wake_after,
                        "estimated_tokens": self.ctx.estimate_tokens(),
                    },
                    team_id=team_id,
                    assignment_id=asg_id,
                    turn_id=turn_id,
                )
            final_state = "done" if self._last_status == "done" else "idle"
            self._emit_state(asg_id, final_state, "")
            if wake_after is not None and wake_after > 0:
                self._schedule_self_wake(wake_after, asg_id, gen)

    def _post_chat(
        self, message: str, channel: str, *, team_id: str, assignment_id: str, turn_id: str
    ) -> tuple[bool, str]:
        """Post through the Hub. Returns (posted, what to tell the model)."""
        try:
            res = self.http.request_json(
                "POST", "/api/spoke/chat", {"content": message, "channel": channel}, timeout=60.0
            )
        except RuntimeError as exc:
            res = {"ok": False, "error": str(exc)}
        ok = bool(res.get("ok"))
        self._emit_event(
            "chat_post" if ok else "chat_failed",
            {"channel": res.get("posted_to") or channel, "content": message, "error": res.get("error")},
            team_id=team_id,
            assignment_id=assignment_id,
            turn_id=turn_id,
        )
        if ok:
            return True, f"Posted to {res.get('posted_to')}."
        return False, f"Not posted: {res.get('error') or 'unknown error'}"

    def _exec_hub_tool(self, name: str, args: Any, *, turn_id: str) -> str:
        """Pass a role tool to the Hub, which checks permission and does the work."""
        try:
            res = self.http.request_json(
                "POST",
                "/api/spoke/tool",
                {"name": name, "arguments": args, "turn_id": turn_id},
                timeout=120.0,
            )
            return str(res.get("result") or "Done.")
        except Exception as exc:
            return f"{name} may not have completed ({exc}). Check with a list tool before repeating it."

    def _resolve_local_path(self, raw_path: str) -> Path:
        p = Path(os.path.expanduser(raw_path.strip()))
        if not p.is_absolute():
            p = Path(self.shell.cwd) / p
        return p

    def _exec_artifact_put(self, args: dict[str, Any], *, turn_id: str) -> str:
        """Upload a file from local disk (0 LLM tokens) or inline text to the Hub team store."""
        target_path = str(args.get("path") or "").strip()
        if not target_path:
            return "artifact_put failed: path is required."
        file_path = str(args.get("file_path") or "").strip()
        description = str(args.get("description") or "").strip()
        if file_path:
            local = self._resolve_local_path(file_path)
            if not local.is_file():
                return f"artifact_put failed: local file not found: {local}"
            try:
                data = local.read_bytes()
            except OSError as exc:
                return f"artifact_put failed: could not read {local}: {exc}"
        elif "content" in args and args.get("content") is not None:
            data = str(args.get("content")).encode("utf-8")
        else:
            return "artifact_put failed: provide file_path (local file on disk) or content (inline text)."

        qs = urllib.parse.urlencode(
            {"path": target_path, "description": description, "turn_id": turn_id}
        )
        try:
            raw_resp, _ = self.http.request_bytes(
                "POST", f"/api/spoke/artifacts?{qs}", data=data, timeout=120.0
            )
            info = json.loads(raw_resp.decode("utf-8", errors="replace"))
        except Exception as exc:
            return f"artifact_put failed: {exc}"
        size_b = int(info.get("size_bytes") or len(data))
        size_s = f"{size_b} B" if size_b < 1024 else f"{size_b / 1024:.1f} KB"
        canon = info.get("canonical_path") or target_path
        rev = info.get("revision") or 1
        url = info.get("full_url") or info.get("url") or ""
        return f"Saved {canon} ({size_s}, rev {rev})." + (f" URL: {url}" if url else "")

    def _exec_artifact_get(self, args: dict[str, Any], *, turn_id: str) -> str:
        """Download a file directly to local disk (0 LLM tokens) or return short UTF-8 text inline."""
        target_path = str(args.get("path") or "").strip()
        if not target_path:
            return "artifact_get failed: path is required."
        file_path = str(args.get("file_path") or "").strip()
        qs = urllib.parse.urlencode({"path": target_path, "turn_id": turn_id})
        try:
            data, headers = self.http.request_bytes(
                "GET", f"/api/spoke/artifacts/download?{qs}", timeout=120.0
            )
        except Exception as exc:
            return f"artifact_get failed: {exc}"

        canon = headers.get("x-artifact-canonical-path") or target_path
        rev = headers.get("x-artifact-revision") or "1"
        ctype = headers.get("x-artifact-content-type") or "application/octet-stream"
        size_s = f"{len(data)} B" if len(data) < 1024 else f"{len(data) / 1024:.1f} KB"

        if file_path:
            local = self._resolve_local_path(file_path)
            try:
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(data)
            except OSError as exc:
                return f"artifact_get failed: could not write {local}: {exc}"
            return f"Downloaded {canon} ({size_s}, rev {rev}) -> {local}"

        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return (
                f"{canon} is binary ({ctype}, {size_s}, rev {rev}). "
                "Pass file_path='/tmp/...' to download it directly to disk."
            )
        if len(text) > 16000:
            return (
                f"{canon} is {size_s} ({len(text)} chars, rev {rev}), which exceeds inline display. "
                "Pass file_path='/tmp/...' to download directly to disk without spending context tokens."
            )
        return f"=== {canon} (rev {rev}, {size_s}) ===\n{text}"

    def _exec_memory_tool(
        self, args: dict[str, Any], *, team_id: str, assignment_id: str, turn_id: str
    ) -> str:
        action = str(args.get("action") or "list")
        scope = str(args.get("scope") or "agent")
        key = str(args.get("key") or "").strip()
        value = str(args.get("value") or "")
        res = self.http.request_json(
            "POST",
            "/api/spoke/memories",
            {
                "action": action,
                "scope": scope,
                "key": key,
                "value": value,
                "assignment_id": assignment_id,
            },
            timeout=20.0,
        )
        self._emit_event(
            "memory_op",
            {"action": action, "scope": scope, "key": key},
            team_id=team_id,
            assignment_id=assignment_id,
            turn_id=turn_id,
        )
        if action == "list":
            items = res.get("memories") or []
            if not items:
                return f"No {scope} memories stored."
            return "\n".join(f"- {m['key']}: {m['value']}" for m in items)
        return str(res.get("message") or f"Memory {action} ok.")

    # ------------------------------------------------------------------
    # Main Run & Reconnect Loop
    # ------------------------------------------------------------------

    def run_forever(self) -> None:
        self.ensure_enrolled()
        worker = threading.Thread(target=self._worker_loop, name="spoke-worker", daemon=True)
        worker.start()

        backoff = 1.0
        while not self._stop_event.is_set():
            ws_base = self.hub_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
            ws_url = f"{ws_base}/ws/spoke?token={urllib.parse.quote(self.machine_token)}"
            ws = MiniWSClient(ws_url, timeout=15.0)
            try:
                ws.connect()
                self._ws = ws
                backoff = 1.0
                ws.send_json(
                    {
                        "type": "hello",
                        "machine_id": self.machine_id,
                        "hostname": self.hostname,
                        "os_info": self.os_info,
                        "arch": self.arch,
                    }
                )
                last_hb = time.monotonic()
                while not self._stop_event.is_set():
                    frame = ws.recv_json(timeout=2.0)
                    if frame is not None:
                        self._on_hub_frame(frame)
                    if time.monotonic() - last_hb >= 15.0:
                        ws.send_json(
                            {
                                "type": "heartbeat",
                                "os_info": self.os_info,
                                "arch": self.arch,
                            }
                        )
                        last_hb = time.monotonic()
            except Exception as exc:
                if not self._stop_event.is_set():
                    _log(f"WebSocket disconnected ({exc}); reconnecting in {backoff:.1f}s...")
            finally:
                ws.close()
                self._ws = None

            if not self._stop_event.is_set():
                time.sleep(backoff + random.uniform(0.0, 0.5))
                backoff = min(backoff * 2.0, 30.0)

    def stop(self) -> None:
        self._stop_event.set()
        self._cancel_self_wake()
        if self._ws is not None:
            self._ws.close()


def _run_wake_cli(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Send a self-wake request to the Hub for this machine (for cron/systemd timers)."""
    candidate_states: list[Path] = []
    if args.state_file:
        candidate_states.append(Path(args.state_file))
    if cfg.get("state_file"):
        candidate_states.append(Path(str(cfg["state_file"])))
    if args.config:
        candidate_states.append(Path(args.config).with_name("state.json"))
    candidate_states.extend(
        [
            Path("/etc/swarm-spoke/state.json"),
            Path("/var/lib/swarm-spoke/state.json"),
            Path.home() / ".swarm-spoke-state.json",
        ]
    )

    state: dict[str, Any] = {}
    for st_path in candidate_states:
        if st_path.exists():
            try:
                loaded = json.loads(st_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state = loaded
                    break
            except Exception:
                continue

    hub_url = (
        args.hub_url
        or str(state.get("hub_url") or "")
        or str(cfg.get("hub_url") or "")
        or os.environ.get("SWARM_HUB_URL", "")
    ).strip()
    machine_token = (
        args.machine_token
        or str(state.get("machine_token") or "")
        or str(cfg.get("machine_token") or "")
        or os.environ.get("SWARM_MACHINE_TOKEN", "")
    ).strip()

    if not hub_url:
        sys.stderr.write("ERROR: Could not determine Hub URL for --wake (pass --hub-url or --config).\n")
        return 2
    if not machine_token:
        sys.stderr.write("ERROR: Could not find enrolled machine_token for --wake (pass --state-file or --machine-token).\n")
        return 2

    client = HubHTTPClient(hub_url, machine_token)
    try:
        resp = client.request_json("POST", "/api/spoke/wake", {"note": str(args.wake)}, timeout=15.0)
    except Exception as exc:
        sys.stderr.write(f"ERROR: Self-wake failed: {exc}\n")
        return 1
    sent = bool(resp.get("sent"))
    asg_id = resp.get("assignment_id") or ""
    if sent:
        sys.stdout.write(f"Wake sent to assignment {asg_id}.\n")
    else:
        sys.stdout.write(f"Wake accepted for assignment {asg_id} (not delivered; team paused or spoke offline).\n")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Swarm Harness Zero-Dep Machine Spoke")
    parser.add_argument("--config", help="Path to JSON config file (e.g. /etc/swarm-spoke/config.json)")
    parser.add_argument("--hub-url", help="Swarm Hub base URL (e.g. http://10.0.0.5:8780)")
    parser.add_argument("--token", default="", help="Pool enrollment token")
    parser.add_argument("--machine-id", default="", help="Explicit machine ID (auto-derived if omitted)")
    parser.add_argument("--machine-token", default="", help="Pre-issued machine auth token")
    parser.add_argument("--label", default="", help="Friendly display label for this machine")
    parser.add_argument("--tags", default="", help="Comma-separated tags (e.g. dotnet,debug-vm)")
    parser.add_argument("--description", default="", help="Machine role/topology description")
    parser.add_argument("--state-file", default="", help="Path to persist enrolled machine credentials")
    parser.add_argument("--workdir", default="", help="Initial working directory for bash tool")
    parser.add_argument(
        "--wake",
        default=None,
        help="Send a self-wake message to this machine's running agent via the Hub and exit (for cron/systemd timers)",
    )
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    cfg_path = Path(args.config) if args.config else Path("/etc/swarm-spoke/config.json")
    if cfg_path.exists() and (args.config or args.wake is not None):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    if args.wake is not None:
        sys.exit(_run_wake_cli(args, cfg))

    hub_url = args.hub_url or cfg.get("hub_url") or os.environ.get("SWARM_HUB_URL", "")
    if not hub_url:
        sys.stderr.write("ERROR: --hub-url (or config.json hub_url) is required.\n")
        sys.exit(2)

    raw_tags = args.tags.split(",") if args.tags else cfg.get("tags", [])
    tags = [t.strip() for t in raw_tags if t and t.strip()]

    default_state = (
        str(Path(args.config).with_name("state.json"))
        if args.config
        else str(Path.home() / ".swarm-spoke-state.json")
    )

    daemon = SpokeDaemon(
        hub_url=hub_url,
        enrollment_token=args.token or cfg.get("enrollment_token", ""),
        machine_id=args.machine_id or cfg.get("machine_id", ""),
        machine_token=args.machine_token or cfg.get("machine_token", ""),
        label=args.label or cfg.get("label", ""),
        tags=tags,
        description=args.description or cfg.get("description", ""),
        state_file=args.state_file or cfg.get("state_file", default_state),
        workdir=args.workdir or cfg.get("workdir") or None,
    )

    def _sig_handler(_signum: int, _frame: Any) -> None:
        _log("Shutting down...")
        daemon.stop()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    daemon.run_forever()


if __name__ == "__main__":
    main()
