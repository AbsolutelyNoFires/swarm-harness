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
                "(survives VM teardown). scope='agent' is portable personality memory "
                "(persists across VMs and is shared if multiple machines use the same personality; "
                "prefix keys with hostname if machine-specific); scope='team' is shared across the current team."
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
                "Post a message to the team's <swarm> chat channel. Use @callsign to "
                "directly alert/wake a teammate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Concise, actionable message for the team.",
                    }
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
                    "wake_after_seconds": {"type": "integer"},
                },
            },
        },
    },
]

_TOOL_PROMPT_DOCS = """Available tools:
1. bash(command, timeout_seconds=120, workdir=None) — run a real bash command on this machine.
2. memory(action="list"|"set"|"delete", key="", value="", scope="agent"|"team") — manage durable Hub-synced memories.
3. send_chat(message) — post to the team <swarm> chat channel (use @callsign to mention teammates).
4. end_turn(status="idle"|"waiting"|"done", summary="", wake_after_seconds=None) — end this turn and release the GPU.

To invoke tools (when not using native function calls), output a JSON object:
{"tool": "bash", "arguments": {"command": "uname -a"}}
or multiple calls:
{"tool_calls": [{"tool": "send_chat", "arguments": {"message": "Done!"}}, {"tool": "end_turn", "arguments": {"status": "done"}}]}"""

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
        self.cwd = initial_cwd or os.getcwd()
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
    inter-turn <swarm_update> deltas are strictly appended to the tail until the context
    budget hits `compaction_threshold`, at which point a fresh Epoch is opened.
    """

    def __init__(self) -> None:
        self.epoch: int = 0
        self.messages: list[dict[str, Any]] = []
        self.last_chat_seq: int = 0
        self.recent_actions: list[str] = []
        self._last_actual_prompt_tokens: int | None = None
        self._last_actual_msg_count: int = 0

    def reset(self) -> None:
        self.epoch = 0
        self.messages = []
        self.last_chat_seq = 0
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
        """Build immutable Block 0 (system) and opening <swarm_channel> user message."""
        self.epoch += 1
        asg = bundle["assignment"]
        team = bundle["team"]
        pers = bundle["personality"]
        mach = bundle["machine"]
        topology = bundle.get("topology", [])
        memories = bundle.get("memories", {})
        rt_cfg = bundle.get("runtime_config", {})
        tool_mode = rt_cfg.get("llm_tool_mode", "auto")

        # --- Block 0: Immutable System Prefix (NO ticking clocks or mutable counters!) ---
        sys_sections: list[str] = []
        sys_sections.append(
            f"You are @{asg['callsign']} ({pers['name']}"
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
            role_part = f" ({peer['personality_role']})" if peer.get("personality_role") else ""
            team_lines.append(
                f"- @{peer['callsign']}{self_tag}: {peer['personality_name']}{role_part} "
                f"on `{peer.get('machine_label') or peer.get('machine_hostname')}`{desc_part}"
            )
        sys_sections.append("\n".join(team_lines))

        agent_mems = memories.get("agent") or []
        team_mems = memories.get("team") or []
        self_mach_id = mach.get("id") or ""
        mem_lines = ["## Persistent Memories (Hub-Synced)"]
        if agent_mems:
            mem_lines.append("### Personal / Personality Memories (portable across VMs)")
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
            mem_lines.append("### Personal / Personality Memories\n- (none saved yet)")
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
            "- You operate directly on your assigned machine using `bash`. There is no interactive user at the keyboard; the `<swarm>` chat channel connects you to your teammates and the remote operator.",
            "- Chain as many `bash` and `memory` calls as needed during your turn to gather real evidence and make progress.",
            "- Save durable discoveries, environment details, or learned lessons with `memory` so they persist if your VM is destroyed.",
            "- Communicate concise, evidence-backed updates with `send_chat`. Mention `@callsign` when asking a specific peer to act.",
            "- Always call `end_turn` when finished with this cycle so other agents can use the GPU. Use `status='done'` when your subtask is finished.",
        ]
        if tool_mode in ("auto", "json_prompt"):
            harness_rules.append("\n" + _TOOL_PROMPT_DOCS)
        sys_sections.append("\n".join(harness_rules))

        system_prompt = "\n\n".join(sys_sections)

        # --- Opening <swarm_channel> message ---
        history = bundle.get("chat_history") or []
        max_seq = self.last_chat_seq
        chat_lines: list[str] = []
        for msg in history[-40:]:
            seq = int(msg.get("team_seq") or 0)
            if seq > max_seq:
                max_seq = seq
            sender = msg.get("sender_name", "unknown")
            stype = msg.get("sender_type", "")
            prefix = f"@{sender}" if stype in ("agent", "operator") else f"[{sender}]"
            chat_lines.append(f"[#{seq}] {prefix}: {msg.get('content', '')}")
        self.last_chat_seq = max_seq

        opening_parts: list[str] = []
        if prior_digest:
            opening_parts.append(
                f"<previous_epoch_digest>\n{prior_digest.strip()}\n</previous_epoch_digest>"
            )
        channel_body = "\n".join(chat_lines) if chat_lines else "(No chat messages yet — begin initial mission assessment.)"
        opening_parts.append(
            f'<swarm_channel team="{team.get("name", "")}" epoch="{self.epoch}">\n'
            f"{channel_body}\n"
            f"</swarm_channel>\n"
            "Proceed with your work using your tools, post concise findings with `send_chat`, and call `end_turn` when ready."
        )

        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(opening_parts)},
        ]
        self._last_actual_prompt_tokens = None
        self._last_actual_msg_count = 0

    def format_mid_turn_update(
        self,
        new_messages: list[dict[str, Any]],
        *,
        topology_note: str = "",
    ) -> str:
        """Consume fresh chat/topology deltas arriving mid-turn without breaking tool alternation."""
        fresh: list[dict[str, Any]] = []
        for msg in new_messages:
            seq = int(msg.get("team_seq") or 0)
            if seq > self.last_chat_seq:
                fresh.append(msg)
                self.last_chat_seq = seq

        lines: list[str] = []
        if topology_note:
            lines.append(f"[Topology Update] {topology_note}")
        for msg in fresh:
            seq = int(msg.get("team_seq") or 0)
            sender = msg.get("sender_name", "unknown")
            stype = msg.get("sender_type", "")
            prefix = f"@{sender}" if stype in ("agent", "operator") else f"[{sender}]"
            lines.append(f"[#{seq}] {prefix}: {msg.get('content', '')}")

        if not lines:
            return ""
        seq_attr = (
            f' seq_range="{fresh[0]["team_seq"]}..{fresh[-1]["team_seq"]}"'
            if fresh
            else ""
        )
        return (
            f'<swarm_update reason="mid_turn"{seq_attr}>\n'
            + "\n".join(lines)
            + "\n</swarm_update>"
        )

    def append_swarm_update(
        self,
        new_messages: list[dict[str, Any]],
        *,
        reason: str = "new_chat",
        topology_note: str = "",
    ) -> bool:
        """Strictly append a <swarm_update> user delta without mutating prior messages."""
        fresh: list[dict[str, Any]] = []
        for msg in new_messages:
            seq = int(msg.get("team_seq") or 0)
            if seq > self.last_chat_seq:
                fresh.append(msg)
                self.last_chat_seq = seq

        lines: list[str] = []
        if topology_note:
            lines.append(f"[Topology Update] {topology_note}")
        for msg in fresh:
            seq = int(msg.get("team_seq") or 0)
            sender = msg.get("sender_name", "unknown")
            stype = msg.get("sender_type", "")
            prefix = f"@{sender}" if stype in ("agent", "operator") else f"[{sender}]"
            lines.append(f"[#{seq}] {prefix}: {msg.get('content', '')}")

        if not lines and reason in ("operator_nudge", "self_timer", "team_start", "reconnect_sync"):
            lines.append(f"[Wake signal: {reason}. Check your work, post updates if needed, and call end_turn.]")

        if not lines:
            return False

        seq_attr = (
            f' seq_range="{fresh[0]["team_seq"]}..{fresh[-1]["team_seq"]}"'
            if fresh
            else ""
        )
        block = (
            f'<swarm_update reason="{reason}"{seq_attr}>\n'
            + "\n".join(lines)
            + "\n</swarm_update>"
        )
        self.messages.append({"role": "user", "content": block})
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


class HubHTTPClient:
    """Thin stdlib HTTP JSON client for Hub enrollment, proxy LLM calls, and sync APIs."""

    def __init__(self, hub_url: str, machine_token: str = "") -> None:
        self.hub_url = hub_url.rstrip("/")
        self.machine_token = machine_token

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
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {err_body}") from exc
        except urllib.error.URLError as exc:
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
        self._pending_messages: list[dict[str, Any]] = []
        self._wake_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._self_wake_timer: threading.Timer | None = None
        self._consecutive_no_tool_turns: int = 0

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

    def _save_persisted_identity(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(
                json.dumps(
                    {
                        "machine_id": self.machine_id,
                        "machine_token": self.machine_token,
                        "hub_url": self.hub_url,
                    },
                    indent=2,
                ),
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
                "last_chat_seq": self.ctx.last_chat_seq,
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

    def _cancel_self_wake(self) -> None:
        if self._self_wake_timer is not None:
            self._self_wake_timer.cancel()
            self._self_wake_timer = None

    def _schedule_self_wake(self, delay_seconds: int, assignment_id: str, gen: int) -> None:
        self._cancel_self_wake()
        bounded = max(5, min(int(delay_seconds), 3600))

        def _fire() -> None:
            with self._state_lock:
                if self._assignment_gen != gen or self._paused:
                    return
            self._wake_queue.put(
                {
                    "assignment_id": assignment_id,
                    "reason": "self_timer",
                    "priority": "normal",
                    "messages": [],
                }
            )

        t = threading.Timer(bounded, _fire)
        t.daemon = True
        t.start()
        self._self_wake_timer = t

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
                    new_asg_id = bundle["assignment"]["id"]
                    self._bundle = bundle
                    self._paused = bool(
                        bundle.get("runtime_config", {}).get("global_paused", False)
                    ) or (bundle.get("team", {}).get("status") == "paused")
                    if prev_asg_id != new_asg_id or not self.ctx.messages:
                        self._assignment_gen += 1
                        self._consecutive_no_tool_turns = 0
                        self._pending_messages = []
                        self._pending_topology_note = ""
                        self.ctx.reset()
                        self.ctx.start_epoch(bundle, cwd=self.shell.cwd)
                _log(
                    f"Assigned to team '{bundle['team']['name']}' as @{bundle['assignment']['callsign']} "
                    f"({bundle['personality']['name']})"
                )
        elif ftype == "unassign":
            with self._state_lock:
                self._assignment_gen += 1
                self._bundle = None
                self._pending_messages = []
                self._pending_topology_note = ""
                self.ctx.reset()
            self._cancel_self_wake()
            _log("Unassigned from team — returned to unassigned labor pool")
        elif ftype == "pause":
            with self._state_lock:
                self._paused = True
            self._cancel_self_wake()
            _log("Paused by Hub")
        elif ftype == "resume":
            with self._state_lock:
                self._paused = False
            _log("Resumed by Hub")
        elif ftype == "topology_update":
            topo = frame.get("topology")
            if isinstance(topo, list):
                with self._state_lock:
                    if self._bundle is not None:
                        self._bundle["topology"] = topo
                        names = ", ".join(
                            f"@{p['callsign']}({p.get('machine_label') or p.get('machine_hostname')})"
                            for p in topo
                        )
                        self._pending_topology_note = f"Current team roster: {names}"
        elif ftype == "wake":
            msgs = frame.get("messages")
            if isinstance(msgs, list) and msgs:
                with self._state_lock:
                    self._pending_messages.extend(msgs)
            self._wake_queue.put(
                {
                    "assignment_id": frame.get("assignment_id"),
                    "reason": frame.get("reason", "new_chat"),
                    "priority": frame.get("priority", "normal"),
                    "messages": msgs if isinstance(msgs, list) else [],
                }
            )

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
            priority = wake.get("priority", "normal")
            reason = wake.get("reason", "new_chat")
            while True:
                try:
                    extra = self._wake_queue.get_nowait()
                    if extra.get("priority") == "high":
                        priority = "high"
                        reason = extra.get("reason", reason)
                except queue.Empty:
                    break

            try:
                self._run_turn(reason=reason, priority=priority)
            except Exception as exc:
                _log(f"Error during agent turn: {exc}")
                with self._state_lock:
                    bundle = self._bundle
                if bundle:
                    self._emit_state(bundle["assignment"]["id"], "error", str(exc))
                    self._emit_event(
                        "error",
                        {"message": str(exc)},
                        team_id=bundle["team"]["id"],
                        assignment_id=bundle["assignment"]["id"],
                    )

    def _run_turn(self, *, reason: str, priority: str) -> None:
        with self._state_lock:
            if self._paused or self._bundle is None:
                return
            bundle = self._bundle
            gen = self._assignment_gen
            pending_msgs = list(self._pending_messages)
            self._pending_messages.clear()
            topo_note = self._pending_topology_note
            self._pending_topology_note = ""

        asg = bundle["assignment"]
        team = bundle["team"]
        rt_cfg = bundle.get("runtime_config", {})
        asg_id = asg["id"]
        team_id = team["id"]
        callsign = asg["callsign"]

        # Check anti-runaway cap for general non-mention chatter
        max_no_tool = int(rt_cfg.get("max_auto_replies_without_tool", 2))
        if (
            priority != "high"
            and reason == "new_chat"
            and self._consecutive_no_tool_turns >= max_no_tool
        ):
            _log(f"Skipping auto-wake (no-tool reply cap {max_no_tool} reached)")
            return

        # Fetch fresh bundle & compact ONLY when context exceeds threshold
        ctx_window = int(rt_cfg.get("context_window", 32768))
        compact_thresh = float(rt_cfg.get("compaction_threshold", 0.75))
        if not self.ctx.messages:
            self.ctx.start_epoch(bundle, cwd=self.shell.cwd)
        elif self.ctx.needs_compaction(ctx_window, compact_thresh):
            _log(
                f"Context ~{self.ctx.estimate_tokens()} tok >= {int(ctx_window * compact_thresh)}; compacting into new Epoch"
            )
            digest = self.ctx.build_compaction_digest()
            try:
                fresh = self.http.request_json("GET", "/api/spoke/bundle", timeout=20.0)
                if fresh and fresh.get("assignment"):
                    bundle = fresh
                    with self._state_lock:
                        if self._assignment_gen == gen:
                            self._bundle = fresh
            except Exception as exc:
                _log(f"Could not refresh bundle before compaction: {exc}")
            self.ctx.start_epoch(bundle, cwd=self.shell.cwd, prior_digest=digest)
            self._emit_event(
                "compaction",
                {"epoch": self.ctx.epoch, "estimated_tokens": self.ctx.estimate_tokens()},
                team_id=team_id,
                assignment_id=asg_id,
            )
            # Pending msgs were already fetched in fresh bundle chat_history
            pending_msgs = []
            topo_note = ""

        # Append delta update if this is Turn 2+ (after initial opening message)
        if len(self.ctx.messages) > 2:
            appended = self.ctx.append_swarm_update(
                pending_msgs, reason=reason, topology_note=topo_note
            )
            if not appended and reason in ("new_chat", "mention", "operator_message"):
                return

        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        max_steps = int(rt_cfg.get("max_steps_per_turn", 12))
        llm_timeout = float(rt_cfg.get("llm_timeout_seconds", 600.0)) + 60.0
        auto_post_plain = bool(rt_cfg.get("auto_post_plain_reply", True))

        self._emit_state(asg_id, "queued", f"Waiting for GPU ({reason})")
        self._emit_event(
            "turn_start",
            {
                "reason": reason,
                "priority": priority,
                "epoch": self.ctx.epoch,
                "estimated_tokens": self.ctx.estimate_tokens(),
            },
            team_id=team_id,
            assignment_id=asg_id,
            turn_id=turn_id,
        )

        end_status = "idle"
        wake_after: int | None = None
        used_action_tool = False
        steps_run = 0
        sent_chats_this_turn: set[str] = set()
        duplicate_chat_hits = 0

        try:
            for step in range(1, max_steps + 1):
                with self._state_lock:
                    if self._stop_event.is_set() or self._paused or self._assignment_gen != gen:
                        break

                steps_run = step
                # Report queued before POST; Hub transitions state -> crunching once GPU slot is acquired
                self._emit_state(asg_id, "queued", f"Requesting GPU (step {step}/{max_steps})")

                llm_payload: dict[str, Any] = {
                    "model": rt_cfg.get("llm_model") or "default",
                    "messages": self.ctx.messages,
                    "tools": SPOKE_TOOLS_SCHEMA,
                    "temperature": rt_cfg.get("temperature", 0.4),
                    "max_tokens": rt_cfg.get("max_tokens", 2048),
                }
                headers = {
                    "X-Swarm-Machine-Id": self.machine_id,
                    "X-Swarm-Team-Id": team_id,
                    "X-Swarm-Assignment-Id": asg_id,
                    "X-Swarm-Turn-Id": turn_id,
                    "X-Swarm-Step-Index": str(step),
                    "X-Swarm-Priority": "0" if priority == "high" else "1",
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
                msg = choices[0].get("message", {}) if choices else {}
                content = str(msg.get("content") or "").strip()
                tool_calls = msg.get("tool_calls") or []

                self.ctx.append_assistant(content, tool_calls if tool_calls else None)

                if not tool_calls:
                    cleaned = _THINK_STRIP_RE.sub("", content).strip()
                    if cleaned and auto_post_plain:
                        self._post_chat(cleaned, team_id=team_id, assignment_id=asg_id, turn_id=turn_id)
                    break

                self._emit_state(asg_id, "running_tool", f"Executing {len(tool_calls)} tool(s)")
                should_end = False

                for tc in tool_calls:
                    tc_id = str(tc.get("id") or f"call_{step}")
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}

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
                        if not chat_text:
                            self.ctx.append_tool_result(
                                tc_id, "send_chat", "Ignored empty chat message."
                            )
                        elif chat_text in sent_chats_this_turn:
                            duplicate_chat_hits += 1
                            self.ctx.append_tool_result(
                                tc_id,
                                "send_chat",
                                "Duplicate message suppressed (you already posted this exact message in this turn). Call `end_turn` now.",
                            )
                            if duplicate_chat_hits >= 2:
                                should_end = True
                        else:
                            sent_chats_this_turn.add(chat_text)
                            seq = self._post_chat(
                                chat_text, team_id=team_id, assignment_id=asg_id, turn_id=turn_id
                            )
                            self.ctx.append_tool_result(
                                tc_id,
                                "send_chat",
                                f"Posted to <swarm> chat as message #{seq}. If you have no more bash or memory commands to run right now, call `end_turn`.",
                            )

                    elif tname == "end_turn":
                        st = str(args.get("status") or "idle")
                        if st in ("idle", "waiting", "done"):
                            end_status = st
                        if args.get("wake_after_seconds") is not None:
                            try:
                                wake_after = int(args["wake_after_seconds"])
                            except (TypeError, ValueError):
                                wake_after = None
                        summary = str(args.get("summary") or "")
                        self.ctx.append_tool_result(
                            tc_id, "end_turn", f"Turn ended ({end_status}). {summary}".strip()
                        )
                        should_end = True

                    else:
                        self.ctx.append_tool_result(
                            tc_id, tname or "unknown", f"Unknown tool: {tname}"
                        )

                if should_end:
                    break

                # Inject any new chat/topology messages that arrived while we ran tools
                # (or while our GPU lease was preempted during a long bash command)
                if step < max_steps:
                    with self._state_lock:
                        mid_msgs = list(self._pending_messages)
                        self._pending_messages.clear()
                        mid_topo = self._pending_topology_note
                        self._pending_topology_note = ""
                    if mid_msgs or mid_topo:
                        mid_block = self.ctx.format_mid_turn_update(
                            mid_msgs, topology_note=mid_topo
                        )
                        if mid_block:
                            self.ctx.append_to_last_tool_result(mid_block)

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
            else:
                self._consecutive_no_tool_turns += 1

        finally:
            # Always release GPU Turn Lease on Hub
            self._ws_send({"type": "turn_release", "turn_id": turn_id})
            try:
                self.http.request_json(
                    "POST", f"/api/spoke/turns/{turn_id}/release", {}, timeout=10.0
                )
            except Exception:
                pass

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
            final_state = "done" if end_status == "done" else "idle"
            self._emit_state(asg_id, final_state, "")
            if wake_after is not None and wake_after > 0:
                self._schedule_self_wake(wake_after, asg_id, gen)

    def _post_chat(
        self, message: str, *, team_id: str, assignment_id: str, turn_id: str
    ) -> int:
        res = self.http.request_json(
            "POST",
            "/api/spoke/chat",
            {"content": message, "assignment_id": assignment_id},
            timeout=20.0,
        )
        seq = int(res.get("team_seq") or 0)
        if seq > self.ctx.last_chat_seq:
            self.ctx.last_chat_seq = seq
        self._emit_event(
            "chat_post",
            {"team_seq": seq, "content": message},
            team_id=team_id,
            assignment_id=assignment_id,
            turn_id=turn_id,
        )
        return seq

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
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.config:
        cfg_path = Path(args.config)
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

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
