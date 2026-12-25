"""Message normalization, thinking extraction, dual tool-call parsing, and timings for local LLMs."""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think\b[^>]*>(.*)$", re.IGNORECASE | re.DOTALL)
_ARG_KEYS = ("arguments", "args", "parameters", "params", "input")


def resolve_format_mode(configured_mode: str, model_name: str = "") -> str:
    """Resolve 'auto' format mode from the target model name."""
    if configured_mode and configured_mode != "auto":
        return configured_mode
    lower = (model_name or "").lower()
    if "gemma" in lower:
        return "gemma_strict"
    if "qwen" in lower:
        return "qwen"
    return "standard"


def content_to_str(content: Any) -> str:
    """Convert OpenAI message content (str, None, or list of blocks) to string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return str(content)


def _merge_consecutive_text_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge adjacent plain messages of the same role to satisfy strict alternation templates."""
    merged: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        is_plain = role in ("system", "user", "assistant") and not msg.get("tool_calls")
        if (
            merged
            and is_plain
            and merged[-1].get("role") == role
            and not merged[-1].get("tool_calls")
        ):
            prev_text = content_to_str(merged[-1].get("content"))
            curr_text = content_to_str(msg.get("content"))
            if prev_text and curr_text:
                merged[-1] = {**merged[-1], "content": f"{prev_text}\n\n{curr_text}"}
            elif curr_text:
                merged[-1] = {**merged[-1], "content": curr_text}
        else:
            merged.append(dict(msg))
    return merged


def normalize_messages(
    messages: list[dict[str, Any]],
    format_mode: str = "standard",
    *,
    disable_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Normalize canonical OpenAI messages for Gemma, Qwen, or standard templates.

    Preserves prefix stability so local llama.cpp KV-cache reuse remains high across
    multi-step tool loops and multi-turn conversations.
    """
    copied = [dict(m) for m in messages]
    if not copied:
        return []

    if format_mode == "gemma_strict":
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for msg in copied:
            role = msg.get("role", "user")
            text = content_to_str(msg.get("content")).strip()
            if role == "system":
                if text:
                    system_parts.append(text)
            elif role == "tool":
                label = msg.get("name") or msg.get("tool_call_id") or "tool"
                converted.append(
                    {"role": "user", "content": f"Tool result ({label}):\n{text}"}
                )
            elif role == "assistant":
                tcs = msg.get("tool_calls")
                if tcs:
                    tc_json = json.dumps(
                        [
                            {
                                "tool": tc.get("function", {}).get("name")
                                or tc.get("name", ""),
                                "arguments": _coerce_arguments(
                                    tc.get("function", {}).get("arguments")
                                    if isinstance(tc.get("function"), dict)
                                    else tc.get("arguments")
                                ),
                            }
                            for tc in tcs
                            if isinstance(tc, dict)
                        ]
                    )
                    combined = f"{text}\n{tc_json}".strip() if text else tc_json
                    converted.append({"role": "assistant", "content": combined})
                else:
                    converted.append({"role": "assistant", "content": text})
            else:
                converted.append({"role": "user", "content": text})

        merged = _merge_consecutive_text_messages(converted)
        if system_parts:
            sys_block = "\n\n".join(system_parts)
            if merged and merged[0]["role"] == "user":
                first_body = merged[0]["content"]
                merged[0] = {
                    "role": "user",
                    "content": (
                        f"{sys_block}\n\n{first_body}" if first_body else sys_block
                    ),
                }
            else:
                merged.insert(0, {"role": "user", "content": sys_block})
        return merged

    # standard / qwen modes
    has_native_tools = any(
        m.get("role") == "tool" or bool(m.get("tool_calls")) for m in copied
    )
    normalized = copied if has_native_tools else _merge_consecutive_text_messages(copied)

    if disable_thinking:
        sys_idx = next(
            (i for i, m in enumerate(normalized) if m.get("role") == "system"),
            None,
        )
        if sys_idx is not None:
            sys_content = content_to_str(normalized[sys_idx].get("content"))
            if "/no_think" not in sys_content:
                normalized[sys_idx] = {
                    **normalized[sys_idx],
                    "content": (
                        f"/no_think\n{sys_content}" if sys_content else "/no_think"
                    ),
                }
        else:
            normalized.insert(0, {"role": "system", "content": "/no_think"})

    return normalized


def extract_thinking_and_content(message: dict[str, Any]) -> tuple[str, str]:
    """Extract all thinking/reasoning traces and cleaned assistant prose."""
    thinking_parts: list[str] = []

    for key in ("reasoning_content", "reasoning"):
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            thinking_parts.append(val.strip())

    raw_content = content_to_str(message.get("content"))
    if raw_content:
        for match in _THINK_BLOCK_RE.finditer(raw_content):
            block = match.group(1).strip()
            if block:
                thinking_parts.append(block)
        without_closed = _THINK_BLOCK_RE.sub("", raw_content)
        unclosed = _THINK_UNCLOSED_RE.search(without_closed)
        if unclosed:
            tail = unclosed.group(1).strip()
            if tail:
                thinking_parts.append(tail)
        cleaned = _THINK_UNCLOSED_RE.sub("", without_closed).strip()
    else:
        cleaned = ""

    return "\n\n".join(thinking_parts), cleaned


def _coerce_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _parse_single_json_call(item: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(item, dict):
        return None

    fn = item.get("function")
    if isinstance(fn, dict):
        fn_name = fn.get("name")
        if isinstance(fn_name, str) and fn_name.strip():
            raw_args: Any = {}
            for key in _ARG_KEYS:
                if key in fn:
                    raw_args = fn[key]
                    break
            return fn_name.strip(), _coerce_arguments(raw_args)

    tool_val = item.get("tool")
    if isinstance(tool_val, str) and tool_val.strip():
        raw_args = {}
        for key in _ARG_KEYS:
            if key in item:
                raw_args = item[key]
                break
        return tool_val.strip(), _coerce_arguments(raw_args)

    name_val = item.get("name")
    if isinstance(name_val, str) and name_val.strip():
        has_arg_key = any(k in item for k in _ARG_KEYS)
        if has_arg_key or set(item.keys()) <= {"name", "id", "type"}:
            raw_args = {}
            for key in _ARG_KEYS:
                if key in item:
                    raw_args = item[key]
                    break
            return name_val.strip(), _coerce_arguments(raw_args)

    return None


def _extract_calls_from_obj(obj: Any) -> list[tuple[str, dict[str, Any]]]:
    results: list[tuple[str, dict[str, Any]]] = []
    if isinstance(obj, dict):
        for container_key in ("tool_calls", "actions"):
            container = obj.get(container_key)
            if isinstance(container, list):
                for entry in container:
                    parsed = _parse_single_json_call(entry)
                    if parsed is not None:
                        results.append(parsed)
                if results:
                    return results
        single = _parse_single_json_call(obj)
        if single is not None:
            results.append(single)
    elif isinstance(obj, list):
        for entry in obj:
            parsed = _parse_single_json_call(entry)
            if parsed is not None:
                results.append(parsed)
    return results


def extract_json_tool_calls(
    text: str, *, allowed_names: set[str] | None = None
) -> list[dict[str, Any]]:
    """Extract JSON tool calls from text and normalize into OpenAI tool_calls format."""
    if not text:
        return []
    decoder = json.JSONDecoder()
    extracted: list[tuple[str, dict[str, Any]]] = []
    idx = 0
    length = len(text)
    while idx < length:
        if text[idx] in "{[":
            try:
                obj, end_idx = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                idx += 1
                continue
            calls = _extract_calls_from_obj(obj)
            if calls:
                for name, args in calls:
                    if allowed_names is None or name in allowed_names:
                        extracted.append((name, args))
            idx = end_idx
        else:
            idx += 1

    return [
        {
            "id": f"call_json_{i}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args),
            },
        }
        for i, (name, args) in enumerate(extracted, start=1)
    ]


def _format_native_arguments(raw_args: Any) -> str:
    """Serialize valid dict/JSON tool arguments, preserving malformed strings verbatim.

    Preserving malformed/truncated JSON strings (instead of silently coercing them to "{}")
    lets the Spoke detect truncation (e.g. finish_reason="length") and report an actionable
    error back to the model instead of running a tool with empty arguments.
    """
    if isinstance(raw_args, dict):
        return json.dumps(raw_args)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return "{}"
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return json.dumps(parsed)
        except json.JSONDecodeError:
            return raw_args
        return raw_args
    return "{}"


def extract_tool_calls(
    message: dict[str, Any],
    clean_content: str,
    *,
    tool_mode: str = "auto",
    allowed_names: set[str] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Return (openai_style_tool_calls, came_from_native)."""
    native_raw = message.get("tool_calls")
    if isinstance(native_raw, list) and native_raw:
        normalized: list[dict[str, Any]] = []
        for idx, tc in enumerate(native_raw, start=1):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or tc.get("name") or ""
            if not name:
                continue
            args_str = _format_native_arguments(fn.get("arguments", tc.get("arguments", {})))
            normalized.append(
                {
                    "id": str(tc.get("id") or f"call_nat_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(name),
                        "arguments": args_str,
                    },
                }
            )
        if normalized:
            return normalized, True

    if tool_mode == "native":
        return [], False

    parsed = extract_json_tool_calls(clean_content, allowed_names=allowed_names)
    return parsed, False


def extract_usage_and_timings(data: dict[str, Any]) -> dict[str, Any]:
    """Extract prompt/completion/KV-cache token counts and llama.cpp timings."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")

    cache_tokens: int | None = None
    if "cache_n" in timings and timings["cache_n"] is not None:
        cache_tokens = int(timings["cache_n"])
    elif isinstance(usage.get("prompt_tokens_details"), dict):
        cached = usage["prompt_tokens_details"].get("cached_tokens")
        if cached is not None:
            cache_tokens = int(cached)

    if prompt_tokens is None and "prompt_n" in timings:
        prompt_tokens = int(timings["prompt_n"]) + (cache_tokens or 0)
    if completion_tokens is None and "predicted_n" in timings:
        completion_tokens = int(timings["predicted_n"])

    prompt_ms = (
        float(timings["prompt_ms"])
        if timings.get("prompt_ms") is not None
        else None
    )
    predicted_ms = (
        float(timings["predicted_ms"])
        if timings.get("predicted_ms") is not None
        else None
    )

    return {
        "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
        "completion_tokens": (
            int(completion_tokens) if completion_tokens is not None else None
        ),
        "cache_tokens": cache_tokens,
        "prompt_ms": prompt_ms,
        "predicted_ms": predicted_ms,
    }
