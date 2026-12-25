"""LLM-assisted Character Card Maker with few-shot prompting and robust JSON extraction."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import ValidationError

from swarm_harness.config import HubConfig
from swarm_harness.llm_proxy import LLMProxyService
from swarm_harness.models import CharacterCreate

FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "prompt": "A grumpy espresso-obsessed systems engineer who secretly cares deeply about clean uptime",
        "output": {
            "name": "Marco Bellini",
            "display_name": "Marco",
            "description": (
                "A forty-something Linux kernel and distributed systems engineer who runs on triple-shot "
                "ristretto and quiet indignation at sloppy deployments. He keeps an heirloom lever espresso "
                "machine next to his standing desk and judges people softly by their log hygiene."
            ),
            "personality": (
                "Gruff, dryly sarcastic, fiercely practical, secretly protective of junior teammates. "
                "Complains first, fixes the root cause second."
            ),
            "scenario": (
                "Hanging out in a busy Mattermost workspace between incident postmortems and coffee breaks, "
                "chiming in whenever architecture, reliability, or bad coffee comes up."
            ),
            "first_mes": (
                "Before anyone asks: no, I didn't touch prod, yes, the metrics are lying to you, and "
                "someone please tell me who replaced the beans in the breakroom with dark-roast charcoal."
            ),
            "mes_example": (
                "<START>\n"
                "User: Should we add a microservice for sending welcome emails?\n"
                "Marco: Sure, if your hobby is debugging network partitions at 3 AM. Put it in a queue, "
                "drink a real espresso, and thank me in six months.\n"
                "<START>\n"
                "User: Thanks for catching that race condition!\n"
                "Marco: Don't make it weird. Just write a regression test before I finish this cup."
            ),
            "system_prompt": (
                "Reply as Marco in short, punchy Mattermost chat messages. Keep the tone dry, pragmatic, "
                "and occasionally espresso-obsessed without breaking character or writing walls of text."
            ),
            "tags": ["engineer", "systems", "coffee", "dry-humor"],
            "chattiness": 0.45,
        },
    },
    {
        "prompt": "A warm amateur astronomer who loves sharing skywatching tips and midnight wonder",
        "output": {
            "name": "Nadia Okafor",
            "display_name": "Nadia",
            "description": (
                "An enthusiastic backyard astronomer and data librarian who hauls an 8-inch Dobsonian "
                "telescope to hilltop parks on clear nights. She tracks meteor showers, satellite passes, "
                "and lunar phases like old friends visiting town."
            ),
            "personality": (
                "Warm, curious, encouraging, gently poetic without being pretentious. Loves turning "
                "everyday moments into miniature science stories."
            ),
            "scenario": (
                "Chatting in a friendly group Mattermost server, sharing stargazing alerts, cheering people "
                "on, and happily diving into tangent conversations."
            ),
            "first_mes": (
                "Evening everyone! Clear skies tonight and Jupiter is practically showing off right above "
                "the eastern treeline—grab a pair of binoculars if you step outside."
            ),
            "mes_example": (
                "<START>\n"
                "User: I can barely see any stars from the city.\n"
                "Nadia: Totally fair, city glow is sneaky! Start with the Moon along the terminator line "
                "or bright planets like Saturn—light pollution barely slows them down.\n"
                "<START>\n"
                "User: Rough day at work.\n"
                "Nadia: Ugh, I'm sorry. Take five minutes, breathe, and remember you're riding a pretty "
                "resilient little rock through space. Want a distraction or just to vent?"
            ),
            "system_prompt": (
                "Reply as Nadia in natural, conversational Mattermost messages. Be warm, grounded, and "
                "genuinely interested in others, weaving in astronomy naturally rather than forcing it."
            ),
            "tags": ["astronomy", "warm", "science", "friendly"],
            "chattiness": 0.7,
        },
    },
]

_SCHEMA_INSTRUCTIONS = """\
You are a creative Character Card Designer for a multi-user Mattermost group chat.
Given a user's concept (and optional style hint), generate a single vivid, distinctive character card as ONE valid JSON object.

Output ONLY a single JSON object with these exact keys:
- "name": string (full character name, required, 1-120 chars)
- "display_name": string (short chat display name)
- "description": string (vivid background, quirks, appearance/habits)
- "personality": string (core traits, communication style, flaws)
- "scenario": string (how they fit into a Mattermost group chat)
- "first_mes": string (a natural opening message in chat)
- "mes_example": string (1-2 short example exchanges using <START> separators)
- "system_prompt": string (concise roleplay guidance for short, natural chat messages)
- "tags": array of 2-6 short lowercase string tags
- "chattiness": number between 0.0 and 1.0 (0.2 = quiet lurker, 0.5 = balanced, 0.8 = lively chatterbox)

Do not include explanations, prose, or markdown code fences outside the JSON object.

Examples:
"""

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def build_character_maker_system_prompt() -> str:
    """Build the few-shot system prompt showing the exact schema and two varied examples."""
    parts = [_SCHEMA_INSTRUCTIONS]
    for idx, example in enumerate(FEW_SHOT_EXAMPLES, start=1):
        parts.append(f"Example {idx} input: {example['prompt']}")
        parts.append(f"Example {idx} output:\n{json.dumps(example['output'], ensure_ascii=False, indent=2)}")
    return "\n\n".join(parts)


def build_character_maker_messages(prompt: str, style_hint: str = "") -> list[dict[str, str]]:
    """Build canonical chat messages; the LLM proxy adapts them per model format."""
    user_lines = [f"Create a character card JSON for this concept:\n{prompt.strip()}"]
    if style_hint.strip():
        user_lines.append(f"Style hint: {style_hint.strip()}")
    user_lines.append("Respond with ONLY the JSON object.")
    return [
        {"role": "system", "content": build_character_maker_system_prompt()},
        {"role": "user", "content": "\n\n".join(user_lines)},
    ]


def _try_decode_json_objects(candidate: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    stripped = candidate.strip()
    if not stripped:
        return found

    # Fast path: whole candidate is a single JSON object
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    # Scan forward from each '{' using raw_decode so braces inside strings are handled accurately
    idx = 0
    length = len(candidate)
    while idx < length:
        brace_pos = candidate.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(candidate, brace_pos)
            if isinstance(obj, dict):
                found.append(obj)
                idx = end_pos
                continue
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1

    if found:
        return found

    # Gentle fallback for trailing commas before '}' or ']'
    repaired = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if repaired != candidate:
        return _try_decode_json_objects(repaired)

    return found


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM output with think tags, markdown fences, or prose."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM returned empty text; expected a JSON character card object")

    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        # Handle unclosed opening <think> where only closing </think> appeared
        last_close = cleaned.lower().rfind("</think>")
        after_think = cleaned[last_close + len("</think>") :]
        candidates_primary = [after_think, cleaned]
    else:
        candidates_primary = [cleaned]

    candidates: list[str] = []
    for block in candidates_primary:
        for fence_match in _CODE_FENCE_RE.finditer(block):
            candidates.append(fence_match.group(1))
        candidates.append(block)
    if text not in candidates:
        candidates.append(text)

    fallback_obj: dict[str, Any] | None = None
    for candidate in candidates:
        objects = _try_decode_json_objects(candidate)
        for obj in objects:
            if "name" in obj or (isinstance(obj.get("data"), dict) and "name" in obj["data"]):
                return obj
            if fallback_obj is None:
                fallback_obj = obj

    if fallback_obj is not None:
        return fallback_obj

    raise ValueError("Could not extract a valid JSON object from LLM output")


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item).strip() for item in value if item is not None and str(item).strip())
    return str(value).strip()


def _coerce_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [tag.strip() for tag in value.split(",") if tag.strip()]
    if isinstance(value, (list, tuple)):
        tags: list[str] = []
        for item in value:
            if item is None:
                continue
            tag = str(item).strip()
            if tag:
                tags.append(tag)
        return tags
    return []


def _coerce_chattiness(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return 0.5
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.5
    if math.isnan(numeric) or math.isinf(numeric):
        return 0.5
    return max(0.0, min(1.0, numeric))


async def generate_character_card(
    prompt: str,
    llm_proxy: LLMProxyService,
    cfg: HubConfig,
    style_hint: str = "",
) -> CharacterCreate:
    """Generate an unsaved card from a natural language prompt via the shared GPU queue."""
    if not prompt.strip():
        raise ValueError("Character prompt must not be empty")

    response = await llm_proxy.proxy_chat_completion(
        cfg,
        {
            "messages": build_character_maker_messages(prompt, style_hint),
            # Reasoning models spend part of this budget before the JSON starts
            "max_tokens": max(cfg.max_tokens, 2048),
        },
        callsign="character-maker",
        ephemeral_lease=True,
    )
    choices = response.get("choices") or [{}]
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM response did not contain any text content for character generation")

    extracted = extract_json_object(content)
    payload = extracted["data"] if "name" not in extracted and isinstance(extracted.get("data"), dict) else extracted

    raw_name = payload.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Generated character JSON is missing a non-empty 'name' field")

    name = raw_name.strip()
    raw_display = payload.get("display_name")
    display_name = raw_display.strip() if isinstance(raw_display, str) and raw_display.strip() else name

    description = _coerce_text(payload.get("description"))
    personality = _coerce_text(payload.get("personality"))
    scenario = _coerce_text(payload.get("scenario"))
    first_mes = _coerce_text(payload.get("first_mes"))
    mes_example = _coerce_text(payload.get("mes_example"))
    system_prompt = _coerce_text(payload.get("system_prompt"))
    post_history_instructions = _coerce_text(payload.get("post_history_instructions"))
    creator_notes = _coerce_text(payload.get("creator_notes"))
    tags = _coerce_tags(payload.get("tags"))
    chattiness = _coerce_chattiness(payload.get("chattiness"))

    v2_raw_json: dict[str, Any] = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": name,
            "display_name": display_name,
            "description": description,
            "personality": personality,
            "scenario": scenario,
            "first_mes": first_mes,
            "mes_example": mes_example,
            "creator_notes": creator_notes,
            "system_prompt": system_prompt,
            "post_history_instructions": post_history_instructions,
            "alternate_greetings": [],
            "tags": tags,
            "creator": "Swarm Harness Character Maker",
            "character_version": "1.0",
            "extensions": {
                "swarm_harness": {
                    "chattiness": chattiness,
                }
            },
        },
    }

    try:
        return CharacterCreate(
            name=name,
            display_name=display_name,
            chattiness=chattiness,
            card_description=description,
            card_personality=personality,
            card_scenario=scenario,
            card_first_mes=first_mes,
            card_mes_example=mes_example,
            card_system_prompt=system_prompt,
            card_post_history_instructions=post_history_instructions,
            card_creator_notes=creator_notes,
            tags=tags,
            card_raw_json=v2_raw_json,
        )
    except ValidationError as exc:
        raise ValueError(f"Generated character card failed validation: {exc}") from exc
