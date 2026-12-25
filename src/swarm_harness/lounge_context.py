"""Prompts for machineless characters: which conversation to join, and what to say there."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field

from swarm_harness.models import Channel, Character, Message, Strand

MAX_HISTORY_MESSAGES = 24
MAX_AMBIENT_STRANDS = 4
MAX_AMBIENT_MESSAGES = 3
MAX_MESSAGE_CHARS = 2000

_INT_RE = re.compile(r"(?<![\w.-])(-?\d+)(?![\w]|\.\d)")
_LEADING_INT_RE = re.compile(r"^[\s#*(\"'\[]*(\d+)[*)\"'\].]*\s*(?:$|[-:.)])")
_CHOICE_RE = re.compile(
    r"(?:choose|chose|pick|picked|select|selected|option|choice|number|answer|reply)"
    r"\s*(?:is|with|#|:|-)?\s*#?(\d+)\b",
    re.IGNORECASE,
)


@dataclass
class Conversation:
    """One strand as a particular character sees it."""

    strand: Strand
    channel: Channel
    messages: list[Message]  # recent, oldest first
    hotness: float
    unread: list[Message] = field(default_factory=list)
    unread_mentions: int = 0
    score: float = 0.0

    @property
    def is_private(self) -> bool:
        return self.channel.channel_type in ("D", "G")

    @property
    def location(self) -> str:
        if self.strand.strand_type == "thread":
            return f'the thread "{self.strand.title}" in {self.channel.label}'
        if self.channel.channel_type == "G":
            return f"a group chat ({self.channel.label})"
        return self.channel.label


def _shorten(text: str, limit: int) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else f"{line[: limit - 1].rstrip()}…"


def _speaker(msg: Message) -> str:
    return " ".join((msg.display_name or msg.username).split()) or "someone"


def _persona(char: Character) -> list[str]:
    parts = [
        char.card_system_prompt,
        f"About you: {char.card_description}" if char.card_description.strip() else "",
        f"Your personality: {char.card_personality}" if char.card_personality.strip() else "",
        f"Scenario: {char.card_scenario}" if char.card_scenario.strip() else "",
    ]
    # Machine-work instructions only stand in when the card has no persona of its own
    found = [p.strip() for p in parts if p.strip()] or [char.system_prompt.strip()]
    return [
        re.sub(
            r"\{\{(char|user)\}\}",
            lambda m: char.effective_name if m[1].lower() == "char" else "the others here",
            p,
            flags=re.IGNORECASE,
        )
        for p in found
        if p
    ]


def _chattiness(value: float) -> str:
    for limit, label in ((0.25, "very quiet"), (0.45, "fairly quiet"), (0.65, "moderately chatty")):
        if value < limit:
            return label
    return "chatty" if value < 0.85 else "very chatty"


def build_triage_messages(char: Character, options: list[Conversation]) -> list[dict[str, str]]:
    """Ask a character which conversation to join. 0 means none."""
    persona = _shorten(" ".join(_persona(char)), 700)
    system = (
        f"You are {char.effective_name}. {persona}\n"
        f"You are {_chattiness(char.chattiness)}.\n\n"
        "You are glancing at your chat app, deciding whether to join a conversation right now. "
        "Pick one if somebody mentioned you, messaged you, or is talking about something you "
        "would enjoy joining. Doing nothing, even leaving a message on read, is fine when you "
        "have nothing to add.\n"
        f"Answer with a single number from 0 to {len(options)} and nothing else."
    )
    lines = ["Which would you like to do?", "0 - do nothing"]
    for number, conv in enumerate(options, start=1):
        notes = [f"{len(conv.unread)} unread"] if conv.unread else []
        if conv.unread_mentions:
            notes.append("you were mentioned")
        lines.append(
            f"{number} - write in {conv.location}" + (f" [{', '.join(notes)}]" if notes else "")
        )
        lines += [f"  > {_speaker(m)}: {_shorten(m.content, 150)}" for m in conv.messages[-2:]]
    lines += ["", f"Answer with one number (0 to {len(options)})."]
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


def parse_choice(text: str, options: int) -> int:
    """The chosen number, or 0 when the answer is unclear or out of range."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return 0
    found = _LEADING_INT_RE.match(lines[0]) or _LEADING_INT_RE.match(lines[-1])
    if not found:
        found = _CHOICE_RE.search(text) or _INT_RE.search(text)
    choice = int(found[1]) if found else 0
    return choice if 0 <= choice <= options else 0


def build_reply_messages(
    char: Character, target: Conversation, others: list[Conversation]
) -> list[dict[str, str]]:
    """The conversation so far, with the character's own posts as the assistant."""
    handle = f" (@{char.mm_username})" if char.mm_username else ""
    sections = ["\n".join([f"You are {char.effective_name}{handle}.", *_persona(char)])]
    if char.card_mes_example.strip():
        sections.append(f"Example of how you talk:\n{char.card_mes_example.strip()[:1200]}")

    # Private conversations stay out, or they could be repeated in front of other people
    ambient = [c for c in others if not c.is_private and c is not target and c.messages]
    if ambient:
        blocks = []
        for conv in ambient[:MAX_AMBIENT_STRANDS]:
            recent = conv.messages[-MAX_AMBIENT_MESSAGES:]
            lines = [f"  - {_speaker(m)}: {_shorten(m.content, 200)}" for m in recent]
            blocks.append("\n".join([f"[{conv.location}]", *lines]))
        sections.append(
            "Going on elsewhere (background only, do not answer it here):\n" + "\n".join(blocks)
        )

    sections.append(
        f"You are now writing in {target.location}. Write only your own next chat message: no "
        "name in front, no lines for anyone else, and as short and natural as chat usually is."
    )
    if char.card_post_history_instructions.strip():
        sections.append(char.card_post_history_instructions.strip())

    turns: list[dict[str, str]] = []
    for msg in target.messages[-MAX_HISTORY_MESSAGES:]:
        text = msg.content.strip()[:MAX_MESSAGE_CHARS]
        if not text:
            continue
        mine = msg.character_id == char.id
        role, line = ("assistant", text) if mine else ("user", f"{_speaker(msg)}: {text}")
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += f"\n{line}"
        else:
            turns.append({"role": role, "content": line})
    # Chat templates want the user first and last
    if not turns or turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": "(The conversation is already under way.)"})
    if turns[-1]["role"] == "assistant":
        turns.append({"role": "user", "content": "(Nobody has answered yet.)"})
    return [{"role": "system", "content": "\n\n".join(sections)}, *turns]


def clean_reply(text: str, char: Character, speakers: Collection[str]) -> str:
    """Drop an echoed name, and anything the model went on to write for other people."""
    text = text.strip()
    for name in {char.effective_name, char.name, char.mm_username} - {""}:
        n = re.escape(name)
        text = re.sub(
            rf"^(?:\[@?{n}\]\s*:|\*\*@?{n}\s*:\s*\*\*|\*\*@?{n}\*\*\s*:|@?{n}\s*:)\s*",
            "",
            text,
            count=1,
            flags=re.IGNORECASE,
        )
    others = "|".join(re.escape(s) for s in speakers if s and s != char.effective_name)
    if others:
        text = re.split(rf"\n\s*(?:\*\*)?@?(?:{others})(?:\*\*)?\s*:", text, maxsplit=1)[0]
    return text.strip()
