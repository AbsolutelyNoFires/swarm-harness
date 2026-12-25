"""Unit tests for character card import/export, avatars, and LLM character maker."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, PngImagePlugin

from swarm_harness.cards import (
    CardParseError,
    export_character_card_png,
    generate_placeholder_avatar,
    parse_character_card_json,
    parse_character_card_png,
    save_avatar,
)
from swarm_harness.character_maker import (
    FEW_SHOT_EXAMPLES,
    build_character_maker_messages,
    build_character_maker_system_prompt,
    extract_json_object,
    generate_character_card,
)
from swarm_harness.config import HubConfig
from swarm_harness.models import Character


def _make_png_with_chunks(
    chunks: dict[str, str],
    color: tuple[int, int, int] = (40, 90, 140),
    size: tuple[int, int] = (64, 64),
) -> bytes:
    img = Image.new("RGB", size, color=color)
    pnginfo = PngImagePlugin.PngInfo()
    for key, val in chunks.items():
        pnginfo.add_text(key, val)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _b64_json(payload: dict[str, Any], strip_padding: bool = False, add_newlines: bool = False) -> str:
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    if strip_padding:
        encoded = encoded.rstrip("=")
    if add_newlines:
        encoded = "\n".join(encoded[i : i + 20] for i in range(0, len(encoded), 20))
    return encoded


# ---------------------------------------------------------------------------
# JSON Parsing (V1, V2, V3)
# ---------------------------------------------------------------------------


def test_parse_v1_card_json_dict_str_and_bytes() -> None:
    v1_payload = {
        "name": "Ada Lovelace",
        "description": "Mathematician and visionary.",
        "personality": "Analytical, poetic, curious",
        "scenario": "Chatting about computing engines",
        "first_mes": "Shall we inspect the analytical engine?",
        "mes_example": "<START>\nUser: Hi\nAda: Good day.",
    }

    for source in (
        v1_payload,
        json.dumps(v1_payload),
        json.dumps(v1_payload).encode("utf-8"),
        b"\xef\xbb\xbf" + json.dumps(v1_payload).encode("utf-8"),
    ):
        card = parse_character_card_json(source)
        assert card.name == "Ada Lovelace"
        assert card.display_name == "Ada Lovelace"
        assert card.card_description == "Mathematician and visionary."
        assert card.card_personality == "Analytical, poetic, curious"
        assert card.card_scenario == "Chatting about computing engines"
        assert card.card_first_mes == "Shall we inspect the analytical engine?"
        assert card.card_mes_example == "<START>\nUser: Hi\nAda: Good day."
        assert card.card_raw_json == v1_payload


def test_parse_v2_card_json_all_fields() -> None:
    v2_payload = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Captain Vance",
            "description": "Retired orbital tug pilot.",
            "personality": "Calm under pressure, dry wit.",
            "scenario": "Station mess hall channel.",
            "first_mes": "Coffee's burnt again, which means systems are nominal.",
            "mes_example": "<START>\nUser: Status?\nCaptain Vance: Green across the board.",
            "system_prompt": "Stay concise and nautical-sci-fi.",
            "post_history_instructions": "Avoid narration walls.",
            "creator_notes": "Created for team chat testing.",
            "tags": ["scifi", "pilot", "  dry-wit  ", ""],
            "creator": "TestSuite",
            "extensions": {"custom_flag": True},
        },
    }

    card = parse_character_card_json(v2_payload)
    assert card.name == "Captain Vance"
    assert card.display_name == "Captain Vance"
    assert card.card_description == "Retired orbital tug pilot."
    assert card.card_personality == "Calm under pressure, dry wit."
    assert card.card_scenario == "Station mess hall channel."
    assert card.card_first_mes.startswith("Coffee's burnt")
    assert card.card_system_prompt == "Stay concise and nautical-sci-fi."
    assert card.card_post_history_instructions == "Avoid narration walls."
    assert card.card_creator_notes == "Created for team chat testing."
    assert card.tags == ["scifi", "pilot", "dry-wit"]
    assert card.card_raw_json["spec"] == "chara_card_v2"
    assert card.card_raw_json["data"]["extensions"] == {"custom_flag": True}


def test_parse_v3_card_json_and_nickname() -> None:
    v3_payload = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {
            "name": "Dr. Juniper Hale",
            "nickname": "Juniper",
            "description": "Botanist studying moss acoustics.",
            "personality": "Gentle, observant, playful.",
            "scenario": "Greenhouse lab Slack/Mattermost.",
            "first_mes": "The ferns look unusually upbeat today.",
            "mes_example": "",
            "system_prompt": "Be warm and curious.",
            "post_history_instructions": "Keep replies under 3 sentences.",
            "creator_notes": "V3 test card",
            "tags": ["botany", "v3"],
            "group_only_greetings": ["Morning lab crew!"],
        },
    }

    card = parse_character_card_json(v3_payload)
    assert card.name == "Dr. Juniper Hale"
    assert card.display_name == "Juniper"
    assert card.tags == ["botany", "v3"]
    assert card.card_raw_json["spec"] == "chara_card_v3"
    assert card.card_raw_json["data"]["group_only_greetings"] == ["Morning lab crew!"]


@pytest.mark.parametrize(
    "bad_input",
    [
        "{not json",
        b"\xff\xfeinvalid",
        "[]",
        {"description": "Missing name"},
        {"name": "   "},
        {"spec": "chara_card_v2", "data": "not-a-dict"},
        {"spec": "chara_card_v3", "data": {"description": "Still no name"}},
    ],
)
def test_parse_character_card_json_errors(bad_input: Any) -> None:
    with pytest.raises(CardParseError):
        parse_character_card_json(bad_input)


# ---------------------------------------------------------------------------
# PNG Parsing & Error Handling
# ---------------------------------------------------------------------------


def test_parse_png_chara_v2_with_whitespace_and_missing_padding() -> None:
    v2 = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Milo",
            "description": "Bakery apprentice.",
            "tags": ["bread"],
        },
    }
    encoded = _b64_json(v2, strip_padding=True, add_newlines=True)
    png_bytes = _make_png_with_chunks({"chara": encoded})

    card, returned_bytes = parse_character_card_png(png_bytes)
    assert card.name == "Milo"
    assert card.card_description == "Bakery apprentice."
    assert card.tags == ["bread"]
    assert returned_bytes == png_bytes


def test_parse_png_prefers_ccv3_over_chara() -> None:
    v2 = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {"name": "Legacy Name", "description": "Old V2 description"},
    }
    v3 = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {"name": "Modern V3 Name", "description": "New V3 description"},
    }
    png_bytes = _make_png_with_chunks(
        {
            "chara": _b64_json(v2),
            "ccv3": _b64_json(v3),
        }
    )

    card, returned_bytes = parse_character_card_png(png_bytes)
    assert card.name == "Modern V3 Name"
    assert card.card_description == "New V3 description"
    assert card.card_raw_json["spec"] == "chara_card_v3"
    assert returned_bytes == png_bytes


def test_parse_png_falls_back_to_chara_when_ccv3_empty() -> None:
    v1 = {"name": "Fallback Hero", "description": "Loaded from chara"}
    png_bytes = _make_png_with_chunks({"ccv3": "   ", "chara": _b64_json(v1)})

    card, _ = parse_character_card_png(png_bytes)
    assert card.name == "Fallback Hero"
    assert card.card_description == "Loaded from chara"


def test_parse_png_errors_on_missing_or_corrupt_chunks_and_non_png() -> None:
    # Valid PNG with no chara/ccv3 chunk
    plain_png = _make_png_with_chunks({"Author": "Nobody"})
    with pytest.raises(CardParseError, match="ccv3.*chara"):
        parse_character_card_png(plain_png)

    # Corrupt base64 in chara chunk
    corrupt_b64_png = _make_png_with_chunks({"chara": "!!!not-valid-base64!!!"})
    with pytest.raises(CardParseError):
        parse_character_card_png(corrupt_b64_png)

    # Valid base64 but invalid JSON
    bad_json_png = _make_png_with_chunks({"chara": base64.b64encode(b"{broken json").decode("ascii")})
    with pytest.raises(CardParseError):
        parse_character_card_png(bad_json_png)

    # JPEG image (not PNG)
    jpg_buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(jpg_buf, format="JPEG")
    with pytest.raises(CardParseError, match="PNG"):
        parse_character_card_png(jpg_buf.getvalue())

    # Random garbage bytes & empty bytes
    with pytest.raises(CardParseError):
        parse_character_card_png(b"not an image at all")
    with pytest.raises(CardParseError):
        parse_character_card_png(b"")


# ---------------------------------------------------------------------------
# Placeholder Avatar & Save Avatar
# ---------------------------------------------------------------------------


def test_generate_placeholder_avatar_deterministic_and_valid_png() -> None:
    a1 = generate_placeholder_avatar("Elena Vance", size=128)
    a2 = generate_placeholder_avatar("Elena Vance", size=128)
    b1 = generate_placeholder_avatar("Marco Bellini", size=128)
    single = generate_placeholder_avatar("Z", size=64)
    blank = generate_placeholder_avatar("   ", size=64)

    assert a1 == a2
    assert a1 != b1

    for png_data, expected_size in ((a1, 128), (b1, 128), (single, 64), (blank, 64)):
        with Image.open(io.BytesIO(png_data)) as img:
            assert img.format == "PNG"
            assert img.size == (expected_size, expected_size)

    with pytest.raises(ValueError):
        generate_placeholder_avatar("Tiny", size=8)


def test_save_avatar_creates_directory_and_rejects_unsafe_ids(tmp_path: Path) -> None:
    avatar_dir = tmp_path / "nested" / "avatars"
    png_bytes = generate_placeholder_avatar("Sam", size=64)

    filename = save_avatar("char_123", png_bytes, avatar_dir)
    assert filename == "char_123.png"
    saved_path = avatar_dir / filename
    assert saved_path.is_file()
    with Image.open(saved_path) as img:
        assert img.size == (64, 64)

    for bad_id in ("", "   ", "../escape", "dir/char", "dir\\char"):
        with pytest.raises(ValueError):
            save_avatar(bad_id, png_bytes, avatar_dir)


# ---------------------------------------------------------------------------
# Export & Full Round-Trip
# ---------------------------------------------------------------------------


def test_export_and_reimport_round_trip_with_saved_avatar(tmp_path: Path) -> None:
    avatar_dir = tmp_path / "avatars"
    custom_avatar = _make_png_with_chunks({}, color=(220, 40, 80), size=(96, 96))
    avatar_filename = save_avatar("char_rt_1", custom_avatar, avatar_dir)

    character = Character(
        created_at=0.0,
        updated_at=0.0,
        id="char_rt_1",
        name="Sora Takahashi",
        display_name="Sora",
        avatar_path=avatar_filename,
        card_description="Synthwave sound designer.",
        card_personality="Playful, upbeat, obsessed with analog tape hiss.",
        card_scenario="Late-night creative guild chat.",
        card_first_mes="Just patched a Juno-60 through a broken spring reverb—hear me out.",
        card_mes_example="<START>\nUser: What are you working on?\nSora: A bassline that rattles coffee mugs.",
        card_system_prompt="Reply like an enthusiastic audio nerd in short chat bursts.",
        card_post_history_instructions="Stay casual.",
        card_creator_notes="Round-trip test notes.",
        tags=["music", "synth", "audio"],
        card_raw_json={
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": {
                "creator": "StudioX",
                "character_version": "2.4",
                "alternate_greetings": ["Yo! Check out this patch."],
                "extensions": {"audio_mode": "analog"},
            },
        },
    )

    exported_png = export_character_card_png(character, avatar_dir)

    # Verify exported image dimensions came from the saved custom avatar
    with Image.open(io.BytesIO(exported_png)) as img:
        assert img.format == "PNG"
        assert img.size == (96, 96)
        assert "chara" in img.info

    # Re-import and verify complete fidelity
    reimported, _ = parse_character_card_png(exported_png)
    assert reimported.name == "Sora Takahashi"
    assert reimported.display_name == "Sora"
    assert reimported.card_description == character.card_description
    assert reimported.card_personality == character.card_personality
    assert reimported.card_scenario == character.card_scenario
    assert reimported.card_first_mes == character.card_first_mes
    assert reimported.card_mes_example == character.card_mes_example
    assert reimported.card_system_prompt == character.card_system_prompt
    assert reimported.card_post_history_instructions == character.card_post_history_instructions
    assert reimported.card_creator_notes == character.card_creator_notes
    assert reimported.tags == ["music", "synth", "audio"]
    assert reimported.card_raw_json["spec"] == "chara_card_v2"
    assert reimported.card_raw_json["spec_version"] == "2.0"
    assert reimported.card_raw_json["data"]["creator"] == "StudioX"
    assert reimported.card_raw_json["data"]["character_version"] == "2.4"
    assert reimported.card_raw_json["data"]["alternate_greetings"] == ["Yo! Check out this patch."]
    assert reimported.card_raw_json["data"]["extensions"]["audio_mode"] == "analog"


def test_export_falls_back_to_placeholder_when_avatar_missing(tmp_path: Path) -> None:
    character = Character(
        created_at=0.0,
        updated_at=0.0,
        id="char_no_avatar",
        name="Ghost Bot",
        display_name="Ghost",
        avatar_path="does_not_exist.png",
        card_description="Lives in the cache.",
        card_raw_json={"custom_v1_extra": "kept"},
    )

    exported_png = export_character_card_png(character, tmp_path)
    with Image.open(io.BytesIO(exported_png)) as img:
        assert img.format == "PNG"
        assert img.size == (256, 256)

    reimported, _ = parse_character_card_png(exported_png)
    assert reimported.name == "Ghost Bot"
    assert reimported.display_name == "Ghost"
    assert reimported.card_raw_json["data"]["custom_v1_extra"] == "kept"


# ---------------------------------------------------------------------------
# Character Maker (Prompting, JSON Extraction, Mock LLM)
# ---------------------------------------------------------------------------


def test_few_shot_template_and_messages() -> None:
    assert len(FEW_SHOT_EXAMPLES) == 2
    required_keys = {
        "name",
        "display_name",
        "description",
        "personality",
        "scenario",
        "first_mes",
        "mes_example",
        "system_prompt",
        "tags",
        "chattiness",
    }
    for example in FEW_SHOT_EXAMPLES:
        assert required_keys.issubset(example["output"].keys())

    sys_prompt = build_character_maker_system_prompt()
    assert "Marco Bellini" in sys_prompt
    assert "Nadia Okafor" in sys_prompt

    msgs = build_character_maker_messages("A pirate baker", style_hint="Keep it witty")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "A pirate baker" in msgs[1]["content"]
    assert "Keep it witty" in msgs[1]["content"]


def test_extract_json_object_handles_think_tags_fences_and_prose() -> None:
    # 1. Plain JSON
    assert extract_json_object('{"name": "Plain"}') == {"name": "Plain"}

    # 2. Think block containing decoy braces + markdown json fence + extra prose
    messy = """<think>
    Let me plan the schema: {"draft": "not the final answer"}
    Okay, I'll make a librarian character.
    </think>
    Sure! Here is your character card:
    ```json
    {
      "name": "Clara Finch",
      "display_name": "Clara",
      "description": "Keeper of rare maps {and tea}.",
      "chattiness": 0.6
    }
    ```
    Let me know if you want tweaks!"""
    extracted = extract_json_object(messy)
    assert extracted["name"] == "Clara Finch"
    assert extracted["description"] == "Keeper of rare maps {and tea}."

    # 3. Unclosed think tag ending with </think>
    unclosed_think = 'Internal notes {ignore me}\n</think>\n{"name": "Orin", "tags": ["calm"]}'
    assert extract_json_object(unclosed_think)["name"] == "Orin"

    # 4. Trailing comma tolerance
    trailing_comma = '```json\n{"name": "Tessa", "tags": ["a", "b",],}\n```'
    assert extract_json_object(trailing_comma) == {"name": "Tessa", "tags": ["a", "b"]}

    # 5. Invalid / empty inputs
    for bad in ("", "   ", "No JSON here at all", "<think>just thoughts</think>"):
        with pytest.raises(ValueError):
            extract_json_object(bad)


class _MockLLMProxy:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []

    async def proxy_chat_completion(
        self, cfg: HubConfig, request_body: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append({**request_body, **kwargs})
        return {"choices": [{"message": {"content": self.reply_text}}]}


@pytest.mark.asyncio
async def test_generate_character_card_success_clamping_and_export_roundtrip(tmp_path: Path) -> None:
    raw_llm_output = """<think>Designing a cheerful pastry chef...</think>
Here you go:
```json
{
  "name": "Theo Marchetti",
  "display_name": "Theo",
  "description": "Sourdough baker who wakes up at 4 AM and names every starter.",
  "personality": "Warm, enthusiastic, pun-prone.",
  "scenario": "Hanging out in #watercooler sharing kitchen disasters.",
  "first_mes": "Morning folks! Starter #4 survived the cold snap.",
  "mes_example": "<START>\\nUser: Got bread?\\nTheo: Always, if you can wait ten minutes for the crust to cool.",
  "system_prompt": "Be upbeat and concise in group chat.",
  "tags": ["baking", "cheerful", "food"],
  "chattiness": 1.75
}
```"""
    client = _MockLLMProxy(raw_llm_output)
    cfg = HubConfig(llm_format_mode="standard", temperature=0.85, max_tokens=350)

    created = await generate_character_card(
        "A joyful sourdough baker",
        client,
        cfg,
        style_hint="Friendly and brief",
    )

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["ephemeral_lease"] is True  # must not hold the GPU after the draft
    assert call["max_tokens"] == 2048  # raised from 350
    assert [m["role"] for m in call["messages"]] == ["system", "user"]

    assert created.name == "Theo Marchetti"
    assert created.display_name == "Theo"
    assert created.chattiness == 1.0  # clamped from 1.75
    assert created.tags == ["baking", "cheerful", "food"]
    assert created.card_raw_json["spec"] == "chara_card_v2"
    assert created.card_raw_json["spec_version"] == "2.0"
    assert created.card_raw_json["data"]["name"] == "Theo Marchetti"

    # Ensure generated card exports cleanly to PNG and parses back
    char = Character(id="char_theo", created_at=0.0, updated_at=0.0, **created.model_dump())
    exported = export_character_card_png(char, tmp_path)
    reimported, _ = parse_character_card_png(exported)
    assert reimported.name == "Theo Marchetti"
    assert reimported.display_name == "Theo"
    assert reimported.card_description == created.card_description


@pytest.mark.asyncio
async def test_generate_character_card_negative_chattiness_and_large_max_tokens() -> None:
    client = _MockLLMProxy('{"name": "Quiet Moss", "chattiness": -0.4, "tags": "nature, calm"}')
    cfg = HubConfig(max_tokens=4000, temperature=0.5)

    created = await generate_character_card("A quiet forest spirit", client, cfg)

    assert client.calls[0]["max_tokens"] == 4000
    assert created.name == "Quiet Moss"
    assert created.display_name == "Quiet Moss"
    assert created.chattiness == 0.0  # clamped from -0.4
    assert created.tags == ["nature", "calm"]


@pytest.mark.asyncio
async def test_generate_character_card_error_cases() -> None:
    cfg = HubConfig()

    # Empty prompt
    with pytest.raises(ValueError, match="prompt"):
        await generate_character_card("   ", _MockLLMProxy("{}"), cfg)

    # Empty LLM response
    with pytest.raises(ValueError, match="text content"):
        await generate_character_card("A wizard", _MockLLMProxy("   "), cfg)

    # Unparseable JSON
    with pytest.raises(ValueError, match="JSON"):
        await generate_character_card("A wizard", _MockLLMProxy("I refuse to output structured data."), cfg)

    # Missing name field
    with pytest.raises(ValueError, match="name"):
        await generate_character_card("A wizard", _MockLLMProxy('{"description": "No name here"}'), cfg)
