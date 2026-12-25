"""SillyTavern Character Card (V1/V2/V3) JSON & PNG import/export and avatar utilities."""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from pydantic import ValidationError

from swarm_harness.models import Character, CharacterCreate, KNOWN_ROLES


class CardParseError(ValueError):
    """Raised when a character card JSON or PNG cannot be parsed."""


# Pleasant, high-contrast background palettes (top_rgb, bottom_rgb) for placeholder avatars
_AVATAR_PALETTES: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = [
    ((79, 70, 229), (49, 46, 129)),    # Indigo
    ((14, 165, 233), (3, 105, 161)),   # Sky
    ((16, 185, 129), (4, 120, 87)),    # Emerald
    ((245, 158, 11), (180, 83, 9)),    # Amber
    ((239, 68, 68), (153, 27, 27)),    # Crimson
    ((168, 85, 247), (107, 33, 168)),  # Purple
    ((236, 72, 153), (157, 23, 77)),   # Rose
    ((20, 184, 166), (15, 118, 110)),  # Teal
    ((249, 115, 22), (194, 65, 12)),   # Orange
    ((59, 130, 246), (29, 78, 216)),   # Blue
    ((132, 204, 22), (77, 124, 15)),   # Lime
    ((99, 102, 241), (67, 56, 202)),   # Violet
]

MAX_AVATAR_PIXELS = 1024

_V2_WRAPPER_KEYS = {"spec", "spec_version", "data"}
_BASE64_RE = re.compile(rb"^[A-Za-z0-9+/=_-]+$")


def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item) for item in value if item is not None)
    return str(value)


def _parse_tags(value: Any) -> list[str]:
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


# Hub-only fields carried in `data.extensions.swarm_harness` so a card survives a
# SillyTavern round trip. Bot credentials and memories are deliberately not among them.
EXTENSION_KEY = "swarm_harness"
_EXTENSION_FIELDS = (
    "role_title",
    "system_prompt",
    "skills",
    "roles",
    "default_temperature",
    "default_max_tokens",
    "enabled",
    "chattiness",
    "energy_regen_per_min",
    "energy_threshold",
    "reply_cooldown_seconds",
)


def _apply_hub_extension(card: CharacterCreate, extensions: Any) -> CharacterCreate:
    """Overlay Hub settings found in a card, skipping any value that is invalid."""
    if not isinstance(extensions, dict):
        return card
    settings: dict[str, Any] = {}
    for key in ("gcmm", EXTENSION_KEY):  # older cards stored sliders under "gcmm"
        if isinstance(extensions.get(key), dict):
            settings.update(extensions[key])
    if isinstance(settings.get("roles"), list):
        settings["roles"] = [r for r in settings["roles"] if r in KNOWN_ROLES]
    for field in _EXTENSION_FIELDS:
        if settings.get(field) is None:
            continue
        try:
            valid = CharacterCreate.model_validate({"name": card.name, field: settings[field]})
        except ValidationError:
            continue
        setattr(card, field, getattr(valid, field))
    return card


def parse_character_card_json(data: bytes | str | dict[str, Any]) -> CharacterCreate:
    """Parse a SillyTavern Character Card (V1, V2, or V3) JSON payload into CharacterCreate."""
    parsed: Any
    if isinstance(data, (bytes, bytearray)):
        try:
            text = bytes(data).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise CardParseError(f"Character card JSON is not valid UTF-8: {exc}") from exc
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CardParseError(f"Invalid character card JSON: {exc}") from exc
    elif isinstance(data, str):
        try:
            parsed = json.loads(data.lstrip("\ufeff"))
        except json.JSONDecodeError as exc:
            raise CardParseError(f"Invalid character card JSON: {exc}") from exc
    elif isinstance(data, dict):
        parsed = data
    else:
        raise CardParseError(f"Unsupported character card input type: {type(data).__name__}")

    if not isinstance(parsed, dict):
        raise CardParseError("Character card JSON root must be an object")

    spec = parsed.get("spec")
    if spec in ("chara_card_v2", "chara_card_v3"):
        card_data = parsed.get("data")
        if not isinstance(card_data, dict):
            raise CardParseError(f"Character card with spec '{spec}' is missing a valid 'data' object")
    elif "name" not in parsed and isinstance(parsed.get("data"), dict):
        card_data = parsed["data"]
    else:
        card_data = parsed

    raw_name = card_data.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise CardParseError("Character card is missing required 'name' field")

    name = raw_name.strip()
    raw_display = card_data.get("display_name")
    if not isinstance(raw_display, str) or not raw_display.strip():
        raw_display = card_data.get("nickname")
    display_name = raw_display.strip() if isinstance(raw_display, str) and raw_display.strip() else name

    try:
        card = CharacterCreate(
            name=name,
            display_name=display_name,
            card_description=_as_str(card_data.get("description")),
            card_personality=_as_str(card_data.get("personality")),
            card_scenario=_as_str(card_data.get("scenario")),
            card_first_mes=_as_str(card_data.get("first_mes")),
            card_mes_example=_as_str(card_data.get("mes_example")),
            card_system_prompt=_as_str(card_data.get("system_prompt")),
            card_post_history_instructions=_as_str(card_data.get("post_history_instructions")),
            card_creator_notes=_as_str(card_data.get("creator_notes")),
            tags=_parse_tags(card_data.get("tags")),
            card_raw_json=copy.deepcopy(parsed),
        )
        return _apply_hub_extension(card, card_data.get("extensions"))
    except ValidationError as exc:
        raise CardParseError(f"Character card failed validation: {exc}") from exc


def _decode_base64_chunk(raw_value: str | bytes) -> bytes:
    if isinstance(raw_value, str):
        try:
            cleaned = re.sub(r"\s+", "", raw_value).encode("ascii")
        except UnicodeEncodeError as exc:
            raise CardParseError(f"Character card PNG chunk contains non-ASCII characters: {exc}") from exc
    elif isinstance(raw_value, (bytes, bytearray)):
        cleaned = re.sub(rb"\s+", b"", bytes(raw_value))
    else:
        raise CardParseError("Character card PNG chunk has unsupported data type")

    if not cleaned:
        raise CardParseError("Character card PNG chunk is empty")

    if not _BASE64_RE.match(cleaned):
        raise CardParseError("Character card PNG chunk is not valid base64")

    remainder = len(cleaned) % 4
    if remainder == 1:
        raise CardParseError("Character card PNG chunk has invalid base64 length")
    if remainder:
        cleaned += b"=" * (4 - remainder)

    try:
        if b"-" in cleaned or b"_" in cleaned:
            return base64.urlsafe_b64decode(cleaned)
        return base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise CardParseError(f"Failed to decode base64 character card PNG chunk: {exc}") from exc


def _extract_png_chunk_value(chunks: dict[str, Any], key: str) -> str | bytes | None:
    if key in chunks:
        val = chunks[key]
        if isinstance(val, (str, bytes, bytearray)) and (val.strip() if isinstance(val, str) else bytes(val).strip()):
            return bytes(val) if isinstance(val, bytearray) else val
    lower_key = key.lower()
    for k, val in chunks.items():
        if isinstance(k, str) and k.lower() == lower_key:
            if isinstance(val, (str, bytes, bytearray)) and (
                val.strip() if isinstance(val, str) else bytes(val).strip()
            ):
                return bytes(val) if isinstance(val, bytearray) else val
    return None


def parse_character_card_png(data: bytes) -> tuple[CharacterCreate, bytes]:
    """Parse a SillyTavern character card embedded in a PNG (`ccv3` preferred, fallback `chara`)."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise CardParseError("PNG data must be non-empty bytes")

    raw_bytes = bytes(data)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format != "PNG":
                raise CardParseError(f"Expected a PNG image, got '{img.format or 'unknown'}'")
            img.load()
            chunks: dict[str, Any] = {}
            if isinstance(img.info, dict):
                chunks.update(img.info)
            png_text = getattr(img, "text", None)
            if isinstance(png_text, dict):
                chunks.update(png_text)
    except CardParseError:
        raise
    except Exception as exc:
        raise CardParseError(f"Invalid or corrupted PNG image: {exc}") from exc

    encoded = _extract_png_chunk_value(chunks, "ccv3")
    if encoded is None:
        encoded = _extract_png_chunk_value(chunks, "chara")
    if encoded is None:
        raise CardParseError("PNG image does not contain a 'ccv3' or 'chara' character card chunk")

    decoded_json = _decode_base64_chunk(encoded)
    character = parse_character_card_json(decoded_json)
    return character, raw_bytes


def _extract_initials(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        return "?"
    tokens = [tok for tok in re.split(r"[\s_\-]+", cleaned) if tok]
    alnum_tokens = [re.sub(r"^[^\w]+|[^\w]+$", "", tok) for tok in tokens]
    alnum_tokens = [tok for tok in alnum_tokens if tok]
    if not alnum_tokens:
        return cleaned[0].upper()
    if len(alnum_tokens) >= 2:
        return (alnum_tokens[0][0] + alnum_tokens[-1][0]).upper()
    token = alnum_tokens[0]
    return token[:2].upper() if len(token) >= 2 else token[0].upper()


def _load_scalable_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def generate_placeholder_avatar(name: str, size: int = 256) -> bytes:
    """Render a deterministic colored PNG avatar with centered initials."""
    if size < 16:
        raise ValueError("Avatar size must be at least 16 pixels")

    digest = hashlib.sha256((name.strip().lower() or "?").encode("utf-8")).digest()
    top_rgb, bottom_rgb = _AVATAR_PALETTES[digest[0] % len(_AVATAR_PALETTES)]
    initials = _extract_initials(name)

    img = Image.new("RGBA", (size, size), color=(*top_rgb, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Smooth vertical gradient background
    denom = max(size - 1, 1)
    for y in range(size):
        ratio = y / denom
        r = int(top_rgb[0] + (bottom_rgb[0] - top_rgb[0]) * ratio)
        g = int(top_rgb[1] + (bottom_rgb[1] - top_rgb[1]) * ratio)
        b = int(top_rgb[2] + (bottom_rgb[2] - top_rgb[2]) * ratio)
        draw.line([(0, y), (size - 1, y)], fill=(r, g, b, 255))

    # Subtle decorative highlight circle for visual polish
    margin = max(int(size * 0.08), 2)
    draw.ellipse(
        [(margin, margin), (size - margin, size - margin)],
        fill=(255, 255, 255, 24),
        outline=(255, 255, 255, 56),
        width=max(int(size * 0.015), 1),
    )

    # Crisp centered initials
    font_size = max(int(size * (0.42 if len(initials) == 1 else 0.36)), 10)
    font = _load_scalable_font(font_size)
    bbox = draw.textbbox((0, 0), initials, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    text_x = (size - text_w) / 2.0 - bbox[0]
    text_y = (size - text_h) / 2.0 - bbox[1]

    shadow_offset = max(int(size * 0.012), 1)
    draw.text((text_x, text_y + shadow_offset), initials, fill=(0, 0, 0, 72), font=font)
    draw.text((text_x, text_y), initials, fill=(255, 255, 255, 245), font=font)

    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def save_avatar(character_id: str, png_bytes: bytes, avatar_dir: str | Path) -> str:
    """Safely save avatar PNG bytes as `<character_id>.png` inside `avatar_dir`."""
    if not character_id or not character_id.strip():
        raise ValueError("character_id must not be empty")
    if "/" in character_id or "\\" in character_id or ".." in character_id or Path(character_id).name != character_id:
        raise ValueError(f"Unsafe character_id for avatar filename: {character_id!r}")

    # Re-encode so the stored file is a real image of sane size, without embedded card data
    try:
        with Image.open(io.BytesIO(bytes(png_bytes))) as img:
            img = img.convert("RGBA")
            img.thumbnail((MAX_AVATAR_PIXELS, MAX_AVATAR_PIXELS))
            out = io.BytesIO()
            img.save(out, format="PNG")
    except Exception as exc:
        raise CardParseError(f"Invalid avatar image: {exc}") from exc

    directory = Path(avatar_dir)
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{character_id}.png"
    target_path = directory / filename
    target_path.write_bytes(out.getvalue())
    return filename


def build_card_payload(character: Character) -> dict[str, Any]:
    """Construct a valid SillyTavern V2 JSON payload preserving extra keys from card_raw_json."""
    raw = character.card_raw_json if isinstance(character.card_raw_json, dict) else {}
    card_data: dict[str, Any] = {}

    if isinstance(raw.get("data"), dict):
        card_data.update(copy.deepcopy(raw["data"]))
        for k, v in raw.items():
            if k not in _V2_WRAPPER_KEYS and k not in card_data:
                card_data[k] = copy.deepcopy(v)
    else:
        for k, v in raw.items():
            if k not in _V2_WRAPPER_KEYS:
                card_data[k] = copy.deepcopy(v)

    card_data["name"] = character.name
    if character.display_name.strip():
        card_data["display_name"] = character.display_name.strip()
    card_data["description"] = character.card_description
    card_data["personality"] = character.card_personality
    card_data["scenario"] = character.card_scenario
    card_data["first_mes"] = character.card_first_mes
    card_data["mes_example"] = character.card_mes_example
    card_data["creator_notes"] = character.card_creator_notes
    card_data["system_prompt"] = character.card_system_prompt
    card_data["post_history_instructions"] = character.card_post_history_instructions
    card_data["tags"] = list(character.tags)
    card_data.setdefault("alternate_greetings", [])
    card_data.setdefault("creator", "")
    card_data.setdefault("character_version", "")
    extensions = card_data.get("extensions")
    extensions = dict(extensions) if isinstance(extensions, dict) else {}
    extensions.pop("gcmm", None)
    extensions[EXTENSION_KEY] = character.model_dump(include=set(_EXTENSION_FIELDS))
    card_data["extensions"] = extensions

    return {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": card_data,
    }


def load_avatar_bytes(character: Character, avatar_dir: str | Path) -> bytes:
    if character.avatar_path:
        base_dir = Path(avatar_dir).resolve()
        candidate = (base_dir / character.avatar_path).resolve()
        try:
            candidate.relative_to(base_dir)
            is_inside = True
        except ValueError:
            is_inside = False

        if is_inside and candidate.is_file():
            try:
                raw = candidate.read_bytes()
                with Image.open(io.BytesIO(raw)) as img:
                    img.load()
                return raw
            except Exception:
                pass

    return generate_placeholder_avatar(character.effective_name)


def export_character_card_png(character: Character, avatar_dir: str | Path) -> bytes:
    """Export a Character as a SillyTavern V2 PNG with base64-encoded JSON in the `chara` tEXt chunk."""
    avatar_bytes = load_avatar_bytes(character, avatar_dir)
    payload = build_card_payload(character)
    json_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    b64_text = base64.b64encode(json_bytes).decode("ascii")

    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("chara", b64_text)

    out = io.BytesIO()
    with Image.open(io.BytesIO(avatar_bytes)) as img:
        img.load()
        if img.mode not in ("RGB", "RGBA", "L", "LA"):
            img = img.convert("RGBA")
        img.save(out, format="PNG", pnginfo=pnginfo)
    return out.getvalue()
