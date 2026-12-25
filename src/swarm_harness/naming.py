"""Themed, collision-safe names for cloned characters."""

from __future__ import annotations

import random
import re
import secrets
from collections.abc import Collection

THEMES: dict[str, tuple[str, ...]] = {
    "elements": (
        "Argon", "Boron", "Carbon", "Cobalt", "Copper", "Gallium", "Helium", "Indium",
        "Iridium", "Krypton", "Lithium", "Neon", "Nickel", "Osmium", "Radon", "Silicon",
        "Titanium", "Tungsten", "Xenon", "Zinc",
    ),
    "birds": (
        "Alpine Swift", "Barn Owl", "Black Kite", "Bullfinch", "Curlew", "Dunnock",
        "Goldcrest", "Goshawk", "Kestrel", "Kingfisher", "Lapwing", "Nightjar", "Osprey",
        "Peregrine", "Redstart", "Sandpiper", "Skylark", "Turnstone", "Wagtail", "Wren",
    ),
    "minerals": (
        "Agate", "Azurite", "Beryl", "Calcite", "Feldspar", "Fluorite", "Galena", "Garnet",
        "Gypsum", "Hematite", "Jasper", "Malachite", "Mica", "Obsidian", "Olivine", "Opal",
        "Pyrite", "Quartz", "Topaz", "Zircon",
    ),
    "stars": (
        "Achernar", "Aldebaran", "Altair", "Antares", "Arcturus", "Bellatrix", "Capella",
        "Deneb", "Electra", "Fomalhaut", "Hadar", "Maia", "Mimosa", "Mira", "Polaris",
        "Procyon", "Regulus", "Rigel", "Sirius", "Vega",
    ),
}
DEFAULT_THEME = "birds"

# Mattermost allows 64 characters; leave room for the "-4f2a" suffix
_MAX_HANDLE_BASE = 50


def generate_clone_name(
    taken: Collection[str], *, theme: str = "", rng: random.Random | None = None
) -> str:
    """Return an unused name such as `Boron-Alpine-Swift` (theme picks the second half)."""
    theme = theme.strip().lower() or DEFAULT_THEME
    if theme not in THEMES:
        raise ValueError(f"Unknown name theme '{theme}'. Choose from: {', '.join(THEMES)}")
    rng = rng or random.Random()
    used = {name.lower() for name in taken}
    prefixes = THEMES["stars" if theme == "elements" else "elements"]
    names = [f"{a}-{b}".replace(" ", "-") for a in prefixes for b in THEMES[theme]]
    free = [n for n in names if n.lower() not in used]
    if free:
        return rng.choice(free)
    base, number = rng.choice(names), 2
    while f"{base}-{number}".lower() in used:
        number += 1
    return f"{base}-{number}"


def mm_handle(name: str, taken: Collection[str]) -> str:
    """Return an unused Mattermost username such as `boron-alpine-swift-4f2a`."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:_MAX_HANDLE_BASE].strip("-")
    if not base or not base[0].isalpha():
        base = f"agent-{base}".strip("-")
    used = {handle.lower() for handle in taken}
    while True:
        handle = f"{base}-{secrets.token_hex(2)}"
        if handle not in used:
            return handle
