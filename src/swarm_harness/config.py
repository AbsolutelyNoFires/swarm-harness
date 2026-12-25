"""Configuration models for Swarm Harness Hub."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Startup environment settings loaded from SH_* variables."""

    model_config = SettingsConfigDict(env_prefix="SH_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8780
    db_path: str = "data/swarm_harness.db"
    public_url: str = ""
    # Defaults to an "avatars" folder beside the database
    avatar_dir: str = ""
    # Used when no admin token was saved in the Web UI, and only against mm_base_url
    mm_admin_token: str = ""
    mm_base_url: str = "http://swarm:8065"


class HubConfig(BaseModel):
    """Runtime Hub configuration persisted in SQLite."""

    # Upstream local/remote OpenAI-compatible LLM endpoint
    llm_base_url: str = "http://cuda:8080/v1"
    llm_api_key: str = ""
    llm_model: str = ""
    llm_format_mode: Literal["auto", "standard", "gemma_strict", "qwen"] = "auto"
    llm_tool_mode: Literal["auto", "native", "json_prompt"] = "auto"
    disable_thinking: bool = False
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, ge=64, le=32768)
    context_window: int = Field(default=32768, ge=1024, le=262144)
    compaction_threshold: float = Field(default=0.75, ge=0.3, le=0.95)
    llm_timeout_seconds: float = Field(default=600.0, ge=10.0, le=3600.0)

    # Local GPU KV-cache-respecting scheduler controls
    max_concurrent_llm: int = Field(default=1, ge=1, le=32)
    max_steps_per_turn: int = Field(default=25, ge=1, le=100)
    lease_idle_yield_seconds: float = Field(default=30.0, ge=2.0, le=600.0)

    # Swarm behavior & anti-runaway controls
    max_auto_replies_without_tool: int = Field(default=2, ge=0, le=20)
    auto_post_plain_reply: bool = True
    global_paused: bool = False
    public_hub_url: str = ""

    # Oldest LLM calls and activity are dropped once the database is bigger than this
    max_database_mb: int = Field(default=8000, ge=200, le=1_000_000)

    # Lounge: idle chat among characters without a machine
    lounge_enabled: bool = False
    lounge_activity: float = Field(default=1.0, ge=0.0, le=2.0)
    # How long the GPU must have been free of real work before anyone chats
    lounge_quiet_seconds: float = Field(default=10.0, ge=0.0, le=3600.0)
    lounge_min_gap_seconds: float = Field(default=8.0, ge=0.0, le=3600.0)
    lounge_temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    lounge_max_tokens: int = Field(default=512, ge=16, le=4096)

    # Mattermost. The admin token is kept apart (see Database.get_mm_admin_token)
    # because this object is returned by the config API.
    mm_base_url: str = "http://swarm:8065"
    mm_default_team_id: str = ""
    # Channel URL names no character reads or posts in. Mattermost puts every account in
    # these two and won't let it leave town-square.
    mm_ignored_channels: str = "town-square, off-topic"

    # Temporary machines, made and destroyed by two Semaphore templates. Its token is kept
    # apart like Mattermost's.
    semaphore_url: str = ""
    semaphore_project_id: int = Field(default=1, ge=1)
    semaphore_spawn_template_id: int = Field(default=0, ge=0)
    semaphore_destroy_template_id: int = Field(default=0, ge=0)
    max_temp_machines: int = Field(default=4, ge=0, le=50)

    @property
    def can_spawn(self) -> bool:
        return bool(
            self.semaphore_url.strip()
            and self.semaphore_spawn_template_id
            and self.semaphore_destroy_template_id
            and self.max_temp_machines
        )

    @property
    def ignored_channels(self) -> set[str]:
        return {n.lstrip("#").lower() for n in re.split(r"[\s,]+", self.mm_ignored_channels) if n}
