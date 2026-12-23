"""Configuration models for Swarm Harness Hub."""

from __future__ import annotations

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
    max_tokens: int = Field(default=2048, ge=64, le=32768)
    context_window: int = Field(default=32768, ge=1024, le=262144)
    compaction_threshold: float = Field(default=0.75, ge=0.3, le=0.95)
    llm_timeout_seconds: float = Field(default=600.0, ge=10.0, le=3600.0)

    # Local GPU KV-cache-respecting scheduler controls
    max_concurrent_llm: int = Field(default=1, ge=1, le=32)
    max_steps_per_turn: int = Field(default=12, ge=1, le=64)
    lease_idle_yield_seconds: float = Field(default=30.0, ge=2.0, le=600.0)

    # Swarm behavior & anti-runaway controls
    max_auto_replies_without_tool: int = Field(default=2, ge=0, le=20)
    auto_post_plain_reply: bool = True
    global_paused: bool = False
    public_hub_url: str = ""
