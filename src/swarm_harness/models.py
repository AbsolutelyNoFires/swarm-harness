"""Pydantic domain models for Swarm Harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Skill(BaseModel):
    """Reusable markdown skill snippet attached to a Personality."""

    name: str
    content: str = ""


class Personality(BaseModel):
    """Portable agent personality definition (prompt + skills + defaults)."""

    id: str
    name: str
    role_title: str = ""
    system_prompt: str
    skills: list[Skill] = Field(default_factory=list)
    default_temperature: float | None = None
    default_max_tokens: int | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: float
    updated_at: float


class PersonalityCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    role_title: str = Field(default="", max_length=160)
    system_prompt: str = Field(min_length=1)
    skills: list[Skill] = Field(default_factory=list)
    default_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    default_max_tokens: int | None = Field(default=None, ge=64, le=32768)
    tags: list[str] = Field(default_factory=list)


class PersonalityUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    role_title: str | None = Field(default=None, max_length=160)
    system_prompt: str | None = Field(default=None, min_length=1)
    skills: list[Skill] | None = None
    default_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    default_max_tokens: int | None = Field(default=None, ge=64, le=32768)
    tags: list[str] | None = None


class MemoryItem(BaseModel):
    """Persistent key-value memory scoped to a Personality or a Team."""

    id: str
    scope: Literal["personality", "team"]
    owner_id: str
    key: str
    value: str
    updated_by_machine_id: str | None = None
    created_at: float
    updated_at: float


class MemoryUpsert(BaseModel):
    scope: Literal["personality", "team"] = "personality"
    owner_id: str
    key: str = Field(min_length=1, max_length=200)
    value: str
    updated_by_machine_id: str | None = None


class Machine(BaseModel):
    """Enrolled machine in the labor pool or currently assigned to a team."""

    id: str
    hostname: str
    label: str = ""
    description: str = ""
    os_info: str = ""
    arch: str = ""
    ip_address: str = ""
    tags: list[str] = Field(default_factory=list)
    status: Literal["online", "busy", "offline", "error"] = "offline"
    current_team_id: str | None = None
    current_team_name: str | None = None
    current_assignment_id: str | None = None
    current_callsign: str | None = None
    last_seen_at: float | None = None
    created_at: float


class MachineUpdate(BaseModel):
    label: str | None = None
    description: str | None = None
    tags: list[str] | None = None


class EnrollmentToken(BaseModel):
    """Pool/machine enrollment token metadata."""

    id: str
    label: str
    token_preview: str
    raw_token: str | None = None
    default_tags: list[str] = Field(default_factory=list)
    max_uses: int | None = None
    use_count: int = 0
    expires_at: float | None = None
    revoked: bool = False
    created_at: float


class EnrollmentTokenCreate(BaseModel):
    label: str = Field(default="Pool Token", min_length=1, max_length=120)
    default_tags: list[str] = Field(default_factory=list)
    max_uses: int | None = Field(default=None, ge=1)


class EnrollRequest(BaseModel):
    enrollment_token: str
    machine_id: str | None = None
    hostname: str = Field(min_length=1)
    label: str = ""
    description: str = ""
    os_info: str = ""
    arch: str = ""
    ip_address: str = ""
    tags: list[str] = Field(default_factory=list)


class EnrollResponse(BaseModel):
    machine_id: str
    machine_token: str
    hub_ws_path: str = "/ws/spoke"
    hub_llm_base_path: str = "/v1"


class TeamConfig(BaseModel):
    max_steps_per_turn: int | None = Field(default=None, ge=1, le=64)
    auto_wake_on_chat: bool = True
    max_auto_replies_without_tool: int | None = Field(default=None, ge=0, le=20)


class Team(BaseModel):
    id: str
    name: str
    goal: str = ""
    mode: Literal["mission", "persistent"] = "mission"
    status: Literal["draft", "active", "paused", "dissolved"] = "draft"
    config: TeamConfig = Field(default_factory=TeamConfig)
    created_at: float
    updated_at: float
    member_count: int = 0
    online_member_count: int = 0


class TeamCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    goal: str = ""
    mode: Literal["mission", "persistent"] = "mission"
    config: TeamConfig = Field(default_factory=TeamConfig)


class TeamUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    goal: str | None = None
    mode: Literal["mission", "persistent"] | None = None
    config: TeamConfig | None = None


class TeamAssignmentCreate(BaseModel):
    machine_id: str
    personality_id: str
    callsign: str = ""
    local_note: str = ""


class TeamAssignment(BaseModel):
    id: str
    team_id: str
    machine_id: str
    personality_id: str
    callsign: str
    local_note: str = ""
    status: Literal["active", "unassigned"] = "active"
    agent_state: Literal[
        "idle", "queued", "crunching", "running_tool", "done", "error", "offline"
    ] = "idle"
    last_chat_seq: int = 0
    assigned_at: float
    unassigned_at: float | None = None
    # Enriched view fields
    machine_hostname: str = ""
    machine_label: str = ""
    machine_description: str = ""
    machine_status: str = "offline"
    machine_tags: list[str] = Field(default_factory=list)
    personality_name: str = ""
    personality_role: str = ""


class ChatMessage(BaseModel):
    seq: int
    team_id: str
    team_seq: int
    sender_type: Literal["operator", "agent", "system"]
    sender_name: str
    assignment_id: str | None = None
    machine_id: str | None = None
    content: str
    mentions: list[str] = Field(default_factory=list)
    created_at: float


class ChatPostRequest(BaseModel):
    content: str = Field(min_length=1)
    sender_name: str = "operator"


class AgentEvent(BaseModel):
    id: int
    team_id: str | None = None
    assignment_id: str | None = None
    machine_id: str
    turn_id: str | None = None
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: float


class AgentEventCreate(BaseModel):
    team_id: str | None = None
    assignment_id: str | None = None
    turn_id: str | None = None
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)


class LLMCallLog(BaseModel):
    id: int
    team_id: str | None = None
    assignment_id: str | None = None
    machine_id: str | None = None
    personality_id: str | None = None
    callsign: str | None = None
    turn_id: str | None = None
    step_index: int = 0
    model: str = ""
    format_mode: str = "standard"
    request_messages: list[dict[str, Any]] = Field(default_factory=list)
    upstream_payload: dict[str, Any] = Field(default_factory=dict)
    response_raw: dict[str, Any] | str | None = None
    thinking_text: str = ""
    assistant_text: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cache_tokens: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    ttft_ms: float | None = None
    duration_ms: float = 0.0
    status_code: int | None = None
    error: str | None = None
    created_at: float


class GPULeaseInfo(BaseModel):
    turn_id: str
    machine_id: str | None = None
    team_id: str | None = None
    assignment_id: str | None = None
    callsign: str | None = None
    step_index: int = 0
    in_flight: bool = False
    acquired_at: float
    last_activity_at: float
    crunch_started_at: float | None = None


class GPUQueueEntry(BaseModel):
    turn_id: str
    machine_id: str | None = None
    callsign: str | None = None
    priority: int = 1
    enqueued_at: float


class GPUQueueStatus(BaseModel):
    max_concurrent: int = 1
    global_paused: bool = False
    active_leases: list[GPULeaseInfo] = Field(default_factory=list)
    waiting_queue: list[GPUQueueEntry] = Field(default_factory=list)
    last_prompt_tokens: int | None = None
    last_cache_tokens: int | None = None
    last_cache_hit_pct: float | None = None
    last_duration_ms: float | None = None


class SSHDeployRequest(BaseModel):
    hosts: list[str] = Field(min_length=1)
    ssh_user: str = "root"
    ssh_port: int = Field(default=22, ge=1, le=65535)
    identity_file: str = ""
    enrollment_token: str = ""
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    template_mode: bool = False


class SSHDeployHostResult(BaseModel):
    host: str
    ok: bool
    message: str
    stdout: str = ""
    stderr: str = ""
