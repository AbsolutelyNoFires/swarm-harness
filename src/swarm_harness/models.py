"""Pydantic domain models for Swarm Harness."""

from __future__ import annotations

import re
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, computed_field, create_model


class Skill(BaseModel):
    """Reusable markdown skill snippet attached to a Character."""

    name: str
    content: str = ""


Role = Literal["swarm_manage", "team_artifacts"]
KNOWN_ROLES: tuple[str, ...] = get_args(Role)


class CharacterFields(BaseModel):
    """Operator-editable fields of a Phone Book card."""

    name: str = Field(min_length=1, max_length=120)
    display_name: str = Field(default="", max_length=120)
    role_title: str = Field(default="", max_length=160)
    # Working prompt used when the character is bound to a machine. When blank, the
    # persona is composed from the SillyTavern card fields instead.
    system_prompt: str = ""
    skills: list[Skill] = Field(default_factory=list)
    roles: list[Role] = Field(default_factory=list)
    default_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    default_max_tokens: int | None = Field(default=None, ge=64, le=32768)
    tags: list[str] = Field(default_factory=list)

    # SillyTavern card
    card_description: str = ""
    card_personality: str = ""
    card_scenario: str = ""
    card_first_mes: str = ""
    card_mes_example: str = ""
    card_system_prompt: str = ""
    card_post_history_instructions: str = ""
    card_creator_notes: str = ""
    card_raw_json: dict[str, Any] = Field(default_factory=dict)

    # Mattermost identity
    mm_username: str = ""
    mm_user_id: str = ""
    mm_bot_token: str = ""

    # Idle-chat (Lounge) sliders
    enabled: bool = True
    chattiness: float = Field(default=0.5, ge=0.0, le=1.0)
    energy: float = Field(default=50.0, ge=0.0, le=100.0)
    energy_regen_per_min: float = Field(default=12.0, ge=0.0, le=200.0)
    energy_threshold: float = Field(default=60.0, ge=1.0, le=100.0)
    reply_cooldown_seconds: float = Field(default=45.0, ge=0.0, le=3600.0)


class CharacterCreate(CharacterFields):
    pass


# Every editable field, optional. Range checks run when the patch is merged onto the
# stored card (see Database.update_character), so constraints live in one place only.
CharacterUpdate = create_model(
    "CharacterUpdate",
    __config__=ConfigDict(extra="forbid"),
    **{
        name: (field.annotation | None, None)
        for name, field in CharacterFields.model_fields.items()
    },
)


class Character(CharacterFields):
    """Phone Book card: a portable persona, or an independent clone of one."""

    id: str
    # Never serialized: API responses and Spoke bundles must not carry bot credentials.
    mm_bot_token: str = Field(default="", exclude=True, repr=False)
    avatar_path: str | None = None
    last_spoke_at: float | None = None
    is_clone: bool = False
    parent_character_id: str | None = None
    clone_note: str = ""
    status: Literal["active", "archived"] = "active"
    archived_at: float | None = None
    created_at: float
    updated_at: float
    # Enriched view fields (None when machineless)
    active_machine_id: str | None = None
    active_team_id: str | None = None
    active_assignment_id: str | None = None
    active_callsign: str | None = None
    active_machine_label: str | None = None
    active_team_name: str | None = None

    @computed_field
    @property
    def has_mm_token(self) -> bool:
        return bool(self.mm_bot_token)

    @property
    def effective_name(self) -> str:
        return self.display_name.strip() or self.name.strip()

    @property
    def persona_prompt(self) -> str:
        """Prompt for machine-bound work: working prompt plus any card persona text."""
        parts: list[str] = []
        lead = self.system_prompt.strip() or self.card_system_prompt.strip()
        if lead:
            parts.append(lead)
        for title, text in (
            ("About you", self.card_description),
            ("Your personality", self.card_personality),
            ("Scenario", self.card_scenario),
        ):
            if text.strip():
                parts.append(f"{title}: {text.strip()}")
        prompt = "\n\n".join(parts) or f"You are {self.effective_name}."
        return re.sub(
            r"\{\{(char|user)\}\}",
            lambda m: self.effective_name if m.group(1).lower() == "char" else "the operator",
            prompt,
            flags=re.IGNORECASE,
        )


class CharacterCloneRequest(BaseModel):
    name: str = Field(default="", max_length=120)
    theme: str = ""
    note: str = ""


class CharacterArchiveRequest(BaseModel):
    reason: str = ""


class PartWaysRequest(BaseModel):
    reason: str = ""


class CharacterGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    style_hint: str = ""


class CharacterArchive(BaseModel):
    """Frozen snapshot taken when a clone parts ways."""

    id: str
    character_id: str
    parent_character_id: str | None = None
    callsign: str = ""
    machine_id: str | None = None
    team_id: str | None = None
    reason: str = ""
    memories: list[dict[str, Any]] = Field(default_factory=list)
    recent_events: list[dict[str, Any]] = Field(default_factory=list)
    created_at: float


class MemoryItem(BaseModel):
    """Persistent key-value memory scoped to a Character or a Team."""

    id: str
    scope: Literal["character", "team"]
    owner_id: str
    key: str
    value: str
    updated_by_machine_id: str | None = None
    created_at: float
    updated_at: float


class MemoryUpsert(BaseModel):
    scope: Literal["character", "team"] = "character"
    owner_id: str
    key: str = Field(min_length=1, max_length=200)
    value: str
    updated_by_machine_id: str | None = None


class Artifact(BaseModel):
    """A team-owned deliverable stored in the Hub's canonical `/<team-slug>/<path>` store."""

    id: str
    team_id: str
    team_slug: str = ""
    path: str
    canonical_path: str = ""
    url: str = ""
    content_type: str = "application/octet-stream"
    size_bytes: int = 0
    sha256: str = ""
    revision: int = 1
    description: str = ""
    uploaded_by_character_id: str | None = None
    uploaded_by_callsign: str = ""
    storage_relpath: str = Field(default="", exclude=True)
    created_at: float
    updated_at: float


class RoleDefinition(BaseModel):
    """A Role in the Hub registry: owns tools, role instructions, and per-tool instructions."""

    id: str
    display_name: str
    description: str = ""
    is_builtin: bool = True
    applies_to_all: bool = False
    tools: list[str] = Field(default_factory=list)
    instructions: str = ""
    tool_instructions: dict[str, str] = Field(default_factory=dict)
    dynamic_facts: list[str] = Field(default_factory=list)
    updated_at: float = 0.0


class RoleUpdate(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = None
    instructions: str | None = None
    tool_instructions: dict[str, str] | None = None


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
    lifecycle: Literal["persistent", "managed_ephemeral"] = "persistent"
    proxmox_vmid: int | None = None
    semaphore_task_id: str | None = None
    pending_destroy: bool = False
    current_team_id: str | None = None
    current_team_name: str | None = None
    current_assignment_id: str | None = None
    current_callsign: str | None = None
    last_seen_at: float | None = None
    created_at: float


class TempMachine(BaseModel):
    """A container made for one clone, from the request until it is destroyed."""

    id: str
    vmid: int
    hostname: str
    # pending: being made; claimed: enrolled and in use; destroying: until confirmed gone
    status: Literal["pending", "claimed", "destroying", "destroyed"] = "pending"
    character_id: str
    character_name: str = ""
    team_id: str
    note: str = ""
    requested_by: str | None = None  # assignment to tell if it fails
    reports_to_character_id: str | None = None
    report_channel_id: str = ""
    machine_id: str | None = None
    connected: bool = False
    spawn_task_id: int | None = None
    destroy_task_id: int | None = None
    attempts: int = 0
    retry_at: float = 0.0
    error: str = ""
    created_at: float
    expires_at: float


class SpawnRequest(BaseModel):
    character_id: str
    clone_name: str = Field(default="", max_length=120)
    local_note: str = ""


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
    max_steps_per_turn: int | None = Field(default=None, ge=1, le=100)
    auto_wake_on_chat: bool = True
    max_auto_replies_without_tool: int | None = Field(default=None, ge=0, le=20)
    # Made by binding one character straight to a machine; ends when it is unbound
    solo: bool = False


class Team(BaseModel):
    id: str
    name: str
    goal: str = ""
    mode: Literal["mission", "persistent"] = "mission"
    status: Literal["draft", "active", "paused", "dissolved"] = "draft"
    config: TeamConfig = Field(default_factory=TeamConfig)
    created_at: float
    updated_at: float
    # Where the team talks. Blank means the Hub's own team chat.
    mm_channel_id: str = ""
    mm_channel_name: str = ""
    # The coordinator that set the team up, if one did
    created_by_character_id: str | None = None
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
    character_id: str
    callsign: str = ""
    local_note: str = ""
    # Fork the card first and bind the clone instead of the canonical character
    clone: bool = False
    clone_name: str = Field(default="", max_length=120)
    reports_to_character_id: str | None = None
    report_channel_id: str = ""


class TeamAssignment(BaseModel):
    id: str
    team_id: str
    machine_id: str
    character_id: str
    callsign: str
    local_note: str = ""
    status: Literal["active", "unassigned"] = "active"
    agent_state: Literal[
        "idle", "queued", "crunching", "running_tool", "done", "error", "offline"
    ] = "idle"
    last_chat_seq: int = 0
    reports_to_character_id: str | None = None
    report_channel_id: str = ""
    assigned_at: float
    unassigned_at: float | None = None
    # Enriched view fields
    machine_hostname: str = ""
    machine_label: str = ""
    machine_description: str = ""
    machine_status: str = "offline"
    machine_tags: list[str] = Field(default_factory=list)
    character_name: str = ""
    character_role: str = ""
    is_clone: bool = False
    mm_username: str = ""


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
    character_id: str | None = None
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


class Channel(BaseModel):
    """Mattermost channel, DM or group DM that at least one character is in."""

    mm_channel_id: str
    mm_team_id: str = ""
    name: str = ""
    display_name: str = ""
    channel_type: Literal["O", "P", "D", "G"] = "O"
    header: str = ""
    members: list[str] = Field(default_factory=list)
    catchup_cursor_ms: int = 0

    @property
    def label(self) -> str:
        if self.channel_type in ("D", "G"):
            return self.display_name or "Direct message"
        return f"#{self.name or self.mm_channel_id}"


class Strand(BaseModel):
    """One conversation: a channel's top level, a thread, or a DM."""

    strand_id: str
    mm_channel_id: str
    root_post_id: str | None = None
    strand_type: Literal["channel_top", "thread", "dm", "gm"]
    title: str = ""


class Message(BaseModel):
    """A Mattermost post mirrored into the Hub."""

    seq: int = 0
    mm_post_id: str
    strand_id: str
    mm_channel_id: str
    root_post_id: str | None = None
    user_id: str
    username: str = ""
    display_name: str = ""
    is_bot: bool = False
    character_id: str | None = None
    content: str
    mentions: list[str] = Field(default_factory=list)
    create_at_ms: int


class ServerTokenRequest(BaseModel):
    token: str = Field(min_length=1)


class TeamChannelRequest(BaseModel):
    # Existing or new channel; blank names it after the team
    channel: str = Field(default="", max_length=64)


class CharacterBindRequest(BaseModel):
    machine_id: str
    goal: str = ""
    clone: bool = False
    clone_name: str = Field(default="", max_length=120)


class LoungeSettings(BaseModel):
    """Changes to the lounge_* settings; ranges are checked when merged into HubConfig."""

    model_config = ConfigDict(extra="forbid")

    lounge_enabled: bool | None = None
    lounge_activity: float | None = None
    lounge_quiet_seconds: float | None = None
    lounge_min_gap_seconds: float | None = None
    lounge_temperature: float | None = None
    lounge_max_tokens: int | None = None


class LoungeTurnRequest(BaseModel):
    character_id: str | None = None
