swarm harness

The usage patterns for this app.

(1) user has started a new, dev/scratch virtual machine and wants to deploy a llm harness onto it . 
they want the agent to continue with an existing personality; importing memories, skills, personal prompt.
The user can safely close and delete the vm, and deploy the same agent elsewhere.

(2) user has four smart home devices, and has installed our swarm harness onto each.
while each drives their home machine, they can communicate to convey requests, and have an understanding of group/home topology.

(3) traditional swarm llm team tasks; like splitting into orthogonal thrusts for solution space searches. Or tackling separate bugs in a repo.
The user can - outside of this app - work hard to set up a dot-net debugging environment, as a vm template.
The user can spawn ten debugging vm, and then come to our app. they can quickly import? the ten machines, or export? our harness to them.
the swarm members then enroll and get their "you are a.." personality, memories, group chat channel, and direction to check, like your team are debugging and simulating ISSUE-1234 to document and resolve the cause of user bug reports.

Traditional Llm harness  - 
- are vaguely session scoped, or directory scoped, or not scoped at all.
- can run sandboxed commands or real shell.
- serves the purpose of a user sat at a keyboard with problems like "first format my csv. now make a pivot table. now i want to look at some graphs. now let's make decisions based off what we see."
- thinking trace is the property of the llm provider and the user owns their conversation history

The swarm harness -
- is machine scoped
- root access to real shell
- facilitates agents; shows them a context engineered for what they need to see, and accomodating the agentic loop of "tool, tool, preliminary thoughts, tool tool, chat message, end". 
- in general the remote swarm operator, human or agentic, has a broad goal in mind and is hands-off
- replaces the concept of the user, the <user> role in conversation, with the <swarm> chat channel 
- Transcripts, full thinking and tool logs, belong to the remote swarm operator, and the swarm members are ephemeral. NB - we aren't trying to cheat providers out of thinking traces, and we aren't engineering to somehow snatch them unoffered, we're just recording as much as possible to the remote operator disk.
- Personalities like "You are a UI designer", "You are a software engineer", and the context + tasks to suit them, are the building blocks for the remote operator to create the swarm
- In a web ui, the operator might define a task, define a team composition, and then click go
- Machine + harness combos maybe should enter unassigned labor pools until they're pulled into a team, where they remain until the team dissolves
- Teams have a chat channel
- when the llm finishes its tool-chat-end loop, or on the first instance, the swarm harness assembles for them a context, showing the agent's memories, team aims and the chat channel history, plus it's own tool calling conversation history on it's own machine. we should have to think more about this.


So its a hub-spoke model, the hub is where the operator works, and it hands out personalities and collects work product.
The harness itself should be minimal - bash tool, memory tool, and context history.

---

## Quick Start & Running

### Install & Start the Hub
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m swarm_harness --host 0.0.0.0 --port 8780
```

Open `http://<hub-host>:8780/` for the Operator Web UI:
- **Teams (`/`)**: Command center with unassigned labor pool count, active GPU lease / KV-cache banner, global Pause/Resume toggle, and team creation.
- **Team Workspace (`/teams/{id}`)**: Compose roster from the Labor Pool, watch live `<swarm>` chat with `@callsign` targeting, inspect real-time `bash` / `memory` / thinking streams, nudge agents, export Markdown transcripts, or dissolve teams back to the pool.
- **Machines & Labor Pool (`/machines`)**: Pull one-liner enrollment (`/enroll.sh`), VM-template golden-image auto-enroll (`template=true`), bulk SSH push-deploy, topology role descriptions, and pool token management.
- **Personalities (`/personalities`)**: Portable personas, reusable markdown skills, JSON import/export, and Hub-persisted memories that survive VM destruction.
- **LLM History (`/history`)**: Full operator-owned audit log of canonical Spoke messages, normalized upstream prompts (`gemma_strict` / `standard` / `qwen`), raw responses, `<think>` / `reasoning_content` traces, tool calls, and `llama.cpp` KV-cache reuse (`cache_n`).
- **Config (`/config`)**: Upstream OpenAI-compatible endpoint (default `http://cuda:8080/v1`), model discovery, connection test, Gemma/SmolLM formatting & tool mode, `600s` crunch timeout, context compaction threshold, and sequential GPU turn-lease tuning.

### Enrolling Target Machines (Zero-Dependency Spoke)
`swarm_spoke.py` uses **only the Python 3.9+ standard library** (no `pip install` needed on target VMs or smart-home devices):

```bash
# Standard VM / Raspberry Pi install (systemd or background fallback)
curl -sSL "http://<hub-host>:8780/enroll.sh?token=<ENROLL_TOKEN>" | sudo bash

# Golden VM Template mode (enables service on boot so cloned VMs auto-enroll uniquely)
curl -sSL "http://<hub-host>:8780/enroll.sh?token=<ENROLL_TOKEN>&template=true&tags=vm-pool" | sudo bash

# Run directly without installing
python3 src/swarm_harness/spoke/swarm_spoke.py --hub-url http://<hub-host>:8780 --token <ENROLL_TOKEN>
```

### Architecture Highlights
- **Spoke-Driven Loop + Hub LLM Proxy**: Each Spoke runs its own minimal loop (`bash`, `memory`, `send_chat`, `end_turn`) locally while proxying `/v1/chat/completions` through the Hub (zero upstream API keys on Spokes; 100% of raw transcripts and thinking traces stored on Hub disk).
- **KV-Cache-Respecting Local GPU Scheduler**: Enforces sequential execution (`max_concurrent_llm=1` default) with **turn-affinity leases** so one agent finishes its multi-step tool loop while its prefix is hot in KV cache, yielding only after `lease_idle_yield_seconds` if another agent is queued.
- **Append-Only, Prefix-Stable Context Engine**: Keeps Block 0 (`system`: personality, skills, machine profile, team mission & topology, initial memories) immutable across steps and turns, appends `<swarm_update>` chat deltas, and compacts into a new Epoch only when crossing `compaction_threshold`.

### Environment Variables
| Variable | Default | Description |
| --- | --- | --- |
| `SH_HOST` | `0.0.0.0` | Hub bind address |
| `SH_PORT` | `8780` | Hub listen port |
| `SH_DB_PATH` | `data/swarm_harness.db` | SQLite WAL persistence database |
| `SH_PUBLIC_URL` | *(auto)* | Optional public Hub URL override for `/enroll.sh` |

### Tests
```bash
.venv/bin/pytest -v
```


