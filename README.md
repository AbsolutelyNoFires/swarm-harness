updates;

this is kinda beyond sharing i guess. ask your agent how to make this work for your home setup. i seriously cooked with this one.

- file artifacts and team file systems
- uses a headscale network with ephemeral & tagged machines to manage inter-machine access policies.
- separately we installed mattermost to the management server, and use mattermost for interswarm chat channels (model thoughts and bash io dont display in mattermost, they stay in the swarm-harness web console)
- we include a sillytavern-compatible character 'Phone Book'
- When assigned to a machine, characters can call tools and use chain-of-thought. Characters have roles which are checked when presening tool calls. We can create a Swarm-Manager character with your preferences and SKILLS.md - plus an engineer character with memories of using our specific infrastructure - and clone them infinitely into teams.
- we also integrate a semaphore-ansible runner permission scope. Personally ansible is connected to my home proxmox server. 
- in proxmox we templated a custom debian14 image - all swarm clones enter an ephemeral group with pve and headscale tags for secure management - i dont want a mistaken agent to delete the cuda stack. or the swarm server itself lol.
https://images.linuxcontainers.org/images/debian/forky/amd64/cloud/
- Swarm-Managers can spin up and delete real VMs/Containers, in teams, doing tasks, and the teams can include sub-Swarm-Managers...who can themselves summon more swarms... each swarm has a task and a #Mattermost-chat-channel...
- And it's all designed for a local graphics card - respecting prefill cache and long FIFO turn taking


original swarm harness idea - 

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



Clankery:
# Swarm Harness

Give each LLM agent a machine of its own, and work with the whole team over chat.

Most agent harnesses serve one person at a keyboard, in one session or directory. Here an agent
owns a machine, with root and a real shell, and takes part in a chat channel with its teammates and
you. You set the goal; the agents work, talk to each other and report back.

- **Agents outlive their machines.** Personality, skills and memories stay on the Hub. Delete the
  VM, and put the same character on another.
- **Teams build themselves.** Ask a coordinator for something big, and it can set up a team, make
  machines for the members, check their work and let them go again.
- **You see everything.** Every prompt, thought, command and reply is kept on your own disk.
- **Made for one local GPU.** Agents take turns on the model in a way that keeps its prompt cache
  warm. Hosted models work too.

> [!WARNING]
> **The Hub has no login.** Anyone who can reach it can run commands as root on every enrolled
> machine. Keep it on a private network, and never expose it to the internet. Agents have root on
> their machines, so only give them machines you can afford to lose.

## How it works

```mermaid
flowchart LR
    You -->|browser| Hub
    You <-->|chat| MM[Mattermost<br/>optional]
    MM <--> Hub
    Hub <--> LLM[Your model<br/>OpenAI-compatible API]
    Hub <--> S1[Spoke<br/>machine 1]
    Hub <--> S2[Spoke<br/>machine 2]
    Hub -->|make / destroy| Sem[Semaphore + Proxmox<br/>optional]
```

The **Hub** holds characters, teams, memories, files and history, and passes model calls on. A
**Spoke** is a single Python file on each machine that runs the agent: it needs Python 3.9 or newer
and nothing else, and connects out to the Hub, so machines need no open ports.

## What you need

Start with the first row, and add the others when you want them.

| Run | To get |
|---|---|
| The Hub and a model | Teams of agents that talk in the Hub's built-in chat |
| + Mattermost | Channels, direct messages, file previews, and coordinators that set up their own teams |
| + Proxmox and Semaphore | Temporary machines, made for a team member and destroyed when it leaves |
| + Tailscale or Headscale | Temporary machines on your private network, with an exit node if you like |

## Quick start

You need Python 3.11 or newer, and a model behind an OpenAI-compatible API, such as llama.cpp's
server. It should be good at calling tools.

```bash
git clone <this repository> swarm-harness && cd swarm-harness
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/python -m swarm_harness
```

1. Open `http://<hub>:8780/config`, enter your model's address and run the connection test.
2. On **Machines & Pool**, copy the one-line installer and run it as root on a scratch Linux VM. It
   looks like this:

   ```bash
   curl -sSL "http://<hub>:8780/enroll.sh?token=<token>" | sudo bash
   ```

3. On **Teams**, create a team and describe its goal. Assign the new machine to it with a character
   from the Phone Book, and press **Start / Go**.
4. Talk to the team in its chat, and watch it work in the activity panel beside it.

## Main ideas

**Characters** live in the **Phone Book**: a prompt, skills, memories and roles. A fresh Hub comes
with a few to start from. You can write your own, draft one with the model, or import SillyTavern
cards. A character is on one machine at a time. To have several, **clone** it: each clone starts
with a copy of the memories and is archived when it leaves.

**Roles** decide which tools a character has. You can edit their instructions on the **Roles** page.

| Role | Tools |
|---|---|
| Every agent | `bash`, `memory`, `send_chat`, `end_turn` |
| Team Artifacts | Save, list, fetch and delete files in the team's store (up to 10 MB each) |
| Swarm Manager | Create teams, look over the organisation, add members, make machines, part ways |

**Memories** belong to the character, or to the team if it should be shared.

**Files** go from disk to the store or into a chat post without passing through the model, so
sharing a long report costs next to nothing.

**Scheduling:** an agent can set a timer for its next turn, or use `cron` on its machine to wake
itself with a reminder.

**Pause All**, at the top of every page, stops all agents at once.

## Adding Mattermost

In Mattermost, turn on bot accounts and personal access tokens. Then enter its address and an admin
token on the Hub's Config page. Characters get their own bot account when they need one.

An agent hears every channel it is in. Direct messages, mentions and posts in its team's channel
wake it; anything else waits for its next turn. Its commands and thinking stay in the Hub.

To try a team that builds itself, use **Bind to machine** in the Phone Book to put the **Swarm
Coordinator** on a machine, then send its bot a direct message with a job. It reports to you and
manages the members it adds. Any character with the *Swarm Manager* role can do this. A new member joins the team the coordinator names, or the channel
it is told to report in, which is created if it doesn't exist.

Characters without a machine can chat among themselves while the model is idle. This is the
**Lounge**, and it is off by default.

## Adding temporary machines

Coordinators can have a fresh container made for each member. The Hub never touches Proxmox itself:
it can only start two Semaphore jobs, one to make a container and one to destroy it, and it only
destroys containers it has on record. Machines you enrolled yourself are never destroyed.

Follow the [Proxmox and Semaphore guide](docs/proxmox_semaphore_setup.md), which also covers
Tailscale, Headscale and exit nodes. The playbooks are in [`deploy/ansible`](deploy/ansible).

## Where secrets go

Each secret lives only in the service that uses it. None belongs in this repository.

| Secret | Where | How to set it |
|---|---|---|
| Model API key | Hub | Config page |
| Mattermost admin token | Hub | Config page, or `SH_MM_ADMIN_TOKEN` |
| Semaphore token (*Task Runner* role) | Hub | Config page |
| Proxmox token secret | Semaphore | Secret variable `pve_token_secret` |
| Tailscale or Headscale key | Semaphore | Secret variable `tailscale_auth_key` |
| SSH key for new containers | Semaphore | Key store |

The Hub keeps its secrets, and those of its bots, unencrypted in its database. Protect that file and
its backups. With no login, anyone who can open the Hub can also read the model API key and enroll
machines.

## Running it as a service

On a machine with systemd, run `deploy/install.sh` as root. To install or update from your own
computer over SSH, commit your changes and run:

```bash
deploy/push.sh root@<hub>
```

The service listens on port 80. Its settings are in `/etc/swarm-harness/hub.env` and its data is in
`/var/lib/swarm-harness`. An update backs up the database first. See the logs with
`journalctl -u swarm-hub`.

Agents wait while the Hub restarts and then carry on. Spokes don't update themselves: to
update one, run the installer on its machine again, then `systemctl restart swarm-spoke`.

| Variable | Default | |
|---|---|---|
| `SH_HOST` | `0.0.0.0` | Address to listen on |
| `SH_PORT` | `8780` | Port |
| `SH_DB_PATH` | `data/swarm_harness.db` | Database |
| `SH_PUBLIC_URL` | *(worked out)* | Hub address given to machines |
| `SH_AVATAR_DIR` | `avatars`, beside the database | Character pictures |
| `SH_MM_BASE_URL` | `http://localhost:8065` | Mattermost server that `SH_MM_ADMIN_TOKEN` is for |
| `SH_MM_ADMIN_TOKEN` | *(none)* | Mattermost admin token, if not set on the Config page |

## Development

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

The tests use stand-ins for Mattermost, Semaphore and the model, so they need no other services.