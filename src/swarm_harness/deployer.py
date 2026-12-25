"""Pull-based /enroll.sh bootstrap generator and async SSH push-deployer."""

from __future__ import annotations

import asyncio
import json
import shlex
from typing import Any

from swarm_harness.events import EventBus
from swarm_harness.models import SSHDeployHostResult, SSHDeployRequest


def render_enroll_script(
    *,
    hub_url: str,
    enrollment_token: str,
    label: str = "",
    tags: list[str] | None = None,
    description: str = "",
    template_mode: bool = False,
) -> str:
    """Render a self-contained bash script that installs and starts swarm_spoke.py."""
    clean_hub = hub_url.rstrip("/")
    cfg_obj: dict[str, Any] = {
        "hub_url": clean_hub,
        "enrollment_token": enrollment_token,
        "label": label,
        "tags": tags or [],
        "description": description,
        "template_mode": template_mode,
    }
    cfg_json = json.dumps(cfg_obj, indent=2)
    start_cmd = (
        "systemctl enable swarm-spoke.service && echo '[swarm-spoke] Template mode: enabled on boot (not started on template image).'"
        if template_mode
        else "systemctl enable --now swarm-spoke.service && echo '[swarm-spoke] systemd service started.'"
    )
    fallback_cmd = (
        "echo '[swarm-spoke] Template mode (no systemd): run python3 /opt/swarm-spoke/swarm_spoke.py --config /etc/swarm-spoke/config.json on boot.'"
        if template_mode
        else (
            "if [ -f /var/run/swarm-spoke.pid ]; then kill $(cat /var/run/swarm-spoke.pid) 2>/dev/null || true; fi\n"
            "  nohup python3 /opt/swarm-spoke/swarm_spoke.py --config /etc/swarm-spoke/config.json >/var/log/swarm-spoke.log 2>&1 &\n"
            "  echo $! > /var/run/swarm-spoke.pid\n"
            "  echo \"[swarm-spoke] Started in background (PID $(cat /var/run/swarm-spoke.pid)), log: /var/log/swarm-spoke.log\""
        )
    )

    return f"""#!/usr/bin/env bash
set -euo pipefail

HUB_URL={shlex.quote(clean_hub)}
INSTALL_DIR="/opt/swarm-spoke"
CONFIG_DIR="/etc/swarm-spoke"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[swarm-spoke] ERROR: python3 is required on the target machine." >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR" "$CONFIG_DIR"

echo "[swarm-spoke] Downloading swarm_spoke.py from $HUB_URL ..."
if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$HUB_URL/spoke/swarm_spoke.py" -o "$INSTALL_DIR/swarm_spoke.py"
elif command -v wget >/dev/null 2>&1; then
  wget -qO "$INSTALL_DIR/swarm_spoke.py" "$HUB_URL/spoke/swarm_spoke.py"
else
  python3 -c "import urllib.request; urllib.request.urlretrieve('$HUB_URL/spoke/swarm_spoke.py', '$INSTALL_DIR/swarm_spoke.py')"
fi
chmod +x "$INSTALL_DIR/swarm_spoke.py"

cat > "$CONFIG_DIR/config.json" <<'SWARM_CFG_EOF'
{cfg_json}
SWARM_CFG_EOF
chmod 600 "$CONFIG_DIR/config.json"

if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
  cat > /etc/systemd/system/swarm-spoke.service <<'SWARM_UNIT_EOF'
[Unit]
Description=Swarm Harness Machine Spoke Daemon
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/root
ExecStart=/usr/bin/env python3 /opt/swarm-spoke/swarm_spoke.py --config /etc/swarm-spoke/config.json
Restart=always
RestartSec=3
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
SWARM_UNIT_EOF
  systemctl daemon-reload
  {start_cmd}
else
  {fallback_cmd}
fi
"""


async def _deploy_single_host(
    host: str,
    script: str,
    req: SSHDeployRequest,
    event_bus: EventBus | None = None,
) -> SSHDeployHostResult:
    clean_host = host.strip()
    if not clean_host:
        return SSHDeployHostResult(host=host, ok=False, message="Empty host")

    target = f"{req.ssh_user}@{clean_host}" if "@" not in clean_host else clean_host
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(req.ssh_port),
    ]
    if req.identity_file.strip():
        cmd.extend(["-i", req.identity_file.strip()])
    cmd.extend([target, "bash -s"])

    if event_bus:
        event_bus.publish(
            "ssh_deploy", {"host": clean_host, "status": "connecting", "message": f"Connecting to {target}..."}
        )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=script.encode("utf-8")), timeout=60.0
        )
        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        ok = proc.returncode == 0
        message = (
            "Deployed & started swarm_spoke.py"
            if ok
            else f"SSH deploy failed (exit {proc.returncode}): {stderr or stdout}"
        )
    except FileNotFoundError:
        ok = False
        stdout = ""
        stderr = "ssh binary not found on Hub host"
        message = stderr
    except asyncio.TimeoutError:
        ok = False
        stdout = ""
        stderr = "SSH deployment timed out after 60s"
        message = stderr
    except Exception as exc:
        ok = False
        stdout = ""
        stderr = str(exc)
        message = f"Error: {exc}"

    if event_bus:
        event_bus.publish(
            "ssh_deploy",
            {
                "host": clean_host,
                "status": "ok" if ok else "error",
                "message": message,
                "stdout": stdout,
                "stderr": stderr,
            },
        )
    return SSHDeployHostResult(
        host=clean_host, ok=ok, message=message, stdout=stdout, stderr=stderr
    )


async def deploy_via_ssh(
    req: SSHDeployRequest,
    *,
    hub_url: str,
    enrollment_token: str,
    event_bus: EventBus | None = None,
) -> list[SSHDeployHostResult]:
    """Push-deploy swarm_spoke.py to one or more hosts concurrently over SSH."""
    script = render_enroll_script(
        hub_url=hub_url,
        enrollment_token=enrollment_token,
        tags=req.tags,
        description=req.description,
        template_mode=req.template_mode,
    )
    hosts = [h.strip() for h in req.hosts if h.strip()]
    results = await asyncio.gather(
        *[_deploy_single_host(h, script, req, event_bus) for h in hosts]
    )
    return list(results)
