#!/usr/bin/env bash
# Install or update the Hub on this machine. Run as root from an unpacked copy of the
# repository; deploy/push.sh does that for another machine. Safe to repeat.
set -euo pipefail

SRC=$(cd "$(dirname "$0")/.." && pwd)
APP=/opt/swarm-harness
DATA=/var/lib/swarm-harness
ENV_FILE=/etc/swarm-harness/hub.env

[ "$(id -u)" = 0 ] || { echo "Run this as root." >&2; exit 1; }
python3 -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 11))' ||
  { echo "Python 3.11 or newer with venv is needed (apt install python3-venv)." >&2; exit 1; }

id swarm-hub >/dev/null 2>&1 ||
  useradd --system --user-group --home-dir "$DATA" --shell /usr/sbin/nologin swarm-hub
install -d -o swarm-hub -g swarm-hub -m 0750 "$DATA"
install -d -m 0755 "$APP" /etc/swarm-harness

if [ ! -e "$ENV_FILE" ]; then
  cat > "$ENV_FILE" <<CONF
# Empty means every address, IPv4 and IPv6
SH_HOST=
SH_PORT=80
SH_DB_PATH=$DATA/swarm_harness.db
SH_PUBLIC_URL=http://$(hostname)
SH_MM_BASE_URL=http://$(hostname):8065
# SH_MM_ADMIN_TOKEN=
CONF
fi
chown root:root "$ENV_FILE"
chmod 0600 "$ENV_FILE"

# Build the new version next to the old one, so a failed download changes nothing
rm -rf "$APP/venv.new"
python3 -m venv "$APP/venv.new"
"$APP/venv.new/bin/pip" install --quiet --disable-pip-version-check "$SRC"
"$APP/venv.new/bin/python" -c 'import swarm_harness.app'

systemctl stop swarm-hub.service 2>/dev/null || true
if [ -e "$DATA/swarm_harness.db" ]; then
  python3 - "$DATA" <<'PY'
import os, sqlite3, sys
db = os.path.join(sys.argv[1], "swarm_harness.db")
new = db + ".before-update.new"
with sqlite3.connect(db) as src, sqlite3.connect(new) as dst:
    src.backup(dst)
os.chmod(new, 0o600)
os.replace(new, db + ".before-update")
PY
fi
rm -rf "$APP/venv.old"
[ ! -e "$APP/venv" ] || mv "$APP/venv" "$APP/venv.old"
mv "$APP/venv.new" "$APP/venv"

install -m 0644 "$SRC/deploy/swarm-hub.service" /etc/systemd/system/swarm-hub.service
systemctl daemon-reload
systemctl enable --quiet swarm-hub.service
systemctl restart swarm-hub.service

port=$(sed -n 's/^SH_PORT=//p' "$ENV_FILE")
for _ in $(seq 30); do
  if python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:${port:-8780}/healthz', timeout=2)" 2>/dev/null; then
    echo "The Hub is running on port ${port:-8780}."
    exit 0
  fi
  sleep 1
done
echo "The Hub did not come up:" >&2
journalctl -u swarm-hub.service -n 30 --no-pager >&2
exit 1
