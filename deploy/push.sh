#!/usr/bin/env bash
# Install or update the Hub on another machine with what is committed here:
#   deploy/push.sh root@swarm [extra ssh options]
set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:?usage: deploy/push.sh root@host [ssh options]}
shift
git diff --quiet HEAD || echo "Note: uncommitted changes are left out." >&2
git archive --format=tar HEAD | ssh "$@" "$host" '
  set -e
  dir=$(mktemp -d); trap "rm -rf $dir" EXIT
  tar -x -C "$dir"
  bash "$dir/deploy/install.sh"'
