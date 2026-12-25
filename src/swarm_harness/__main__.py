"""CLI entrypoint for running the Swarm Harness Hub."""

from __future__ import annotations

import argparse
import logging
import os
import re

import uvicorn

from swarm_harness.config import EnvSettings


def _hide_tokens(record: logging.LogRecord) -> bool:
    """Spokes connect with their token in the address, which uvicorn logs."""
    if isinstance(record.args, tuple):
        record.args = tuple(
            re.sub(r"token=[^&\s\"]+", "token=...", a) if isinstance(a, str) else a
            for a in record.args
        )
    return True


def main() -> None:
    env = EnvSettings()
    parser = argparse.ArgumentParser(description="Swarm Harness Hub Server")
    parser.add_argument("--host", default=env.host, help="Bind host (default: 0.0.0.0)")
    parser.add_argument(
        "--port", type=int, default=env.port, help="Listen port (default: 8780)"
    )
    parser.add_argument(
        "--db-path",
        default=env.db_path,
        help="SQLite database path (default: data/swarm_harness.db)",
    )
    parser.add_argument(
        "--public-url",
        default=env.public_url,
        help="Public Hub base URL for enrollment scripts (optional)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    os.environ["SH_HOST"] = args.host
    os.environ["SH_PORT"] = str(args.port)
    os.environ["SH_DB_PATH"] = args.db_path
    if args.public_url:
        os.environ["SH_PUBLIC_URL"] = args.public_url

    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s", level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").addFilter(_hide_tokens)
    uvicorn.run(
        "swarm_harness.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_config=None,
        access_log=False,  # every Spoke asks for its turn over HTTP; /history has the details
        timeout_graceful_shutdown=5,  # open pages and Spokes would hold it up for good
    )


if __name__ == "__main__":
    main()
