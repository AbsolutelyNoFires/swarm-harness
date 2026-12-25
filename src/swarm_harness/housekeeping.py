"""Small jobs that keep a Hub running unattended."""

from __future__ import annotations

import asyncio
import logging

from swarm_harness.db import Database
from swarm_harness.mattermost import MattermostError
from swarm_harness.mm_provision import MattermostProvisioner

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 60.0


class Housekeeping:
    def __init__(self, db: Database, mm: MattermostProvisioner) -> None:
        self.db = db
        self.mm = mm
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.wait({self._task})

    async def _run(self) -> None:
        while True:
            for job in (self.retire_bots, self.limit_history):
                try:
                    await job()
                except Exception:
                    logger.exception("Housekeeping failed")
            await asyncio.sleep(INTERVAL_SECONDS)

    async def retire_bots(self) -> None:
        """Disable bots that couldn't be when their character left."""
        try:
            await self.mm.finish_retiring()
        except MattermostError as exc:
            logger.warning("Bots of departed characters are still enabled: %s", exc)

    async def limit_history(self) -> None:
        limit = (await self.db.get_config()).max_database_mb
        while await self.db.used_mb() > limit:
            dropped = await self.db.prune_history()
            if not dropped:
                return
            logger.info("Database is over %s MB: dropped the oldest %s LLM calls", limit, dropped)
