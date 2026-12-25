from __future__ import annotations

import httpx
import pytest

from fake_mattermost import ADMIN, FakeMattermost, Hub
from swarm_harness.app import create_app


@pytest.fixture
async def hub(tmp_path, monkeypatch):
    monkeypatch.setenv("SH_MM_ADMIN_TOKEN", ADMIN)
    server = FakeMattermost()
    app = create_app(db_path=str(tmp_path / "h.db"), mm_transport=server.transport,
                     mm_ws_factory=server.connect)
    app.state.mm_bridge.backoff_base = 0.02
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as api:
            yield Hub(app, api, server)
