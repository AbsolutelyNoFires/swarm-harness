"""Async Mattermost v4 REST client. Every call names the token it acts with."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import quote as _quote

import httpx


class MattermostError(Exception):
    """Error raised when a Mattermost API request fails."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def is_system_post(post: dict[str, Any]) -> bool:
    """Joins, header changes, and the DM Mattermost sends in a new bot's name."""
    kind = str(post.get("type") or "")
    return kind.startswith("system_") or kind == "add_bot_teams_channels"


def quote(segment: str) -> str:
    """Escape one URL path segment, slashes and dot-segments included."""
    return _quote(segment, safe="").replace("..", "%2E%2E")


class MattermostClient:
    """Shared async HTTP client for Mattermost API v4 supporting per-request bot tokens."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
        user_cache_ttl: float = 300.0,
    ) -> None:
        self._base_url: str = base_url.rstrip("/")
        self._user_cache_ttl: float = max(0.0, user_cache_ttl)
        self._user_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    @property
    def base_url(self) -> str:
        return self._base_url

    @base_url.setter
    def base_url(self, value: str) -> None:
        self._base_url = value.rstrip("/")

    def clear_user_cache(self) -> None:
        self._user_cache.clear()

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> MattermostClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def _request(
        self,
        method: str,
        path: str,
        token: str | None = None,
        params: dict[str, Any] | None = None,
        json: Any = None,
        files: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self._base_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            response = await self._client.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                json=json,
                files=files,
            )
        except httpx.HTTPError as exc:
            raise MattermostError(f"Mattermost HTTP error on {method} {path}: {exc}") from exc

        if response.status_code >= 400:
            body = response.text
            detail = body
            try:
                err_json = response.json()
                if isinstance(err_json, dict) and err_json.get("message"):
                    detail = str(err_json["message"])
            except ValueError:
                pass
            raise MattermostError(
                f"Mattermost API error {response.status_code} on {method} {path}: {detail}",
                status_code=response.status_code,
                body=body,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise MattermostError(
                f"Invalid JSON from Mattermost on {method} {path}",
                status_code=response.status_code,
                body=response.text,
            ) from exc

    async def ping(self) -> dict[str, Any]:
        """Check Mattermost server health via GET /api/v4/system/ping."""
        data = await self._request("GET", "/api/v4/system/ping")
        return data if isinstance(data, dict) else {"status": str(data)}

    async def get_me(self, token: str) -> dict[str, Any]:
        """Fetch authenticated bot/user profile via GET /api/v4/users/me."""
        data = await self._request("GET", "/api/v4/users/me", token=token)
        if not isinstance(data, dict):
            raise MattermostError("Unexpected response format from /api/v4/users/me")
        return data

    async def get_channels_for_user(self, token: str, user_id: str) -> list[dict[str, Any]]:
        """All live channels, DMs and group DMs a user belongs to, across teams."""
        try:
            data = await self._request("GET", f"/api/v4/users/{user_id}/channels", token=token)
        except MattermostError as exc:
            if exc.status_code == 404:  # belongs to no channel yet
                return []
            raise
        return [c for c in data or [] if not int(c.get("delete_at") or 0)]

    async def get_posts_after(
        self,
        token: str,
        channel_id: str,
        after_ms: int,
        *,
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        """Every visible post created after `after_ms`, oldest first.

        Walks back page by page instead of using `since=`, which silently truncates
        after 1000 posts. With after_ms=0 only the newest page is returned.
        """
        found: dict[str, dict[str, Any]] = {}
        before = ""
        while True:
            params: dict[str, Any] = {"per_page": per_page}
            if before:
                params["before"] = before
            payload = await self._request(
                "GET", f"/api/v4/channels/{channel_id}/posts", token=token, params=params
            )
            page = list((payload.get("posts") or {}).values())
            order = payload.get("order") or []
            for post in page:
                if (
                    int(post.get("create_at") or 0) > after_ms
                    and not int(post.get("delete_at") or 0)
                    and not is_system_post(post)
                ):
                    found[post["id"]] = post
            # `posts` may also hold thread roots from further back; `order` is the page itself
            in_page = [p for p in page if p["id"] in set(order)]
            oldest = min(in_page, key=lambda p: int(p["create_at"]), default=None)
            if (
                after_ms <= 0
                or len(order) < per_page
                or oldest is None
                or int(oldest["create_at"]) <= after_ms
                or oldest["id"] == before
            ):
                break
            before = oldest["id"]
        return sorted(found.values(), key=lambda p: (int(p["create_at"]), p["id"]))

    async def get_user(self, token: str, user_id: str) -> dict[str, Any]:
        """Fetch a Mattermost user by ID using an in-memory TTL cache."""
        now = time.monotonic()
        cached = self._user_cache.get(user_id)
        if cached is not None:
            cached_at, user_data = cached
            if self._user_cache_ttl <= 0.0 or (now - cached_at) < self._user_cache_ttl:
                return user_data

        data = await self._request("GET", f"/api/v4/users/{user_id}", token=token)
        if not isinstance(data, dict):
            raise MattermostError(f"Unexpected response format for user {user_id}")
        self._user_cache[user_id] = (now, data)
        return data

    async def get_user_by_username(self, token: str, username: str) -> dict[str, Any] | None:
        try:
            return await self._request("GET", f"/api/v4/users/username/{quote(username)}", token=token)
        except MattermostError as exc:
            if exc.status_code in (400, 404):
                return None
            raise

    async def get_channel(self, token: str, channel_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/api/v4/channels/{channel_id}", token=token)

    async def get_channel_users(
        self, token: str, channel_id: str, *, per_page: int = 100
    ) -> list[dict[str, Any]]:
        """Active users in a channel via GET /api/v4/users?in_channel=<id>."""
        data = await self._request(
            "GET",
            "/api/v4/users",
            token=token,
            params={"in_channel": channel_id, "per_page": per_page},
        )
        return [u for u in data or [] if not int(u.get("delete_at") or 0)]

    async def get_channel_by_name(
        self, token: str, team_id: str, name: str
    ) -> dict[str, Any] | None:
        try:
            return await self._request(
                "GET", f"/api/v4/teams/{team_id}/channels/name/{quote(name)}", token=token
            )
        except MattermostError as exc:
            if exc.status_code == 404:
                return None
            raise

    async def create_post(
        self,
        token: str,
        channel_id: str,
        message: str,
        root_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a post (or thread reply when root_id is provided) in Mattermost."""
        payload: dict[str, Any] = {
            "channel_id": channel_id,
            "message": message,
        }
        if root_id:
            payload["root_id"] = root_id

        data = await self._request(
            "POST",
            "/api/v4/posts",
            token=token,
            json=payload,
        )
        if not isinstance(data, dict):
            raise MattermostError("Unexpected response format from POST /api/v4/posts")
        return data

    # ------------------------------------------------------------------
    # Provisioning (admin token)
    # ------------------------------------------------------------------

    async def get_client_config(self, token: str) -> dict[str, Any]:
        return await self._request(
            "GET", "/api/v4/config/client", token=token, params={"format": "old"}
        )

    async def list_teams(self, token: str) -> list[dict[str, Any]]:
        teams = await self._request("GET", "/api/v4/teams", token=token, params={"per_page": 200})
        return [t for t in teams or [] if not int(t.get("delete_at") or 0)]

    async def create_bot(
        self, token: str, username: str, display_name: str = "", description: str = ""
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/api/v4/bots",
            token=token,
            json={"username": username, "display_name": display_name, "description": description},
        )

    async def enable_bot(self, token: str, user_id: str) -> dict[str, Any]:
        return await self._request("POST", f"/api/v4/bots/{user_id}/enable", token=token)

    async def disable_bot(self, token: str, user_id: str) -> dict[str, Any]:
        """Disable a bot. Mattermost rejects its access tokens from then on."""
        return await self._request("POST", f"/api/v4/bots/{user_id}/disable", token=token)

    async def create_user_access_token(
        self, token: str, user_id: str, description: str
    ) -> str:
        data = await self._request(
            "POST",
            f"/api/v4/users/{user_id}/tokens",
            token=token,
            json={"description": description},
        )
        return str(data["token"])

    async def set_user_avatar(self, token: str, user_id: str, png: bytes) -> None:
        await self._request(
            "POST",
            f"/api/v4/users/{user_id}/image",
            token=token,
            files={"image": ("avatar.png", png, "image/png")},
        )

    async def add_user_to_team(self, token: str, team_id: str, user_id: str) -> None:
        await self._request(
            "POST",
            f"/api/v4/teams/{team_id}/members",
            token=token,
            json={"team_id": team_id, "user_id": user_id},
        )

    async def create_channel(
        self,
        token: str,
        team_id: str,
        name: str,
        display_name: str,
        *,
        header: str = "",
        private: bool = False,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/api/v4/channels",
            token=token,
            json={
                "team_id": team_id,
                "name": name,
                "display_name": display_name,
                "header": header,
                "type": "P" if private else "O",
            },
        )

    async def add_user_to_channel(self, token: str, channel_id: str, user_id: str) -> None:
        await self._request(
            "POST",
            f"/api/v4/channels/{channel_id}/members",
            token=token,
            json={"user_id": user_id},
        )

    async def update_channel_header(
        self, token: str, channel_id: str, header: str
    ) -> dict[str, Any]:
        return await self._request(
            "PUT", f"/api/v4/channels/{channel_id}/patch", token=token, json={"header": header}
        )

    async def create_direct_channel(
        self, token: str, user_id: str, other_user_id: str
    ) -> dict[str, Any]:
        """Open (or fetch) the DM channel between two users."""
        return await self._request(
            "POST", "/api/v4/channels/direct", token=token, json=[user_id, other_user_id]
        )
