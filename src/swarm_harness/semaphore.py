"""Async client for the few Semaphore UI calls the Hub makes: run a task, watch it, stop it."""

from __future__ import annotations

import json
from typing import Any

import httpx

# "rejected" is a refused approval; Semaphore never runs such a task
FAILED = {"error", "stopped", "rejected"}
FINISHED = FAILED | {"success"}


class SemaphoreError(Exception):
    """A Semaphore request failed. `refused` means it certainly had no effect."""

    def __init__(self, message: str, *, refused: bool = False) -> None:
        super().__init__(message)
        self.refused = refused


class SemaphoreUnreachable(SemaphoreError):
    """No connection was made at all."""


class SemaphoreClient:
    def __init__(
        self, timeout: float = 15.0, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self, method: str, base_url: str, token: str, path: str, body: Any = None
    ) -> httpx.Response:
        url = f"{base_url.rstrip('/')}/api{path}"
        try:
            resp = await self._client.request(
                method, url, json=body, headers={"Authorization": f"Bearer {token}"}
            )
        except (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.InvalidURL,
            httpx.UnsupportedProtocol,
        ) as exc:
            raise SemaphoreUnreachable(f"Can't reach Semaphore: {exc}", refused=True) from exc
        except httpx.HTTPError as exc:
            raise SemaphoreError(f"Semaphore did not answer: {exc or type(exc).__name__}") from exc
        if resp.status_code >= 400 and not (method == "GET" and resp.status_code == 404):
            raise SemaphoreError(
                f"Semaphore answered {resp.status_code} to {method} {path}: {resp.text[:300]}",
                refused=resp.status_code < 500,
            )
        return resp

    async def run(
        self,
        base_url: str,
        token: str,
        project_id: int,
        template_id: int,
        variables: dict[str, Any],
        *,
        secrets: dict[str, str] | None = None,
        message: str = "",
    ) -> int:
        """Start a task and return its id. `secrets` are kept out of the stored task."""
        body: dict[str, Any] = {
            "template_id": template_id,
            "environment": json.dumps(variables),
            "message": message,
        }
        if secrets:
            body["secret"] = json.dumps(secrets)
        resp = await self._request("POST", base_url, token, f"/project/{project_id}/tasks", body)
        try:
            return int(resp.json()["id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise SemaphoreError("Semaphore gave no task id") from exc

    async def task_status(self, base_url: str, token: str, project_id: int, task_id: int) -> str:
        """The task's status, or "" if Semaphore no longer has it."""
        resp = await self._request("GET", base_url, token, f"/project/{project_id}/tasks/{task_id}")
        if resp.status_code == 404:
            return ""
        try:
            return str(resp.json()["status"])
        except (ValueError, KeyError, TypeError) as exc:
            raise SemaphoreError("Semaphore gave no task status") from exc

    async def stop(self, base_url: str, token: str, project_id: int, task_id: int) -> None:
        await self._request("POST", base_url, token, f"/project/{project_id}/tasks/{task_id}/stop", {})

    async def template(
        self, base_url: str, token: str, project_id: int, template_id: int
    ) -> tuple[str, set[str]]:
        """The template's name and survey variables. The name is "" if there is no such template."""
        resp = await self._request(
            "GET", base_url, token, f"/project/{project_id}/templates/{template_id}"
        )
        if resp.status_code == 404:
            return "", set()
        try:
            data = resp.json()
            return str(data["name"]), {str(v["name"]) for v in data.get("survey_vars") or []}
        except (ValueError, KeyError, TypeError) as exc:
            raise SemaphoreError("This doesn't look like a Semaphore server") from exc
