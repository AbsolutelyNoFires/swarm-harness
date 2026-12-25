"""In-memory Mattermost server and Hub helper shared by tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
import uuid

import httpx

ADMIN = "adm1n-s3cret"
URL = "http://swarm:8065"


class FakeSocket:
    def __init__(self, server: FakeMattermost) -> None:
        self.server = server
        self.queue: asyncio.Queue = asyncio.Queue()
        self.user_id = ""
        self.seq = 0

    async def send(self, raw: str) -> None:
        token = json.loads(raw)["data"]["token"]
        self.user_id = self.server.tokens.get(token, "")
        if not self.user_id or self.user_id in self.server.disabled:
            self.queue.put_nowait({"status": "FAIL", "seq_reply": 1})
            return
        self.server.sockets.append(self)
        self.push("hello", {})
        self.queue.put_nowait({"status": "OK", "seq_reply": 1})

    def push(self, event: str, data: dict, *, lose: bool = False) -> None:
        if not lose:
            self.queue.put_nowait({"event": event, "data": data, "seq": self.seq})
        self.seq += 1

    async def recv(self) -> str:
        item = await self.queue.get()
        if item is None:
            raise ConnectionError("socket dropped")
        return json.dumps(item)


class FakeMattermost:
    """Just enough of the v4 API, with real membership rules for reads and events."""

    def __init__(self) -> None:
        self.users = {
            "u_admin": {"id": "u_admin", "username": "administrator",
                        "roles": "system_admin system_user"},
            "u_dave": {"id": "u_dave", "username": "dave", "first_name": "Dave"},
        }
        self.tokens = {ADMIN: "u_admin"}
        self.disabled: set[str] = set()
        self.channels: dict[str, dict] = {}
        self.members: dict[str, set[str]] = {}
        self.posts: list[dict] = []
        self.sockets: list[FakeSocket] = []
        self.fail: dict[str, int] = {}  # path regex -> status, once
        self.close_delay = 0.0
        self.settings = {"EnableBotAccountCreation": "true", "EnableUserAccessTokens": "true"}
        self.avatars: set[str] = set()
        self.team_members: set[str] = set()
        self.clock = int(time.time() * 1000)
        self.transport = httpx.MockTransport(self.handle)

    @contextlib.asynccontextmanager
    async def connect(self, url: str):
        assert url == "ws://swarm:8065/api/v4/websocket"
        sock = FakeSocket(self)
        try:
            yield sock
        finally:
            if sock in self.sockets:
                self.sockets.remove(sock)
            await asyncio.sleep(self.close_delay)

    # --- things that happen on the server ---
    def add_channel(self, cid: str, *members: str, kind: str = "O") -> str:
        name = "__".join(members) if kind == "D" else cid
        self.channels[cid] = {"id": cid, "name": name, "display_name": "" if kind == "D" else cid,
                              "type": kind, "team_id": "" if kind == "D" else "t1", "delete_at": 0}
        self.members[cid] = set(members)
        return cid

    def join(self, cid: str, user: str) -> None:
        self.members[cid].add(user)
        self.emit(cid, "user_added", {"user_id": user})

    def post(self, cid: str, user: str, text: str, *, lose=False, **extra) -> dict:
        self.clock += 1
        post = {"id": uuid.uuid4().hex, "channel_id": cid, "user_id": user, "message": text,
                "create_at": self.clock, "delete_at": 0, "root_id": "", "type": "", **extra}
        self.posts.append(post)
        self.emit(cid, "posted", {"post": json.dumps(post)}, lose=lose)
        return post

    def emit(self, cid: str, event: str, data: dict, *, lose=False) -> None:
        for sock in self.sockets:
            if sock.user_id in self.members[cid]:
                sock.push(event, data, lose=lose)

    def drop_sockets(self) -> None:
        for sock in list(self.sockets):
            sock.queue.put_nowait(None)
        self.sockets.clear()

    # --- REST ---
    def handle(self, req: httpx.Request) -> httpx.Response:
        path, method = req.url.path.removeprefix("/api/v4"), req.method
        me = self.tokens.get(req.headers.get("authorization", "").removeprefix("Bearer "))
        if not me or me in self.disabled:
            return httpx.Response(401, json={"message": "Invalid or expired session"})
        for pattern in list(self.fail):
            if re.fullmatch(pattern, path):
                return httpx.Response(self.fail.pop(pattern), json={"message": "injected"})
        is_json = req.headers.get("content-type", "").startswith("application/json")
        body = json.loads(req.content) if req.content and is_json else {}
        is_admin = me == "u_admin"
        if path == "/users/me":
            return httpx.Response(200, json=self.users[me])
        if path == "/config/client":
            return httpx.Response(200, json=self.settings)
        if path == "/teams":
            return httpx.Response(200, json=[{"id": "t1", "display_name": "home"}])
        if m := re.fullmatch(r"/users/(\w+)/channels", path):
            mine = [c for cid, c in self.channels.items() if m[1] in self.members[cid]]
            return httpx.Response(200, json=mine) if mine else httpx.Response(404, json={})
        if m := re.fullmatch(r"/channels/([\w-]+)/posts", path):
            if me not in self.members[m[1]]:
                return httpx.Response(403, json={"message": "no permission"})
            posts = [p for p in reversed(self.posts) if p["channel_id"] == m[1] and not p["delete_at"]]
            if before := req.url.params.get("before"):
                posts = posts[[p["id"] for p in posts].index(before) + 1:]
            posts = posts[: int(req.url.params["per_page"])]
            return httpx.Response(200, json={"order": [p["id"] for p in posts],
                                             "posts": {p["id"]: p for p in posts}})
        if method == "GET" and path == "/users":
            if cid := req.url.params.get("in_channel"):
                if not is_admin and me not in self.members.get(cid, set()):
                    return httpx.Response(403, json={"message": "no permission"})
                users = [
                    self.users[uid]
                    for uid in self.members.get(cid, set())
                    if uid in self.users and uid not in self.disabled
                ]
                return httpx.Response(200, json=users)
            return httpx.Response(200, json=list(self.users.values()))
        if method == "GET" and (m := re.fullmatch(r"/users/(\w+)", path)):
            return httpx.Response(200, json=self.users[m[1]])
        if m := re.fullmatch(r"/users/username/([\w.-]+)", path):
            user = next((u for u in self.users.values() if u["username"] == m[1]), None)
            return httpx.Response(200 if user else 404, json=user or {"message": "no such user"})
        if path == "/posts":
            if me not in self.members[body["channel_id"]]:
                return httpx.Response(403, json={"message": "no permission"})
            post = self.post(body["channel_id"], me, body["message"],
                             root_id=body.get("root_id") or "")
            return httpx.Response(201, json=post)
        if path == "/channels/direct" and (is_admin or me in body):
            cid = "dm_" + "_".join(sorted(body))
            if cid not in self.channels:
                self.add_channel(cid, *body, kind="D")
                self.emit(cid, "direct_added", {})
            return httpx.Response(201, json=self.channels[cid])
        if not is_admin:
            return httpx.Response(403, json={"message": "admin only"})
        if path == "/bots":
            if any(u["username"] == body["username"] for u in self.users.values()):
                return httpx.Response(400, json={"message": "username taken"})
            uid = f"u_bot{len(self.users)}"
            self.users[uid] = {"id": uid, "username": body["username"], "is_bot": True}
            return httpx.Response(201, json={"user_id": uid, "username": body["username"]})
        if m := re.fullmatch(r"/bots/(\w+)/(enable|disable)", path):
            (self.disabled.discard if m[2] == "enable" else self.disabled.add)(m[1])
            return httpx.Response(200, json={"user_id": m[1]})
        if m := re.fullmatch(r"/users/(\w+)/tokens", path):
            token = f"bot-secret-{len(self.tokens)}"
            self.tokens[token] = m[1]
            return httpx.Response(200, json={"token": token})
        if m := re.fullmatch(r"/users/(\w+)/image", path):
            assert b"\x89PNG" in req.content
            self.avatars.add(m[1])
            return httpx.Response(200, json={"status": "OK"})
        if path == "/teams/t1/members":
            self.team_members.add(body["user_id"])
            return httpx.Response(201, json={})
        if m := re.fullmatch(r"/teams/t1/channels/name/([\w-]+)", path):
            chan = self.channels.get(m[1])
            return httpx.Response(200 if chan else 404, json=chan or {"message": "not found"})
        if method == "GET" and (m := re.fullmatch(r"/channels/([\w-]+)", path)):
            return httpx.Response(200, json=self.channels[m[1]])
        if path == "/channels":
            cid = self.add_channel(body["name"], me, kind=body["type"])
            return httpx.Response(201, json={**self.channels[cid], "header": body["header"]})
        if m := re.fullmatch(r"/channels/([\w-]+)/members", path):
            self.join(m[1], body["user_id"])
            return httpx.Response(201, json={})
        if m := re.fullmatch(r"/channels/([\w-]+)/patch", path):
            self.channels[m[1]].update(body)
            return httpx.Response(200, json=self.channels[m[1]])
        raise AssertionError(f"unhandled {method} {path}")


async def until(check, timeout: float = 5.0):
    """Wait for a (possibly async) condition to hold."""
    async with asyncio.timeout(timeout):
        while True:
            result = check()
            if asyncio.iscoroutine(result):
                result = await result
            if result:
                return result
            await asyncio.sleep(0.01)


class Hub:
    def __init__(self, app, api, server) -> None:
        self.app, self.api, self.mm = app, api, server
        self.bridge = app.state.mm_bridge
        self.store = self.bridge.store

    async def character(self, name: str, *, connect: bool = True) -> dict:
        char = (await self.api.post("/api/characters", json={"name": name})).json()
        if connect:
            resp = await self.api.post(f"/api/characters/{char['id']}/mattermost")
            assert resp.status_code == 200, resp.text
            char = resp.json()
            await self.connected(char["id"])
        return char

    async def connected(self, cid: str) -> None:
        await until(lambda: self.bridge.status().get(cid, {}).get("state") == "connected")

    async def unread(self, cid: str) -> list[str]:
        return [m.content for m in await self.store.list_unread(cid)]

    async def expect_unread(self, cid: str, texts: list[str]) -> None:
        async def matches():
            return await self.unread(cid) == texts
        try:
            await until(matches)
        except TimeoutError:
            raise AssertionError(f"{await self.unread(cid)} != {texts}") from None
