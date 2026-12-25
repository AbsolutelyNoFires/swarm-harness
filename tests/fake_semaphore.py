"""A stand-in for Semaphore UI and the Proxmox containers its two playbooks manage."""

from __future__ import annotations

import json

import httpx

URL = "http://semaphore:3000"
TOKEN = "sem-token"
SPAWN, DESTROY = 11, 12


class FakeSemaphore:
    def __init__(self) -> None:
        self.tasks: dict[int, dict] = {}
        self.containers: dict[int, str] = {}  # vmid -> hostname
        self.hold = False  # leave new tasks running until finish()
        self.fail: list[int | Exception] = []  # answers for the next requests
        self.lose_reply = False  # do the next task, but never answer
        self.stopped: list[int] = []
        self.survey = {SPAWN: ["vmid", "lxc_hostname", "hub_url", "reservation_token"],
                       DESTROY: ["vmid", "lxc_hostname"]}
        self.on_spawn = lambda vmid, env, secret: None
        self.on_destroy = lambda vmid: None
        self.transport = httpx.MockTransport(self.handle)

    def runs(self, template: int) -> list[dict]:
        return [t for t in self.tasks.values() if t["template_id"] == template]

    def finish(self, task_id: int, status: str = "success") -> None:
        task = self.tasks[task_id]
        task["status"] = status
        if status != "success":
            return
        env = json.loads(task["environment"])
        vmid, host = env["vmid"], env["lxc_hostname"]
        if task["template_id"] == SPAWN:
            if vmid in self.containers:
                task["status"] = "error"
                return
            self.containers[vmid] = host
            self.on_spawn(vmid, env, json.loads(task["secret"]))
        elif self.containers.get(vmid) == host:  # the playbook leaves any other name alone
            del self.containers[vmid]
            self.on_destroy(vmid)
        elif vmid in self.containers:
            task["status"] = "error"

    def handle(self, req: httpx.Request) -> httpx.Response:
        if self.fail:
            answer = self.fail.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return httpx.Response(answer, text="injected")
        if req.headers["authorization"] != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "unauthorized"})
        path = req.url.path.removeprefix("/api/project/1")
        if path == "/tasks":
            body = json.loads(req.content)
            assert isinstance(body["environment"], str)  # an object is refused
            for name in json.loads(body["environment"]):
                if name not in self.survey[body["template_id"]]:
                    return httpx.Response(400, json={
                        "error": f'variable "{name}" is not declared in the template survey'})
            task_id = len(self.tasks) + 1
            self.tasks[task_id] = {**body, "id": task_id, "status": "running"}
            if not self.hold:
                self.finish(task_id)
            if self.lose_reply:
                self.lose_reply = False
                raise httpx.ReadTimeout("no answer")
            return httpx.Response(201, json={"id": task_id, "status": "waiting"})
        if path.startswith("/templates/"):
            tid = int(path[11:])
            name = {SPAWN: "spawn-worker-lxc", DESTROY: "destroy-worker-lxc"}.get(tid)
            if not name:
                return httpx.Response(404, json={})
            survey = [{"name": v} for v in self.survey[tid]]
            return httpx.Response(200, json={"name": name, "survey_vars": survey or None})
        task_id = int(path.split("/")[2])
        if path.endswith("/stop"):
            self.stopped.append(task_id)
            self.tasks[task_id]["status"] = "stopping"
            return httpx.Response(204)
        task = self.tasks.get(task_id)
        return httpx.Response(200 if task else 404, json=task or {})
