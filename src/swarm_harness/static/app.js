/* Swarm Harness Hub — Live SSE client & UI helpers */

window.SwarmUI = (function () {
  let crunchStartEpoch = null;

  function showToast(msg, isError = false) {
    const el = document.createElement("div");
    el.className = "toast";
    if (isError) el.style.borderColor = "#ef4444";
    el.textContent = msg;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 3500);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      const msg = data.detail || (data.error && data.error.message) || `HTTP ${res.status}`;
      showToast(msg, true);
      throw new Error(msg);
    }
    return data;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function updateGpuBar(status) {
    const labelEl = document.getElementById("gpu-bar-label");
    const kvEl = document.getElementById("gpu-bar-kv");
    const pauseBtn = document.getElementById("btn-global-pause");
    if (!labelEl) return;

    if (pauseBtn) {
      pauseBtn.dataset.paused = status.global_paused ? "1" : "0";
      pauseBtn.textContent = status.global_paused ? "Resume All" : "Pause All";
      pauseBtn.className = status.global_paused ? "btn btn-sm btn-success" : "btn btn-sm btn-warn";
    }

    const active = status.active_leases || [];
    const queued = status.waiting_queue || [];
    if (status.global_paused) {
      crunchStartEpoch = null;
      labelEl.innerHTML = `<span class="badge badge-paused">PAUSED</span>`;
    } else if (active.length > 0) {
      const a = active[0];
      const who = escapeHtml(a.callsign || a.machine_id || a.turn_id);
      if (a.in_flight) {
        crunchStartEpoch = a.crunch_started_at || Date.now() / 1000;
        const elapsed = Math.max(0, Math.round(Date.now() / 1000 - crunchStartEpoch));
        labelEl.innerHTML = `<span class="badge badge-crunching">CRUNCHING</span> <strong>@${who}</strong> step ${a.step_index} (<span id="gpu-crunch-sec">${elapsed}</span>s) · Q:${queued.length}`;
      } else {
        crunchStartEpoch = null;
        labelEl.innerHTML = `<span class="badge badge-busy">LEASE HELD</span> <strong>@${who}</strong> (tool exec) · Q:${queued.length}`;
      }
    } else {
      crunchStartEpoch = null;
      labelEl.innerHTML = `<span class="badge badge-online">GPU IDLE</span> · Q:${queued.length}`;
    }

    if (kvEl && status.last_cache_hit_pct !== null && status.last_cache_hit_pct !== undefined) {
      kvEl.textContent = `KV hit: ${status.last_cache_hit_pct}% (${status.last_cache_tokens}/${status.last_prompt_tokens})`;
    }
  }

  // Live 1-second crunch timer tick
  setInterval(() => {
    if (crunchStartEpoch !== null) {
      const secEl = document.getElementById("gpu-crunch-sec");
      if (secEl) {
        secEl.textContent = String(Math.max(0, Math.round(Date.now() / 1000 - crunchStartEpoch)));
      }
    }
  }, 1000);

  async function toggleGlobalPause() {
    const btn = document.getElementById("btn-global-pause");
    const currentlyPaused = btn && btn.dataset.paused === "1";
    await api("/api/global-pause", {
      method: "POST",
      body: JSON.stringify({ paused: !currentlyPaused }),
    });
    showToast(!currentlyPaused ? "Swarm globally paused" : "Swarm resumed");
  }

  function connectSSE(handlers = {}) {
    const es = new EventSource("/api/events");
    es.addEventListener("gpu_status", (e) => {
      const msg = JSON.parse(e.data);
      updateGpuBar(msg.data);
      if (handlers.gpu_status) handlers.gpu_status(msg.data);
    });
    for (const [evName, fn] of Object.entries(handlers)) {
      if (evName === "gpu_status") continue;
      es.addEventListener(evName, (e) => {
        try {
          const parsed = JSON.parse(e.data);
          fn(parsed.data);
        } catch (err) {
          console.error("SSE parse error", evName, err);
        }
      });
    }
    return es;
  }

  function copyText(text) {
    navigator.clipboard.writeText(text).then(() => showToast("Copied to clipboard"));
  }

  return { api, showToast, escapeHtml, updateGpuBar, toggleGlobalPause, connectSSE, copyText };
})();

document.addEventListener("DOMContentLoaded", () => {
  const pauseBtn = document.getElementById("btn-global-pause");
  if (pauseBtn) {
    pauseBtn.addEventListener("click", () => window.SwarmUI.toggleGlobalPause());
  }
  document.querySelectorAll("[data-mm-connect]").forEach((button) => {
    button.addEventListener("click", async () => {
      button.disabled = true;
      button.textContent = "Adding…";
      try {
        await window.SwarmUI.api(`/api/characters/${button.dataset.mmConnect}/mattermost`, { method: "POST" });
        location.reload();
      } catch {
        button.disabled = false;
        button.textContent = "Add to Mattermost";
      }
    });
  });
  if (!window.__SWARM_CUSTOM_SSE) {
    window.SwarmUI.connectSSE();
  }
});
