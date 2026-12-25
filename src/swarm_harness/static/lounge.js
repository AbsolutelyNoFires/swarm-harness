/* Lounge page: settings, energy meters, conversations and recent turns */
(function () {
  const { api, showToast, escapeHtml } = window.SwarmUI;
  const byId = (id) => document.getElementById(id);
  const settings = byId("lounge-settings");
  const STATE_BADGE = { ready: "badge-online", recharging: "badge-queued", "just spoke": "badge-busy" };
  const ACTION = { replied: "badge-online", error: "badge-error" };

  // Only touch the page when something changed, so focus and clicks survive polling
  const shown = {};
  function render(id, html, empty) {
    const next = html || `<p class="muted">${empty}</p>`;
    if (shown[id] === next) return;
    shown[id] = next;
    byId(id).innerHTML = next;
  }

  function character(c) {
    const energy = Math.max(0, Math.min(100, c.energy));
    return `<div class="event-item">
      <div class="flex" style="justify-content:space-between;">
        <strong>${escapeHtml(c.name)}</strong>
        <span class="badge ${STATE_BADGE[c.state] || ""}">${escapeHtml(c.state)}</span>
      </div>
      <div class="meter mt-2" role="meter" aria-label="Energy of ${escapeHtml(c.name)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(energy)}">
        <div class="meter-fill" style="width:${energy}%"></div>
        <div class="meter-mark" style="left:${Number(c.threshold)}%"></div>
      </div>
      <div class="flex mt-2" style="justify-content:space-between;">
        <span class="muted">Energy ${Math.round(energy)} of ${Number(c.threshold)} needed</span>
        ${c.can_chat ? `<button class="btn btn-sm" data-turn="${escapeHtml(c.id)}">Give a turn</button>` : ""}
      </div>
    </div>`;
  }

  const time = (seconds) => new Date(seconds * 1000).toLocaleTimeString();

  const conversation = (c) => `<div class="event-item">
      <div class="flex" style="justify-content:space-between;"><strong>${escapeHtml(c.where)}</strong><span class="badge" title="Hotness">${Number(c.hotness).toFixed(2)}</span></div>
      <div class="muted">${escapeHtml(c.last_speaker)}: ${escapeHtml(c.last_message)}</div>
    </div>`;

  const event = (e) => `<div class="event-item ${e.action === "error" ? "error" : ""}">
      <div class="flex" style="justify-content:space-between;"><span><span class="badge ${ACTION[e.action] || ""}">${escapeHtml(e.action)}</span> <strong>${escapeHtml(e.character)}</strong>${e.where ? ` in ${escapeHtml(e.where)}` : ""}</span><span class="muted">${time(e.at)}</span></div>
      <div class="muted">${escapeHtml(e.detail)}</div>
    </div>`;

  async function refresh() {
    let s;
    try {
      const res = await fetch("/api/lounge");
      if (!res.ok) throw new Error(res.statusText);
      s = await res.json();
    } catch {
      byId("lounge-now").textContent = "Hub unreachable";
      return;
    }
    byId("lounge-now").textContent = s.current
      ? `${s.current.character} is ${s.current.doing}`
      : s.paused ? "Paused" : s.enabled ? "Quiet" : "Off";
    render("lounge-characters", s.characters.map(character).join(""), "No characters yet.");
    render("lounge-conversations", s.conversations.map(conversation).join(""), "Nothing mirrored from Mattermost yet.");
    render("lounge-events", s.events.map(event).join(""), "No turns since the hub started.");
  }

  async function takeTurn(characterId, button) {
    button.disabled = true;
    try {
      const r = await api("/api/lounge/turn", { method: "POST", body: JSON.stringify({ character_id: characterId }) });
      const who = r.character || "Nobody";
      showToast(r.action === "replied" ? `${who} wrote in ${r.where}` : r.detail || `${who}: ${r.action}`, r.action === "error");
    } catch {
      // the shared helper already showed why
    } finally {
      button.disabled = false;
      refresh();
    }
  }

  byId("lounge-turn").addEventListener("click", (e) => takeTurn(null, e.target));
  byId("lounge-characters").addEventListener("click", (e) => {
    const button = e.target.closest("[data-turn]");
    if (button) takeTurn(button.dataset.turn, button);
  });

  settings.elements.lounge_activity.addEventListener("input", (e) => {
    settings.querySelector("output").textContent = e.target.value;
  });
  settings.addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = { lounge_enabled: settings.elements.lounge_enabled.checked };
    settings.querySelectorAll('input[type="number"], input[type="range"]').forEach((i) => { body[i.name] = Number(i.value); });
    await api("/api/lounge/settings", { method: "PATCH", body: JSON.stringify(body) });
    showToast("Lounge settings saved");
    refresh();
  });

  refresh();
  setInterval(refresh, 3000);
})();
