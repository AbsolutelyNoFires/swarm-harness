/* Phone Book page: card editor, clone and LLM-draft dialogs, import, memories */
(function () {
  const { api, showToast } = window.SwarmUI;
  const byId = (id) => document.getElementById(id);
  const editor = byId("editor");
  const form = byId("editor-form");
  const cloner = byId("cloner");
  const generator = byId("generator");
  const binder = byId("binder");

  const SLIDERS = ["chattiness", "energy_regen_per_min", "energy_threshold", "reply_cooldown_seconds"];
  const TEXT = [
    "name", "display_name", "role_title", "system_prompt", "card_description",
    "card_personality", "card_scenario", "card_first_mes", "card_mes_example",
    "card_system_prompt", "card_post_history_instructions", "card_creator_notes",
  ];
  const BLANK = {
    enabled: true, chattiness: 0.5, energy_regen_per_min: 12, energy_threshold: 60,
    reply_cooldown_seconds: 45,
  };
  let editingId = null;
  let draft = {};
  let cloningId = null;
  let bindingId = null;

  const post = (url, body, method = "POST") => api(url, { method, body: JSON.stringify(body) });

  async function upload(url, file, method = "POST") {
    // Sent as a raw body, so the shared helper's JSON handling and error toasts still apply
    return api(url, {
      method,
      headers: { "Content-Type": file.type || "application/octet-stream" },
      body: file,
    });
  }

  function addSkill(skill = { name: "", content: "" }) {
    const row = document.createElement("div");
    row.className = "event-item mb-2 skill-row";
    const name = document.createElement("input");
    name.placeholder = "Skill name";
    name.value = skill.name;
    const content = document.createElement("textarea");
    content.rows = 3;
    content.placeholder = "Instructions (Markdown)";
    content.value = skill.content;
    content.className = "mt-2";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-sm mt-2";
    remove.textContent = "Remove skill";
    remove.addEventListener("click", () => row.remove());
    row.append(name, content, remove);
    byId("skills").append(row);
  }

  function showSliderValue(name) {
    form.querySelector(`output[data-for="${name}"]`).textContent = form.elements[name].value;
  }

  function openEditor(card, id = null) {
    editingId = id;
    draft = card;
    form.reset();
    byId("editor-title").textContent = id ? `Edit ${card.name}` : "New character";
    TEXT.forEach((n) => { form.elements[n].value = card[n] || ""; });
    form.elements.tags.value = (card.tags || []).join(", ");
    form.elements.enabled.checked = card.enabled;
    form.querySelectorAll('[name="roles"]').forEach((box) => {
      box.checked = (card.roles || []).includes(box.value);
    });
    SLIDERS.forEach((n) => { form.elements[n].value = card[n]; showSliderValue(n); });
    byId("skills").replaceChildren();
    (card.skills || []).forEach(addSkill);
    editor.showModal();
  }

  SLIDERS.forEach((n) => form.elements[n].addEventListener("input", () => showSliderValue(n)));
  byId("btn-add-skill").addEventListener("click", () => addSkill());
  byId("btn-new").addEventListener("click", () => openEditor(BLANK));
  byId("btn-generate").addEventListener("click", () => generator.showModal());
  byId("btn-import").addEventListener("click", () => byId("import-file").click());
  document.querySelectorAll("[data-close]").forEach((b) =>
    b.addEventListener("click", () => b.closest("dialog").close()));

  // api() already shows a toast when a request fails; keep the dialog open so nothing is lost
  function onSubmit(target, handler) {
    target.addEventListener("submit", async (e) => {
      e.preventDefault();
      const button = target.querySelector('[type="submit"]');
      const label = button.textContent;
      button.disabled = true;
      button.textContent = "Working…";
      try {
        await handler(new FormData(target));
      } catch (err) {
        console.error(err);
      } finally {
        button.disabled = false;
        button.textContent = label;
      }
    });
  }

  onSubmit(form, async (fd) => {
    const body = {
      tags: fd.get("tags").split(",").map((t) => t.trim()).filter(Boolean),
      roles: fd.getAll("roles"),
      enabled: form.elements.enabled.checked,
      skills: [...document.querySelectorAll(".skill-row")]
        .map((row) => ({
          name: row.querySelector("input").value.trim() || "Skill",
          content: row.querySelector("textarea").value.trim(),
        }))
        .filter((s) => s.content || s.name !== "Skill"),
    };
    TEXT.forEach((n) => { body[n] = fd.get(n); });
    SLIDERS.forEach((n) => { body[n] = Number(fd.get(n)); });
    if (!editingId && draft.card_raw_json) body.card_raw_json = draft.card_raw_json;

    const saved = editingId
      ? await post(`/api/characters/${editingId}`, body, "PATCH")
      : await post("/api/characters", body);
    editingId = saved.id; // if the avatar fails, saving again must not create a second card
    const avatar = form.elements.avatar.files[0];
    if (avatar) await upload(`/api/characters/${saved.id}/avatar`, avatar, "PUT");
    location.reload();
  });

  onSubmit(byId("clone-form"), async (fd) => {
    await post(`/api/characters/${cloningId}/clone`, Object.fromEntries(fd));
    location.href = "/clones";
  });

  onSubmit(byId("bind-form"), async (fd) => {
    const asg = await post(`/api/characters/${bindingId}/bind`, Object.fromEntries(fd));
    location.href = `/teams/${asg.team_id}`;
  });

  onSubmit(byId("generate-form"), async (fd) => {
    const card = await post("/api/characters/generate", Object.fromEntries(fd));
    generator.close();
    openEditor(card);
  });

  byId("import-file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    const card = await upload("/api/characters/import", file);
    const roles = card.requested_roles;
    if (roles.length && confirm(
      `"${card.name}" asks for: ${roles.join(", ")}.\n\n` +
      "This lets it create teams and manage members. Only allow it for a card you trust."
    )) {
      await post(`/api/characters/${card.id}`, { roles }, "PATCH");
    }
    location.reload();
  });

  document.querySelectorAll("article[data-id]").forEach((el) => {
    const { id, name } = el.dataset;
    const actions = {
      edit: async () => openEditor(await api(`/api/characters/${id}`), id),
      clone: async () => {
        cloningId = id;
        byId("clone-form").reset();
        byId("clone-title").textContent = `Clone ${name}`;
        cloner.showModal();
      },
      bind: async () => {
        bindingId = id;
        byId("bind-form").reset();
        byId("bind-title").textContent = `Bind ${name} to a machine`;
        binder.showModal();
      },
      unbind: async (button) => {
        const { assignment, machine } = button.dataset;
        if (!confirm(`Take ${name} off ${machine}? Its memories and the machine are kept.`)) return;
        await api(`/api/assignments/${assignment}`, { method: "DELETE" });
        location.reload();
      },
      delete: async () => {
        if (!confirm(`Delete "${name}" and its memories? This cannot be undone.`)) return;
        const res = await api(`/api/characters/${id}`, { method: "DELETE" });
        if (res.warning) alert(res.warning);
        location.reload();
      },
      forget: async (button) => {
        await api(`/api/memories/${button.dataset.memory}`, { method: "DELETE" });
        location.reload();
      },
    };
    el.addEventListener("click", (e) => {
      const button = e.target.closest("[data-action]");
      if (button) actions[button.dataset.action](button).catch(console.error);
    });
    el.querySelector('[data-form="memory"]').addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      await post("/api/memories", {
        scope: "character", owner_id: id, key: fd.get("key"), value: fd.get("value"),
      });
      showToast("Memory saved");
      location.reload();
    });
  });
})();
