/* Page « Entraîner un LoRA » (FLUX 3 Image Klein) : choix du dossier, descriptions
   par le pup, sélection des images, réglages, suivi de l'entraînement.
   API : /v1/training/… (voir src/fresque/training/api.py). */
(() => {
  "use strict";

  const API = "/v1/training";
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else if (v === true) node.setAttribute(k, "");
      else if (v !== false && v != null) node.setAttribute(k, v);
    }
    for (const c of children) if (c != null) node.append(c);
    return node;
  };

  async function api(path, options = {}) {
    const res = await fetch(API + path, {
      headers: { "Content-Type": "application/json" }, ...options,
    });
    if (!res.ok) {
      let body = {};
      try { body = await res.json(); } catch (_) { /* non JSON */ }
      throw new Error(body.detail || `${res.status} ${res.statusText}`);
    }
    return res.status === 204 ? null : res.json();
  }

  let toastTimer = null;
  function toast(message, isError = false) {
    const t = $("#toast");
    t.textContent = message;
    t.classList.toggle("error", isError);
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), isError ? 6000 : 3000);
  }

  const STATES = {
    starting: "démarrage…", waiting: "attente du GPU", captioning: "description des images",
    caching: "préparation des images", loading: "chargement du modèle",
    training: "entraînement", sampling: "échantillons", done: "terminé",
    stopped: "arrêté", error: "échec", interrupted: "interrompu", finishing: "retour du LoRA",
  };
  const PRESET_LABELS = { rapide: "Rapide", equilibre: "Équilibré", qualite: "Qualité" };

  let project = null; // projet affiché (réponse complète de l'API)
  let machines = []; // machines où entraîner : celle-ci et celles qui ont rejoint l'application
  let pollTimer = null;
  let filter = "all";

  const enc = encodeURIComponent;
  const fmtTime = (s) => {
    if (s == null || !isFinite(s)) return "—";
    s = Math.round(s);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? `${h} h ${String(m).padStart(2, "0")}` : m ? `${m} min ${String(r).padStart(2, "0")}` : `${r} s`;
  };
  const num = (v, d = 2) => (v == null ? "—" : Number(v).toLocaleString("fr-FR", { maximumFractionDigits: d }));

  // --- Fenêtre -------------------------------------------------------------------------

  function build() {
    const modal = el("div", { id: "train-modal", class: "modal", hidden: true },
      el("div", { class: "modal-box train-box", role: "dialog", "aria-modal": "true",
                  "aria-labelledby": "train-title" },
        el("header", { class: "modal-head" },
          el("h2", { id: "train-title", text: "Entraîner un LoRA (FLUX 3)" }),
          el("select", { id: "train-project", title: "Projet d'entraînement",
                         "aria-label": "Projet d'entraînement" }),
          el("span", { id: "train-state", class: "muted" }),
          el("span", { class: "spacer" }),
          el("button", { id: "train-close", title: "Fermer (Échap)", text: "Fermer" })),
        el("div", { class: "modal-body" },
          el("div", { class: "train-main", id: "train-main" }),
          el("aside", { class: "train-side", id: "train-side" }))));
    document.body.append(modal);
    $("#train-close").addEventListener("click", close);
    modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !modal.hidden && !$(".train-browser")) close();
    });
    $("#train-project").addEventListener("change", (e) => {
      if (e.target.value === "") showNew(); else openProject(e.target.value);
    });
    const btn = el("button", { id: "btn-train", title: "Entraîner un LoRA FLUX 3 sur vos images",
                               text: "Entraîner un LoRA" });
    const gallery = $("#btn-gallery");
    if (gallery) gallery.after(btn); else $("#toolbar").append(btn);
    btn.addEventListener("click", open);
  }

  async function open() {
    $("#train-modal").hidden = false;
    await refreshMachines();
    await refreshProjects();
  }

  async function refreshMachines() {
    try {
      machines = (await fetch("/v1/machines").then((r) => (r.ok ? r.json() : [])))
        .filter((m) => m.local || m.agent);
    } catch (_) { machines = []; }
  }

  const localHost = () => (machines.find((m) => m.local) || {}).host || "";
  const machineName = (host) => {
    const m = machines.find((x) => x.host === host);
    return m ? (m.local ? `${m.name} (cette machine)` : m.name) : host;
  };

  /** Liste de choix des machines ; `value` : hôte choisi (vide : cette machine). */
  function machineSelect(value, label, onchange) {
    const sel = el("select", { "aria-label": label, onchange });
    for (const m of machines) {
      const state = m.training ? `entraîne ${m.training.project}` : m.state;
      const ready = !m.requirements || m.requirements.ready;
      sel.append(el("option", { value: m.host,
        text: `${machineName(m.host)}${m.gpu ? ` · ${m.gpu}` : ""} · ${state}${ready ? "" : " · modèles manquants"}` }));
    }
    if (!machines.length) sel.append(el("option", { value: "", text: "cette machine" }));
    sel.value = value || localHost();
    return sel;
  }

  function close() {
    $("#train-modal").hidden = true;
    clearTimeout(pollTimer);
  }

  async function refreshProjects(select) {
    let list = [];
    try { list = await api("/projects"); } catch (e) { toast(e.message, true); }
    const sel = $("#train-project");
    sel.replaceChildren(el("option", { value: "", text: "Nouveau projet…" }),
      ...list.map((p) => el("option", { value: p.name,
        text: `${p.name} (${p.selected}/${p.images} images)` })));
    const wanted = select || (project && project.name) || (list[0] && list[0].name);
    if (wanted && list.some((p) => p.name === wanted)) {
      sel.value = wanted;
      await openProject(wanted);
    } else {
      sel.value = "";
      showNew();
    }
  }

  // --- Nouveau projet ----------------------------------------------------------------------

  function showNew() {
    project = null;
    clearTimeout(pollTimer);
    $("#train-state").textContent = "";
    const name = el("input", { type: "text", placeholder: "ex. ma_mascotte", maxlength: 64,
                               "aria-label": "Nom du projet" });
    const folder = el("input", { type: "text", placeholder: "C:\\Images\\mon_dossier",
                                 "aria-label": "Dossier des images", class: "grow" });
    const where = machineSelect("", "Machine du dossier", () => { folder.value = ""; });
    const create = async (e) => {
      const btn = e && e.target;
      if (btn) btn.disabled = true;
      try {
        const remote = where.value && where.value !== localHost();
        if (remote) toast(`Copie des images depuis ${machineName(where.value)}…`);
        const p = await api("/projects", { method: "POST",
          body: JSON.stringify({ name: name.value.trim(), folder: folder.value.trim(),
                                 machine: remote ? where.value : null }) });
        toast(`Projet ${p.name} : ${p.images.length} image(s) trouvée(s)`);
        await refreshProjects(p.name);
      } catch (err) { toast(err.message, true); } finally { if (btn) btn.disabled = false; }
    };
    $("#train-main").replaceChildren(el("div", { class: "train-new" },
      el("h3", { text: "Nouveau projet" }),
      el("p", { class: "muted", text: "Choisissez un dossier d'images (sous-dossiers compris). " +
        "Fresque fera décrire chaque image par le pup de FLUX 3, vous cocherez celles à " +
        "garder, puis l'entraînement produira un LoRA dans models/loras/." }),
      el("label", { text: "Nom du LoRA" }), name,
      el("label", { text: "Dossier des images, sur" }),
      el("div", { class: "row" }, where),
      el("div", { class: "row" }, folder,
        el("button", { text: "Parcourir…", onclick: () => browseFolder(folder, where.value) })),
      el("p", { class: "muted", text: "Un dossier d'une autre machine est copié dans le projet " +
        "(vignettes, descriptions) ; un entraînement sur cette machine reprend ses originaux." }),
      el("div", { class: "row" }, el("button", { class: "primary", text: "Créer le projet",
                                                 onclick: create }))));
    $("#train-side").replaceChildren(el("p", { class: "muted",
      text: "Conseils : 10 à 30 images variées (cadrages, fonds, lumières) d'un même sujet " +
            "ou d'un même style. Les images sont redimensionnées et rognées automatiquement." }));
  }

  async function browseFolder(input, host) {
    const box = el("div", { class: "train-browser", role: "dialog", "aria-label": "Choisir un dossier" });
    const list = el("ul");
    const where = el("div", { class: "muted where" });
    let current = "";
    const go = async (path) => {
      try {
        const r = await fetch(host ? `/v1/machines/${enc(host)}/browse?path=${enc(path)}`
          : `${API}/browse?path=${enc(path)}`);
        if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
        const d = await r.json();
        current = d.path;
        where.textContent = (host && host !== localHost() ? `${machineName(host)} : ` : "") +
          (d.path ? `${d.path} — ${d.images} image(s) ici` : "Lecteurs");
        list.replaceChildren(
          ...(d.parent !== null ? [el("li", {}, el("button", { text: "⬑ dossier parent",
            onclick: () => go(d.parent) }))] : []),
          ...d.dirs.map((x) => el("li", {}, el("button", { text: x.name, onclick: () => go(x.path) }))));
      } catch (e) { toast(e.message, true); }
    };
    const done = (ok) => { if (ok && current) input.value = current; box.remove(); };
    box.append(el("header", {}, el("strong", { text: "Choisir un dossier" }), where), list,
      el("footer", {}, el("button", { text: "Annuler", onclick: () => done(false) }),
        el("button", { class: "primary", text: "Choisir ce dossier", onclick: () => done(true) })));
    box.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); done(false); } });
    $("#train-modal .modal-box").append(box);
    await go(input.value.trim());
  }

  // --- Projet --------------------------------------------------------------------------------

  async function openProject(name) {
    try {
      project = await api(`/projects/${enc(name)}`);
    } catch (e) { toast(e.message, true); return; }
    renderMain();
    renderSide();
    renderStatus(project);
    schedulePoll();
  }

  async function save(changes) {
    try {
      const fresh = await api(`/projects/${enc(project.name)}`, { method: "PUT",
        body: JSON.stringify(changes) });
      project = { ...fresh };
      updateCounts();
      return true;
    } catch (e) { toast(e.message, true); return false; }
  }

  function renderMain() {
    const counts = el("span", { id: "train-counts", class: "muted" });
    const filterSel = el("select", { "aria-label": "Filtre", onchange: (e) => { filter = e.target.value; renderGrid(); } },
      el("option", { value: "all", text: "Toutes les images" }),
      el("option", { value: "selected", text: "Cochées" }),
      el("option", { value: "missing", text: "Sans description" }));
    filterSel.value = filter;
    const setAll = (include) => save({ images: project.images.map((i) => ({ file: i.file, include })) })
      .then(renderGrid);
    $("#train-main").replaceChildren(
      el("div", { class: "train-bar" },
        el("span", { class: "folder", title: project.folder, text: project.folder }),
        el("button", { text: "Relire le dossier", title: "Ajouter les nouvelles images",
          onclick: async () => {
            try { project = await api(`/projects/${enc(project.name)}/rescan`, { method: "POST" }); renderGrid(); updateCounts(); }
            catch (e) { toast(e.message, true); }
          } }),
        el("span", { class: "spacer" }), counts, filterSel,
        el("button", { text: "Tout cocher", onclick: () => setAll(true) }),
        el("button", { text: "Tout décocher", onclick: () => setAll(false) })),
      el("div", { class: "train-grid", id: "train-grid" }));
    renderGrid();
    updateCounts();
  }

  function updateCounts() {
    const c = $("#train-counts");
    if (!c || !project) return;
    const sel = project.images.filter((i) => i.include);
    const described = sel.filter((i) => i.caption.trim()).length;
    c.textContent = `${sel.length}/${project.images.length} cochées · ${described} décrites`;
  }

  function renderGrid() {
    const grid = $("#train-grid");
    if (!grid) return;
    const items = project.images.filter((i) => filter === "all" || (filter === "selected" ? i.include
      : i.include && !i.caption.trim()));
    if (!items.length) {
      grid.replaceChildren(el("p", { class: "muted", text: project.images.length
        ? "Aucune image pour ce filtre." : "Aucune image dans ce dossier." }));
      return;
    }
    grid.replaceChildren(...items.map(card));
  }

  function card(item) {
    const box = el("input", { type: "checkbox", title: "Inclure cette image" });
    box.checked = item.include;
    const caption = el("textarea", { rows: 6, placeholder: "Description (vide : le pup la rédigera)",
                                     "aria-label": `Description de ${item.file}`, "data-file": item.file });
    caption.value = item.caption;
    const root = el("div", { class: `train-card${item.include ? "" : " off"}` });
    const toggle = async () => {
      const include = !item.include;
      if (await save({ images: [{ file: item.file, include }] })) {
        item.include = include;
        box.checked = include;
        root.classList.toggle("off", !include);
      }
    };
    box.addEventListener("change", (e) => { e.preventDefault(); toggle(); });
    caption.addEventListener("change", async () => {
      if (await save({ images: [{ file: item.file, caption: caption.value }] })) item.caption = caption.value;
    });
    const src = `${API}/projects/${enc(project.name)}/thumb?file=${enc(item.file)}&size=256`;
    const big = `${API}/projects/${enc(project.name)}/image?file=${enc(item.file)}`;
    const small = item.width && Math.max(item.width, item.height) < (project.settings.resolution || 768);
    root.append(
      el("div", { class: "thumb", title: "Clic : cocher / décocher · double-clic : voir en grand",
                  onclick: toggle, ondblclick: (e) => { e.stopPropagation(); window.open(big, "_blank"); } },
        el("img", { src, alt: item.file, loading: "lazy" })),
      el("div", { class: "meta" }, box,
        el("span", { class: "name", title: item.file, text: item.file }),
        el("span", { class: small ? "size warn" : "size muted",
          title: small ? "Plus petite que la résolution choisie : sera agrandie" : "",
          text: item.width ? `${item.width}×${item.height}` : "" })),
      caption);
    return root;
  }

  // --- Réglages et lancement -------------------------------------------------------------------

  function presetOf(settings) {
    for (const [k, p] of Object.entries(project.presets)) {
      if (Object.entries(p).every(([key, v]) => settings[key] === v)) return k;
    }
    return "custom";
  }

  function renderSide() {
    const s = project.settings;
    const trigger = el("input", { type: "text", value: project.trigger, maxlength: 100,
      placeholder: "ex. zorblin (facultatif)", "aria-label": "Mot déclencheur",
      onchange: (e) => save({ trigger: e.target.value }) });
    const mode = el("select", { "aria-label": "Descriptions",
      onchange: (e) => save({ caption_mode: e.target.value }) },
      el("option", { value: "subject", text: "Mode sujet (personnage, objet)" }),
      el("option", { value: "detail", text: "Complètes (style, ambiance)" }));
    mode.value = project.caption_mode || "subject";
    const preset = el("select", { "aria-label": "Préréglage" },
      ...Object.keys(project.presets).map((k) => el("option", { value: k, text: PRESET_LABELS[k] || k })),
      el("option", { value: "custom", text: "Personnalisé" }));
    preset.value = presetOf(s);
    const field = (label, key, attrs) => {
      const input = el("input", { type: "number", ...attrs, value: s[key], "aria-label": label,
        onchange: async (e) => {
          const v = attrs.step && String(attrs.step).includes(".") || key === "learning_rate"
            ? parseFloat(e.target.value) : parseInt(e.target.value, 10);
          if (!Number.isFinite(v)) return;
          if (await save({ settings: { [key]: v } })) { preset.value = presetOf(project.settings); renderSummary(); }
        } });
      return el("label", { class: "field" }, el("span", { text: label }), input);
    };
    const resolution = el("select", { "aria-label": "Résolution",
      onchange: async (e) => { if (await save({ settings: { resolution: +e.target.value } })) { preset.value = presetOf(project.settings); renderSummary(); renderGrid(); } } },
      ...[512, 768, 1024].map((r) => el("option", { value: r, text: `${r} px` })));
    resolution.value = s.resolution;
    preset.addEventListener("change", async () => {
      if (preset.value === "custom") return;
      if (await save({ settings: project.presets[preset.value] })) renderSide();
    });
    const prompts = el("textarea", { rows: 3, placeholder: "Un prompt par ligne (vide : deux descriptions du jeu d'images)",
      "aria-label": "Prompts des échantillons",
      onchange: (e) => save({ settings: { sample_prompts: e.target.value.split("\n").map((l) => l.trim()).filter(Boolean) } }) });
    prompts.value = (s.sample_prompts || []).join("\n");
    const target = machineSelect(project.machine, "Machine d'entraînement", async (e) => {
      const host = e.target.value === localHost() ? "" : e.target.value;
      if (await save({ machine: host })) renderSummary();
    });
    target.id = "train-machine";
    const redo = el("input", { type: "checkbox", id: "train-redo" });
    const fresh = el("input", { type: "checkbox", id: "train-fresh" });
    $("#train-side").replaceChildren(
      el("label", { class: "field" }, el("span", { text: "Mot déclencheur" }), trigger),
      el("p", { class: "hint muted", text: "Mis en tête de chaque description : écrivez-le dans vos prompts pour appeler le LoRA." }),
      el("label", { class: "field" }, el("span", { text: "Descriptions" }), mode),
      el("p", { class: "hint muted", text: "Mode sujet : le pup décrit la scène mais pas l'apparence du sujet, qu'il nomme par le mot déclencheur ; le LoRA lie ainsi le sujet à ce mot (sans déclencheur : descriptions complètes). Pour un style, choisir « complètes ». Redécrire les images après un changement." }),
      el("label", { class: "field" }, el("span", { text: "Entraîner sur" }), target),
      el("p", { id: "train-machine-note", class: "hint muted" }),
      el("label", { class: "field" }, el("span", { text: "Préréglage" }), preset),
      el("p", { id: "train-summary", class: "hint muted" }),
      el("details", {},
        el("summary", { text: "Réglages avancés" }),
        el("label", { class: "field" }, el("span", { text: "Résolution" }), resolution),
        field("Pas", "steps", { min: 50, max: 20000, step: 50 }),
        field("Rang", "rank", { min: 4, max: 128, step: 4 }),
        field("Taux d'apprentissage", "learning_rate", { min: 0.000001, max: 0.01, step: 0.00001 }),
        field("Échantillons tous les … pas (0 : aucun)", "sample_every", { min: 0, max: 5000, step: 50 }),
        field("Sauvegarde tous les … pas", "save_every", { min: 50, max: 5000, step: 50 }),
        field("Graine", "seed", { min: 0, max: 2147483647, step: 1 }),
        el("label", { class: "field col" }, el("span", { text: "Prompts des échantillons" }), prompts)),
      el("div", { class: "train-actions" },
        el("button", { id: "train-caption", text: "Décrire les images",
          title: "Le pup de FLUX 3 décrit les images cochées sans description",
          onclick: () => run("caption") }),
        el("label", { class: "check" }, redo, " toutes, même déjà décrites"),
        el("button", { id: "train-run", class: "primary", text: "Lancer l'entraînement",
          title: "Décrit d'abord les images sans description, puis entraîne",
          onclick: () => run("all") }),
        el("label", { class: "check" }, fresh, " repartir de zéro (sinon : reprise)"),
        el("button", { id: "train-stop", class: "danger", text: "Arrêter", hidden: true,
          title: "Arrêt propre : sauvegarde de reprise et LoRA du moment",
          onclick: stop })),
      el("div", { id: "train-progress", class: "train-progress" }));
    renderSummary();
  }

  function renderSummary() {
    const host = project.machine || localHost();
    const m = machines.find((x) => x.host === host);
    const note = $("#train-machine-note");
    if (note) {
      const missing = m && m.requirements && !m.requirements.ready
        ? m.requirements.items.filter((i) => !i.present).map((i) => i.label) : [];
      note.className = missing.length ? "hint warn" : "hint muted";
      note.textContent = missing.length
        ? `${machineName(host)} n'a pas : ${missing.join(", ")} (copie possible depuis le panneau Machines).`
        : m && !m.local ? `Images envoyées à ${m.name} ; avancement, échantillons et LoRA reviennent ici. ` +
          "Seule cette machine arrête de générer pendant l'entraînement." : "";
    }
    const s = project.settings;
    const n = project.images.filter((i) => i.include).length;
    const per = { 512: 0.65, 768: 1.5, 1024: 2.6 }[s.resolution] || 1.5; // s/pas mesurés (RTX 5070 Ti)
    $("#train-summary").textContent = `${s.resolution} px, ${s.steps} pas, rang ${s.rank} · ` +
      `${n ? (s.steps / n).toFixed(0) : "—"} passages par image · ~${fmtTime(s.steps * per + 240)} sur une RTX 5070 Ti`;
  }

  async function run(action) {
    const body = { action, only_missing: !$("#train-redo").checked, resume: !$("#train-fresh").checked };
    if (action === "all" && !project.trigger && !confirm("Aucun mot déclencheur : le LoRA s'appliquera sans mot-clé. Continuer ?")) return;
    try {
      const host = project.machine || localHost();
      body.machine = host;
      if (host !== localHost()) toast(`Envoi du projet à ${machineName(host)}…`);
      await api(`/projects/${enc(project.name)}/run`, { method: "POST", body: JSON.stringify(body) });
      toast((action === "caption" ? "Description des images lancée" : "Entraînement lancé") +
        ` sur ${machineName(host)} : ses générations sont suspendues, les autres machines continuent`);
      schedulePoll(300);
    } catch (e) { toast(e.message, true); }
  }

  async function stop() {
    try {
      await api(`/projects/${enc(project.name)}/stop`, { method: "POST" });
      toast("Arrêt demandé : sauvegarde en cours…");
    } catch (e) { toast(e.message, true); }
  }

  // --- Suivi --------------------------------------------------------------------------------------

  function schedulePoll(delay) {
    clearTimeout(pollTimer);
    if ($("#train-modal").hidden || !project) return;
    pollTimer = setTimeout(poll, delay ?? (project.running ? 1500 : 5000));
  }

  async function poll() {
    if (!project) return;
    const name = project.name;
    try {
      const st = await api(`/projects/${enc(name)}/status`);
      if (!project || project.name !== name) return;
      project.running = st.running;
      project.status = st.status;
      project.summary = st.summary;
      // Descriptions écrites par le pup : affichées au fur et à mesure.
      for (const item of project.images) {
        const text = st.captions[item.file];
        if (text != null && text !== item.caption) {
          item.caption = text;
          const area = document.querySelector(`#train-grid textarea[data-file="${CSS.escape(item.file)}"]`);
          if (area && document.activeElement !== area) area.value = text;
        }
      }
      updateCounts();
      renderStatus(project);
    } catch (_) { /* serveur momentanément indisponible */ }
    schedulePoll();
  }

  function renderStatus(p) {
    const st = p.status || {};
    let state = p.summary && p.summary.state;
    if (p.running && st.state) state = st.state;
    const on = st.machine && st.machine !== localHost() ? ` sur ${machineName(st.machine)}` : "";
    $("#train-state").textContent = state ? `● ${STATES[state] || state}${on}` : "";
    $("#train-state").className = state === "error" ? "err" : p.running ? "ok" : "muted";
    const stopBtn = $("#train-stop");
    if (!stopBtn) return;
    stopBtn.hidden = !p.running;
    $("#train-run").disabled = p.running;
    $("#train-caption").disabled = p.running;
    // Mise à jour en place : rien n'est reconstruit d'un relevé à l'autre (la hauteur
    // de la page ne bouge pas, le défilement reste où l'utilisateur l'a laissé).
    const v = progressView($("#train-progress"));
    setText(v.message, st.message || "");
    v.message.className = state === "error" ? "err" : "";
    const preparing = ["captioning", "caching"].includes(st.state) && st.total;
    v.prep.hidden = !preparing;
    if (preparing) {
      setBar(v.prep, st.done / st.total, `${st.done}/${st.total}` + (st.eta_s ? ` · reste ${fmtTime(st.eta_s)}` : ""));
    }
    const training = st.steps && (st.action === "train" || st.action === "all") && !preparing
      && st.state !== "captioning" && st.state !== "caching";
    v.train.hidden = v.stats.hidden = !training;
    if (training) {
      setBar(v.train, st.step / st.steps, `pas ${st.step}/${st.steps}`);
      setText(v.loss, `${num(st.loss_avg, 4)} (${num(st.loss, 4)})`);
      setText(v.speed, st.s_per_step ? `${num(st.s_per_step)} s/pas` : "—");
      setText(v.eta, p.running ? fmtTime(st.eta_s) : "—");
      setText(v.vram, st.vram_peak_mib ? `${num(st.vram_peak_mib / 1024, 1)} Go` : "—");
    }
    const losses = (training && st.losses) || [];
    v.chart.hidden = losses.length < 2;
    const last = losses.length ? `${losses.length}:${losses[losses.length - 1].join(",")}` : "";
    if (losses.length > 1 && v.chart.dataset.key !== last) {
      v.chart.dataset.key = last;
      drawChart(v.chart, losses);
    }
    const loraText = st.lora && ["done", "stopped"].includes(st.state)
      ? (st.state === "done"
        ? `LoRA prêt : ${st.lora} — dans le nœud « LoRA (FLUX 3) »${p.trigger ? `, avec « ${p.trigger} » dans le prompt` : ""}.`
        : `LoRA du moment enregistré : ${st.lora} (relancer pour reprendre).`) : "";
    v.lora.hidden = !loraText;
    setText(v.lora, loraText);
    v.error.hidden = !st.error;
    setText(v.errorText, st.error || "");
    renderSamples(v, p.name, st);
  }

  const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

  // Squelette du suivi, créé une fois par panneau (renderSide le recrée).
  function progressView(box) {
    if (box._view) return box._view;
    const message = el("p");
    const prep = bar(), train = bar();
    const cell = () => el("dd", { text: "—" });
    const loss = cell(), speed = cell(), eta = cell(), vram = cell();
    const stats = el("dl", {},
      el("dt", { text: "Perte (moyenne)" }), loss, el("dt", { text: "Vitesse" }), speed,
      el("dt", { text: "Temps restant" }), eta, el("dt", { text: "Pic de VRAM" }), vram);
    const chartCanvas = el("canvas", { width: 600, height: 180, class: "train-chart",
                                       "aria-label": "Courbe de perte" });
    const lora = el("p", { class: "ok" });
    const errorText = el("pre");
    const error = el("details", {}, el("summary", { text: "Détail de l'erreur" }), errorText);
    const samplesTitle = el("h4", { text: "Échantillons" });
    const samples = el("div", { class: "train-samples-list" });
    for (const n of [prep, train, stats, chartCanvas, lora, error, samplesTitle]) n.hidden = true;
    box.replaceChildren(message, prep, train, stats, chartCanvas, lora, error, samplesTitle, samples);
    box._view = { message, prep, train, stats, loss, speed, eta, vram, chart: chartCanvas, lora,
                  error, errorText, samplesTitle, samples, rows: new Map(), run: null };
    return box._view;
  }

  // Échantillons : on garde les images déjà affichées et on n'ajoute que les nouvelles,
  // avec une adresse fixe par fichier (seul un nouvel entraînement la change).
  function renderSamples(v, name, st) {
    const run = String(st.started || 0);
    if (v.run !== run) { v.rows.clear(); v.samples.replaceChildren(); v.run = run; }
    const samples = st.samples || [];
    const steps = new Set(samples.map((s) => s.step));
    for (const [step, row] of v.rows) if (!steps.has(step)) { row.remove(); v.rows.delete(step); }
    for (const s of samples) {
      let row = v.rows.get(s.step);
      if (!row) {
        row = el("div", { class: "train-samples" },
          el("span", { class: "muted", text: s.step ? `pas ${s.step}` : "avant" }));
        row._files = new Set();
        // Plus récents en haut : insérer avant la première ligne d'un pas plus ancien.
        const after = [...v.rows.entries()].filter(([k]) => k < s.step).sort((a, b) => b[0] - a[0])[0];
        v.samples.insertBefore(row, after ? after[1] : null);
        v.rows.set(s.step, row);
      }
      const [w, h] = s.size || [512, 512];
      for (const f of s.files) {
        if (row._files.has(f)) continue;
        row._files.add(f);
        const url = `${API}/projects/${enc(name)}/samples/${enc(f)}?run=${enc(run)}`;
        row.append(el("a", { href: url, target: "_blank", title: f },
          el("img", { src: url, alt: f, width: w, height: h, style: `aspect-ratio:${w}/${h}` })));
      }
    }
    v.samplesTitle.hidden = !samples.length;
  }

  function bar() {
    const inner = el("div", { class: "train-bar-inner" });
    const label = el("span");
    const outer = el("div", { class: "train-bar-outer", role: "progressbar", "aria-valuemin": 0,
                              "aria-valuemax": 100 }, inner, label);
    outer._inner = inner;
    outer._label = label;
    return outer;
  }

  function setBar(outer, fraction, label) {
    const f = Math.max(0, Math.min(1, fraction || 0));
    outer.setAttribute("aria-valuenow", Math.round(f * 100));
    outer._inner.style.width = `${(f * 100).toFixed(1)}%`;
    setText(outer._label, label);
  }

  function drawChart(canvas, points) {
    const w = 300, h = 90, pad = 4;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const xs = points.map((p) => p[0]);
    // Moyenne glissante : la perte d'un pas varie beaucoup selon le niveau de bruit tiré.
    const k = Math.max(1, Math.round(points.length / 25));
    const ys = points.map((_, i) => {
      const a = points.slice(Math.max(0, i - k), i + 1);
      return a.reduce((s, p) => s + p[1], 0) / a.length;
    });
    const raw = points.map((p) => p[1]);
    const lo = Math.min(...ys) * 0.9, hi = Math.max(...ys) * 1.1;
    const x = (v) => pad + (v - xs[0]) / Math.max(1, xs[xs.length - 1] - xs[0]) * (w - 2 * pad);
    const y = (v) => h - pad - (Math.min(hi, Math.max(lo, v)) - lo) / Math.max(1e-9, hi - lo) * (h - 2 * pad);
    ctx.fillStyle = "rgba(106,169,255,.18)";
    raw.forEach((v, i) => ctx.fillRect(x(xs[i]), y(v), 1.5, 1.5));
    ctx.strokeStyle = "#6aa9ff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ys.forEach((v, i) => (i ? ctx.lineTo(x(xs[i]), y(v)) : ctx.moveTo(x(xs[i]), y(v))));
    ctx.stroke();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
