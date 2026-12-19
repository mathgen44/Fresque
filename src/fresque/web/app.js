/* Éditeur Fresque : nœuds construits à partir du schéma déclaré en Python
   (GET /v1/nodes), exécution via POST /v1/runs, suivi en direct par nœud. */
(() => {
  "use strict";

  const API = "/v1";
  const STORAGE_KEY = "fresque.brouillon";
  const STATE_COLORS = { queued: "#8a909c", running: "#6aa9ff", done: "#5cc98a", failed: "#ef6a6a",
    cancelled: "#e3b341" };
  const STATE_LABELS = { queued: "en file", running: "en cours", done: "terminé", failed: "échec",
    cancelled: "arrêté" };
  const FINISHED = ["done", "failed", "cancelled"];
  const CATEGORY_COLORS = {
    "Modèles": ["#3d3550", "#2e2a38"],
    "Génération": ["#2f3f52", "#262e38"],
    "Sorties": ["#2f4a40", "#25332d"],
    "Entrées": ["#3a4a2f", "#2b3326"],
    "Analyse": ["#4a3a2f", "#332a25"],
    "3D": ["#2f4552", "#263239"],
  };

  const $ = (sel) => document.querySelector(sel);
  let schema = null;
  let graph, canvas;
  let currentName = null;
  let dirty = false;
  // Images envoyées : liste partagée par toutes les listes « image » (mise à jour en direct).
  const uploadedImages = [];
  const previewCache = new Map();

  function isUploadNode(spec) {
    return spec.widgets.some((w) => w.upload && w.kind === "combo");
  }

  function isBatchNode(spec) {
    return spec.widgets.some((w) => w.kind === "images");
  }

  /** Nœud « Débruitage » : il montre l'aperçu en direct de l'image qu'il produit. */
  function isDenoiseNode(spec) {
    return spec.step === "denoise";
  }

  // Hauteur réservée sous les réglages du Débruitage pour son aperçu.
  const DENOISE_PREVIEW_H = 240;

  /** Taille minimale d'un nœud Débruitage : ses réglages, puis la place de l'aperçu. */
  function denoiseMinSize(node) {
    const [w, h] = node.computeSize();
    return [Math.max(w, 300), h + DENOISE_PREVIEW_H];
  }

  // --- Utilitaires -------------------------------------------------------------------

  async function api(path, options = {}) {
    const res = await fetch(API + path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      let body = {};
      try { body = await res.json(); } catch (_) { /* réponse non JSON */ }
      const err = new Error(body.detail || `${res.status} ${res.statusText}`);
      err.node = body.node;
      throw err;
    }
    return res.status === 204 ? null : res.json();
  }

  let toastTimer = null;
  function toast(message, isError = false) {
    const el = $("#toast");
    el.textContent = message;
    el.classList.toggle("error", isError);
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), isError ? 6000 : 3000);
  }

  function setDirty(value) {
    dirty = value;
    $("#dirty").hidden = !value;
    if (value) scheduleSnapshot();
    renderTabs();
  }

  function setName(name) {
    currentName = name;
    $("#workflow-name").textContent = name || "sans titre";
    document.title = name ? `${name} — Fresque` : "Fresque";
    renderTabs();
  }

  // --- Nœuds à partir du schéma --------------------------------------------------------

  function registerNodes() {
    LiteGraph.clearRegisteredTypes();
    for (const [type, color] of Object.entries(schema.types)) {
      LGraphCanvas.link_type_colors[type] = color;
    }
    for (const spec of schema.nodes) {
      function FresqueNode() {
        this.fspec = spec;
        this.serialize_widgets = true;  // sinon LiteGraph n'enregistre pas les valeurs
        this.fwidgets = {};
        this.fstatus = null;
        this.fimages = [];
        for (const port of spec.inputs) this.addInput(port.name, port.type, { label: port.label });
        for (const port of spec.outputs) this.addOutput(port.name, port.type, { label: port.label });
        for (const w of spec.widgets) this.fwidgets[w.name] = addWidget(this, w);
        syncChoices(this, false);
        const colors = CATEGORY_COLORS[spec.category];
        if (colors) { this.color = colors[0]; this.bgcolor = colors[1]; }
        this.size = this.computeSize();
        const minWidth = spec.terminal ? 300 : spec.widgets.some((w) => w.multiline) ? 360 : 240;
        this.size[0] = Math.max(this.size[0], contentWidth(this), minWidth);
        if (spec.terminal) this.size[1] = Math.max(this.size[1], 320);
        if (isUploadNode(spec)) this.size = [Math.max(this.size[0], 280), Math.max(this.size[1], 300)];
        if (isBatchNode(spec)) this.size = [Math.max(this.size[0], 300), Math.max(this.size[1], 320)];
        if (spec.step === "analyze") this.size = [Math.max(this.size[0], 320), Math.max(this.size[1], 170)];
        if (isDenoiseNode(spec)) {
          const min = denoiseMinSize(this);
          this.size = [Math.max(this.size[0], min[0]), Math.max(this.size[1], min[1])];
        }
      }
      FresqueNode.title = spec.title;
      FresqueNode.desc = spec.description;
      FresqueNode.prototype.onDrawForeground = drawStatus;
      FresqueNode.prototype.onDrawBackground = drawImages;
      FresqueNode.prototype.onDblClick = openImage;
      if (isBatchNode(spec)) FresqueNode.prototype.onMouseDown = batchMouseDown;
      FresqueNode.prototype.onConnectionsChange = function () { syncLinkedWidgets(this); };
      FresqueNode.prototype.onRemoved = function () {
        for (const w of Object.values(this.fwidgets)) if (w.el) w.el.remove();
      };
      LiteGraph.registerNodeType(`${spec.category}/${spec.type}`, FresqueNode);
    }
  }

  /** Entrée reliée qui porte le nom d'un widget (largeur venue d'un Format d'image…) :
   *  elle le remplace, le widget est grisé. */
  function syncLinkedWidgets(node) {
    if (!node.fspec) return;
    for (const slot of node.inputs || []) {
      const widget = node.fwidgets[slot.name];
      if (widget) widget.disabled = slot.link != null;
    }
    node.setDirtyCanvas(true, true);
  }

  /** Largeur pour que libellé et valeur des listes et champs texte ne se chevauchent pas. */
  function contentWidth(node) {
    let width = 0;
    for (const widget of node.widgets || []) {
      if (widget.type !== "combo" && widget.type !== "text") continue;
      const values = widget.type === "combo" && Array.isArray(widget.options.values)
        ? [widget.value, ...widget.options.values] : [widget.value];
      const longest = Math.max(...values.map((v) => String(v ?? "").length));
      width = Math.max(width, (String(widget.label || widget.name).length + longest) * 7 + 70);
    }
    return Math.min(480, width);
  }

  /** Valeurs d'une liste qui dépend d'un autre widget (`options_by`) : par exemple les
   *  encodeurs de texte compatibles avec le modèle choisi, précédés de « automatique ». */
  function choicesFor(node, w) {
    const byValue = ((schema && schema.choices) || {})[w.choices] || {};
    const other = node.fwidgets[w.options_by];
    return [w.default, ...(byValue[other ? other.value : ""] || [])];
  }

  /** Met à jour ces listes. `reset` (l'autre widget vient de changer) : une valeur qui ne
   *  convient plus revient au défaut ; sinon (workflow ouvert, machine pas encore là),
   *  elle reste affichée et le lancement dira si elle ne convient pas. */
  function syncChoices(node, reset) {
    if (!node.fspec) return;
    for (const w of node.fspec.widgets) {
      const widget = node.fwidgets[w.name];
      if (!w.options_by || !widget) continue;
      const values = choicesFor(node, w);
      if (!values.includes(widget.value)) {
        if (reset || widget.value == null || widget.value === "") widget.value = w.default;
        else values.push(widget.value);
      }
      widget.options.values = values;
    }
  }

  function addWidget(node, w) {
    const changed = () => setDirty(true);
    switch (w.kind) {
      case "int":
      case "float": {
        const isInt = w.kind === "int";
        // LiteGraph incrémente de 0,1 × step : on lui passe 10 × le pas voulu.
        const widget = node.addWidget("number", w.name, w.default, (v) => {
          let value = isInt ? Math.round(v / (w.step || 1)) * (w.step || 1) : v;
          if (w.min !== null) value = Math.max(w.min, value);
          if (w.max !== null) value = Math.min(w.max, value);
          widget.value = isInt ? value : Math.round(value * 1000) / 1000;
          changed();
        }, { min: w.min, max: w.max, step: (w.step || 1) * 10, precision: isInt ? 0 : 2 });
        widget.label = w.label;
        return widget;
      }
      case "combo": {
        if (w.upload) {
          for (const id of w.options) if (id && !uploadedImages.includes(id)) uploadedImages.push(id);
          const widget = node.addWidget("combo", w.name, w.default, changed, { values: uploadedImages });
          widget.label = w.label;
          node.addWidget("button", "Envoyer une image…", null, () => pickFile(node));
          return widget;
        }
        // Une liste peut dépendre de ce choix (encodeurs compatibles avec le modèle).
        const widget = node.addWidget("combo", w.name, w.default, () => {
          syncChoices(node, true);
          changed();
        }, { values: w.options });
        widget.label = w.label;
        return widget;
      }
      case "images": return addBatchWidget(node, w);
      case "toggle": {
        const widget = node.addWidget("toggle", w.name, w.default, changed,
          { on: "oui", off: "non" });
        widget.label = w.label;
        return widget;
      }
      default: {
        if (w.multiline) return addTextarea(node, w);
        const widget = node.addWidget("text", w.name, w.default, changed);
        widget.label = w.label;
        return widget;
      }
    }
  }

  // --- Zone de texte dans le nœud (prompts) ---------------------------------------------------

  const TEXTAREA_H = 110;
  let frame = 0;
  const textareas = new Set();

  function addTextarea(node, w) {
    const el = document.createElement("textarea");
    el.className = "node-textarea";
    el.spellcheck = false;
    el.placeholder = w.label;
    el.value = w.default;
    el.hidden = true;
    $("#canvas-wrap").appendChild(el);
    const widget = {
      type: "fresque-textarea", name: w.name, label: w.label, value: w.default, options: {}, el,
      node, frame: -1,
      computeSize: (width) => [width, TEXTAREA_H],
      draw(ctx, n, width, y) {
        widget.frame = frame;
        // Valeur changée par ailleurs (ouverture d'un workflow) : on resynchronise.
        if (document.activeElement !== el && el.value !== (widget.value ?? "")) {
          el.value = widget.value ?? "";
        }
        const scale = canvas.ds.scale;
        if (scale < 0.5) {  // trop petit pour écrire : texte dessiné sur le nœud
          ctx.fillStyle = "#c8ccd4";
          ctx.font = "12px system-ui, sans-serif";
          wrapText(ctx, el.value.slice(0, 160), 12, y + 16, width - 24, 15);
          widget.hiddenBySize = true;
          return;
        }
        widget.hiddenBySize = false;
        const [sx, sy] = canvas.ds.convertOffsetToCanvas([n.pos[0] + 10, n.pos[1] + y + 2]);
        el.style.left = `${sx}px`;
        el.style.top = `${sy}px`;
        el.style.width = `${width - 20}px`;
        el.style.height = `${TEXTAREA_H - 8}px`;
        el.style.transform = `scale(${scale})`;
      },
    };
    el.addEventListener("input", () => { widget.value = el.value; setDirty(true); });
    // Taper du texte ne doit pas déclencher les raccourcis du canevas (Suppr, Ctrl+C…),
    // sauf ceux de l'application (lancer, enregistrer).
    el.addEventListener("keydown", (e) => {
      if (!((e.ctrlKey || e.metaKey) && (e.key === "Enter" || e.key.toLowerCase() === "s"))) {
        e.stopPropagation();
      }
    });
    node.addCustomWidget(widget);
    textareas.add(widget);
    return widget;
  }

  /** Après chaque image du canevas : n'afficher que les zones des nœuds dessinés. */
  function syncTextareas() {
    for (const w of textareas) {
      if (!w.el.isConnected) { textareas.delete(w); continue; }
      w.el.hidden = w.frame !== frame || w.hiddenBySize || w.node.flags.collapsed;
    }
    frame += 1;
  }

  // --- Affichage de l'état d'exécution sur les nœuds ----------------------------------------

  function drawStatus(ctx) {
    const st = this.fstatus;
    if (!st) return;
    const titleH = LiteGraph.NODE_TITLE_HEIGHT;
    const color = STATE_COLORS[st.state] || STATE_COLORS.queued;
    // Barre de progression sous le titre.
    ctx.fillStyle = "rgba(0,0,0,.35)";
    ctx.fillRect(0, -3, this.size[0], 3);
    ctx.fillStyle = color;
    ctx.fillRect(0, -3, this.size[0] * Math.max(0, Math.min(1, st.progress || 0)), 3);
    // Étiquette au-dessus du nœud : état, worker(s), avancement.
    let label = STATE_LABELS[st.state] || "";
    if (st.workers && st.workers.length) label += ` · ${st.workers.join(", ")}`;
    if (st.total > 1) label += ` · ${st.done}/${st.total}`;
    if (st.error && !this.fspec.terminal) label += ` : ${st.error}`;
    else if (st.state === "running" && st.progress) label += ` · ${Math.round(st.progress * 100)} %`;
    ctx.font = "12px system-ui, sans-serif";
    const w = ctx.measureText(label).width + 16;
    const y = -titleH - 24;
    ctx.fillStyle = "rgba(20,22,26,.92)";
    roundRect(ctx, 0, y, w, 20, 10);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(10, y + 10, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#e6e6e6";
    ctx.fillText(label, 18, y + 14);
    if (st.state === "failed") {
      ctx.strokeStyle = STATE_COLORS.failed;
      ctx.lineWidth = 2;
      ctx.strokeRect(-1, -titleH - 1, this.size[0] + 2, this.size[1] + titleH + 2);
    }
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  // --- Lot d'images -----------------------------------------------------------------------

  const THUMB = 64;
  const THUMB_GAP = 6;

  function addBatchWidget(node, w) {
    const widget = node.addCustomWidget({
      name: w.name, type: "fresque_images", value: [...(w.default || [])],
      draw(ctx, n, width, y, H) {
        const count = (this.value || []).length;
        ctx.fillStyle = "#8a909c";
        ctx.font = "12px system-ui, sans-serif";
        ctx.fillText(count ? `${count} image${count > 1 ? "s" : ""} dans le lot`
          : "lot vide", 15, y + H * 0.7);
      },
    });
    node.addWidget("button", "Ajouter des images…", null, () => pickFiles(node));
    node.addWidget("button", "Vider le lot", null, () => setBatch(node, []));
    return widget;
  }

  function batchWidget(node) {
    const w = node.fspec.widgets.find((x) => x.kind === "images");
    return node.fwidgets[w.name];
  }

  function setBatch(node, ids) {
    batchWidget(node).value = [...new Set(ids)];
    node.fstatus = null;
    setDirty(true);
    canvas.setDirty(true, true);
  }

  function addToBatch(node, infos) {
    for (const info of infos) if (!uploadedImages.includes(info.id)) uploadedImages.unshift(info.id);
    setBatch(node, [...(batchWidget(node).value || []), ...infos.map((i) => i.id)]);
  }

  function thumbnailOf(id) {
    if (!previewCache.has(id)) {
      const img = new Image();
      img.onload = () => canvas.setDirty(true, true);
      img.src = `${API}/uploads/${encodeURIComponent(id)}`;
      previewCache.set(id, img);
    }
    return previewCache.get(id);
  }

  /** Position des vignettes du lot : [{id, x, y}] dans le repère du nœud. */
  function batchLayout(node) {
    const top = (node.widgets ? node.widgets.length : 0) * (LiteGraph.NODE_WIDGET_HEIGHT + 4) + 24;
    const perRow = Math.max(1, Math.floor((node.size[0] - 16 + THUMB_GAP) / (THUMB + THUMB_GAP)));
    const rows = Math.max(1, Math.floor((node.size[1] - top - 8 + THUMB_GAP) / (THUMB + THUMB_GAP)));
    const ids = batchWidget(node).value || [];
    const shown = ids.slice(0, perRow * rows);
    return {
      top, hidden: ids.length - shown.length,
      cells: shown.map((id, i) => ({ id, x: 8 + (i % perRow) * (THUMB + THUMB_GAP),
        y: top + Math.floor(i / perRow) * (THUMB + THUMB_GAP) })),
    };
  }

  function drawBatch(node, ctx) {
    const { top, cells, hidden } = batchLayout(node);
    if (!cells.length) {
      ctx.fillStyle = "#8a909c";
      ctx.font = "12px system-ui, sans-serif";
      wrapText(ctx, "glisser ici plusieurs photos, ou « Ajouter des images… » : chacune "
        + "sera traitée de la même façon", 8, top + 16, node.size[0] - 16, 16);
      return;
    }
    for (const c of cells) {
      const img = thumbnailOf(c.id);
      ctx.fillStyle = "#1b1d22";
      ctx.fillRect(c.x, c.y, THUMB, THUMB);
      if (img.complete && img.naturalWidth) {
        const s = Math.min(THUMB / img.naturalWidth, THUMB / img.naturalHeight);
        const w = img.naturalWidth * s;
        const h = img.naturalHeight * s;
        ctx.drawImage(img, c.x + (THUMB - w) / 2, c.y + (THUMB - h) / 2, w, h);
      }
      // Bouton de retrait.
      ctx.fillStyle = "rgba(20,22,26,.85)";
      ctx.beginPath();
      ctx.arc(c.x + THUMB - 8, c.y + 8, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#e6e6e6";
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText("×", c.x + THUMB - 11, c.y + 12);
    }
    if (hidden > 0) {
      const last = cells[cells.length - 1];
      ctx.fillStyle = "rgba(20,22,26,.85)";
      roundRect(ctx, last.x + 4, last.y + THUMB - 22, THUMB - 8, 18, 9);
      ctx.fill();
      ctx.fillStyle = "#e6e6e6";
      ctx.fillText(`+${hidden}`, last.x + 12, last.y + THUMB - 9);
    }
  }

  function batchMouseDown(e, pos) {
    const hit = batchLayout(this).cells.find((c) =>
      (pos[0] - (c.x + THUMB - 8)) ** 2 + (pos[1] - (c.y + 8)) ** 2 <= 64);
    if (!hit) return false;
    setBatch(this, (batchWidget(this).value || []).filter((id) => id !== hit.id));
    return true;
  }

  function pickFiles(node) {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.accept = "image/png,image/jpeg,image/webp";
    input.onchange = async () => {
      if (!input.files.length) return;
      try {
        const infos = await Promise.all([...input.files].map(uploadFile));
        addToBatch(node, infos);
        toast(`${infos.length} image(s) ajoutée(s) au lot`);
      } catch (e) {
        toast(`Envoi impossible : ${e.message}`, true);
      }
    };
    input.click();
  }

  /** Image choisie dans un nœud « Charger une image ». */
  function uploadImageOf(node) {
    const w = node.fspec.widgets.find((x) => x.upload);
    const id = w && node.fwidgets[w.name].value;
    if (!id) return null;
    if (!previewCache.has(id)) {
      const img = new Image();
      img.onload = () => canvas.setDirty(true, true);
      img.src = `${API}/uploads/${encodeURIComponent(id)}`;
      previewCache.set(id, img);
    }
    return previewCache.get(id);
  }

  /** Aperçu du débruitage en cours (image JPEG renouvelée à chaque étape) ; une fois le
   *  débruitage fini, le dernier reçu reste affiché jusqu'au lancement suivant. */
  function previewImageOf(node) {
    const url = node.fstatus && node.fstatus.preview;
    if (!url) return node.fpreview || null;
    const current = node.fpreview;
    const next = node.fnextPreview;
    if (!current || (current.dataset.url !== url && (!next || next.dataset.url !== url))) {
      const img = new Image();
      img.dataset.url = url;
      // L'ancien aperçu reste affiché tant que le nouveau n'est pas chargé.
      img.onload = () => {
        node.fpreview = img;
        if (node.fnextPreview === img) node.fnextPreview = null;
        canvas.setDirty(true, true);
      };
      img.src = url;
      if (!current) node.fpreview = img;
      else node.fnextPreview = img;
    }
    return node.fpreview;
  }

  /** Résumé d'une analyse des visages. */
  function describeAnalysis(a) {
    const n = a.faces.length;
    let text = n === 0 ? "aucun visage" : n === 1 ? "1 visage" : `${n} visages`;
    if (a.reference_faces === 0) text += " · aucun visage dans la référence";
    else if (a.similarity !== undefined && a.similarity !== null) {
      // Similarité cosinus SFace : seuil publié 0,363. Deux photos différentes d'une même
      // personne dépassent rarement 0,7 ; 1 n'est atteint que pour une image identique.
      const s = a.similarity;
      const score = s.toFixed(2).replace(".", ",");
      const verdict = !a.same_person ? "✗ personne différente"
        : s >= 0.5 ? "✓ même personne"
        : "✓ même personne probable (ressemblance faible)";
      text += ` · ressemblance ${score} ${verdict}`;
    }
    return text;
  }

  function drawAnalyses(node, ctx) {
    const list = (node.fstatus && node.fstatus.analyses) || [];
    ctx.font = "12px system-ui, sans-serif";
    // Sous les entrées et sorties du nœud.
    const slots = Math.max((node.inputs || []).length, (node.outputs || []).length);
    let y = slots * LiteGraph.NODE_SLOT_HEIGHT + 18;
    if (!list.length) {
      ctx.fillStyle = "#8a909c";
      const linked = node.inputs && node.inputs[0] && node.inputs[0].link != null;
      const msg = node.fstatus && node.fstatus.error ? node.fstatus.error
        : !linked ? "Relier « image produite » à la sortie image du Décodage VAE, et la "
          + "sortie à Enregistrer l'image. Facultatif : une photo (Charger une image) "
          + "en visage de référence, pour mesurer la ressemblance."
        : "Le résultat de l'analyse apparaîtra ici. Ressemblance : de 0 à 1 ; deux photos "
          + "d'une même personne donnent souvent 0,4 à 0,7 ; 1 seulement pour la même image.";
      wrapText(ctx, msg, 8, y, node.size[0] - 16, 16);
      return;
    }
    const shown = list.slice(-5);
    if (list.length > shown.length) {
      ctx.fillStyle = "#8a909c";
      ctx.fillText(`… ${list.length - shown.length} de plus`, 8, y);
      y += 18;
    }
    for (const a of shown) {
      ctx.fillStyle = a.same_person === true ? "#81c784" : a.same_person === false ? "#e57373" : "#e6e6e6";
      y = wrapText(ctx, describeAnalysis(a), 8, y, node.size[0] - 16, 16) + 4;
    }
    // Agrandir le nœud si les résultats dépassent (prise en compte au dessin suivant).
    if (y > node.size[1]) { node.size[1] = y; node.setDirtyCanvas(true, true); }
  }

  /** Prompt réécrit par le pup (option « enrichir le prompt »), sous les réglages. */
  function drawEnhanced(node, ctx) {
    const texts = (node.fstatus && node.fstatus.texts) || [];
    const on = node.fwidgets && node.fwidgets.enrichir && node.fwidgets.enrichir.value;
    const last = node.widgets && node.widgets[node.widgets.length - 1];
    if ((!texts.length && !on) || !last || last.last_y == null) return;
    let y = last.last_y + LiteGraph.NODE_WIDGET_HEIGHT + 18;
    const width = node.size[0] - 16;
    ctx.font = "12px system-ui, sans-serif";
    if (!texts.length) {
      ctx.fillStyle = "#8a909c";
      const running = node.fstatus && node.fstatus.state === "running";
      y = wrapText(ctx, running ? "réécriture du prompt par le pup…"
        : "le prompt réécrit par le pup apparaîtra ici", 8, y, width, 16);
    } else {
      ctx.fillStyle = "#90caf9";
      ctx.fillText(texts.length > 1 ? `prompt enrichi (dernier de ${texts.length}) :`
        : "prompt enrichi :", 8, y);
      y += 18;
      ctx.fillStyle = "#e6e6e6";
      // Les 16 premières lignes ; le texte entier est dans la galerie (métadonnées).
      const lines = [];
      let line = "";
      for (const word of texts[texts.length - 1].split(/\s+/)) {
        const test = line ? `${line} ${word}` : word;
        if (ctx.measureText(test).width > width && line) { lines.push(line); line = word; }
        else line = test;
      }
      if (line) lines.push(line);
      const shown = lines.slice(0, 16);
      if (lines.length > shown.length) shown[shown.length - 1] += " …";
      for (const l of shown) { ctx.fillText(l, 8, y); y += 16; }
    }
    if (y > node.size[1]) { node.size[1] = y; node.setDirtyCanvas(true, true); }
  }

  /** Aperçu en direct du Débruitage, sous ses réglages. */
  function drawDenoisePreview(node, ctx) {
    const last = node.widgets && node.widgets[node.widgets.length - 1];
    if (!last || last.last_y == null) return;  // position connue au premier dessin
    const top = last.last_y + LiteGraph.NODE_WIDGET_HEIGHT + 8;
    const areaW = node.size[0] - 16;
    const areaH = node.size[1] - top - 8;
    if (areaH < 40) return;
    const img = previewImageOf(node);
    if (!img || !img.complete || !img.naturalWidth) {
      ctx.strokeStyle = "rgba(255,255,255,.22)";
      ctx.setLineDash([4, 4]);
      roundRect(ctx, 8, top, areaW, areaH, 6);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#8a909c";
      ctx.font = "12px system-ui, sans-serif";
      wrapText(ctx, "l'aperçu du débruitage apparaîtra ici pendant la génération",
        16, top + 20, areaW - 16, 16);
      return;
    }
    const scale = Math.min(areaW / img.naturalWidth, areaH / img.naturalHeight);
    const w = img.naturalWidth * scale;
    const h = img.naturalHeight * scale;
    const x = 8 + (areaW - w) / 2;
    ctx.drawImage(img, x, top, w, h);
    const running = node.fstatus && node.fstatus.state === "running" && node.fstatus.preview;
    const label = running ? "aperçu du débruitage" : "dernier aperçu";
    ctx.font = "11px system-ui, sans-serif";
    const bw = ctx.measureText(label).width + 16;
    ctx.fillStyle = "rgba(20,22,26,.85)";
    roundRect(ctx, x + 4, top + h - 22, bw, 18, 9);
    ctx.fill();
    ctx.fillStyle = "#e6e6e6";
    ctx.fillText(label, x + 12, top + h - 9);
  }

  function drawImages(ctx) {
    const upload = isUploadNode(this.fspec);
    if (this.fspec.step === "analyze") return drawAnalyses(this, ctx);
    if (isDenoiseNode(this.fspec)) return drawDenoisePreview(this, ctx);
    if (isBatchNode(this.fspec)) return drawBatch(this, ctx);
    if (this.fspec.type === "ImageFormat") return drawFormat(this, ctx);
    if (this.fspec.type === "EncodePrompt") return drawEnhanced(this, ctx);
    const intermediate = !this.fspec.terminal && !upload;
    if (intermediate && !(this.fimages && this.fimages.length)) return;
    const top = (this.widgets ? this.widgets.length : 0) * (LiteGraph.NODE_WIDGET_HEIGHT + 4) + 16;
    if (intermediate && this.size[1] < top + 160) {  // place pour l'aperçu
      this.size[1] = top + 160;
      this.setDirtyCanvas(true, true);
    }
    const areaW = this.size[0] - 16;
    const areaH = this.size[1] - top - 8;
    if (areaH < 40) return;
    // Image enregistrée ou affichée (l'aperçu en direct est dans le Débruitage).
    const img = upload ? uploadImageOf(this) : this.fimages[this.fimages.length - 1];
    if (!img || !img.complete || !img.naturalWidth) {
      ctx.fillStyle = "#8a909c";
      ctx.font = "12px system-ui, sans-serif";
      const msg = this.fstatus && this.fstatus.error ? this.fstatus.error
        : upload ? "glisser une image ici, ou « Envoyer une image… »"
        : is3d(this.fspec) ? "le modèle 3D apparaîtra ici" : "l'image apparaîtra ici";
      wrapText(ctx, msg, 8, top + 16, areaW, 16);
      return;
    }
    const scale = Math.min(areaW / img.naturalWidth, areaH / img.naturalHeight);
    const w = img.naturalWidth * scale;
    const h = img.naturalHeight * scale;
    ctx.drawImage(img, 8 + (areaW - w) / 2, top, w, h);
    if (this.fmodels && this.fmodels.length) {
      const label = this.fmodels.length > 1
        ? `${this.fmodels.length} modèles 3D — double-clic pour les voir`
        : "modèle 3D — double-clic pour le faire tourner";
      ctx.font = "11px system-ui, sans-serif";
      const bw = ctx.measureText(label).width + 16;
      ctx.fillStyle = "rgba(20,22,26,.85)";
      roundRect(ctx, 12, top + 4, bw, 18, 9);
      ctx.fill();
      ctx.fillStyle = "#90caf9";
      ctx.fillText(label, 20, top + 17);
    } else if (!upload && this.fimages.length > 1) {
      ctx.fillStyle = "rgba(20,22,26,.85)";
      roundRect(ctx, 12, top + 4, 64, 18, 9);
      ctx.fill();
      ctx.fillStyle = "#e6e6e6";
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`${this.fimages.length} images`, 18, top + 17);
    }
  }

  /** Dimensions choisies, sous les réglages du Format d'image. */
  function drawFormat(node, ctx) {
    const f = node.fwidgets.format, t = node.fwidgets.taille;
    const dims = f && t && schema.formats && schema.formats[`${f.value}|${t.value}`];
    if (!dims) return;
    // Sous le dernier widget (LiteGraph note sa position au dessin).
    const last = node.widgets && node.widgets[node.widgets.length - 1];
    if (!last || last.last_y == null) return;
    const top = last.last_y + LiteGraph.NODE_WIDGET_HEIGHT + 14;
    if (node.size[1] < top + 22) { node.size[1] = top + 22; node.setDirtyCanvas(true, true); }
    ctx.fillStyle = "#c8ccd4";
    ctx.font = "12px system-ui, sans-serif";
    const mpx = (dims[0] * dims[1] / 1e6).toFixed(2).replace(".", ",");
    ctx.fillText(`${dims[0]} × ${dims[1]} px (${mpx} Mpx)`, 10, top + 6);
  }

  function wrapText(ctx, text, x, y, maxWidth, lineHeight) {
    let line = "";
    for (const word of String(text).split(" ")) {
      const test = line ? `${line} ${word}` : word;
      if (ctx.measureText(test).width > maxWidth && line) {
        ctx.fillText(line, x, y);
        line = word;
        y += lineHeight;
      } else {
        line = test;
      }
    }
    if (line) ctx.fillText(line, x, y);
    return y + lineHeight;  // ordonnée de la ligne suivante
  }

  /** Nœud terminal qui enregistre un modèle 3D (entrée de type MESH). */
  function is3d(spec) {
    return spec.terminal && spec.inputs.some((p) => typesOf(p.type).includes("MESH"));
  }

  function openImage() {
    if (this.fmodels && this.fmodels.length && window.FresqueViewer3D) {
      window.FresqueViewer3D.open(this.fmodels, this.title);
      return;
    }
    const img = isUploadNode(this.fspec) ? uploadImageOf(this)
      : this.fimages && this.fimages[this.fimages.length - 1];
    if (img) window.open(img.src, "_blank", "noopener");
  }

  // --- Images de référence : envoi, glisser-déposer, collage ------------------------------

  async function uploadFile(file) {
    const res = await fetch(`${API}/uploads?name=${encodeURIComponent(file.name || "image")}`,
      { method: "POST", body: file });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `${res.status} ${res.statusText}`);
    return body;
  }

  async function uploadFromOutput(path) {
    return api(`/uploads/from-output?path=${encodeURIComponent(path)}`, { method: "POST" });
  }

  function setNodeImage(node, info) {
    if (!uploadedImages.includes(info.id)) uploadedImages.unshift(info.id);
    const w = node.fspec.widgets.find((x) => x.upload);
    node.fwidgets[w.name].value = info.id;
    node.fstatus = null;
    setDirty(true);
    canvas.setDirty(true, true);
  }

  // --- Lien relâché dans le vide : nœuds compatibles ----------------------------------

  const typesOf = (t) => String(t || "").split(",").filter(Boolean);

  /** Nœuds qu'on peut brancher au bout d'un lien tiré depuis une sortie de type
   * `type` (fromOutput) ou depuis une entrée acceptant `type` (sinon). Les ports du
   * type exact d'abord, puis les entrées obligatoires, puis l'ordre du schéma. */
  function compatibleNodes(type, fromOutput) {
    const wanted = typesOf(type);
    const out = [];
    schema.nodes.forEach((spec, order) => {
      const ports = fromOutput ? spec.inputs : spec.outputs;
      const matching = ports.filter((p) => typesOf(p.type).some((t) => wanted.includes(t)));
      if (!matching.length) return;
      const port = matching.find((p) => typesOf(p.type)[0] === wanted[0] && !p.optional)
        || matching.find((p) => typesOf(p.type)[0] === wanted[0]) || matching[0];
      const exact = typesOf(port.type)[0] === wanted[0];
      out.push({ spec, port, order, rank: (exact ? 0 : 2) + (port.optional ? 1 : 0),
        label: matching.length > 1 || !exact || ports.length > 1
          ? `${spec.title} · ${port.label}` : spec.title });
    });
    return out.sort((a, b) => a.rank - b.rank || a.order - b.order);
  }

  function showCompatibleMenu(opts) {
    const fromOutput = !!opts.nodeFrom;
    const node = fromOutput ? opts.nodeFrom : opts.nodeTo;
    let slot = fromOutput ? opts.slotFrom : opts.slotTo;
    const index = typeof slot === "number" ? slot
      : (fromOutput ? node.outputs : node.inputs).indexOf(slot);
    slot = (fromOutput ? node.outputs : node.inputs)[index];
    if (!slot) return false;
    const e = opts.e;
    const items = compatibleNodes(slot.type, fromOutput).map((c) => ({
      content: escapeHtml(c.label),
      callback: () => {
        const created = LiteGraph.createNode(`${c.spec.category}/${c.spec.type}`);
        graph.add(created);
        const size = created.size || [200, 100];
        created.pos = fromOutput ? [e.canvasX + 20, e.canvasY - 20]
          : [e.canvasX - size[0] - 20, e.canvasY - 20];
        if (fromOutput) node.connect(index, created, c.port.name);
        else created.connect(created.findOutputSlot(c.port.name), node, index);
        canvas.setDirty(true, true);
      },
    }));
    if (!items.length) items.push({ content: "aucun nœud compatible", disabled: true });
    items.push(null, {
      content: "Rechercher…",
      callback: () => canvas.showSearchBox(e, fromOutput
        ? { node_from: node, slot_from: slot, type_filter_in: slot.type }
        : { node_to: node, slot_from: slot, type_filter_out: slot.type }),
    });
    new LiteGraph.ContextMenu(items, { event: e, title: `Relier « ${slot.label || slot.name} » à…` });
    return false;
  }

  function addImageNode(info, pos) {
    const spec = schema.nodes.find((n) => isUploadNode(n));
    const node = LiteGraph.createNode(`${spec.category}/${spec.type}`);
    node.pos = pos;
    graph.add(node);
    setNodeImage(node, info);
    return node;
  }

  function pickFile(node) {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "image/png,image/jpeg,image/webp";
    input.onchange = async () => {
      if (!input.files.length) return;
      try {
        setNodeImage(node, await uploadFile(input.files[0]));
      } catch (e) {
        toast(`Envoi impossible : ${e.message}`, true);
      }
    };
    input.click();
  }

  /** Dépôt d'images (fichiers, ou vignettes de la galerie) sur le canevas. */
  async function onDrop(e) {
    e.preventDefault();
    canvas.adjustMouseEvent(e);
    const pos = [e.canvasX, e.canvasY];
    const target = graph.getNodeOnPos(pos[0], pos[1]);
    const onImageNode = target && target.fspec && isUploadNode(target.fspec) ? target : null;
    const onBatch = target && target.fspec && isBatchNode(target.fspec) ? target : null;
    try {
      const output = e.dataTransfer.getData("application/x-fresque-output");
      const infos = output ? [await uploadFromOutput(output)]
        : await Promise.all([...e.dataTransfer.files]
          .filter((f) => f.type.startsWith("image/")).map(uploadFile));
      if (onBatch) {
        addToBatch(onBatch, infos);
        if (infos.length) toast(`${infos.length} image(s) ajoutée(s) au lot`);
        return;
      }
      infos.forEach((info, i) => {
        if (i === 0 && onImageNode) setNodeImage(onImageNode, info);
        else addImageNode(info, [pos[0] + i * 300, pos[1]]);
      });
      if (infos.length) toast(infos.length > 1 ? `${infos.length} images ajoutées` : "Image ajoutée");
    } catch (err) {
      toast(`Envoi impossible : ${err.message}`, true);
    }
  }

  async function onPaste(e) {
    if (e.target.closest && e.target.closest("textarea, input")) return;
    const files = [...(e.clipboardData ? e.clipboardData.files : [])]
      .filter((f) => f.type.startsWith("image/"));
    if (!files.length) return;
    e.preventDefault();
    const [cx, cy] = canvas.convertCanvasToOffset([canvas.canvas.width / 2, canvas.canvas.height / 2]);
    try {
      addImageNode(await uploadFile(files[0]), [cx - 140, cy - 150]);
      toast("Image collée");
    } catch (err) {
      toast(`Envoi impossible : ${err.message}`, true);
    }
  }

  // --- Graphe par défaut, sérialisation ---------------------------------------------------

  function nodeType(type) {
    const spec = schema.nodes.find((n) => n.type === type);
    return `${spec.category}/${spec.type}`;
  }

  function defaultGraph() {
    graph.clear();
    const add = (type, x, y) => {
      const n = LiteGraph.createNode(nodeType(type));
      n.pos = [x, y];
      graph.add(n);
      return n;
    };
    // Positions calculées d'après la taille des nœuds : rien ne se chevauche, même
    // quand un nœud gagne des paramètres.
    const gap = 60, titleH = LiteGraph.NODE_TITLE_HEIGHT;
    const model = add("LoadModel", 0, 0);
    const encode = add("EncodePrompt", 0, model.size[1] + titleH + gap);
    const left = Math.max(model.size[0], encode.size[0]) + gap * 2;
    const denoise = add("Denoise", left, 0);
    const decode = add("DecodeVAE", left, denoise.size[1] + titleH + gap);
    const save = add("SaveImage", left + Math.max(denoise.size[0], decode.size[0]) + gap * 2, 0);
    model.connect(0, encode, 0);
    encode.connect(0, denoise, 0);
    denoise.connect(0, decode, 0);
    decode.connect(0, save, 0);
  }

  /** Cadre la vue sur l'ensemble des nœuds (sans agrandir au-delà de 100 %). */
  function fitView() {
    const nodes = graph._nodes;
    if (!nodes.length) return;
    const titleH = LiteGraph.NODE_TITLE_HEIGHT;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      minX = Math.min(minX, n.pos[0]);
      minY = Math.min(minY, n.pos[1] - titleH - 30);  // place pour l'étiquette d'état
      maxX = Math.max(maxX, n.pos[0] + n.size[0]);
      maxY = Math.max(maxY, n.pos[1] + n.size[1]);
    }
    const margin = 40;
    const w = canvas.canvas.width, h = canvas.canvas.height;
    const scale = Math.min(1, (w - 2 * margin) / (maxX - minX), (h - 2 * margin) / (maxY - minY));
    canvas.ds.scale = scale;
    canvas.ds.offset[0] = (w / scale - (maxX - minX)) / 2 - minX;
    canvas.ds.offset[1] = (h / scale - (maxY - minY)) / 2 - minY;
    canvas.setDirty(true, true);
  }

  /** Format d'exécution attendu par POST /v1/runs. */
  function toWorkflow() {
    const nodes = {};
    for (const node of graph._nodes) {
      if (!node.fspec) continue;
      const widgets = {};
      for (const [name, w] of Object.entries(node.fwidgets)) widgets[name] = w.value;
      const inputs = {};
      (node.inputs || []).forEach((slot) => {
        if (slot.link == null) return;
        const link = graph.links[slot.link];
        const origin = graph.getNodeById(link.origin_id);
        inputs[slot.name] = { node: String(origin.id), output: origin.outputs[link.origin_slot].name };
      });
      nodes[String(node.id)] = { type: node.fspec.type, widgets, inputs };
    }
    return { nodes };
  }

  function serialize() {
    return { fresque: { version: 1 }, graph: graph.serialize() };
  }

  function resyncWidgets() {
    for (const node of graph._nodes) {
      // Les valeurs restaurées par LiteGraph sont dans node.widgets : on resynchronise.
      if (node.fspec && node.widgets) {
        node.fspec.widgets.forEach((w, i) => { if (node.widgets[i]) node.fwidgets[w.name] = node.widgets[i]; });
        syncChoices(node, false);  // ex. encodeurs du modèle enregistré
        // Ancienne case « graine aléatoire » (oui/non) devenue une liste de modes.
        for (const w of node.fspec.widgets) {
          const widget = node.fwidgets[w.name];
          if (w.randomizes && w.kind === "combo" && widget && !w.options.includes(widget.value)) {
            widget.value = widget.value === false || widget.value === 0 ? "fixe" : w.options[0];
          }
        }
      }
      // Entrées ajoutées depuis l'enregistrement du workflow (ex. largeur et hauteur du
      // Débruitage) : ajoutées à la fin, les liens existants ne bougent pas.
      if (node.fspec) {
        for (const port of node.fspec.inputs) {
          if (!(node.inputs || []).some((slot) => slot.name === port.name)) {
            node.addInput(port.name, port.type, { label: port.label });
          }
        }
        syncLinkedWidgets(node);
      }
      // Titre d'origine complété depuis (ex. « Morphologie » → « Morphologie (FLUX.2) ») :
      // le nouveau titre remplace l'ancien ; un titre choisi par l'utilisateur reste.
      if (node.fspec && node.title !== node.fspec.title && node.fspec.title.startsWith(node.title)) {
        node.title = node.fspec.title;
      }
      // Libellés des entrées et sorties : ceux de la version actuelle (ils peuvent avoir
      // été renommés depuis l'enregistrement du workflow).
      if (node.fspec) {
        for (const [slots, specs] of [[node.inputs, node.fspec.inputs],
          [node.outputs, node.fspec.outputs]]) {
          for (const slot of slots || []) {
            const port = specs.find((p) => p.name === slot.name);
            if (port) {
              slot.label = port.label;
              slot.type = port.type;  // types acceptés : ils peuvent s'être élargis
            }
          }
        }
      }
      // Un workflow enregistré avant l'ajout d'un paramètre garde l'ancienne taille du
      // nœud : on l'agrandit pour que tous les paramètres tiennent dedans.
      if (node.fspec && node.computeSize) {
        const min = node.computeSize();
        node.size[0] = Math.max(node.size[0], min[0], contentWidth(node));
        node.size[1] = Math.max(node.size[1] || 0, min[1],
          node.fspec.step === "analyze" ? 170 : 0);
        // Débruitage d'un workflow enregistré avant l'aperçu dans ce nœud : agrandi pour
        // qu'il reste lisible (unstack() fait descendre les nœuds recouverts).
        if (isDenoiseNode(node.fspec)) {
          const dmin = denoiseMinSize(node);
          node.size[0] = Math.max(node.size[0], dmin[0]);
          node.size[1] = Math.max(node.size[1], dmin[1]);
        }
      }
    }
  }

  /** Un nœud recouvert par celui du dessus (devenu plus haut) descend juste en dessous ;
   *  ceux qui le suivent dans la colonne descendent à leur tour si besoin. */
  function unstack() {
    const titleH = LiteGraph.NODE_TITLE_HEIGHT, gap = 30;
    const nodes = [...graph._nodes].sort((a, b) => a.pos[1] - b.pos[1]);
    nodes.forEach((upper, i) => {
      const bottom = upper.pos[1] + upper.size[1];
      for (const lower of nodes.slice(i + 1)) {
        const side = lower.pos[0] >= upper.pos[0] + upper.size[0]
          || lower.pos[0] + lower.size[0] <= upper.pos[0];
        if (side || lower.pos[1] === upper.pos[1]) continue;
        if (lower.pos[1] - titleH < bottom) lower.pos[1] = bottom + titleH + gap;
      }
    });
  }

  function load(data, name) {
    restoring = true;
    try {
      graph.clear();
      graph.configure(data.graph || data);
      resyncWidgets();
      unstack();  // seulement au chargement : annuler/rétablir garde la disposition
    } finally {
      restoring = false;
    }
    setName(name);
    setDirty(false);
    clearStatuses();
    fitView();
  }

  // --- Annuler / rétablir -------------------------------------------------------------------

  function newHistory() {
    return { undo: [], redo: [], last: null, timer: null };
  }
  let history = newHistory();
  let restoring = false;

  function graphJson() {
    return JSON.stringify(graph.serialize());
  }

  /** Mémorise l'état du graphe s'il a changé depuis la dernière fois. */
  function snapshot() {
    if (restoring || !graph) return;
    const current = graphJson();
    if (current === history.last) return;
    if (history.last !== null) {
      history.undo.push(history.last);
      if (history.undo.length > 100) history.undo.shift();
      history.redo = [];
    }
    history.last = current;
  }

  function scheduleSnapshot() {
    clearTimeout(history.timer);
    history.timer = setTimeout(snapshot, 250);
  }

  function restoreGraph(json) {
    restoring = true;
    try {
      graph.clear();
      graph.configure(JSON.parse(json));
      resyncWidgets();
    } finally {
      restoring = false;
    }
    clearStatuses();
    setDirty(true);
    canvas.setDirty(true, true);
  }

  function undo() {
    snapshot();
    if (!history.undo.length) { toast("Rien à annuler"); return; }
    history.redo.push(history.last);
    history.last = history.undo.pop();
    restoreGraph(history.last);
  }

  function redo() {
    snapshot();
    if (!history.redo.length) { toast("Rien à rétablir"); return; }
    history.undo.push(history.last);
    history.last = history.redo.pop();
    restoreGraph(history.last);
  }

  // --- Onglets : plusieurs workflows ouverts ------------------------------------------------

  const TABS_KEY = "fresque.onglets";
  let tabs = [];
  let activeTab = -1;
  let tabSeq = 0;

  function makeTab(name, data) {
    return { id: ++tabSeq, name, data, dirty: false, history: newHistory() };
  }

  /** Range l'état du graphe affiché dans son onglet. */
  function captureActive() {
    const tab = tabs[activeTab];
    if (!tab) return;
    snapshot();
    tab.data = serialize();
    tab.name = currentName;
    tab.dirty = dirty;
    tab.history = history;
  }

  function showTab(index) {
    activeTab = index;
    const tab = tabs[index];
    if (tab.data) {
      load(tab.data, tab.name);
    } else {
      restoring = true;
      try { defaultGraph(); } finally { restoring = false; }
      setName(tab.name);
      clearStatuses();
      fitView();
    }
    history = tab.history;
    if (history.last === null) history.last = graphJson();
    setDirty(tab.dirty);
  }

  function switchTab(index) {
    if (index === activeTab) return;
    captureActive();
    showTab(index);
    persistTabs();
  }

  function newTab(name = null, data = null) {
    captureActive();
    tabs.push(makeTab(name, data));
    showTab(tabs.length - 1);
    persistTabs();
  }

  function closeTab(index) {
    const isDirty = index === activeTab ? dirty : tabs[index].dirty;
    const name = (index === activeTab ? currentName : tabs[index].name) || "sans titre";
    if (isDirty && !confirm(`Fermer « ${name} » sans enregistrer les modifications ?`)) return;
    if (index === activeTab) {
      tabs.splice(index, 1);
      if (!tabs.length) tabs.push(makeTab(null, null));
      showTab(Math.min(index, tabs.length - 1));
    } else {
      captureActive();
      tabs.splice(index, 1);
      if (index < activeTab) activeTab -= 1;
      renderTabs();
    }
    persistTabs();
  }

  function renderTabs() {
    const bar = $("#tabs");
    if (!bar || !tabs.length) return;
    bar.innerHTML = "";
    tabs.forEach((tab, i) => {
      const active = i === activeTab;
      const name = (active ? currentName : tab.name) || "sans titre";
      const isDirty = active ? dirty : tab.dirty;
      const el = document.createElement("div");
      el.className = `tab${active ? " active" : ""}`;
      el.title = name;
      el.setAttribute("role", "tab");
      el.setAttribute("aria-selected", String(active));
      const label = document.createElement("span");
      label.className = "label";
      label.textContent = isDirty ? `${name} •` : name;
      const close = document.createElement("button");
      close.className = "close";
      close.textContent = "×";
      close.title = "Fermer";
      close.setAttribute("aria-label", `Fermer ${name}`);
      close.onclick = (e) => { e.stopPropagation(); closeTab(i); };
      el.append(label, close);
      el.onclick = () => switchTab(i);
      bar.appendChild(el);
    });
    const add = document.createElement("button");
    add.className = "add";
    add.textContent = "+";
    add.title = "Nouveau workflow";
    add.onclick = () => newTab();
    bar.appendChild(add);
  }

  function persistTabs() {
    try {
      captureActive();
      localStorage.setItem(TABS_KEY, JSON.stringify({
        active: activeTab,
        tabs: tabs.map((t) => ({ name: t.name, data: t.data, dirty: t.dirty })),
      }));
    } catch (_) { /* stockage indisponible : sans importance */ }
  }

  function restoreTabs() {
    let saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(TABS_KEY) || "null");
      if (!saved) {  // ancien brouillon unique
        const draft = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
        if (draft) saved = { active: 0, tabs: [{ name: draft.name, data: draft.data, dirty: true }] };
      }
    } catch (_) { saved = null; }
    tabs = (saved && saved.tabs.length ? saved.tabs : [{ name: null, data: null, dirty: false }])
      .map((t) => Object.assign(makeTab(t.name, t.data), { dirty: !!t.dirty }));
    try {
      showTab(Math.min(Math.max(saved ? saved.active : 0, 0), tabs.length - 1));
    } catch (_) {  // brouillon illisible (schéma changé…) : on repart d'un graphe neuf
      tabs = [makeTab(null, null)];
      showTab(0);
    }
  }

  // --- Workflows enregistrés --------------------------------------------------------------

  async function refreshList() {
    const select = $("#open-select");
    const items = await api("/workflows");
    select.innerHTML = '<option value="">Ouvrir…</option>';
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.name;
      opt.textContent = item.name;
      select.appendChild(opt);
    }
  }

  async function save(askName) {
    let name = currentName;
    if (askName || !name) {
      name = prompt("Nom du workflow :", name || "mon workflow");
      if (!name) return;
      name = name.trim();
    }
    try {
      await api(`/workflows/${encodeURIComponent(name)}`, { method: "PUT", body: JSON.stringify(serialize()) });
      setName(name);
      setDirty(false);
      persistTabs();
      await refreshList();
      toast(`« ${name} » enregistré`);
    } catch (e) {
      toast(`Enregistrement impossible : ${e.message}`, true);
    }
  }

  async function open(name) {
    if (!name) return;
    const existing = tabs.findIndex((t, i) => (i === activeTab ? currentName : t.name) === name);
    if (existing >= 0) { switchTab(existing); return; }
    try {
      const data = await api(`/workflows/${encodeURIComponent(name)}`);
      // L'onglet courant est vierge (sans titre, non modifié) : on l'utilise.
      if (!currentName && !dirty) {
        load(data, name);
        history = tabs[activeTab].history = newHistory();
        history.last = graphJson();
        persistTabs();
      } else {
        newTab(name, data);
      }
      toast(`« ${name} » ouvert`);
    } catch (e) {
      toast(`Ouverture impossible : ${e.message}`, true);
    }
  }

  // --- Exécution et suivi -------------------------------------------------------------------

  function clearStatuses() {
    for (const node of graph._nodes) { node.fstatus = null; node.fimages = []; node.fmodels = []; node.fpreview = null; }
  }

  // Graine à chaque lancement (comme « control after generate » de ComfyUI) :
  // « aléatoire » tire une nouvelle graine avant le lancement (la graine affichée est
  // celle utilisée), « +1 » / « -1 » lancent avec la graine affichée puis la changent
  // pour le lancement suivant, « fixe » n'y touche pas.
  const SEED_RANDOM = "aléatoire";

  function seedMode(node, w) {
    const value = node.fwidgets[w.name].value;
    if (w.kind === "toggle") return value ? SEED_RANDOM : "fixe";
    return value;
  }

  /** Applique le mode de chaque widget « graine » ; `after` : après l'envoi. */
  function controlSeeds(after) {
    for (const node of graph._nodes) {
      if (!node.fspec) continue;
      for (const w of node.fspec.widgets) {
        if (!w.randomizes || !node.fwidgets[w.name]) continue;
        const mode = seedMode(node, w);
        const target = node.fspec.widgets.find((t) => t.name === w.randomizes);
        const widget = node.fwidgets[target.name];
        const min = target.min ?? 0;
        const max = target.max ?? 2 ** 31 - 1;
        if (!after && mode === SEED_RANDOM) {
          widget.value = min + Math.floor(Math.random() * (max - min + 1));
        } else if (after && (mode === "+1" || mode === "-1")) {
          const next = Number(widget.value) + (mode === "+1" ? 1 : -1);
          widget.value = next > max ? min : next < min ? max : next;
        } else {
          continue;
        }
        setDirty(true);
      }
    }
  }

  // --- File des lancements ------------------------------------------------------------------
  // Chaque clic sur « Lancer » envoie l'état du graphe à cet instant (prompt, graine,
  // réglages figés) ; le serveur exécute les lancements l'un après l'autre.

  const runTabs = new Map();  // lancement envoyé depuis cette page → onglet
  const watched = new Set();  // lancements de cette page pas encore finis
  let shownRun = null;  // lancement dont l'état s'affiche sur les nœuds
  let lastQueue = { running: [], queued: [] };
  let pollTimer = null;
  let submitChain = Promise.resolve();

  function runCount() {
    const input = $("#run-count");
    const n = Math.round(Number(input.value));
    const count = Number.isFinite(n) ? Math.min(100, Math.max(1, n)) : 1;
    input.value = count;
    return count;
  }

  /** Met en file `count` lancements, chacun avec l'état du graphe à son tour. */
  function run() {
    const count = runCount();
    const tabId = tabs[activeTab].id;
    const label = currentName || "sans titre";
    const workflows = [];
    for (let i = 0; i < count; i++) {
      controlSeeds(false);
      workflows.push({ ...toWorkflow(), label });
      controlSeeds(true);
    }
    canvas.setDirty(true, true);
    // Les envois restent dans l'ordre des clics.
    submitChain = submitChain.then(() => submit(workflows, tabId));
    return submitChain;
  }

  async function submit(workflows, tabId) {
    let sent = 0;
    for (const wf of workflows) {
      try {
        const view = await api("/runs", { method: "POST", body: JSON.stringify(wf) });
        runTabs.set(view.id, tabId);
        watched.add(view.id);
        sent += 1;
      } catch (e) {
        if (e.node && tabs[activeTab] && tabs[activeTab].id === tabId) {
          const node = graph.getNodeById(Number(e.node));
          if (node) {
            clearStatuses();
            const error = e.message.replace(`${node.fspec.title} : `, "");
            node.fstatus = { state: "failed", error, progress: 0 };
            canvas.centerOnNode(node);
          }
        }
        toast(e.message, true);
        $("#run-status").textContent = `non lancé : ${e.message}`;
        canvas.setDirty(true, true);
        break;  // les suivants échoueraient de même
      }
    }
    if (!sent) return;
    if (sent > 1) toast(`${sent} lancements mis en file`);
    if (lastWorkers.length && !lastWorkers.some((w) => w.alive && w.enabled)) {
      toast("Aucune machine active : la génération attend qu'une machine soit activée", true);
    }
    await pollQueue();
  }

  async function cancelRun(id) {
    try {
      const view = await api(`/runs/${id}/cancel`, { method: "POST" });
      if (id === shownRun) applyRun(view);
    } catch (e) {
      toast(`Arrêt impossible : ${e.message}`, true);
    }
    pollQueue();
  }

  /** « Arrêter » : le lancement en cours (la file continue avec le suivant). */
  async function stopRun() {
    const current = lastQueue.running[0];
    if (!current) return;
    const stop = $("#btn-stop");
    stop.disabled = true;
    stop.textContent = "Arrêt…";
    await cancelRun(current.id);
  }

  async function clearQueue() {
    try {
      const { cancelled } = await api("/runs/clear", { method: "POST" });
      toast(cancelled ? `${cancelled} lancement(s) retiré(s) de la file` : "File déjà vide");
    } catch (e) {
      toast(`File non vidée : ${e.message}`, true);
    }
    pollQueue();
  }

  /** Suivi : la file, puis l'état du lancement affiché. Rapide tant qu'il y a du travail. */
  async function pollQueue() {
    clearTimeout(pollTimer);
    let busy = false;
    try {
      const queue = await api("/runs");
      lastQueue = queue;
      busy = queue.running.length + queue.queued.length > 0;
      const current = queue.running[0];
      if (current && current.id !== shownRun && runTabs.has(current.id)) {
        // Un lancement de cette page démarre : ses nœuds remplacent les précédents.
        shownRun = current.id;
        if (tabs[activeTab] && tabs[activeTab].id === runTabs.get(current.id)) clearStatuses();
      } else if (current && !shownRun) {
        shownRun = current.id;  // lancé ailleurs (autre page, script) : suivi quand même
      }
      if (shownRun) applyRun(await api(`/runs/${shownRun}`));
      const live = new Set([...queue.running, ...queue.queued].map((r) => r.id));
      for (const id of [...watched]) {
        if (live.has(id)) continue;
        watched.delete(id);
        refreshGallery();
        const view = await api(`/runs/${id}`).catch(() => null);
        const state = view ? view.state : "done";
        if (state === "failed") {
          toast(`${runName(view)} : la génération a échoué`, true);
        } else if (!live.size) {  // dernier lancement de la file
          toast(state === "cancelled" ? "Génération arrêtée" : "Génération terminée");
        }
      }
      renderQueue(queue);
    } catch (e) {
      $("#queue").textContent = `file indisponible : ${e.message}`;
    }
    pollTimer = setTimeout(pollQueue, busy || watched.size ? 500 : 2500);
  }

  function runName(r) {
    return r.label || "sans titre";
  }

  /** Liste de la file dans le panneau, compteur dans la barre d'outils. */
  function renderQueue(queue) {
    const running = queue.running.length;
    const waiting = queue.queued.length;
    const badge = $("#queue-badge");
    badge.hidden = !running && !waiting;
    badge.textContent = waiting ? `${running} en cours · ${waiting} en file` : `${running} en cours`;
    const stop = $("#btn-stop");
    stop.hidden = !running;
    if (!running || stop.textContent !== "Arrêt…" || stop.dataset.run !== queue.running[0].id) {
      stop.disabled = false;
      stop.textContent = "■ Arrêter";
    }
    stop.dataset.run = running ? queue.running[0].id : "";
    $("#btn-clear-queue").hidden = !waiting;

    const list = $("#queue");
    // Reconstruite seulement si elle change : un bouton × reste cliquable.
    const signature = JSON.stringify([...queue.running, ...queue.queued]
      .map((r) => [r.id, r.state, r.position, r.done, r.total, r.label]));
    if (list.dataset.signature === signature) return;
    list.dataset.signature = signature;
    list.innerHTML = "";
    if (!running && !waiting) {
      list.innerHTML = '<li class="muted">file vide</li>';
      return;
    }
    for (const r of [...queue.running, ...queue.queued]) {
      const li = document.createElement("li");
      li.className = r.position == null ? "running" : "waiting";
      const name = document.createElement("span");
      name.className = "q-name";
      name.textContent = runName(r);
      name.title = `${runName(r)} — lancement ${r.id}`;
      const info = document.createElement("span");
      info.className = "q-info";
      info.textContent = r.position == null
        ? `${STATE_LABELS[r.state] || r.state} · ${r.done}/${r.total}`
        : `#${r.position + 1} · ${r.total} image(s)`;
      const cancel = document.createElement("button");
      cancel.className = "q-cancel";
      cancel.textContent = "×";
      cancel.title = r.position == null ? "Arrêter ce lancement" : "Retirer de la file";
      cancel.setAttribute("aria-label", `${cancel.title} : ${runName(r)}`);
      cancel.onclick = () => cancelRun(r.id);
      li.append(name, info, cancel);
      list.appendChild(li);
    }
  }

  function applyRun(view) {
    // L'état ne s'affiche que sur l'onglet du workflow lancé.
    const onTab = tabs[activeTab] && tabs[activeTab].id === runTabs.get(view.id);
    const nodes = onTab ? view.nodes : {};
    for (const [id, st] of Object.entries(nodes)) {
      const node = graph.getNodeById(Number(id));
      if (!node) continue;
      node.fstatus = st;
      node.fmodels = st.models || [];
      // Images du nœud terminal, ou aperçu d'une étape intermédiaire (détourage d'un
      // lot avant sa génération), non enregistrée.
      if (node.fspec.terminal || (st.images && st.images.length)) {
        const known = new Set(node.fimages.map((img) => img.dataset.url));
        for (const url of st.images) {
          if (known.has(url)) continue;
          const img = new Image();
          img.dataset.url = url;
          img.onload = () => canvas.setDirty(true, true);
          img.src = url;
          node.fimages.push(img);
        }
      }
    }
    const pct = view.total ? Math.round((view.done / view.total) * 100) : 0;
    const files = Object.values(view.nodes).flatMap((st) => st.files || []);
    const status = $("#run-status");
    status.dataset.state = view.state;
    status.classList.remove("muted");
    status.innerHTML = "";
    const head = document.createElement("div");
    head.textContent = `${runName(view)} — ${STATE_LABELS[view.state]} — ` +
      `${view.done}/${view.total} image(s)`;
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.innerHTML = `<div style="width:${pct}%"></div>`;
    status.append(head, bar);
    if (view.error) {
      const err = document.createElement("div");
      err.className = "files";
      err.textContent = view.error;
      status.appendChild(err);
    }
    if (files.length) {
      const list = document.createElement("div");
      list.className = "files";
      list.textContent = `Enregistrée(s) dans outputs/ : ${files.join(", ")}`;
      status.appendChild(list);
    }
    canvas.setDirty(true, true);
  }

  // --- Images récentes ---------------------------------------------------------------------

  async function refreshGallery() {
    try {
      const items = await api("/outputs?limit=12");
      const gallery = $("#gallery");
      if (!items.length) return;
      gallery.className = "";
      gallery.innerHTML = "";
      for (const item of items) {
        const link = document.createElement("a");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener";
        link.title = `outputs/${item.path} — glisser sur le canevas pour la retoucher`;
        link.draggable = true;
        link.addEventListener("dragstart", (e) => {
          e.dataTransfer.setData("application/x-fresque-output", item.path);
        });
        link.addEventListener("click", (e) => { e.preventDefault(); openGallery(item.path); });
        const img = document.createElement("img");
        img.loading = "lazy";
        img.alt = item.path;
        img.src = item.url;
        link.appendChild(img);
        gallery.appendChild(link);
      }
    } catch (_) { /* galerie facultative */ }
  }

  // --- Galerie : toutes les images, paramètres, réutilisation -----------------------------

  const gallery = { items: [], total: 0, query: "", selected: null, timer: null };

  function findNode(type) {
    return graph._nodes.find((n) => n.fspec && n.fspec.type === type);
  }

  function setWidget(node, name, value) {
    if (node && node.fwidgets[name] && value !== undefined && value !== null) {
      node.fwidgets[name].value = value;
    }
  }

  async function loadGalleryPage(reset) {
    if (reset) gallery.items = [];
    const params = new URLSearchParams({ limit: 48, offset: gallery.items.length, q: gallery.query });
    const res = await fetch(`${API}/outputs?${params}`);
    const page = await res.json();
    gallery.total = Number(res.headers.get("X-Total-Count") || page.length);
    gallery.items.push(...page);
    renderGallery();
  }

  function renderGallery() {
    const grid = $("#gallery-grid");
    grid.innerHTML = "";
    for (const item of gallery.items) {
      const btn = document.createElement("button");
      btn.title = (item.params && item.params.prompt) || item.path;
      btn.classList.toggle("selected", gallery.selected === item.path);
      const img = document.createElement("img");
      img.loading = "lazy";
      img.alt = btn.title;
      img.src = item.url;
      btn.appendChild(img);
      btn.onclick = () => selectGalleryItem(item);
      grid.appendChild(btn);
    }
    $("#gallery-count").textContent = `${gallery.total} image(s)`;
    $("#gallery-more").hidden = gallery.items.length >= gallery.total;
  }

  function selectGalleryItem(item) {
    gallery.selected = item.path;
    renderGallery();
    const p = item.params || {};
    const detail = $("#gallery-detail");
    detail.innerHTML = "";
    const img = document.createElement("img");
    img.src = item.url;
    img.alt = p.prompt || item.path;
    detail.appendChild(img);
    const dl = document.createElement("dl");
    const rows = [
      ["Prompt", p.prompt], ["Prompt enrichi", p.enhanced_prompt], ["Modèle", p.model],
      ["Encodeur", p.text_encoder || (p.text_encoder_file
        ? `automatique (${p.text_encoder_file})` : null)],
      ["Graine", p.seed],
      ["Taille", p.width && `${p.width} × ${p.height}`], ["Étapes", p.steps],
      ["Guidage", p.guidance], ["Références", p.images && p.images.length ? p.images.length : null],
      ["LoRA", p.loras && p.loras.length
        ? p.loras.map((l) => `${l.name} ×${l.strength}`).join(", ") : null],
      ["Fichier", `outputs/${item.path}`],
    ];
    for (const [label, value] of rows) {
      if (value === undefined || value === null || value === "") continue;
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = value;
      if (label.startsWith("Prompt")) dd.className = "prompt";
      dl.append(dt, dd);
    }
    detail.appendChild(dl);
    if (!item.params) {
      const note = document.createElement("p");
      note.className = "muted";
      note.textContent = "Paramètres non enregistrés dans cette image.";
      detail.appendChild(note);
    }
    const actions = document.createElement("div");
    actions.className = "actions";
    const action = (label, fn, primary) => {
      const b = document.createElement("button");
      b.textContent = label;
      if (primary) b.className = "primary";
      b.onclick = fn;
      actions.appendChild(b);
    };
    if (item.params) action("Réutiliser les paramètres", () => reuseParams(p), true);
    action("Retoucher", () => retouch(item));
    action("Ouvrir", () => window.open(item.url, "_blank", "noopener"));
    if (p.prompt) {
      action("Copier le prompt", async () => {
        try {
          await navigator.clipboard.writeText(p.prompt);
          toast("Prompt copié");
        } catch (_) {
          toast("Copie impossible dans ce navigateur", true);
        }
      });
    }
    if (p.enhanced_prompt) {
      action("Copier le prompt enrichi", async () => {
        try {
          await navigator.clipboard.writeText(p.enhanced_prompt);
          toast("Prompt enrichi copié");
        } catch (_) {
          toast("Copie impossible dans ce navigateur", true);
        }
      });
    }
    detail.appendChild(actions);
  }

  /** Remplit le graphe avec les paramètres d'une image produite. */
  async function reuseParams(p) {
    if (!findNode("Denoise") || !findNode("EncodePrompt")) defaultGraph();
    const model = findNode("LoadModel");
    setWidget(model, "modele", p.model);
    // Images d'avant le choix de l'encodeur : automatique, comme alors.
    setWidget(model, "encodeur", p.text_encoder || "automatique");
    syncChoices(model, false);
    setWidget(findNode("EncodePrompt"), "prompt", p.prompt);
    // Prompt d'origine, enrichi de nouveau (glouton : même réécriture qu'alors).
    setWidget(findNode("EncodePrompt"), "enrichir", !!p.enhance_prompt);
    const denoise = findNode("Denoise");
    setWidget(denoise, "largeur", p.width);
    setWidget(denoise, "hauteur", p.height);
    setWidget(denoise, "etapes", p.steps);
    setWidget(denoise, "guidage", p.guidance);
    setWidget(denoise, "graine", p.seed);
    setWidget(denoise, "graine_mode", "fixe");  // pour refaire la même image
    setWidget(denoise, "images", 1);
    setLoras(p.loras || []);
    const refs = p.images || [];
    if (refs.length) {
      setWidget(denoise, "taille_reference", false);  // la taille enregistrée fait foi
      refs.forEach((id, i) => {
        const slot = `reference_${i + 1}`;
        const input = denoise.inputs.find((x) => x.name === slot);
        if (!input || input.link != null) return;
        const node = addImageNode({ id }, [denoise.pos[0] - 320, denoise.pos[1] + i * 320]);
        node.connect(0, denoise, slot);
      });
    }
    setDirty(true);
    closeGallery();
    canvas.setDirty(true, true);
    toast("Paramètres repris (graine fixe) : ▶ Lancer pour refaire l'image");
  }

  /** Remplace la chaîne de LoRA entre « Modèle » et « Encodage du prompt ». */
  function setLoras(loras) {
    const model = findNode("LoadModel");
    const encode = findNode("EncodePrompt");
    if (!model || !encode) return;
    const types = ["LoRA", "LoRAFlux3"];
    for (const n of graph._nodes.filter((x) => x.fspec && types.includes(x.fspec.type))) {
      graph.remove(n);
    }
    // LoRA FLUX 3 : listés par le nœud « LoRA (FLUX 3) » ; les autres, par « LoRA (FLUX.2) ».
    const flux3 = schema.nodes.find((n) => n.type === "LoRAFlux3");
    const flux3Names = flux3 ? flux3.widgets.find((w) => w.name === "lora").options : [];
    let previous = model;
    loras.forEach((l, i) => {
      const spec = schema.nodes.find((n) => n.type
        === (flux3Names.includes(l.name) ? "LoRAFlux3" : "LoRA"));
      const node = LiteGraph.createNode(`${spec.category}/${spec.type}`);
      node.pos = [model.pos[0], model.pos[1] - 110 * (loras.length - i)];
      graph.add(node);
      const w = node.fwidgets.lora;
      if (w.options && w.options.values && !w.options.values.includes(l.name)) {
        w.options.values.push(l.name);  // LoRA absent ici : affiché quand même
      }
      setWidget(node, "lora", l.name);
      setWidget(node, "force", l.strength);
      previous.connect(0, node, "modele");
      previous = node;
    });
    previous.connect(0, encode, "modele");
  }

  /** Ajoute l'image comme référence, reliée à la première entrée libre du Débruitage. */
  async function retouch(item) {
    try {
      const info = await uploadFromOutput(item.path);
      const denoise = findNode("Denoise");
      const pos = denoise ? [denoise.pos[0] - 320, denoise.pos[1] + 240] : [0, 0];
      const node = addImageNode(info, pos);
      const free = denoise && denoise.inputs.find((x) => String(x.type).split(",").includes("REFERENCE") && x.link == null);
      if (free) node.connect(0, denoise, free.name);
      closeGallery();
      toast(free ? "Image ajoutée comme référence : décrire la modification dans le prompt"
        : "Image ajoutée : la relier à une entrée « référence »");
    } catch (e) {
      toast(`Impossible : ${e.message}`, true);
    }
  }

  function openGallery(selectPath) {
    $("#gallery-modal").hidden = false;
    $("#gallery-search").focus();
    loadGalleryPage(true).then(() => {
      const item = selectPath && gallery.items.find((i) => i.path === selectPath);
      if (item) selectGalleryItem(item);
    });
  }

  function closeGallery() {
    $("#gallery-modal").hidden = true;
  }

  // --- Workers ----------------------------------------------------------------------------

  // --- Machines : état, charge en direct, activation ----------------------------------------

  let lastWorkers = [];
  const machineEls = new Map();

  /** Workers regroupés par machine (voies d'une même machine ensemble). */
  function machinesOf(workers) {
    const groups = new Map();
    for (const w of workers) {
      const key = w.host || w.name.split(".")[0];
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(w);
    }
    return [...groups.entries()].map(([key, list]) => {
      list.sort((a, b) => a.name.length - b.name.length || a.name.localeCompare(b.name));
      const main = list.find((w) => w.metrics) || list[0];
      return { key, list, main, name: list[0].name, enabled: list.some((w) => w.enabled) };
    });
  }

  function workerState(w) {
    if (!w.alive) return "down";
    if (!w.enabled) return "off";
    if (w.paused) return "paused";
    return w.busy_with ? "busy" : "idle";
  }

  const STATE_TEXT = { down: "injoignable", off: "désactivé", paused: "en pause",
    busy: "occupé", idle: "disponible" };

  function gb(mib) {
    return (mib / 1024).toFixed(1).replace(".", ",");
  }

  function machineElement(key) {
    if (machineEls.has(key)) return machineEls.get(key);
    const li = document.createElement("li");
    li.className = "machine";
    li.innerHTML = `
      <div class="machine-head">
        <span class="dot"></span><span class="machine-name"></span>
        <label class="switch" title="Activer ou désactiver cette machine">
          <input type="checkbox"><span class="slider"></span></label>
      </div>
      <div class="machine-info"></div>
      <div class="gauges"></div>
      <canvas class="spark" height="34"></canvas>
      <details class="memory" hidden>
        <summary>Détail de la mémoire</summary>
        <table></table>
      </details>
      <div class="mem-warning" hidden></div>
      <div class="worker-lines"></div>`;
    li.querySelector("input").addEventListener("change", (e) => toggleMachine(key, e.target));
    machineEls.set(key, li);
    return li;
  }

  async function toggleMachine(key, input) {
    const m = machinesOf(lastWorkers).find((x) => x.key === key);
    if (!m) return;
    input.disabled = true;
    try {
      for (const w of m.list) {
        await api(`/workers/${encodeURIComponent(w.name)}/enabled`,
          { method: "PUT", body: JSON.stringify({ enabled: input.checked }) });
      }
      toast(input.checked ? `${m.name} activée` : `${m.name} désactivée : plus aucune nouvelle tâche`);
    } catch (e) {
      toast(`Impossible : ${e.message}`, true);
    } finally {
      input.disabled = false;
      refreshWorkers();
    }
  }

  function gauge(label, pct, text, cls) {
    const v = pct == null ? 0 : Math.max(0, Math.min(100, pct));
    const level = v >= 90 ? "high" : v >= 70 ? "mid" : "";
    return `<div class="gauge ${cls}"><span class="g-label">${label}</span>
      <span class="g-bar"><span class="g-fill ${level}" style="width:${v}%"></span></span>
      <span class="g-value">${text}</span></div>`;
  }

  function renderGauges(el, m) {
    if (!m) {
      el.innerHTML = '<div class="muted small">charge non disponible</div>';
      return;
    }
    let html = gauge("CPU", m.cpu, `${Math.round(m.cpu)} %`, "cpu")
      + gauge("RAM", 100 * m.ram_used_mib / m.ram_total_mib,
        `${gb(m.ram_used_mib)} / ${gb(m.ram_total_mib)} Go`, "ram");
    if (m.gpu != null) {
      html += gauge("GPU", m.gpu, `${Math.round(m.gpu)} %${m.gpu_temp != null ? ` · ${Math.round(m.gpu_temp)} °C` : ""}`, "gpu");
    }
    if (m.vram_total_mib) {
      html += gauge("VRAM", 100 * m.vram_used_mib / m.vram_total_mib,
        `${gb(m.vram_used_mib)} / ${gb(m.vram_total_mib)} Go`, "vram");
    }
    el.innerHTML = html;
  }

  const COMPONENT_NAMES = {
    text_encoder: "Encodeur de texte", transformer: "Transformer (débruitage)",
    vae: "VAE (décodage)", prompts: "Prompts encodés", "intermédiaires": "Résultats intermédiaires",
  };
  const STRATEGY_TEXT = {
    gpu: "modèles gardés sur le GPU", offload: "modèles chargés sur le GPU à la demande",
    sequential: "chargement par blocs (VRAM insuffisante, lent)", cpu: "calcul sur le processeur",
  };

  function size(mib) {
    if (!mib) return "—";
    return mib >= 1024 ? `${(mib / 1024).toFixed(1).replace(".", ",")} Go` : `${Math.round(mib)} Mo`;
  }

  /** Ce qui occupe la VRAM et la RAM : composants du modèle, LoRA, caches, puis le reste
   *  (réserve de PyTorch, calcul en cours, autres applications). */
  function renderMemory(el, m) {
    const mem = m && m.memory;
    el.hidden = !mem;
    const warn = el.nextElementSibling;
    warn.hidden = !(mem && mem.warning);
    if (mem && mem.warning) warn.textContent = `⚠ ${mem.warning}`;
    if (!mem) return;
    const rows = [];
    const row = (label, detail, vram, ram, cls = "") => rows.push(
      `<tr class="${cls}"><td>${escapeHtml(label)}${detail ? ` <span class="muted">${escapeHtml(detail)}</span>` : ""}</td>`
      + `<td>${size(vram)}</td><td>${size(ram)}</td></tr>`);
    let vram = 0, ram = 0;
    for (const it of mem.items) {
      const label = it.kind === "lora" ? `LoRA ${it.name}` : COMPONENT_NAMES[it.name] || it.name;
      row(label, it.detail, it.vram_mib, it.ram_mib);
      vram += it.vram_mib;
      ram += it.ram_mib;
    }
    if (mem.torch_allocated_mib != null) {
      row("Calcul en cours", "images, activations", Math.max(0, mem.torch_allocated_mib - vram), 0);
      row("Réserve de PyTorch", "libérée au besoin",
        Math.max(0, mem.torch_reserved_mib - mem.torch_allocated_mib), 0);
    }
    const ours = { vram: mem.torch_reserved_mib ?? vram, ram: mem.process_ram_mib ?? ram };
    if (mem.process_ram_mib != null) row("Python et bibliothèques", "", 0, Math.max(0, mem.process_ram_mib - ram));
    row("Total Fresque", "", ours.vram, ours.ram, "total");
    if (m.vram_used_mib != null || m.ram_used_mib != null) {
      row("Autres", "contexte CUDA, autres applications, système",
        m.vram_used_mib != null ? Math.max(0, m.vram_used_mib - ours.vram) : 0,
        Math.max(0, m.ram_used_mib - ours.ram), "other");
    }
    const strategy = STRATEGY_TEXT[mem.strategy] || mem.strategy || "";
    el.querySelector("summary").textContent = `Détail de la mémoire${strategy ? ` · ${strategy}` : ""}`;
    el.querySelector("table").innerHTML =
      `<thead><tr><th></th><th>VRAM</th><th>RAM</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  const SPARK = [["cpu", 0, "#5cc98a"], ["gpu", 2, "#6aa9ff"], ["vram", 3, "#b39ddb"]];

  function drawSpark(cv, history) {
    const w = cv.clientWidth;
    if (!w) return;
    if (cv.width !== w) cv.width = w;
    const h = cv.height;
    const c = cv.getContext("2d");
    c.clearRect(0, 0, w, h);
    c.fillStyle = "rgba(255,255,255,.03)";
    c.fillRect(0, 0, w, h);
    const n = 80;
    for (const [, idx, color] of SPARK) {
      c.strokeStyle = color;
      c.lineWidth = 1.5;
      c.beginPath();
      let started = false;
      history.forEach((row, i) => {
        const v = row[idx];
        if (v == null) return;
        const x = w - (history.length - 1 - i) * (w / (n - 1));
        const y = h - 2 - (v / 100) * (h - 4);
        if (started) c.lineTo(x, y); else { c.moveTo(x, y); started = true; }
      });
      c.stroke();
    }
  }

  /** Les listes de modèles et de LoRA viennent des machines connectées. L'éditeur s'ouvre
   *  souvent avant que la machine locale ait fini de charger son modèle : quand l'ensemble
   *  change, le schéma est relu et les listes des nœuds sont mises à jour. */
  let optionsKey = null;
  async function syncOptions(workers) {
    const key = JSON.stringify([...new Set(workers.flatMap((w) => [...(w.models || []),
      ...(w.loras || []).map((l) => `lora:${l}`)]))].sort());
    if (key === optionsKey) return;
    optionsKey = key;
    try {
      applySchema(await api("/nodes"));
    } catch (_) {
      optionsKey = null;
    }
  }

  /** Bouton ⟳ : chaque machine relit ses dossiers de modèles et de LoRA (fichiers
   *  ajoutés ou retirés depuis), puis les listes des nœuds sont mises à jour. */
  async function rescanNodes() {
    const btn = $("#btn-rescan");
    btn.disabled = true;
    const label = btn.textContent;
    btn.textContent = "Relecture…";  // quelques secondes : chaque machine répond à son rythme
    try {
      const fresh = await api("/nodes/rescan", { method: "POST" });
      applySchema(fresh);
      const count = (type, name) => {
        const spec = fresh.nodes.find((s) => s.type === type);
        const w = spec && spec.widgets.find((x) => x.name === name);
        return w ? w.options.filter(Boolean).length : 0;
      };
      const loras = count("LoRA", "lora") + count("LoRAFlux3", "lora");
      let msg = `Listes à jour : ${count("LoadModel", "modele")} modèle(s), `
        + `${loras} LoRA`;
      if (fresh.late && fresh.late.length) msg += ` (sans réponse : ${fresh.late.join(", ")})`;
      toast(msg, Boolean(fresh.late && fresh.late.length));
    } catch (err) {
      toast(`Rechargement impossible : ${err.message}`, true);
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  }

  function applySchema(fresh) {
    schema.choices = fresh.choices || {};
    for (const spec of fresh.nodes) {
      const old = schema.nodes.find((s) => s.type === spec.type);
      if (!old) continue;
      for (const w of spec.widgets) {
        const ow = old.widgets.find((x) => x.name === w.name);
        if (!ow || w.kind !== "combo" || w.upload) continue;
        ow.options.splice(0, ow.options.length, ...w.options);
        ow.default = w.default;
      }
    }
    for (const node of graph._nodes) {
      if (!node.fspec) continue;
      for (const w of node.fspec.widgets) {
        const widget = node.fwidgets[w.name];
        if (w.kind !== "combo" || w.upload || !widget || w.options_by) continue;
        widget.options.values = w.options;
        if (!widget.value && w.default) widget.value = w.default;  // ex. LoRA pas encore choisi
      }
      syncChoices(node, false);
      node.size[0] = Math.max(node.size[0], contentWidth(node));
    }
    canvas.setDirty(true, true);
  }

  async function refreshWorkers() {
    let workers;
    try {
      workers = await api("/workers");
    } catch (_) {
      return; /* application momentanément injoignable : on réessaie */
    }
    lastWorkers = workers;
    syncOptions(workers);
    const list = $("#workers");
    if (!workers.length) {
      machineEls.clear();
      list.innerHTML = '<li class="muted">aucune machine connectée</li>';
      return;
    }
    const machines = machinesOf(workers);
    const keys = new Set(machines.map((m) => m.key));
    for (const [key, el] of machineEls) if (!keys.has(key)) { el.remove(); machineEls.delete(key); }
    const empty = list.querySelector(".muted");
    if (empty) empty.remove();
    for (const m of machines) {
      const li = machineElement(m.key);
      if (li.parentNode !== list) list.appendChild(li);
      const states = m.list.map(workerState);
      const state = ["busy", "idle", "paused", "off", "down"].find((s) => states.includes(s));
      li.classList.toggle("disabled", !m.enabled);
      li.querySelector(".dot").className = `dot ${state}`;
      li.querySelector(".machine-name").textContent = m.name;
      li.title = [m.key, ...m.list.map((w) => w.plan)].filter(Boolean).join("\n");
      const input = li.querySelector("input");
      if (!input.disabled) input.checked = m.enabled;
      renderGauges(li.querySelector(".gauges"), m.main.alive ? m.main.metrics : null);
      drawSpark(li.querySelector(".spark"), m.main.history || []);
      renderMemory(li.querySelector(".memory"), m.main.alive ? m.main.metrics : null);
      li.querySelector(".worker-lines").innerHTML = m.list.map((w) => {
        const st = workerState(w);
        const text = st === "paused" ? (w.pause_reason || "en pause") : STATE_TEXT[st];
        return `<div class="worker-detail"><span class="dot ${st}"></span>${escapeHtml(w.name)} · `
          + `${escapeHtml(text)} · ${w.roles.join(", ")} · ${w.completed} tâche(s)</div>`;
      }).join("");
    }
    refreshMachineInfo();
  }

  /** Carte graphique, état (libre / génère / entraîne) et modèles d'entraînement de
   *  chaque machine (/v1/machines) ; copie des modèles manquants depuis cette machine. */
  let machineInfoBusy = false;
  async function refreshMachineInfo() {
    if (machineInfoBusy) return;
    machineInfoBusy = true;
    let machines = [];
    try { machines = await api("/machines"); } catch (_) { return; } finally { machineInfoBusy = false; }
    for (const m of machines) {
      const li = machineEls.get(m.host);
      if (!li) continue;
      const box = li.querySelector(".machine-info");
      const state = m.training ? `entraîne ${m.training.project}` : m.state;
      let html = `<div class="m-line"><span class="m-gpu">${escapeHtml(m.gpu || "GPU inconnu")}</span>`
        + `<span class="m-state ${m.training || m.state === "entraîne" ? "train" : m.state === "génère" ? "busy" : ""}">`
        + `${escapeHtml(state)}</span></div>`;
      const req = m.requirements;
      const copy = m.copy;
      if (copy && copy.state === "copie") {
        html += `<div class="m-note">Copie des modèles : ${gb(copy.done / 2 ** 20)} / ${gb(copy.total / 2 ** 20)} Go`
          + `${copy.file ? ` (${escapeHtml(copy.file.split("/").pop())})` : ""}</div>`;
      } else if (req && !req.ready) {
        const missing = (req.items || []).filter((i) => !i.present).map((i) => i.label);
        html += `<div class="m-note warn">Entraînement de LoRA impossible ici : il manque `
          + `${escapeHtml(missing.join(", ") || req.error || "des modèles")}.`
          + (m.local ? "" : ` <button type="button" class="m-copy" data-host="${escapeHtml(m.host)}">Copier depuis cette machine</button>`)
          + `</div>`;
        if (copy && copy.state === "échec") html += `<div class="m-note warn">Copie échouée : ${escapeHtml(copy.error || "")}</div>`;
      } else if (!m.local && !m.agent) {
        html += '<div class="m-note">Pilotage à distance indisponible (Fresque à mettre à jour sur cette machine)</div>';
      }
      if (box.innerHTML !== html) box.innerHTML = html;
    }
  }

  document.addEventListener("click", async (e) => {
    const btn = e.target.closest && e.target.closest(".m-copy");
    if (!btn) return;
    const host = btn.dataset.host;
    if (!window.confirm(`Copier sur ${host} les modèles d'entraînement qui lui manquent ? `
      + "Plusieurs gigaoctets passent par le réseau local.")) return;
    btn.disabled = true;
    try {
      const r = await api(`/machines/${encodeURIComponent(host)}/copy-models`, { method: "POST" });
      toast(`Copie vers ${host} : ${r.files.length} fichier(s)` + (r.absent_here.length ? ` (absents ici : ${r.absent_here.join(", ")})` : ""));
    } catch (err) {
      toast(`Copie impossible : ${err.message}`, true);
      btn.disabled = false;
    }
  });

  // --- Mise à jour depuis GitHub ------------------------------------------------------------

  let updateInfo = null;

  async function checkUpdate() {
    try {
      updateInfo = await api("/update");
    } catch (_) {
      return;
    }
    const btn = $("#btn-update");
    btn.hidden = !updateInfo.available;
    if (!updateInfo.available) return;
    btn.textContent = `⬆ Fresque ${updateInfo.latest}`;
    btn.title = `Nouvelle version ${updateInfo.latest} (installée : ${updateInfo.current})`;
  }

  async function installUpdate() {
    const u = updateInfo;
    if (!u || !u.available) return;
    if (!u.can_apply || !u.launcher) {
      toast(u.can_apply ? "Mise à jour automatique : lancer Fresque avec Fresque.bat "
        + "(ou « fresque update --apply »). Ouverture de la page de la version…"
        : u.reason, true);
      if (u.url) window.open(u.url, "_blank", "noopener");
      return;
    }
    const notes = (u.notes || "").split("\n").filter((l) => l.trim()).slice(0, 12).join("\n");
    if (!window.confirm(`Installer Fresque ${u.latest} (installée : ${u.current}) ?\n\n`
      + "Fresque s'arrête, installe la mise à jour puis redémarre tout seul. Les "
      + "générations en cours sont interrompues.\n\n" + notes)) return;
    try {
      await api("/update", { method: "POST" });
    } catch (e) {
      toast(`Mise à jour impossible : ${e.message}`, true);
      return;
    }
    $("#btn-update").disabled = true;
    $("#btn-update").textContent = "Mise à jour en cours…";
    toast(`Installation de Fresque ${u.latest}… la page se rechargera toute seule`);
    // Attendre l'arrêt, puis le retour de l'application dans sa nouvelle version.
    const started = Date.now();
    const timer = setInterval(async () => {
      try {
        const st = await api("/update");
        if (st.current !== u.current) {
          clearInterval(timer);
          location.reload();
        }
      } catch (_) { /* application arrêtée pendant l'installation */ }
      if (Date.now() - started > 30 * 60 * 1000) {
        clearInterval(timer);
        toast("La mise à jour prend du temps : voir la fenêtre de Fresque", true);
      }
    }, 2000);
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;",
      '"': "&quot;", "'": "&#39;" })[ch]);
  }

  // --- Démarrage -------------------------------------------------------------------------

  function resize() {
    $("#btn-gallery").onclick = () => openGallery();
    $("#btn-rescan").onclick = rescanNodes;
    $("#gallery-close").onclick = closeGallery;
    $("#gallery-modal").addEventListener("click", (e) => { if (e.target.id === "gallery-modal") closeGallery(); });
    $("#gallery-more").onclick = () => loadGalleryPage(false);
    $("#gallery-search").addEventListener("input", (e) => {
      clearTimeout(gallery.timer);
      gallery.timer = setTimeout(() => { gallery.query = e.target.value; loadGalleryPage(true); }, 250);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("#gallery-modal").hidden) closeGallery();
    });
    const wrap = $("#canvas-wrap");
    canvas.resize(wrap.clientWidth, wrap.clientHeight);
  }

  async function start() {
    LiteGraph.dialog_close_on_mouse_leave = false;
    LiteGraph.search_hide_on_mouse_leave = false;
    LiteGraph.release_link_on_empty_shows_menu = true;
    // Fenêtre de saisie de LiteGraph : titre en français.
    const basePrompt = LGraphCanvas.prototype.prompt;
    LGraphCanvas.prototype.prompt = function (title, ...rest) {
      return basePrompt.call(this, title === "Value" ? "Valeur" : title, ...rest);
    };
    schema = await api("/nodes");
    registerNodes();

    graph = new LGraph();
    canvas = new LGraphCanvas("#graph", graph);
    canvas.allow_searchbox = true;
    // Lien relâché dans le vide : menu des nœuds compatibles (au lieu de « Add Node »).
    canvas.showConnectionMenu = showCompatibleMenu;
    canvas.show_info = false;
    canvas.render_canvas_border = false;
    canvas.onDrawForeground = syncTextareas;
    graph.onNodeAdded = () => setDirty(true);
    graph.onNodeRemoved = () => setDirty(true);
    graph.onConnectionChange = () => setDirty(true);
    canvas.onNodeMoved = () => setDirty(true);
    window.addEventListener("resize", resize);
    resize();

    restoreTabs();
    graph.start();
    setInterval(persistTabs, 3000);
    window.addEventListener("beforeunload", persistTabs);

    $("#btn-new").onclick = () => newTab();
    $("#btn-undo").onclick = undo;
    $("#btn-redo").onclick = redo;
    $("#btn-save").onclick = () => save(false);
    $("#btn-save-as").onclick = () => save(true);
    $("#btn-run").onclick = run;
    $("#btn-stop").onclick = stopRun;
    $("#btn-clear-queue").onclick = clearQueue;
    $("#open-select").onchange = (e) => { open(e.target.value); e.target.value = ""; };
    const wrap = $("#canvas-wrap");
    wrap.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
    wrap.addEventListener("drop", onDrop);
    document.addEventListener("paste", onPaste);
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        run();
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); save(false); }
      const typing = e.target.closest && e.target.closest("input, textarea, select");
      if (!typing && (e.ctrlKey || e.metaKey) && !e.altKey) {
        const key = e.key.toLowerCase();
        if (key === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
        if (key === "y" || (key === "z" && e.shiftKey)) { e.preventDefault(); redo(); }
      }
    });

    await refreshList();
    refreshGallery();
    refreshWorkers();
    setInterval(refreshWorkers, 1500);
    pollQueue();
    $("#btn-update").onclick = installUpdate;
    setTimeout(checkUpdate, 3000);
    setInterval(checkUpdate, 3600 * 1000);
  }

  start().catch((e) => toast(`Démarrage impossible : ${e.message}`, true));
})();
