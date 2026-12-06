/* Éditeur Fresque : nœuds construits à partir du schéma déclaré en Python
   (GET /v1/nodes), exécution via POST /v1/runs, suivi en direct par nœud. */
(() => {
  "use strict";

  const API = "/v1";
  const STORAGE_KEY = "fresque.brouillon";
  const STATE_COLORS = { queued: "#8a909c", running: "#6aa9ff", done: "#5cc98a", failed: "#ef6a6a" };
  const STATE_LABELS = { queued: "en file", running: "en cours", done: "terminé", failed: "échec" };
  const CATEGORY_COLORS = {
    "Modèles": ["#3d3550", "#2e2a38"],
    "Génération": ["#2f3f52", "#262e38"],
    "Sorties": ["#2f4a40", "#25332d"],
    "Entrées": ["#3a4a2f", "#2b3326"],
    "Analyse": ["#4a3a2f", "#332a25"],
  };

  const $ = (sel) => document.querySelector(sel);
  let schema = null;
  let graph, canvas;
  let currentName = null;
  let dirty = false;
  let currentRun = null;
  let pollTimer = null;
  let runTabId = null;
  // Images envoyées : liste partagée par toutes les listes « image » (mise à jour en direct).
  const uploadedImages = [];
  const previewCache = new Map();

  function isUploadNode(spec) {
    return spec.widgets.some((w) => w.upload);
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
        const colors = CATEGORY_COLORS[spec.category];
        if (colors) { this.color = colors[0]; this.bgcolor = colors[1]; }
        this.size = this.computeSize();
        // Largeur selon le contenu : libellé + valeur des widgets texte et listes.
        const textWidth = Math.max(0, ...spec.widgets
          .filter((w) => (w.kind === "text" && !w.multiline) || w.kind === "combo")
          .map((w) => (w.label.length + String(w.default).length) * 7 + 70));
        const minWidth = spec.terminal ? 300 : spec.widgets.some((w) => w.multiline) ? 360 : 240;
        this.size[0] = Math.min(440, Math.max(this.size[0], textWidth, minWidth));
        if (spec.terminal) this.size[1] = Math.max(this.size[1], 320);
        if (isUploadNode(spec)) this.size = [Math.max(this.size[0], 280), Math.max(this.size[1], 300)];
        if (spec.step === "analyze") this.size = [Math.max(this.size[0], 300), Math.max(this.size[1], 120)];
      }
      FresqueNode.title = spec.title;
      FresqueNode.desc = spec.description;
      FresqueNode.prototype.onDrawForeground = drawStatus;
      FresqueNode.prototype.onDrawBackground = drawImages;
      FresqueNode.prototype.onDblClick = openImage;
      FresqueNode.prototype.onRemoved = function () {
        for (const w of Object.values(this.fwidgets)) if (w.el) w.el.remove();
      };
      LiteGraph.registerNodeType(`${spec.category}/${spec.type}`, FresqueNode);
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
        const widget = node.addWidget("combo", w.name, w.default, changed, { values: w.options });
        widget.label = w.label;
        return widget;
      }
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

  /** Aperçu du débruitage en cours (image JPEG renouvelée à chaque étape). */
  function previewImageOf(node) {
    const url = node.fstatus && node.fstatus.state === "running" && node.fstatus.preview;
    if (!url) return null;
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
      const score = a.similarity.toFixed(2).replace(".", ",");
      text += ` · ressemblance ${score} ${a.same_person ? "✓ même personne" : "✗ différente"}`;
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
      const msg = node.fstatus && node.fstatus.error ? node.fstatus.error
        : "le résultat de l'analyse apparaîtra ici";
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
      wrapText(ctx, describeAnalysis(a), 8, y, node.size[0] - 16, 16);
      y += 18;
    }
  }

  function drawImages(ctx) {
    const upload = isUploadNode(this.fspec);
    if (this.fspec.step === "analyze") return drawAnalyses(this, ctx);
    if (!this.fspec.terminal && !upload) return;
    const top = (this.widgets ? this.widgets.length : 0) * (LiteGraph.NODE_WIDGET_HEIGHT + 4) + 16;
    const areaW = this.size[0] - 16;
    const areaH = this.size[1] - top - 8;
    if (areaH < 40) return;
    const preview = upload ? null : previewImageOf(this);
    const img = upload ? uploadImageOf(this)
      : preview && preview.complete && preview.naturalWidth ? preview
      : this.fimages[this.fimages.length - 1];
    if (!img || !img.complete || !img.naturalWidth) {
      ctx.fillStyle = "#8a909c";
      ctx.font = "12px system-ui, sans-serif";
      const msg = this.fstatus && this.fstatus.error ? this.fstatus.error
        : upload ? "glisser une image ici, ou « Envoyer une image… »" : "l'image apparaîtra ici";
      wrapText(ctx, msg, 8, top + 16, areaW, 16);
      return;
    }
    const scale = Math.min(areaW / img.naturalWidth, areaH / img.naturalHeight);
    const w = img.naturalWidth * scale;
    const h = img.naturalHeight * scale;
    ctx.drawImage(img, 8 + (areaW - w) / 2, top, w, h);
    if (img === preview) {
      ctx.fillStyle = "rgba(20,22,26,.85)";
      roundRect(ctx, 12, top + h - 22, 120, 18, 9);
      ctx.fill();
      ctx.fillStyle = "#e6e6e6";
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText("aperçu du débruitage", 20, top + h - 9);
    } else if (!upload && this.fimages.length > 1) {
      ctx.fillStyle = "rgba(20,22,26,.85)";
      roundRect(ctx, 12, top + 4, 64, 18, 9);
      ctx.fill();
      ctx.fillStyle = "#e6e6e6";
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`${this.fimages.length} images`, 18, top + 17);
    }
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
  }

  function openImage() {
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
    try {
      const output = e.dataTransfer.getData("application/x-fresque-output");
      const infos = output ? [await uploadFromOutput(output)]
        : await Promise.all([...e.dataTransfer.files]
          .filter((f) => f.type.startsWith("image/")).map(uploadFile));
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
    const model = add("LoadModel", 0, 0);
    const encode = add("EncodePrompt", 0, 120);
    const denoise = add("Denoise", 500, 0);
    const decode = add("DecodeVAE", 500, 290);
    const save = add("SaveImage", 800, 0);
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
      }
    }
  }

  function load(data, name) {
    restoring = true;
    try {
      graph.clear();
      graph.configure(data.graph || data);
      resyncWidgets();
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
    for (const node of graph._nodes) { node.fstatus = null; node.fimages = []; node.fpreview = null; }
  }

  /** Tire une nouvelle valeur pour les widgets dont la case « aléatoire » est cochée. */
  function randomizeSeeds() {
    for (const node of graph._nodes) {
      if (!node.fspec) continue;
      for (const w of node.fspec.widgets) {
        if (!w.randomizes || !node.fwidgets[w.name].value) continue;
        const target = node.fspec.widgets.find((t) => t.name === w.randomizes);
        const min = target.min ?? 0;
        const max = target.max ?? 2 ** 31 - 1;
        node.fwidgets[target.name].value = min + Math.floor(Math.random() * (max - min + 1));
        setDirty(true);
      }
    }
  }

  async function run() {
    const btn = $("#btn-run");
    btn.disabled = true;
    clearStatuses();
    randomizeSeeds();
    try {
      const view = await api("/runs", { method: "POST", body: JSON.stringify(toWorkflow()) });
      currentRun = view.id;
      runTabId = tabs[activeTab].id;
      applyRun(view);
      poll();
    } catch (e) {
      btn.disabled = false;
      if (e.node) {
        const node = graph.getNodeById(Number(e.node));
        if (node) {
          const error = e.message.replace(`${node.fspec.title} : `, "");
          node.fstatus = { state: "failed", error, progress: 0 };
          canvas.centerOnNode(node);
        }
      }
      toast(e.message, true);
      $("#run-status").textContent = `non lancé : ${e.message}`;
      canvas.setDirty(true, true);
    }
  }

  function poll() {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(async () => {
      try {
        const view = await api(`/runs/${currentRun}`);
        applyRun(view);
        if (view.state === "done" || view.state === "failed") {
          $("#btn-run").disabled = false;
          refreshGallery();
          toast(view.state === "done" ? "Génération terminée" : "La génération a échoué", view.state === "failed");
          return;
        }
      } catch (e) {
        toast(`Suivi interrompu : ${e.message}`, true);
        $("#btn-run").disabled = false;
        return;
      }
      poll();
    }, 400);
  }

  function applyRun(view) {
    let done = 0;
    let total = 0;
    // L'état ne s'affiche que sur l'onglet du workflow lancé.
    const nodes = tabs[activeTab] && tabs[activeTab].id === runTabId ? view.nodes : {};
    for (const [id, st] of Object.entries(nodes)) {
      const node = graph.getNodeById(Number(id));
      if (!node) continue;
      node.fstatus = st;
      if (node.fspec.terminal) {
        done += st.done;
        total += st.total;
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
    const pct = total ? Math.round((done / total) * 100) : 0;
    const files = Object.values(view.nodes).flatMap((st) => st.files || []);
    const status = $("#run-status");
    status.innerHTML =
      `<div>${STATE_LABELS[view.state]} — ${done}/${total} image(s)</div>` +
      `<div class="bar"><div style="width:${pct}%"></div></div>`;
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
      ["Prompt", p.prompt], ["Modèle", p.model], ["Graine", p.seed],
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
      if (label === "Prompt") dd.className = "prompt";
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
    detail.appendChild(actions);
  }

  /** Remplit le graphe avec les paramètres d'une image produite. */
  async function reuseParams(p) {
    if (!findNode("Denoise") || !findNode("EncodePrompt")) defaultGraph();
    setWidget(findNode("LoadModel"), "modele", p.model);
    setWidget(findNode("EncodePrompt"), "prompt", p.prompt);
    const denoise = findNode("Denoise");
    setWidget(denoise, "largeur", p.width);
    setWidget(denoise, "hauteur", p.height);
    setWidget(denoise, "etapes", p.steps);
    setWidget(denoise, "guidage", p.guidance);
    setWidget(denoise, "graine", p.seed);
    setWidget(denoise, "graine_aleatoire", false);  // pour refaire la même image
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
    for (const n of graph._nodes.filter((x) => x.fspec && x.fspec.type === "LoRA")) graph.remove(n);
    const spec = schema.nodes.find((n) => n.type === "LoRA");
    let previous = model;
    loras.forEach((l, i) => {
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
      const free = denoise && denoise.inputs.find((x) => x.type === "REFERENCE" && x.link == null);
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

  async function refreshWorkers() {
    try {
      const workers = await api("/workers");
      const list = $("#workers");
      list.innerHTML = "";
      if (!workers.length) {
        list.innerHTML = '<li class="muted">aucun worker connecté</li>';
        return;
      }
      for (const w of workers) {
        const state = !w.alive ? "down" : w.paused ? "paused" : w.busy_with ? "busy" : "idle";
        const text = { down: "injoignable", paused: w.pause_reason || "en pause",
          busy: "occupé", idle: "disponible" }[state];
        const li = document.createElement("li");
        li.title = w.plan;
        li.innerHTML = `<div><span class="dot ${state}"></span><span class="worker-name"></span></div>
          <div class="worker-detail"></div>`;
        li.querySelector(".worker-name").textContent = w.name;
        li.querySelector(".worker-detail").textContent =
          `${text} · ${w.roles.join(", ")} · ${w.completed} tâche(s)`;
        list.appendChild(li);
      }
    } catch (_) {
      /* application momentanément injoignable : on réessaie */
    }
  }

  // --- Démarrage -------------------------------------------------------------------------

  function resize() {
    $("#btn-gallery").onclick = () => openGallery();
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
    $("#open-select").onchange = (e) => { open(e.target.value); e.target.value = ""; };
    const wrap = $("#canvas-wrap");
    wrap.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
    wrap.addEventListener("drop", onDrop);
    document.addEventListener("paste", onPaste);
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); run(); }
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
    setInterval(refreshWorkers, 3000);
  }

  start().catch((e) => toast(`Démarrage impossible : ${e.message}`, true));
})();
