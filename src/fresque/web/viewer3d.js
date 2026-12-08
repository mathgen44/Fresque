/* Visualiseur de modèles 3D (GLB) de Fresque : WebGL2, sans dépendance.
 *
 * Fait pour les GLB produits par « Image vers 3D » (un maillage ; textures de
 * couleur, métal/rugosité, normales et occlusion), mais lit tout glTF binaire
 * simple : chaque primitive triangulée avec positions, normales et coordonnées de
 * texture, tangentes facultatives.
 *
 * Souris : glisser pour tourner, clic droit (ou Maj) + glisser pour déplacer, molette
 * pour zoomer, double-clic pour recadrer. Le modèle tourne seul jusqu'au premier geste.
 */
(() => {
  "use strict";

  const VERT = `#version 300 es
  in vec3 aPos; in vec3 aNormal; in vec2 aUv; in vec4 aTangent;
  uniform mat4 uProj, uView;
  out vec3 vPos; out vec3 vNormal; out vec2 vUv; out vec4 vTangent;
  void main() {
    vPos = aPos; vNormal = aNormal; vUv = aUv; vTangent = aTangent;
    gl_Position = uProj * uView * vec4(aPos, 1.0);
  }`;

  // Lumière d'atelier : ciel/sol, une lumière principale et un contre-jour, GGX.
  const FRAG = `#version 300 es
  precision highp float;
  in vec3 vPos; in vec3 vNormal; in vec2 vUv; in vec4 vTangent;
  uniform sampler2D uColor, uMetalRough, uNormalMap, uOcclusion;
  uniform vec4 uBaseColor; uniform vec2 uMR;  // facteurs du matériau
  uniform bool uTextured, uHasColor, uHasMR, uRelief, uHasNormalMap, uHasOcclusion;
  uniform vec3 uEye;
  out vec4 outColor;
  const float PI = 3.14159265;
  float ggx(float nh, float a) { float a2 = a * a; float d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d); }
  vec3 light(vec3 n, vec3 v, vec3 l, vec3 radiance, vec3 albedo, float metal, float rough) {
    vec3 h = normalize(l + v);
    float nl = max(dot(n, l), 0.0), nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.0);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
    vec3 f0 = mix(vec3(0.04), albedo, metal);
    vec3 f = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    vec3 spec = ggx(nh, rough * rough) * g * f / max(4.0 * nl * nv, 1e-3);
    vec3 diff = (1.0 - f) * (1.0 - metal) * albedo / PI;
    return (diff + spec) * radiance * nl;
  }
  void main() {
    vec3 n = normalize(vNormal);
    vec3 v = normalize(uEye - vPos);
    float facing = dot(n, v) < 0.0 ? -1.0 : 1.0;  // faces vues de dos (double face)
    if (uRelief && uHasNormalMap && dot(vTangent.xyz, vTangent.xyz) > 0.0) {
      // Repère tangent glTF : bitangente = normale × tangente × w.
      vec3 t = normalize(vTangent.xyz - n * dot(n, vTangent.xyz));
      vec3 b = cross(n, t) * vTangent.w;
      vec3 m = texture(uNormalMap, vUv).xyz * 2.0 - 1.0;
      n = normalize(t * m.x + b * m.y + n * m.z);
    }
    n *= facing;
    float ao = (uRelief && uHasOcclusion) ? texture(uOcclusion, vUv).r : 1.0;
    vec4 base = uBaseColor;
    float metal = uMR.x, rough = uMR.y;
    if (uTextured) {
      if (uHasColor) base *= texture(uColor, vUv);
      if (uHasMR) { vec4 mr = texture(uMetalRough, vUv); rough *= mr.g; metal *= mr.b; }
    } else {
      base = vec4(0.8, 0.8, 0.8, 1.0); metal = 0.0; rough = 0.6;
    }
    rough = clamp(rough, 0.05, 1.0);
    vec3 albedo = base.rgb;
    vec3 c = light(n, v, normalize(vec3(0.6, 0.9, 0.7)), vec3(2.6), albedo, metal, rough)
           + light(n, v, normalize(vec3(-0.7, 0.3, -0.8)), vec3(1.0), albedo, metal, rough);
    float sky = 0.5 + 0.5 * n.y;
    vec3 ambient = mix(vec3(0.20, 0.19, 0.18), vec3(0.42, 0.45, 0.50), sky);
    c += (ambient * albedo * (1.0 - 0.6 * metal) + ambient * 0.25 * metal * albedo) * ao;
    c = c / (c + vec3(1.0));  // tone mapping de Reinhard
    outColor = vec4(pow(c * 1.6, vec3(1.0 / 2.2)), 1.0);
  }`;

  // --- Lecture du GLB ------------------------------------------------------------------

  async function parseGlb(buffer) {
    const view = new DataView(buffer);
    if (view.getUint32(0, true) !== 0x46546c67) throw new Error("fichier GLB invalide");
    let offset = 12;
    let json = null;
    let bin = null;
    while (offset < buffer.byteLength) {
      const length = view.getUint32(offset, true);
      const type = view.getUint32(offset + 4, true);
      const start = offset + 8;
      if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, start, length)));
      else if (type === 0x004e4942) bin = buffer.slice(start, start + length);
      offset = start + length;
    }
    if (!json || !bin) throw new Error("GLB incomplet");

    const COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
    const ARRAYS = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array, 5121: Uint8Array };
    function accessor(index) {
      const acc = json.accessors[index];
      const bv = json.bufferViews[acc.bufferView];
      const Type = ARRAYS[acc.componentType];
      if (!Type) throw new Error(`type de composante non géré : ${acc.componentType}`);
      const n = COMPONENTS[acc.type];
      const stride = bv.byteStride || 0;
      const start = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      if (stride && stride !== n * Type.BYTES_PER_ELEMENT) {  // données entrelacées
        const out = new Type(acc.count * n);
        const src = new DataView(bin);
        const get = { 5126: "getFloat32", 5125: "getUint32", 5123: "getUint16", 5121: "getUint8" }[acc.componentType];
        for (let i = 0; i < acc.count; i++) {
          for (let j = 0; j < n; j++) out[i * n + j] = src[get](start + i * stride + j * Type.BYTES_PER_ELEMENT, true);
        }
        return out;
      }
      return new Type(bin.slice(start, start + acc.count * n * Type.BYTES_PER_ELEMENT));
    }
    async function image(textureIndex) {
      if (textureIndex == null || !json.textures) return null;
      const img = json.images[json.textures[textureIndex].source];
      if (img.bufferView == null) return null;
      const bv = json.bufferViews[img.bufferView];
      const blob = new Blob([bin.slice(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength)],
        { type: img.mimeType || "image/png" });
      return createImageBitmap(blob, { imageOrientation: "none", premultiplyAlpha: "none",
        colorSpaceConversion: "none" });
    }

    const primitives = [];
    for (const mesh of json.meshes || []) {
      for (const p of mesh.primitives) {
        if ((p.mode ?? 4) !== 4 || p.attributes.POSITION == null) continue;
        const mat = p.material != null ? json.materials[p.material] : {};
        const pbr = mat.pbrMetallicRoughness || {};
        const mrIndex = pbr.metallicRoughnessTexture && pbr.metallicRoughnessTexture.index;
        const occIndex = mat.occlusionTexture && mat.occlusionTexture.index;
        primitives.push({
          positions: accessor(p.attributes.POSITION),
          normals: p.attributes.NORMAL != null ? accessor(p.attributes.NORMAL) : null,
          uvs: p.attributes.TEXCOORD_0 != null ? accessor(p.attributes.TEXCOORD_0) : null,
          tangents: p.attributes.TANGENT != null ? accessor(p.attributes.TANGENT) : null,
          indices: p.indices != null ? accessor(p.indices) : null,
          baseColor: pbr.baseColorFactor || [1, 1, 1, 1],
          metallic: pbr.metallicFactor ?? 1,
          roughness: pbr.roughnessFactor ?? 1,
          colorImage: await image(pbr.baseColorTexture && pbr.baseColorTexture.index),
          mrImage: await image(mrIndex),
          normalImage: await image(mat.normalTexture && mat.normalTexture.index),
          // Occlusion rangée dans le canal R de l'image métal/rugosité (cas courant).
          occlusionInMR: occIndex != null && occIndex === mrIndex,
          occlusionImage: occIndex != null && occIndex !== mrIndex ? await image(occIndex) : null,
        });
      }
    }
    if (!primitives.length) throw new Error("aucun maillage dans le fichier");
    return primitives;
  }

  function computeNormals(pos, idx) {
    const out = new Float32Array(pos.length);
    const count = idx ? idx.length : pos.length / 3;
    for (let t = 0; t < count; t += 3) {
      const [a, b, c] = idx ? [idx[t], idx[t + 1], idx[t + 2]] : [t, t + 1, t + 2];
      const ux = pos[b * 3] - pos[a * 3], uy = pos[b * 3 + 1] - pos[a * 3 + 1], uz = pos[b * 3 + 2] - pos[a * 3 + 2];
      const vx = pos[c * 3] - pos[a * 3], vy = pos[c * 3 + 1] - pos[a * 3 + 1], vz = pos[c * 3 + 2] - pos[a * 3 + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const i of [a, b, c]) { out[i * 3] += nx; out[i * 3 + 1] += ny; out[i * 3 + 2] += nz; }
    }
    for (let i = 0; i < out.length; i += 3) {
      const l = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1;
      out[i] /= l; out[i + 1] /= l; out[i + 2] /= l;
    }
    return out;
  }

  // --- Matrices ----------------------------------------------------------------------------

  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0]);
  }

  function lookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]), -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1]);
  }

  // --- Visualiseur -------------------------------------------------------------------------

  class Viewer {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
      if (!gl) throw new Error("WebGL2 indisponible dans ce navigateur");
      this.gl = gl;
      this.program = this.link(VERT, FRAG);
      this.loc = {};
      for (const name of ["uProj", "uView", "uColor", "uMetalRough", "uBaseColor", "uMR",
        "uTextured", "uHasColor", "uHasMR", "uEye", "uNormalMap", "uOcclusion", "uRelief",
        "uHasNormalMap", "uHasOcclusion"]) {
        this.loc[name] = gl.getUniformLocation(this.program, name);
      }
      this.parts = [];
      this.textured = true;
      this.relief = true;
      this.autoRotate = true;
      this.reset();
      this.bindInput();
      this.frame = this.frame.bind(this);
      this.running = true;
      this.last = performance.now();
      requestAnimationFrame(this.frame);
    }

    link(vs, fs) {
      const gl = this.gl;
      const prog = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
        gl.attachShader(prog, sh);
      }
      gl.bindAttribLocation(prog, 0, "aPos");
      gl.bindAttribLocation(prog, 1, "aNormal");
      gl.bindAttribLocation(prog, 2, "aUv");
      gl.bindAttribLocation(prog, 3, "aTangent");
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      return prog;
    }

    texture(image, srgb) {
      if (!image) return null;
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
      if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
      if (image.close) image.close();
      return tex;
    }

    load(primitives) {
      const gl = this.gl;
      this.dispose();
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      this.triangles = 0;
      for (const p of primitives) {
        for (let i = 0; i < p.positions.length; i += 3) {
          for (let k = 0; k < 3; k++) {
            lo[k] = Math.min(lo[k], p.positions[i + k]);
            hi[k] = Math.max(hi[k], p.positions[i + k]);
          }
        }
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const buffers = [];
        const attrib = (loc, data, size) => {
          const buf = gl.createBuffer();
          buffers.push(buf);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
          gl.enableVertexAttribArray(loc);
          gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
        };
        attrib(0, p.positions, 3);
        attrib(1, p.normals || computeNormals(p.positions, p.indices), 3);
        if (p.uvs) attrib(2, p.uvs, 2);
        else gl.vertexAttrib2f(2, 0, 0);
        if (p.tangents) attrib(3, p.tangents, 4);
        else gl.vertexAttrib4f(3, 0, 0, 0, 0);
        let count = p.positions.length / 3;
        let type = null;
        if (p.indices) {
          const buf = gl.createBuffer();
          buffers.push(buf);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, p.indices, gl.STATIC_DRAW);
          count = p.indices.length;
          type = p.indices instanceof Uint32Array ? gl.UNSIGNED_INT
            : p.indices instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.UNSIGNED_BYTE;
        }
        gl.bindVertexArray(null);
        this.triangles += count / 3;
        const mr = this.texture(p.mrImage, false);
        this.parts.push({
          vao, buffers, count, type,
          color: this.texture(p.colorImage, true), mr,
          normal: p.tangents ? this.texture(p.normalImage, false) : null,
          occlusion: p.occlusionInMR ? mr : this.texture(p.occlusionImage, false),
          ownOcclusion: !p.occlusionInMR,
          baseColor: p.baseColor, metallic: p.metallic, roughness: p.roughness,
        });
      }
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.radius = Math.max(1e-3, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
      this.reset();
    }

    dispose() {
      const gl = this.gl;
      for (const p of this.parts) {
        gl.deleteVertexArray(p.vao);
        p.buffers.forEach((b) => gl.deleteBuffer(b));
        if (p.color) gl.deleteTexture(p.color);
        if (p.mr) gl.deleteTexture(p.mr);
        if (p.normal) gl.deleteTexture(p.normal);
        if (p.occlusion && p.ownOcclusion) gl.deleteTexture(p.occlusion);
      }
      this.parts = [];
    }

    reset() {
      this.yaw = 0.6;
      this.pitch = 0.25;
      this.distance = 2.6;  // en rayons du modèle
      this.target = this.center ? [...this.center] : [0, 0, 0];
    }

    bindInput() {
      const c = this.canvas;
      let drag = null;
      c.addEventListener("contextmenu", (e) => e.preventDefault());
      c.addEventListener("pointerdown", (e) => {
        drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
        this.autoRotate = false;
        c.setPointerCapture(e.pointerId);
      });
      c.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const dx = e.clientX - drag.x;
        const dy = e.clientY - drag.y;
        drag.x = e.clientX;
        drag.y = e.clientY;
        if (drag.pan) {
          const s = (this.distance * this.radius) / c.clientHeight;
          const [cy, sy, cp, sp] = [Math.cos(this.yaw), Math.sin(this.yaw), Math.cos(this.pitch), Math.sin(this.pitch)];
          const right = [cy, 0, -sy];
          const up = [-sy * sp, cp, -cy * sp];
          for (let k = 0; k < 3; k++) this.target[k] += (-dx * right[k] + dy * up[k]) * s;
        } else {
          this.yaw -= dx * 0.008;
          this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.008));
        }
      });
      const end = () => { drag = null; };
      c.addEventListener("pointerup", end);
      c.addEventListener("pointercancel", end);
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.autoRotate = false;
        this.distance = Math.max(0.3, Math.min(20, this.distance * Math.exp(e.deltaY * 0.001)));
      }, { passive: false });
      c.addEventListener("dblclick", () => this.reset());
    }

    frame(now) {
      if (!this.running) return;
      const dt = Math.min(0.1, (now - this.last) / 1000);
      this.last = now;
      if (this.autoRotate) this.yaw += dt * 0.5;
      this.draw();
      requestAnimationFrame(this.frame);
    }

    draw() {
      const gl = this.gl;
      const c = this.canvas;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(c.clientWidth * dpr));
      const h = Math.max(1, Math.round(c.clientHeight * dpr));
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!this.parts.length) return;
      gl.enable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      const r = this.radius;
      const d = this.distance * r;
      const eye = [
        this.target[0] + d * Math.cos(this.pitch) * Math.sin(this.yaw),
        this.target[1] + d * Math.sin(this.pitch),
        this.target[2] + d * Math.cos(this.pitch) * Math.cos(this.yaw),
      ];
      gl.useProgram(this.program);
      gl.uniformMatrix4fv(this.loc.uProj, false, perspective(0.7, w / h, d * 0.02, d + r * 4));
      gl.uniformMatrix4fv(this.loc.uView, false, lookAt(eye, this.target, [0, 1, 0]));
      gl.uniform3fv(this.loc.uEye, eye);
      gl.uniform1i(this.loc.uColor, 0);
      gl.uniform1i(this.loc.uMetalRough, 1);
      gl.uniform1i(this.loc.uNormalMap, 2);
      gl.uniform1i(this.loc.uOcclusion, 3);
      gl.uniform1i(this.loc.uRelief, this.relief ? 1 : 0);
      for (const p of this.parts) {
        gl.uniform1i(this.loc.uTextured, this.textured ? 1 : 0);
        gl.uniform1i(this.loc.uHasColor, p.color ? 1 : 0);
        gl.uniform1i(this.loc.uHasMR, p.mr ? 1 : 0);
        gl.uniform1i(this.loc.uHasNormalMap, p.normal ? 1 : 0);
        gl.uniform1i(this.loc.uHasOcclusion, p.occlusion ? 1 : 0);
        gl.uniform4fv(this.loc.uBaseColor, p.baseColor);
        gl.uniform2f(this.loc.uMR, p.metallic, p.roughness);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, p.color);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, p.mr);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, p.normal);
        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, p.occlusion);
        gl.bindVertexArray(p.vao);
        if (p.type) gl.drawElements(gl.TRIANGLES, p.count, p.type, 0);
        else gl.drawArrays(gl.TRIANGLES, 0, p.count);
      }
      gl.bindVertexArray(null);
    }

    stop() {
      this.running = false;
      this.dispose();
    }
  }

  // --- Fenêtre ---------------------------------------------------------------------------

  let modal = null;
  let viewer = null;

  function build() {
    modal = document.createElement("div");
    modal.className = "modal";
    modal.id = "viewer3d-modal";
    modal.hidden = true;
    modal.innerHTML = `
      <div class="modal-box viewer3d-box" role="dialog" aria-modal="true" aria-labelledby="viewer3d-title">
        <header class="modal-head">
          <h2 id="viewer3d-title">Modèle 3D</h2>
          <span id="viewer3d-info" class="muted"></span>
          <span class="spacer"></span>
          <select id="viewer3d-pick" hidden title="Modèle affiché"></select>
          <label class="viewer3d-toggle"><input type="checkbox" id="viewer3d-textured" checked> texture</label>
          <label class="viewer3d-toggle" title="Carte de normales et occlusion ambiante"><input type="checkbox" id="viewer3d-relief" checked> relief</label>
          <a id="viewer3d-download" class="button" download>Télécharger le GLB</a>
          <button id="viewer3d-close" title="Fermer (Échap)">Fermer</button>
        </header>
        <div class="viewer3d-stage">
          <canvas id="viewer3d-canvas"></canvas>
          <div id="viewer3d-status" class="viewer3d-status">chargement…</div>
          <div class="viewer3d-help muted">glisser : tourner · clic droit : déplacer · molette : zoom · double-clic : recadrer</div>
        </div>
      </div>`;
    document.body.appendChild(modal);
    modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
    modal.querySelector("#viewer3d-close").onclick = close;
    modal.querySelector("#viewer3d-textured").onchange = (e) => {
      if (viewer) viewer.textured = e.target.checked;
    };
    modal.querySelector("#viewer3d-relief").onchange = (e) => {
      if (viewer) viewer.relief = e.target.checked;
    };
    modal.querySelector("#viewer3d-pick").onchange = (e) => show(e.target.value);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !modal.hidden) close();
    });
  }

  async function show(url) {
    const status = modal.querySelector("#viewer3d-status");
    const info = modal.querySelector("#viewer3d-info");
    status.hidden = false;
    status.textContent = "chargement…";
    info.textContent = "";
    modal.querySelector("#viewer3d-download").href = url;
    try {
      if (!viewer) viewer = new Viewer(modal.querySelector("#viewer3d-canvas"));
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const buffer = await res.arrayBuffer();
      viewer.load(await parseGlb(buffer));
      viewer.autoRotate = true;
      viewer.textured = modal.querySelector("#viewer3d-textured").checked;
      viewer.relief = modal.querySelector("#viewer3d-relief").checked;
      info.textContent = `${Math.round(viewer.triangles).toLocaleString("fr-FR")} triangles · `
        + `${(buffer.byteLength / 2 ** 20).toFixed(1)} Mo`;
      status.hidden = true;
    } catch (err) {
      status.textContent = `Lecture impossible : ${err.message}`;
    }
  }

  /** Ouvre la fenêtre sur `urls` (le dernier affiché ; les autres au choix). */
  function open(urls, title) {
    if (!modal) build();
    const list = Array.isArray(urls) ? urls : [urls];
    const pick = modal.querySelector("#viewer3d-pick");
    pick.innerHTML = list.map((u, i) => `<option value="${u}">modèle ${i + 1}</option>`).join("");
    pick.hidden = list.length < 2;
    pick.value = list[list.length - 1];
    modal.querySelector("#viewer3d-title").textContent = title || "Modèle 3D";
    modal.hidden = false;
    show(list[list.length - 1]);
  }

  function close() {
    modal.hidden = true;
    if (viewer) {  // libère la mémoire du GPU ; la fenêtre suivante recrée tout
      viewer.stop();
      viewer = null;
    }
  }

  window.FresqueViewer3D = { open, close, parseGlb };
})();
