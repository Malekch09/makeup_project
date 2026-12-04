// Zina — virtual makeup try-on in the browser.
// Pipeline per frame:
//   camera/photo -> MediaPipe Face Landmarker (478 points) -> One Euro smoothing
//   -> MediaPipe skin segmentation (face skin vs hair/glasses) -> draw makeup layers.
// Everything runs on the user's device; no image is uploaded anywhere.

import { FilesetResolver, FaceLandmarker, ImageSegmenter }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";
import { CATALOG, CATEGORIES } from "./products.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const FACE_MODELS = [
  "../models/face_landmarker.task",   // copy in the repo (works offline / GitHub Pages)
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
];
const SEG_MODELS = [
  "../models/selfie_multiclass_256x256.tflite",
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
];
const FACE_SKIN = 3;   // selfie_multiclass classes: 0 bg, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other

// ---------------------------------------------------------------- landmarks
const FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
  152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const LEFT_EYE  = [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7];
const RIGHT_EYE = [362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382];
const LEFT_BROW  = [70,63,105,66,107,55,65,52,53,46];
const RIGHT_BROW = [300,293,334,296,336,285,295,282,283,276];
const OUTER_LIPS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146];
const INNER_LIPS = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95];
const LEFT_LOWER_LID  = [33,7,163,144,145,153,154,155,133];
const RIGHT_LOWER_LID = [263,249,390,373,374,380,381,382,362];
const CHEEKS = [50, 280];
const SKIN_SAMPLES = [50, 280, 151, 205, 425];
const CHIN = 152, TOP = 10, FACE_L = 234, FACE_R = 454;

// ---------------------------------------------------------------- state
const state = {};
for (const c of CATEGORIES) {
  const first = CATALOG.find(p => p.category === c.id);
  state[c.id] = { productId: first.id, shade: null, intensity: c.id === "lipstick" ? 0.7 : 0.5 };
}
let landmarker = null, segmenter = null;
let source = null, mode = null;            // mode: "camera" | "photo"
let comparing = false;
let pts = null, faceWasFound = null;
let lastTs = 0, frameNo = 0;
let skinRGB = null;                         // smoothed skin colour from the camera
let recommended = { foundation: {}, concealer: {} };   // productId -> shade index

const $ = id => document.getElementById(id);
const canvas = $("output");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const layer = document.createElement("canvas");
const lctx = layer.getContext("2d");
const segCanvas = document.createElement("canvas");
const segCtx = segCanvas.getContext("2d");
let segReady = false, segImage = null;

// ---------------------------------------------------------------- helpers
const product = id => CATALOG.find(p => p.id === id);
const hexToRgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const announce = msg => { $("status").textContent = msg; };

function rgbToLab([r, g, b]) {
  const lin = v => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; };
  const [R, G, B] = [lin(r), lin(g), lin(b)];
  let x = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
  let y = (R * 0.2126 + G * 0.7152 + B * 0.0722);
  let z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
  const f = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  [x, y, z] = [f(x), f(y), f(z)];
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}
const deltaE = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// One Euro filter: smooths the 478 points (less jitter when still, little lag when moving)
class OneEuro {
  constructor(minCutoff = 1.0, beta = 0.02, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff }); this.reset();
  }
  reset() { this.x = null; this.dx = null; this.t = null; }
  static alpha(cutoff, dt) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
  filter(points, tMs) {
    const t = tMs / 1000;
    if (!this.x) { this.x = points.map(p => [...p]); this.dx = points.map(() => [0, 0]); this.t = t; return points; }
    const dt = Math.max(t - this.t, 1e-3), aD = OneEuro.alpha(this.dCutoff, dt);
    const out = points.map((p, i) => {
      const dxr = [(p[0] - this.x[i][0]) / dt, (p[1] - this.x[i][1]) / dt];
      const dxh = [aD * dxr[0] + (1 - aD) * this.dx[i][0], aD * dxr[1] + (1 - aD) * this.dx[i][1]];
      const a = OneEuro.alpha(this.minCutoff + this.beta * Math.hypot(dxh[0], dxh[1]), dt);
      this.dx[i] = dxh;
      return [a * p[0] + (1 - a) * this.x[i][0], a * p[1] + (1 - a) * this.x[i][1]];
    });
    this.x = out; this.t = t;
    return out;
  }
}
const smoother = new OneEuro();

// ---------------------------------------------------------------- models
async function createWithFallback(Task, fileset, urls, extra) {
  for (const url of urls) {
    for (const delegate of ["GPU", "CPU"]) {
      try {
        return await Task.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: url, delegate }, runningMode: "VIDEO", ...extra,
        });
      } catch (e) { console.warn(`Model ${url} (${delegate}) failed`, e); }
    }
  }
  return null;
}

const modelsReady = (async () => {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  landmarker = await createWithFallback(FaceLandmarker, fileset, FACE_MODELS, { numFaces: 1 });
  if (!landmarker) throw new Error("face model");
  segmenter = await createWithFallback(ImageSegmenter, fileset, SEG_MODELS,
    { outputCategoryMask: true, outputConfidenceMasks: false });
  console.log("Skin segmentation:", segmenter ? "on" : "off (simple face outline)");
})();

// ---------------------------------------------------------------- start
async function start(newSource, newMode) {
  $("loading").hidden = false;
  try { await modelsReady; }
  catch (e) {
    $("loading").textContent = "Impossible de charger le modèle. Vérifiez votre connexion internet.";
    return;
  }
  source = newSource; mode = newMode;
  const w = source.videoWidth || source.width, h = source.videoHeight || source.height;
  for (const c of [canvas, layer]) { c.width = w; c.height = h; }
  canvas.classList.toggle("mirror", mode === "camera");
  $("start-screen").hidden = true;
  $("start-screen").style.display = "none";
  for (const id of ["btn-compare", "btn-snapshot", "btn-reset"]) $(id).disabled = false;
  smoother.reset(); skinRGB = null; segReady = false;
  announce(mode === "camera" ? "Caméra activée. Choisissez un produit." : "Photo chargée. Choisissez un produit.");
  if (!start.looping) { start.looping = true; requestAnimationFrame(loop); }
}

$("btn-camera").addEventListener("click", async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    const video = document.createElement("video");
    video.playsInline = true; video.muted = true; video.srcObject = stream;
    await video.play();
    await start(video, "camera");
  } catch (e) {
    console.error(e);
    announce("Caméra indisponible ou refusée. Vous pouvez utiliser une photo à la place.");
  }
});

$("file-input").addEventListener("change", e => {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    const scale = Math.min(1, 1280 / Math.max(img.width, img.height));
    const c = document.createElement("canvas");
    c.width = Math.round(img.width * scale); c.height = Math.round(img.height * scale);
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    start(c, "photo");
  };
  img.src = URL.createObjectURL(file);
});

// ---------------------------------------------------------------- main loop
function loop() {
  requestAnimationFrame(loop);
  if (!source || !landmarker) return;
  if (mode === "camera" && source.readyState < 2) return;
  const W = canvas.width, H = canvas.height;
  let ts = performance.now(); if (ts <= lastTs) ts = lastTs + 1; lastTs = ts;
  frameNo++;

  resetCtx(ctx);
  ctx.drawImage(source, 0, 0, W, H);

  const res = landmarker.detectForVideo(source, ts);
  if (res.faceLandmarks && res.faceLandmarks.length) {
    const raw = res.faceLandmarks[0].map(p => [p.x * W, p.y * H]);
    pts = smoother.filter(raw, ts);
    if (faceWasFound !== true) { faceWasFound = true; announce("Visage détecté."); }
  } else {
    pts = null; smoother.reset();
    if (faceWasFound !== false) { faceWasFound = false; announce("Aucun visage détecté. Placez votre visage face à la caméra."); }
  }
  if (!pts) return;

  if (frameNo % 15 === 1) sampleSkin();
  if (segmenter && (mode === "photo" ? !segReady : frameNo % 2 === 0)) updateSegmentation(ts);
  if (!comparing) applyMakeup();
}

function resetCtx(c) {
  c.globalCompositeOperation = "source-over"; c.globalAlpha = 1; c.filter = "none";
  c.setTransform(1, 0, 0, 1, 0, 0);
}

function updateSegmentation(ts) {
  try {
    segmenter.segmentForVideo(source, ts, result => {
      const m = result.categoryMask;
      if (!m) return;
      const data = m.getAsUint8Array(), w = m.width, h = m.height;
      if (segCanvas.width !== w || segCanvas.height !== h || !segImage) {
        segCanvas.width = w; segCanvas.height = h; segImage = segCtx.createImageData(w, h);
      }
      const px = segImage.data;
      for (let i = 0; i < data.length; i++) {
        const j = i * 4;
        px[j] = px[j + 1] = px[j + 2] = 255;
        px[j + 3] = data[i] === FACE_SKIN ? 255 : 0;
      }
      segCtx.putImageData(segImage, 0, 0);
      segReady = true;
    });
  } catch (e) {
    console.warn("Segmentation failed, using the face outline instead", e);
    segmenter = null; segReady = false;
  }
}

// ---------------------------------------------------------------- skin tone → recommendations
function sampleSkin() {
  const fw = dist(pts[FACE_L], pts[FACE_R]);
  const r = Math.max(2, Math.round(fw * 0.025));
  let sum = [0, 0, 0], n = 0;
  for (const i of SKIN_SAMPLES) {
    const [x, y] = pts[i].map(Math.round);
    if (x - r < 0 || y - r < 0 || x + r >= canvas.width || y + r >= canvas.height) continue;
    const d = ctx.getImageData(x - r, y - r, 2 * r, 2 * r).data;
    for (let k = 0; k < d.length; k += 4) { sum[0] += d[k]; sum[1] += d[k + 1]; sum[2] += d[k + 2]; n++; }
  }
  if (!n) return;
  const rgb = sum.map(v => v / n);
  skinRGB = skinRGB ? skinRGB.map((v, i) => 0.8 * v + 0.2 * rgb[i]) : rgb;
  updateRecommendations();
}

function updateRecommendations() {
  const skinLab = rgbToLab(skinRGB);
  let changed = false;
  for (const cat of ["foundation", "concealer"]) {
    // concealer: about one shade lighter than the skin
    const target = cat === "concealer" ? [skinLab[0] + 6, skinLab[1], skinLab[2]] : skinLab;
    for (const p of CATALOG.filter(p => p.category === cat)) {
      let best = 0, bestD = Infinity;
      p.shades.forEach((s, i) => {
        const d = deltaE(rgbToLab(hexToRgb(s.hex)), target);
        if (d < bestD) { bestD = d; best = i; }
      });
      if (recommended[cat][p.id] !== best) { recommended[cat][p.id] = best; changed = true; }
    }
  }
  const chip = $("skin-chip");
  if (chip) chip.style.background = `rgb(${skinRGB.map(Math.round).join(",")})`;
  if (changed) { renderSwatches("foundation"); renderSwatches("concealer"); }
}

// ---------------------------------------------------------------- drawing
function polyPath(c, idx, points = pts) {
  c.moveTo(points[idx[0]][0], points[idx[0]][1]);
  for (let k = 1; k < idx.length; k++) c.lineTo(points[idx[k]][0], points[idx[k]][1]);
  c.closePath();
}

function extendedOval(extra) {
  // Push the face outline up towards the hairline (the mesh stops mid-forehead).
  const up = [pts[TOP][0] - pts[CHIN][0], pts[TOP][1] - pts[CHIN][1]];
  const fh = Math.hypot(up[0], up[1]); up[0] /= fh; up[1] /= fh;
  const eye = [(pts[33][0] + pts[263][0]) / 2, (pts[33][1] + pts[263][1]) / 2];
  const topH = (pts[TOP][0] - eye[0]) * up[0] + (pts[TOP][1] - eye[1]) * up[1];
  return FACE_OVAL.map(i => {
    const h = (pts[i][0] - eye[0]) * up[0] + (pts[i][1] - eye[1]) * up[1];
    const w = Math.min(1, Math.max(0, h / topH)) ** 1.5;
    return [pts[i][0] + up[0] * extra * fh * w, pts[i][1] + up[1] * extra * fh * w];
  });
}

function fillPoints(c, points) {
  c.beginPath();
  c.moveTo(points[0][0], points[0][1]);
  for (const p of points.slice(1)) c.lineTo(p[0], p[1]);
  c.closePath(); c.fill();
}

function composite(ops) {
  for (const [op, a] of ops) {
    if (a <= 0) continue;
    ctx.globalCompositeOperation = op; ctx.globalAlpha = Math.min(1, a);
    ctx.drawImage(layer, 0, 0);
  }
  resetCtx(ctx);
}

function current(cat) {
  const s = state[cat];
  if (s.shade === null) return null;
  const p = product(s.productId);
  return { p, shade: p.shades[s.shade], a: s.intensity };
}

function applyMakeup() {
  const fw = dist(pts[FACE_L], pts[FACE_R]);
  const W = layer.width, H = layer.height;
  let m;

  // ---------------- Foundation
  if ((m = current("foundation"))) {
    resetCtx(lctx); lctx.clearRect(0, 0, W, H);
    lctx.fillStyle = m.shade.hex; lctx.fillRect(0, 0, W, H);
    const useSeg = segmenter && segReady;
    if (useSeg) {
      lctx.globalCompositeOperation = "destination-in";
      lctx.filter = `blur(${Math.max(1, fw * 0.012)}px)`;
      lctx.drawImage(segCanvas, 0, 0, W, H);
    }
    lctx.globalCompositeOperation = "destination-in";
    lctx.filter = `blur(${Math.max(1, fw * 0.02)}px)`;
    lctx.fillStyle = "#000";
    fillPoints(lctx, extendedOval(useSeg ? 0.5 : 0.2));
    lctx.globalCompositeOperation = "destination-out";
    lctx.filter = `blur(${Math.max(1, fw * 0.006)}px)`;
    for (const hole of [LEFT_EYE, RIGHT_EYE, OUTER_LIPS]) { lctx.beginPath(); polyPath(lctx, hole); lctx.fill(); }
    lctx.globalAlpha = 0.6;
    for (const hole of [LEFT_BROW, RIGHT_BROW]) { lctx.beginPath(); polyPath(lctx, hole); lctx.fill(); }
    composite([["color", m.a * 0.55], ["source-over", m.a * 0.35]]);
  }

  // ---------------- Concealer (band under each eye, follows head tilt)
  if ((m = current("concealer"))) {
    resetCtx(lctx); lctx.clearRect(0, 0, W, H);
    const down = [pts[CHIN][0] - pts[TOP][0], pts[CHIN][1] - pts[TOP][1]];
    const len = Math.hypot(down[0], down[1]); down[0] /= len; down[1] /= len;
    const drop = fw * 0.07, gap = fw * 0.012;
    lctx.fillStyle = m.shade.hex;
    lctx.filter = `blur(${Math.max(1, fw * 0.03)}px)`;
    for (const lid of [LEFT_LOWER_LID, RIGHT_LOWER_LID]) {
      const top = lid.map(i => [pts[i][0] + down[0] * gap, pts[i][1] + down[1] * gap]);
      const bottom = top.map(p => [p[0] + down[0] * drop, p[1] + down[1] * drop]).reverse();
      fillPoints(lctx, [...top, ...bottom]);
    }
    composite([["source-over", m.a * 0.5], ["color", m.a * 0.2]]);
  }

  // ---------------- Blush (soft radial gradient, no hard circles)
  if ((m = current("blush"))) {
    resetCtx(lctx); lctx.clearRect(0, 0, W, H);
    const [r, g, b] = hexToRgb(m.shade.hex);
    const rad = fw * 0.17;
    for (const i of CHEEKS) {
      const [cx, cy] = pts[i];
      const grad = lctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
      grad.addColorStop(0, `rgba(${r},${g},${b},1)`);
      grad.addColorStop(0.45, `rgba(${r},${g},${b},0.55)`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
      lctx.fillStyle = grad;
      lctx.beginPath(); lctx.arc(cx, cy, rad, 0, Math.PI * 2); lctx.fill();
    }
    composite([["multiply", m.a * 0.45], ["source-over", m.a * 0.3]]);
  }

  // ---------------- Lipstick (+ shine for gloss/satin finishes)
  if ((m = current("lipstick"))) {
    const lipsPath = () => {
      lctx.beginPath(); polyPath(lctx, OUTER_LIPS); polyPath(lctx, INNER_LIPS);
    };
    resetCtx(lctx); lctx.clearRect(0, 0, W, H);
    lctx.fillStyle = m.shade.hex;
    lctx.filter = `blur(${Math.max(0.8, fw * 0.005)}px)`;
    lipsPath(); lctx.fill("evenodd");
    const ops = { mat: [0.6, 0.55], satin: [0.5, 0.45], gloss: [0.45, 0.3] }[m.p.finish] || [0.5, 0.45];
    composite([["multiply", m.a * ops[0]], ["source-over", m.a * ops[1]]]);

    if (m.p.finish !== "mat") {               // light reflection on the lower lip
      resetCtx(lctx); lctx.clearRect(0, 0, W, H);
      lipsPath(); lctx.fillStyle = "#000"; lctx.fill("evenodd");
      const c = [(pts[14][0] + pts[17][0]) / 2, (pts[14][1] + pts[17][1]) / 2];
      const grad = lctx.createRadialGradient(c[0], c[1], 0, c[0], c[1], fw * 0.07);
      grad.addColorStop(0, "rgba(255,255,255,0.9)"); grad.addColorStop(1, "rgba(255,255,255,0)");
      lctx.globalCompositeOperation = "source-in"; lctx.fillStyle = grad; lctx.fillRect(0, 0, W, H);
      composite([["screen", m.a * (m.p.finish === "gloss" ? 0.6 : 0.3)]]);
    }
  }
}

// ---------------------------------------------------------------- UI
function buildUI() {
  const tabs = $("tabs"), panels = $("tab-panels");
  CATEGORIES.forEach((c, idx) => {
    const tab = document.createElement("button");
    tab.type = "button"; tab.role = "tab"; tab.id = `tab-${c.id}`;
    tab.setAttribute("aria-controls", `panel-${c.id}`);
    tab.setAttribute("aria-selected", idx === 0 ? "true" : "false");
    tab.tabIndex = idx === 0 ? 0 : -1;
    tab.innerHTML = `${c.label}<span class="tab-dot" id="dot-${c.id}" hidden aria-hidden="true"></span>`;
    tab.addEventListener("click", () => selectTab(c.id));
    tab.addEventListener("keydown", e => {
      const order = CATEGORIES.map(x => x.id);
      let k = order.indexOf(c.id);
      if (e.key === "ArrowRight") k = (k + 1) % order.length;
      else if (e.key === "ArrowLeft") k = (k - 1 + order.length) % order.length;
      else if (e.key === "Home") k = 0;
      else if (e.key === "End") k = order.length - 1;
      else return;
      e.preventDefault(); selectTab(order[k]); $(`tab-${order[k]}`).focus();
    });
    tabs.appendChild(tab);

    const panel = document.createElement("div");
    panel.role = "tabpanel"; panel.id = `panel-${c.id}`;
    panel.setAttribute("aria-labelledby", `tab-${c.id}`);
    panel.hidden = idx !== 0;
    const products = CATALOG.filter(p => p.category === c.id);
    const options = products.map(p =>
      `<option value="${p.id}">${p.brand} — ${p.name}${p.tunisian ? " (marque tunisienne)" : ""}</option>`).join("");
    const skinLine = (c.id === "foundation" || c.id === "concealer") ? `
      <p class="row finish" id="skin-line-${c.id}">
        <span class="chip" id="${c.id === "foundation" ? "skin-chip" : ""}" aria-hidden="true"
          style="display:inline-block;width:1.2em;height:1.2em;border-radius:50%;background:#ccc"></span>
        La teinte marquée « Pour vous » est la plus proche de votre peau${c.id === "concealer" ? " (un ton plus clair)" : ""}.
      </p>` : "";
    panel.innerHTML = `
      <div class="field">
        <label for="product-${c.id}">Produit</label>
        <select id="product-${c.id}">${options}</select>
        <p class="finish" id="finish-${c.id}"></p>
      </div>
      ${skinLine}
      <div class="field">
        <span class="legend" id="shades-label-${c.id}">Teintes</span>
        <div class="swatches" role="radiogroup" aria-labelledby="shades-label-${c.id}" id="swatches-${c.id}"></div>
      </div>
      <div class="field">
        <label for="intensity-${c.id}">Intensité</label>
        <input type="range" id="intensity-${c.id}" min="0" max="100" step="5"
          value="${Math.round(state[c.id].intensity * 100)}"
          aria-valuetext="${Math.round(state[c.id].intensity * 100)} pour cent">
      </div>
      <button type="button" id="remove-${c.id}">Retirer ${c.label.toLowerCase()}</button>`;
    panels.appendChild(panel);

    $(`product-${c.id}`).addEventListener("change", e => {
      state[c.id].productId = e.target.value; state[c.id].shade = null;
      updateDot(c.id); renderSwatches(c.id);
    });
    $(`intensity-${c.id}`).addEventListener("input", e => {
      state[c.id].intensity = e.target.value / 100;
      e.target.setAttribute("aria-valuetext", `${e.target.value} pour cent`);
    });
    $(`remove-${c.id}`).addEventListener("click", () => {
      state[c.id].shade = null; updateDot(c.id); renderSwatches(c.id);
      announce(`${c.label} retiré.`);
    });
    renderSwatches(c.id);
  });
}

function selectTab(id) {
  for (const c of CATEGORIES) {
    const on = c.id === id;
    $(`tab-${c.id}`).setAttribute("aria-selected", on ? "true" : "false");
    $(`tab-${c.id}`).tabIndex = on ? 0 : -1;
    $(`panel-${c.id}`).hidden = !on;
  }
}

function updateDot(cat) {
  const cur = current(cat), dot = $(`dot-${cat}`);
  dot.hidden = !cur;
  if (cur) dot.style.background = cur.shade.hex;
}

function renderSwatches(cat) {
  const box = $(`swatches-${cat}`);
  const p = product(state[cat].productId);
  const reco = recommended[cat]?.[p.id];
  const focused = box.contains(document.activeElement);
  $(`finish-${cat}`).textContent =
    `Fini : ${{ mat: "mat", satin: "satiné", gloss: "brillant" }[p.finish]}${p.tunisian ? " · Marque tunisienne" : ""}`;
  box.innerHTML = "";
  const sel = state[cat].shade;
  p.shades.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "swatch"; b.role = "radio";
    const checked = sel === i;
    b.setAttribute("aria-checked", checked ? "true" : "false");
    b.tabIndex = (sel === null ? i === 0 : checked) ? 0 : -1;
    const forYou = reco === i;
    b.setAttribute("aria-label",
      `${s.name}, ${s.desc}${forYou ? ", recommandé pour votre peau" : ""}${s.indicative ? ", teinte indicative" : ""}`);
    b.innerHTML = `<span class="chip" style="background:${s.hex}"></span>
      <span>${s.name}</span><span class="desc">${s.desc}</span>
      ${forYou ? '<span class="reco">Pour vous</span>' : ""}`;
    b.addEventListener("click", () => chooseShade(cat, i));
    b.addEventListener("keydown", e => {
      const n = p.shades.length;
      let k = i;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") k = (i + 1) % n;
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") k = (i - 1 + n) % n;
      else return;
      e.preventDefault(); chooseShade(cat, k); box.children[k].focus();
    });
    box.appendChild(b);
  });
  if (focused && sel !== null && box.children[sel]) box.children[sel].focus();
}

function chooseShade(cat, i) {
  state[cat].shade = i;
  renderSwatches(cat); updateDot(cat);
  const p = product(state[cat].productId), s = p.shades[i];
  const label = CATEGORIES.find(c => c.id === cat).label;
  announce(`${label} : ${p.brand} ${s.name}, ${s.desc}, appliqué.`);
  if (!source) announce(`${label} sélectionné. Activez la caméra ou choisissez une photo pour l'essayer.`);
}

// ---------------------------------------------------------------- buttons
$("btn-compare").addEventListener("click", e => {
  comparing = !comparing;
  e.currentTarget.setAttribute("aria-pressed", String(comparing));
  announce(comparing ? "Affichage sans maquillage." : "Affichage avec maquillage.");
});

$("btn-reset").addEventListener("click", () => {
  for (const c of CATEGORIES) { state[c.id].shade = null; updateDot(c.id); renderSwatches(c.id); }
  announce("Tout le maquillage a été retiré.");
});

$("btn-snapshot").addEventListener("click", () => {
  const out = document.createElement("canvas");
  out.width = canvas.width; out.height = canvas.height;
  const o = out.getContext("2d");
  if (mode === "camera") { o.translate(out.width, 0); o.scale(-1, 1); }
  o.drawImage(canvas, 0, 0);
  const a = document.createElement("a");
  a.download = "zina-mon-look.png"; a.href = out.toDataURL("image/png"); a.click();
  announce("Image enregistrée.");
});

$("btn-bigtext").addEventListener("click", e => {
  const on = document.body.classList.toggle("big-text");
  e.currentTarget.setAttribute("aria-pressed", String(on));
});
$("btn-contrast").addEventListener("click", e => {
  const on = document.body.classList.toggle("high-contrast");
  e.currentTarget.setAttribute("aria-pressed", String(on));
});

buildUI();
modelsReady.catch(e => console.error("Model loading failed", e));
