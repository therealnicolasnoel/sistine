// Sistine: take the MVP-1 rocket apart and put it back together with your hands (or a mouse).
// Browser port of controller.py: MediaPipe hand + face tracking, Three.js rendering.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { FilesetResolver, HandLandmarker, FaceLandmarker } from "@mediapipe/tasks-vision";

// ---------- tuning (same meaning as in controller.py) ----------
const GRIP_ON = 1.55, GRIP_OFF = 1.72;      // fingertip reach: ~2 open, ~1.5 claw, ~1 fist
const HOLD_ON = 0.06, HOLD_OFF = 0.10;      // seconds a grip must hold before it grabs / releases
const MOVE_GAIN = 1.8;                      // pointer moves this much more than your hand
const HOLD_MOVE = 1.2;                      // held things move this much relative to your hand
const DEPTH_GAIN = 2.0, HOLD_DEPTH = 0.8;   // push / pull sensitivity
const DEPTH_DEADZONE = 0.04, ROT_DEADZONE = 6 * Math.PI / 180, STRETCH_DEADZONE = 10;
const PINCH_ON = 0.25, PINCH_OFF = 0.40;    // thumb-index gap / hand size to start / end a menu pinch
const MENU_RADIUS = 175, MENU_DEAD = 45;
const HEAD_GAIN = 1400;                     // px of virtual eye movement per camera-width of head movement
const GRAB_MARGIN = 22;                     // px around a part that still count as touching it
const SNAP_PX = 40;                         // let go within this many px of its slot and a part snaps home
const PART_EASE = 0.07, EXPLODE_EASE = 0.3, POSE_EASE = 0.09, EYE_EASE = 0.03;
const PALM = [0, 5, 9, 13, 17], TIPS = [8, 12, 16, 20], KNUCKLES = [5, 9, 13, 17];
const MENU = ["Undo", "Home", "Zoom in", "Align", "Display", "Explode", "Info", "Measure", "Grab mode", "Zoom out", "Appearance"]; // clockwise from top
const STEP = 360 / MENU.length;            // degrees between menu options
const GRAB_MODES = ["sections", "parts", "whole rocket"];
const MIN_SCALE = 0.15, MAX_SCALE = 12, ZOOM_STEP = 1.6;
const STYLES = ["Shaded", "Shaded + edges", "Wireframe"];
const APPEARANCES = { Original: null, Clay: 0xe6aa78, Steel: 0x91a0af, "Red plastic": 0xd23232, Graphite: 0x3e4246 };
const SCREEN_H = 1.2;                       // world height of the screen plane (metres); the rocket is 1.06 m long
const EYE_DIST = 1.5 * SCREEN_H;            // eye to screen plane
const MODEL_DIR = "models/MVP-1/";

const $ = (id) => document.getElementById(id);
const setText = (id, text) => { const el = $(id); if (el.textContent !== text) el.textContent = text; };
let toastTimer = 0;
function flash(msg) {  // a short message under the top bar
  if (!msg) return;
  $("toast").textContent = msg; $("toast").classList.add("on");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").classList.remove("on"), 1600);
}

// ---------- scene ----------
const renderer = new THREE.WebGLRenderer({ canvas: $("scene"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111418);
scene.fog = new THREE.Fog(0x111418, 4, 13);
const camera = new THREE.PerspectiveCamera();
scene.add(new THREE.HemisphereLight(0xe4ecff, 0x22262c, 1.15));
const rim = new THREE.DirectionalLight(0x8abbff, 0.8);
rim.position.set(2, 1, -2);
scene.add(rim);
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(-1.5, 3, 2);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2, near: 0.5, far: 8 });
scene.add(sun);
const FLOOR_Y = -SCREEN_H * 0.36;
const grid = new THREE.GridHelper(30, 120, 0x394b59, 0x252a31);
grid.position.y = FLOOR_Y;
scene.add(grid);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.ShadowMaterial({ opacity: 0.35 }));
floor.rotation.x = -Math.PI / 2;
floor.position.y = FLOOR_Y + 0.001;
floor.receiveShadow = true;
scene.add(floor);

const root = new THREE.Group();   // the rocket's pose: what two hands (or a mouse drag) move
const model = new THREE.Group();  // centres the rocket on root
root.add(model);
scene.add(root);
const ghosts = new THREE.Group(); // where held parts belong
model.add(ghosts);

const overlay = $("overlay"), ctx = overlay.getContext("2d");
let W = innerWidth, H = innerHeight;
function resize() {
  W = innerWidth; H = innerHeight;
  renderer.setSize(W, H, false);
  overlay.width = W * devicePixelRatio; overlay.height = H * devicePixelRatio;
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
}
addEventListener("resize", resize);
resize();
const pxw = () => SCREEN_H / H;   // world units per screen pixel on the screen plane

// Head-coupled view: the window is a fixed pane at z = 0 seen from the eye, so moving your head
// shifts near things against far ones (off-axis projection).
const eye = new THREE.Vector2(), shownEye = new THREE.Vector2();
function updateCamera() {
  const ws = SCREEN_H * W / H, n = 0.05, k = n / EYE_DIST;
  camera.position.set(shownEye.x, shownEye.y, EYE_DIST);
  camera.quaternion.identity();
  camera.updateMatrixWorld();
  camera.projectionMatrix.makePerspective((-ws / 2 - shownEye.x) * k, (ws / 2 - shownEye.x) * k,
    (SCREEN_H / 2 - shownEye.y) * k, (-SCREEN_H / 2 - shownEye.y) * k, n, 40);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}
function toScreen(v) {  // world point -> CSS pixels
  const p = v.clone().project(camera);
  return new THREE.Vector2((p.x + 1) / 2 * W, (1 - p.y) / 2 * H);
}

// ---------- the rocket ----------
let parts = [], INFO = { parts: {} };  // parts: {id, label, group, holder, meshes, target, explode, info}
const HOME = { pos: new THREE.Vector3(0, 0.03, 0), scale: 0.75,
  quat: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -0.35)
    .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.4))
    .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2)) };  // nose to the right
const pose = { pos: HOME.pos.clone(), scale: HOME.scale, quat: HOME.quat.clone() };   // what's shown
const goal = { pos: HOME.pos.clone(), scale: HOME.scale, quat: HOME.quat.clone() };   // where it's easing to
let ease = PART_EASE;

const prettyGroup = (g) => g.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/_/g, " & ");

async function loadRocket() {
  const manifest = await (await fetch(MODEL_DIR + "MVP-1_parts_manifest.json")).json();
  INFO = await (await fetch(MODEL_DIR + "parts_info.json")).json();
  const gltf = await new GLTFLoader().loadAsync(MODEL_DIR + "MVP-1_assembly.glb");
  gltf.scene.updateMatrixWorld(true);
  const centre = new THREE.Box3().setFromObject(gltf.scene).getCenter(new THREE.Vector3());
  for (const info of manifest.parts) {
    const node = gltf.scene.getObjectByName(info.id);
    if (!node) continue;
    const holder = new THREE.Group();   // holder.position is the part's offset from its assembled place
    model.add(holder);
    holder.attach(node);                // keeps the node's assembled placement
    const meshes = [];
    node.traverse((o) => {
      if (!o.isMesh) return;
      o.material = o.material.clone();
      o.material.userData.color = o.material.color.clone();
      o.castShadow = o.receiveShadow = true;
      o.userData.part = parts.length;
      meshes.push(o);
    });
    parts.push({ id: info.id, name: info.name, label: `${info.id} ${info.name}`, group: prettyGroup(info.assembly), holder, meshes,
      info: INFO.parts[info.id] || {}, material: info.material,
      target: new THREE.Vector3(), explode: new THREE.Vector3(...(info.exploded_offset_m || [0, 0, 0])),
      centre: new THREE.Box3().setFromObject(node).getCenter(new THREE.Vector3()) });
  }
  model.position.copy(centre).negate();  // after attaching, which keeps the parts where the file put them
}

const groupOf = (i) => grabMode === 2 ? parts.map((p, j) => j)
  : grabMode === 0 ? parts.map((p, j) => j).filter((j) => parts[j].group === parts[i].group) : [i];
const nameOf = (i) => grabMode === 2 ? "MVP-1 rocket" : grabMode === 0 ? parts[i].group : parts[i].label;

// Zoom by k about a screen point, so whatever is under it stays put.
function zoomAt(pt, k) {
  k = Math.min(MAX_SCALE, Math.max(MIN_SCALE, goal.scale * k)) / goal.scale;
  const p = new THREE.Vector3((pt.x / W - 0.5) * SCREEN_H * W / H, (0.5 - pt.y / H) * SCREEN_H, goal.pos.z);
  goal.pos.sub(p).multiplyScalar(k).add(p);
  goal.scale *= k;
}
const pickables = () => parts.flatMap((p) => p.meshes);
const raycaster = new THREE.Raycaster();
const RING = [[0, 0]].concat([...Array(8)].map((_, k) => [Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]));
function pick(pt) {  // the part under a screen point (nearest if several overlap), trying a ring around it too
  const list = pickables();
  for (const [dx, dy] of RING) {
    const ndc = new THREE.Vector2((pt.x + dx * GRAB_MARGIN) / W * 2 - 1, 1 - (pt.y + dy * GRAB_MARGIN) / H * 2);
    raycaster.setFromCamera(ndc, camera);
    const hit = raycaster.intersectObjects(list, false)[0];
    if (hit) return hit.object.userData.part;
  }
  return null;
}
function partWorldZ(i) { return parts[i].holder.localToWorld(parts[i].centre.clone()).z; }
function offsetPx(i) { return parts[i].target.length() * pose.scale / pxw(); }

// ---------- small maths ----------
class OneEuro {  // adaptive low-pass filter: steady when still, quick when moving
  constructor(minCutoff = 2.5, beta = 0.05) { Object.assign(this, { minCutoff, beta, x: null }); }
  filter(x, t) {
    if (!this.x) { this.x = x.slice(); this.dx = x.map(() => 0); this.t = t; return this.x.slice(); }
    const dt = Math.max(t - this.t, 1e-3), a = (c) => 1 / (1 + 1 / (2 * Math.PI * c * dt));
    const ad = a(1.0);
    this.dx = this.dx.map((d, i) => d + ad * ((x[i] - this.x[i]) / dt - d));
    const speed = Math.hypot(...this.dx), ax = a(this.minCutoff + this.beta * speed);
    this.x = this.x.map((v, i) => v + ax * (x[i] - v));
    this.t = t;
    return this.x.slice();
  }
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], (a[2] || 0) - (b[2] || 0)];
const norm = (v) => Math.hypot(...v);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (v) => { const n = norm(v) || 1; return v.map((x) => x / n); };
function handFrame(wl) {  // palm orientation (x right, y down, z into the screen) as a quaternion in three's axes
  const across = sub(wl[17], wl[5]), up = sub(wl[9], wl[0]);
  const y = unit(up), z = unit(cross(across, up)), x = cross(y, z);
  // screen axes -> three's (y up, z toward you): flip y and z
  const m = new THREE.Matrix4().makeBasis(new THREE.Vector3(x[0], -x[1], -x[2]), new THREE.Vector3(-y[0], y[1], y[2]),
    new THREE.Vector3(-z[0], z[1], z[2]));
  return new THREE.Quaternion().setFromRotationMatrix(m);
}
function rotvec(q) { // quaternion -> axis * angle
  const qq = q.w < 0 ? new THREE.Quaternion(-q.x, -q.y, -q.z, -q.w) : q;
  const s = Math.hypot(qq.x, qq.y, qq.z), ang = 2 * Math.atan2(s, qq.w);
  return s < 1e-9 ? new THREE.Vector3() : new THREE.Vector3(qq.x, qq.y, qq.z).multiplyScalar(ang / s);
}
function fromRotvec(v) { const a = v.length(); return a < 1e-9 ? new THREE.Quaternion() : new THREE.Quaternion().setFromAxisAngle(v.clone().divideScalar(a), a); }
function deadzone(v, zone) { const m = v.length(); return m > 1e-9 ? v.clone().multiplyScalar(Math.max(0, m - zone) / m) : v; }
function nearestAxis(q) {  // snap a rotation to the closest "square" one
  const e = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
  const R = [[e[0], e[4], e[8]], [e[1], e[5], e[9]], [e[2], e[6], e[10]]], S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const ur = new Set(), uc = new Set();
  for (let k = 0; k < 3; k++) {
    let best = -1, bi = 0, bj = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      if (!ur.has(i) && !uc.has(j) && Math.abs(R[i][j]) > best) { best = Math.abs(R[i][j]); bi = i; bj = j; }
    S[bi][bj] = Math.sign(R[bi][bj]) || 1; ur.add(bi); uc.add(bj);
  }
  const m = new THREE.Matrix4().set(S[0][0], S[0][1], S[0][2], 0, S[1][0], S[1][1], S[1][2], 0, S[2][0], S[2][1], S[2][2], 0, 0, 0, 0, 1);
  if (m.determinant() < 0) m.elements[0] *= -1, m.elements[1] *= -1, m.elements[2] *= -1;
  return new THREE.Quaternion().setFromRotationMatrix(m);
}

// ---------- hands ----------
class Hand {
  constructor() {
    this.fpt = new OneEuro(); this.fsize = new OneEuro(1.5, 0.05);
    this.fhpt = new OneEuro(0.7, 0.004); this.fhsize = new OneEuro(0.5, 0.01); this.fhrot = new OneEuro(0.6, 0.05);
    Object.assign(this, { raw: false, gripped: false, since: 0, holding: false, armed: false, part: null,
      praw: false, pinched: false, psince: 0, menuUsed: false, t: 0, squeeze: 0 });
  }
  update(lmN, wl, t) {  // lmN: 21 mirrored, normalised landmarks; wl: 21 mirrored world landmarks
    const lm = lmN.map(([x, y]) => [x * 1280, y * 1280 * video.videoHeight / video.videoWidth]);
    const d = (a, b) => Math.hypot(lm[a][0] - lm[b][0], lm[a][1] - lm[b][1]);
    const palmN = PALM.reduce((s, i) => [s[0] + lmN[i][0] / 5, s[1] + lmN[i][1] / 5], [0, 0]);
    const palm = [palmN[0] * W, palmN[1] * H];
    this.cursor = new THREE.Vector2(Math.min(W, Math.max(0, W / 2 + (palm[0] - W / 2) * MOVE_GAIN)),
      Math.min(H, Math.max(0, H / 2 + (palm[1] - H / 2) * MOVE_GAIN)));
    const reach = TIPS.reduce((s, tip, k) => s + d(tip, 0) / (d(KNUCKLES[k], 0) + 1e-6), 0) / 4;
    const raw = reach < (this.gripped ? GRIP_OFF : GRIP_ON);
    if (reach > GRIP_OFF) this.armed = true;  // must be seen open first, so an already-closed fist can't grab
    if (raw !== this.raw) { this.raw = raw; this.since = t; }
    if (raw !== this.gripped && t - this.since >= (raw ? HOLD_ON : HOLD_OFF)) {
      this.gripped = raw;
      this.part = raw && this.armed ? pick(this.cursor) : null;
      this.holding = this.part !== null;
      this.armed = false; this.gripReach = reach;
    }
    const size = d(0, 9) + 1e-6;
    const relaxed = [[12, 9], [16, 13], [20, 17]].filter(([tip, k]) => d(tip, 0) > 1.6 * d(k, 0)).length;
    const praw = relaxed >= 2 && !this.gripped && d(4, 8) / size < (this.pinched ? PINCH_OFF : PINCH_ON);
    if (praw !== this.praw) { this.praw = praw; this.psince = t; }
    if (praw !== this.pinched && t - this.psince >= (praw ? HOLD_ON : HOLD_OFF)) this.pinched = praw;
    const c = this.fpt.filter([this.cursor.x, this.cursor.y], t);
    this.pt = new THREE.Vector2(c[0], c[1]);
    this.size = this.fsize.filter([size], t)[0];
    this.hpt = new THREE.Vector2(...this.fhpt.filter(palm, t));
    this.hsize = this.fhsize.filter([size], t)[0];
    const q = handFrame(wl), f = this.fhrot.filter([q.x, q.y, q.z, q.w], t);
    this.hrot = new THREE.Quaternion(...f).normalize();
    const base = this.gripReach ?? GRIP_ON;
    this.squeeze = Math.min(1, Math.max(0, (base - 0.05 - reach) / (base - 0.9)));
    this.t = t;
  }
}

// The mouse acts like one more hand: drag a part to carry it, right-drag for the menu.
const mouse = { pt: new THREE.Vector2(-100, -100), cursor: new THREE.Vector2(-100, -100), hpt: new THREE.Vector2(), hsize: 1,
  hrot: new THREE.Quaternion(), holding: false, gripped: false, raw: true, part: null, pinched: false, menuUsed: false,
  squeeze: 0, isMouse: true, orbit: null, seen: false };

// ---------- state ----------
const tracked = new Map();
let holders = [], anchor = null, menu = null, history = [], selected = null, inspectorOn = true;
let style = 0, appearance = 0, showMeasure = false, exploded = false, grabMode = 0, eyeOn = true;
let headZero = [0.5, 0.5], headFilter = new OneEuro();
const now = () => performance.now() / 1000;
const labels = () => MENU.map((m) => m === "Explode" ? (exploded ? "Assemble" : "Explode") : m);

function remember() {
  history.push({ pos: goal.pos.clone(), scale: goal.scale, quat: goal.quat.clone(), off: parts.map((p) => p.target.clone()) });
  if (history.length > 30) history.shift();
}

function run(cmd, at) {  // marking-menu commands; returns the message to flash
  if (cmd === "Undo") {
    const s = history.pop();
    if (!s) return "Nothing to undo";
    goal.pos.copy(s.pos); goal.scale = s.scale; goal.quat.copy(s.quat);
    parts.forEach((p, i) => p.target.copy(s.off[i])); ease = EXPLODE_EASE;
    return "Undone";
  }
  if (cmd === "Home") { remember(); goal.pos.copy(HOME.pos); goal.scale = HOME.scale; goal.quat.copy(HOME.quat); return "Home view"; }
  if (cmd === "Align") { remember(); goal.quat.copy(nearestAxis(goal.quat)); return "Aligned to axes"; }
  if (cmd === "Display") { style = (style + 1) % STYLES.length; applyLook(); return "Display: " + STYLES[style]; }
  if (cmd === "Explode" || cmd === "Assemble") {
    remember(); exploded = cmd === "Explode"; ease = EXPLODE_EASE;
    parts.forEach((p) => exploded ? p.target.copy(p.explode) : p.target.set(0, 0, 0));
    return exploded ? "Exploded view" : "Assembled";
  }
  if (cmd === "Info") { showInspector(!inspectorOn); return inspectorOn ? "Inspector open" : "Inspector closed"; }
  if (cmd === "Measure") { showMeasure = !showMeasure; return "Measure " + (showMeasure ? "on" : "off"); }
  if (cmd === "Grab mode") { grabMode = (grabMode + 1) % 3; return "Grab: " + ["whole sections", "single parts", "the whole rocket"][grabMode]; }
  if (cmd === "Zoom in" || cmd === "Zoom out") {
    remember(); zoomAt(at || new THREE.Vector2(W / 2, H / 2), cmd === "Zoom in" ? ZOOM_STEP : 1 / ZOOM_STEP);
    return cmd === "Zoom in" ? "Zoomed in" : "Zoomed out";
  }
  if (cmd === "Appearance") { appearance = (appearance + 1) % Object.keys(APPEARANCES).length; applyLook(); return "Appearance: " + Object.keys(APPEARANCES)[appearance]; }
}

function applyLook() {
  const override = Object.values(APPEARANCES)[appearance];
  for (const p of parts) for (const m of p.meshes) {
    m.material.wireframe = style === 2;
    m.material.color.copy(override === null ? m.material.userData.color : new THREE.Color(override));
    if (style === 1 && !m.userData.edges) {
      m.userData.edges = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry, 30), new THREE.LineBasicMaterial({ color: 0x232323 }));
      m.add(m.userData.edges);
    }
    if (m.userData.edges) m.userData.edges.visible = style === 1;
  }
}

function setGhost(group) {  // translucent copies of held parts at their assembled place
  ghosts.clear();
  if (!group) return;
  for (const i of group) for (const m of parts[i].meshes) {
    const g = new THREE.Mesh(m.geometry, new THREE.MeshBasicMaterial({ color: 0xaaaaaa, transparent: true, opacity: 0.18, depthWrite: false }));
    m.updateWorldMatrix(true, false);  // its placement inside the rocket, minus the part's current offset
    g.matrixAutoUpdate = false;
    g.matrix.copy(new THREE.Matrix4().copy(model.matrixWorld).invert().multiply(m.matrixWorld)).premultiply(
      new THREE.Matrix4().makeTranslation(parts[i].holder.position.clone().negate()));
    ghosts.add(g);
  }
}

// How far a holding hand has carried something at world depth z: screen motion plus a dead-zoned push / pull.
function moved(hd, pt0, size0, z) {
  const f = (EYE_DIST - z) / EYE_DIST;
  let ratio = Math.log(hd.hsize / size0);
  ratio = Math.sign(ratio) * Math.max(0, Math.abs(ratio) - DEPTH_DEADZONE);
  return new THREE.Vector3((hd.hpt.x - pt0.x) * HOLD_MOVE * pxw() * f, -(hd.hpt.y - pt0.y) * HOLD_MOVE * pxw() * f,
    -(EYE_DIST - z) * (Math.exp(ratio * HOLD_DEPTH * DEPTH_GAIN) - 1));
}

function nearHome(group) { return group && offsetPx(group[0]) < SNAP_PX; }

function regrip(nowHolding, t) {  // hands joined or left: settle the last hold, then re-anchor on the current state
  if (anchor && anchor.group && nearHome(anchor.group)) {
    const moved = anchor.group.some((i) => parts[i].holder.position.length() > 1e-3);
    anchor.group.forEach((i) => parts[i].target.set(0, 0, 0)); ease = EXPLODE_EASE;
    if (moved) flash("Seated " + nameOf(anchor.group[0]));
  }
  if (nowHolding.length && !holders.length) remember();
  holders = nowHolding;
  let group = null, z = pose.pos.z;
  if (holders.length === 1 && grabMode !== 2) { group = groupOf(holders[0].part); z = partWorldZ(holders[0].part); ease = PART_EASE; }
  anchor = { pos: goal.pos.clone(), scale: goal.scale, quat: goal.quat.clone(), off: parts.map((p) => p.target.clone()), group, z,
    hands: holders.map((h) => ({ pt: (h.isMouse ? h.downPt : h.hpt).clone(), size: h.hsize, rot: h.hrot.clone() })) };
  setGhost(group);
}

function steer(t) {  // turn the current hold into targets for the parts or the rocket
  const all = (tour.on ? demoHands : [...tracked.values()]).filter((h) => h.holding).sort((a, b) => a.pt.x - b.pt.x);
  const nowHolding = all.length ? all.slice(0, 2) : mouse.holding && !tour.on ? [mouse] : [];
  if (nowHolding.map((h) => h === mouse ? "m" : h.key).join() !== holders.map((h) => h === mouse ? "m" : h.key).join()) regrip(nowHolding, t);
  if (holders.some((h) => !h.raw)) return;  // fingers starting to open: freeze, so letting go can't nudge anything
  if (holders.length === 1 && !anchor.group) {  // whole-rocket mode: one hand carries and turns the rocket
    const h = holders[0], a = anchor.hands[0];
    goal.pos.copy(anchor.pos).add(moved(h, a.pt, a.size, anchor.z));
    goal.quat.copy(fromRotvec(deadzone(rotvec(h.hrot.clone().multiply(a.rot.clone().invert())), ROT_DEADZONE)).multiply(anchor.quat));
  } else if (holders.length === 1) {
    const h = holders[0], a = anchor.hands[0];
    const d = moved(h, a.pt, a.size, anchor.z).applyQuaternion(pose.quat.clone().invert()).divideScalar(pose.scale);
    for (const i of anchor.group) parts[i].target.copy(anchor.off[i]).add(d);
  } else if (holders.length === 2) {
    const [ha, hb] = holders, [a, b] = anchor.hands;
    const mid = moved(ha, a.pt, a.size, anchor.z).add(moved(hb, b.pt, b.size, anchor.z)).multiplyScalar(0.5);
    const v0 = b.pt.clone().sub(a.pt), v = hb.hpt.clone().sub(ha.hpt);
    let spread = v.length() - v0.length();
    spread = Math.sign(spread) * Math.max(0, Math.abs(spread) - STRETCH_DEADZONE);
    const roll = new THREE.Vector3(0, 0, -(Math.atan2(v.y, v.x) - Math.atan2(v0.y, v0.x)));  // screen y is down
    const tilt = rotvec(ha.hrot.clone().multiply(a.rot.clone().invert())).add(rotvec(hb.hrot.clone().multiply(b.rot.clone().invert()))).multiplyScalar(0.5);
    const turn = fromRotvec(deadzone(roll.add(tilt), ROT_DEADZONE));
    goal.pos.copy(anchor.pos).add(mid);
    goal.scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, anchor.scale * (v0.length() + spread * HOLD_MOVE) / Math.max(v0.length(), 1)));
    goal.quat.copy(turn.multiply(anchor.quat));
  }
}

function menuStep(t) {
  const hands = tour.on ? demoHands : [...tracked.values(), mouse];
  if (!menu) {  // a fresh pinch (not while holding) opens the marking menu at that pointer
    for (const h of hands) if (h.pinched && !h.menuUsed && !h.holding) {
      const at = h.isMouse ? h.downPt : h.pt;
      const c = new THREE.Vector2(Math.min(Math.max(at.x, MENU_RADIUS + 60), W - MENU_RADIUS - 60),
        Math.min(Math.max(at.y, MENU_RADIUS + 60), H - MENU_RADIUS - 60));
      menu = { hand: h, centre: c, origin: (h.isMouse ? h.downPt : h.pt).clone(), opened: t, sel: null }; h.menuUsed = true; break;
    }
  } else {
    const h = menu.hand;
    if (!hands.includes(h)) menu = null;
    else if (h.pinched) {
      const v = h.pt.clone().sub(menu.origin);
      menu.sel = v.length() < MENU_DEAD ? null : ((Math.round((Math.atan2(v.y, v.x) * 180 / Math.PI + 90) / STEP) % MENU.length) + MENU.length) % MENU.length;
    } else { flash(menu.sel === null ? "Cancelled" : run(labels()[menu.sel], menu.origin)); menu = null; }
  }
  for (const h of hands) if (!h.pinched) h.menuUsed = false;
}

// ---------- camera tracking ----------
const video = $("video");
let handLandmarker = null, faceLandmarker = null, lastVideoTime = -1, trackFps = 0, frameNo = 0, faceSeen = false;

let cameraError = null;
async function startTracking() {
  $("notice").style.display = "none";
  setCam("STARTING", false);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, facingMode: "user" } });
    video.srcObject = stream;
    await video.play();
    const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm");
    const base = "https://storage.googleapis.com/mediapipe-models/";
    handLandmarker = await HandLandmarker.createFromOptions(fs, { baseOptions: {
      modelAssetPath: base + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", delegate: "GPU" },
      runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.6 });
    faceLandmarker = await FaceLandmarker.createFromOptions(fs, { baseOptions: {
      modelAssetPath: base + "face_landmarker/face_landmarker/float16/1/face_landmarker.task", delegate: "GPU" },
      runningMode: "VIDEO", numFaces: 1 });
    cameraError = null;
    setCam("LIVE", true);
  } catch (e) {
    console.warn(e);
    cameraError = e.name || e.message;
    setCam("OFF", false);
    showNotice();
  }
}
function setCam(text, live) {
  $("chipCam").innerHTML = `CAMERA <b>${text}</b>`;
  $("chipCam").classList.toggle("live", live);
}
function showNotice() {  // only once the tour is out of the way
  if (!cameraError || tour.on) return;
  $("noticeText").innerHTML = `The camera isn't available (<span class="mono">${cameraError}</span>). Hand tracking needs camera
    access; everything else works with the mouse.`;
  $("notice").style.display = "block";
}
$("noticeRetry").onclick = startTracking;
$("noticeMouse").onclick = () => { $("notice").style.display = "none"; cameraError = null; };

function track(t) {
  if (!handLandmarker || video.readyState < 2 || video.currentTime === lastVideoTime) return false;
  lastVideoTime = video.currentTime;
  const ts = performance.now();
  const res = handLandmarker.detectForVideo(video, ts);
  const sides = res.handedness || res.handednesses || [];
  (res.landmarks || []).forEach((lms, k) => {
    const key = sides[k]?.[0]?.categoryName || "hand" + k;
    const lmN = lms.map((p) => [1 - p.x, p.y]);                         // mirrored, like a mirror
    const wl = res.worldLandmarks[k].map((p) => [-p.x, p.y, -p.z]);
    if (!tracked.has(key)) { const h = new Hand(); h.key = key; tracked.set(key, h); }
    tracked.get(key).update(lmN, wl, t);
  });
  for (const [k, h] of tracked) if (t - h.t > 0.3) tracked.delete(k);  // forget hands only after a short absence
  if (faceLandmarker && frameNo++ % 2 === 0) {
    const f = faceLandmarker.detectForVideo(video, ts).faceLandmarks?.[0];
    faceSeen = !!f;
    if (f) {
      const head = headFilter.filter([1 - (f[33].x + f[263].x) / 2, (f[33].y + f[263].y) / 2], t);
      if (eyeOn) eye.set((head[0] - headZero[0]) * HEAD_GAIN * W / 1280 * pxw(), -(head[1] - headZero[1]) * HEAD_GAIN * W / 1280 * pxw());
    }
  }
  trackFps = 0.9 * trackFps + 0.1 / Math.max(t - (track.last || t - 0.033), 1e-3); track.last = t;
  return true;
}

// ---------- mouse ----------
const mpt = (e) => new THREE.Vector2(e.clientX, e.clientY);
const sceneEl = $("scene");
sceneEl.addEventListener("contextmenu", (e) => e.preventDefault());
sceneEl.addEventListener("pointerdown", (e) => {
  if (tour.on) return;
  sceneEl.setPointerCapture(e.pointerId);
  mouse.seen = true; mouse.pt = mouse.cursor = mpt(e); mouse.hpt = mpt(e); mouse.downPt = mpt(e);
  if (e.button === 2) { mouse.pinched = true; return; }
  const p = pick(mouse.pt);
  if (p !== null) { mouse.part = p; mouse.holding = mouse.gripped = true; }
  else mouse.orbit = { pt: mpt(e), quat: goal.quat.clone() };
});
sceneEl.addEventListener("pointermove", (e) => {
  mouse.seen = true; mouse.pt = mouse.cursor = mpt(e); mouse.hpt = mpt(e);
  if (mouse.orbit) {
    const d = mpt(e).sub(mouse.orbit.pt);
    goal.quat.copy(new THREE.Quaternion().setFromEuler(new THREE.Euler(d.y * 0.008, d.x * 0.008, 0)).multiply(mouse.orbit.quat));
  }
});
sceneEl.addEventListener("pointerup", (e) => {
  if (e.button === 2) { mouse.pinched = false; return; }
  mouse.pt = mouse.cursor = mouse.hpt = mpt(e);
  const click = mouse.downPt && mouse.downPt.distanceTo(mpt(e)) < 4;
  if (mouse.holding) {
    if (click) selected = mouse.part;  // a click (no drag) selects the part for the inspector
    steer(now());                      // place it exactly where the drag ended before letting go
  } else if (click && mouse.orbit) selected = null;
  mouse.holding = mouse.gripped = false; mouse.part = null; mouse.orbit = null;
});
sceneEl.addEventListener("pointerleave", () => { mouse.seen = false; });
sceneEl.addEventListener("wheel", (e) => { e.preventDefault(); if (!tour.on) zoomAt(mpt(e), Math.exp(-e.deltaY * 0.0015)); }, { passive: false });

addEventListener("keydown", (e) => {
  if (e.key === "r") {
    goal.pos.copy(HOME.pos); goal.scale = HOME.scale; goal.quat.copy(HOME.quat);
    parts.forEach((p) => p.target.set(0, 0, 0)); ease = EXPLODE_EASE; exploded = false;
  }
  if (e.key === "c") {
    if (headFilter.x) headZero = headFilter.x.slice();
    eye.set(0, 0);
  }
  if (e.key === "e") { eyeOn = !eyeOn; eye.set(0, 0); }
  if (e.key === "+" || e.key === "=") zoomAt(new THREE.Vector2(W / 2, H / 2), 1.25);
  if (e.key === "-" || e.key === "_") zoomAt(new THREE.Vector2(W / 2, H / 2), 0.8);
  if (e.key === "g") flash(run("Grab mode"));
  if (e.key === "i") showInspector(!inspectorOn);
});

// ---------- drawing the 2D layer ----------
const BLUE = "#4c90f0", BLUE2 = "#2d72d2";
const ARROW = [[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]];
function drawPointer(pt, size, state, badge) {
  if (state === "grab") size *= 0.85;
  const path = (dx, dy) => { ctx.beginPath(); ARROW.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](pt.x + x * size + dx, pt.y + y * size + dy)); ctx.closePath(); };
  path(2, 3); ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.fill();
  path(0, 0); ctx.fillStyle = { idle: "#f6f7f9", hover: "#8abbff", grab: BLUE }[state]; ctx.fill();
  ctx.lineWidth = state === "grab" ? 2 : 1.2; ctx.strokeStyle = "#111418"; ctx.stroke();
  if (badge) {  // the gesture a demo hand is making
    ctx.font = "600 10px ui-monospace, Menlo, monospace";
    const w = ctx.measureText(badge).width + 10, x = pt.x - w / 2 + 6, y = pt.y - 24;
    ctx.fillStyle = BLUE2; ctx.fillRect(x, y, w, 16);
    ctx.fillStyle = "#fff"; ctx.fillText(badge, x + 5, y + 11.5);
  }
}
function drawLabel(text, pt) {
  ctx.font = "12px -apple-system, sans-serif";
  const w = ctx.measureText(text).width, x = pt.x + 22, y = pt.y + 34;
  ctx.fillStyle = "rgba(28,33,39,.95)"; ctx.fillRect(x - 7, y - 14, w + 14, 20);
  ctx.fillStyle = BLUE; ctx.fillRect(x - 7, y - 14, 2, 20);
  ctx.fillStyle = "#f6f7f9"; ctx.fillText(text, x, y);
}
function drawMenu(t) {
  const grow = Math.min(1, (t - menu.opened) / 0.12), r = MENU_RADIUS * (0.6 + 0.4 * grow), c = menu.centre;
  ctx.fillStyle = `rgba(17,20,24,${0.72 * grow})`; ctx.beginPath(); ctx.arc(c.x, c.y, r + 52, 0, 7); ctx.fill();
  ctx.strokeStyle = "rgba(56,62,71,.9)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(c.x, c.y, r + 52, 0, 7); ctx.stroke();
  ctx.beginPath(); ctx.arc(c.x, c.y, MENU_DEAD, 0, 7); ctx.stroke();
  ctx.font = "600 10px ui-monospace, Menlo, monospace"; ctx.fillStyle = "#738091"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(menu.sel === null ? "CANCEL" : "RELEASE", c.x, c.y);
  ctx.font = "12px -apple-system, sans-serif";
  if (menu.sel !== null) {
    const a = (-90 + STEP * menu.sel) * Math.PI / 180;
    ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(c.x + Math.cos(a) * MENU_DEAD, c.y + Math.sin(a) * MENU_DEAD);
    ctx.lineTo(c.x + Math.cos(a) * (r - 28), c.y + Math.sin(a) * (r - 28)); ctx.stroke();
  }
  labels().forEach((label, i) => {
    const a = (-90 + STEP * i) * Math.PI / 180, x = c.x + Math.cos(a) * r, y = c.y + Math.sin(a) * r;
    const w = ctx.measureText(label).width + 22, on = i === menu.sel;
    ctx.fillStyle = on ? BLUE2 : "#252a31"; ctx.fillRect(x - w / 2, y - 13, w, 26);
    ctx.strokeStyle = on ? BLUE : "#383e47"; ctx.lineWidth = 1; ctx.strokeRect(x - w / 2 + 0.5, y - 12.5, w - 1, 25);
    ctx.fillStyle = on ? "#fff" : "#dce0e5"; ctx.fillText(label, x, y + 1);
  });
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
}
function drawMeasure() {  // bounding box of the parts in the rocket's own frame, in millimetres
  const box = new THREE.Box3(), tmp = new THREE.Box3();
  model.updateMatrixWorld(true);
  const inv = new THREE.Matrix4().copy(model.matrixWorld).invert();
  for (const p of parts) for (const m of p.meshes) {
    if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
    box.union(tmp.copy(m.geometry.boundingBox).applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, m.matrixWorld)));
  }
  const lo = box.min, hi = box.max;
  const corner = (i) => model.localToWorld(new THREE.Vector3(i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z));
  const pts = [...Array(8)].map((_, i) => toScreen(corner(i)));
  ctx.strokeStyle = "#4c90f0"; ctx.lineWidth = 1;
  for (let i = 0; i < 8; i++) for (let k = 0; k < 3; k++) if (!(i >> k & 1)) {
    ctx.beginPath(); ctx.moveTo(pts[i].x, pts[i].y); ctx.lineTo(pts[i | 1 << k].x, pts[i | 1 << k].y); ctx.stroke();
  }
  const size = box.getSize(new THREE.Vector3()).multiplyScalar(1000);
  ctx.font = "12px ui-monospace, Menlo, monospace"; ctx.fillStyle = "#8abbff";
  ["x", "y", "z"].forEach((ax, k) => {
    const a = pts[0], b = pts[1 << k];
    ctx.fillText(`${ax.toUpperCase()} ${size[ax].toFixed(0)} mm`, (a.x + b.x) / 2 + 6, (a.y + b.y) / 2 - 6);
  });
}

// ---------- panels: object explorer and inspector ----------
function buildTree() {
  const tree = $("tree");
  tree.innerHTML = "";
  const sectionsSeen = [...new Set(parts.map((p) => p.group))];
  for (const g of sectionsSeen) {
    const members = parts.map((p, i) => i).filter((i) => parts[i].group === g);
    tree.insertAdjacentHTML("beforeend", `<div class="sec"><span class="label">${g}</span><span class="mono" style="color:var(--dim);font-size:11px">${members.length}</span></div>`);
    for (const i of members) {
      const row = document.createElement("div");
      row.className = "row";
      row.innerHTML = `<span class="id">${parts[i].id}</span><span class="nm">${parts[i].name}</span><span class="dot"></span>`;
      row.onclick = () => { selected = selected === i ? null : i; if (!inspectorOn) showInspector(true); };
      row.onmouseenter = () => { treeHover = i; };
      row.onmouseleave = () => { if (treeHover === i) treeHover = null; };
      parts[i].row = row;
      tree.appendChild(row);
    }
  }
  setText("partCount", `${parts.length} parts`);
}
let treeHover = null;

function showInspector(on) {
  inspectorOn = on;
  $("inspector").classList.toggle("hidden", !on);
  $("btnInfo").classList.toggle("primary", on);
}
$("btnInfo").onclick = () => showInspector(!inspectorOn);
$("btnCloseInfo").onclick = () => showInspector(false);

const fmt = (v, unit = "") => v === null || v === undefined || v === "" ? "—" : `${v}${unit}`;
let inspKey = "";
function renderInspector(subject) {
  const out = subject !== null && parts[subject].holder.position.length() > 1e-3;
  const key = subject === null ? "rocket" + exploded : subject + ":" + out;
  if (key === inspKey) return;
  inspKey = key;
  const el = $("insp");
  if (subject === null) {
    const a = INFO.analysis || {};
    el.innerHTML = `<span class="tag">ASSEMBLY</span><h2>MVP-1 sport rocket</h2>
      <div class="sub">${parts.length} components · ${new Set(parts.map((p) => p.group)).size} sections · ${exploded ? "exploded" : "assembled"}</div>
      <p>Single-stage sport rocket with a GPS-tracked avionics bay and single parachute recovery. Hover or click any
      component to see what it does and what it's made of.</p>
      <table class="kv">
        <tr><td>Length</td><td>1060 mm</td></tr><tr><td>Body diameter</td><td>56 mm</td></tr>
        <tr><td>Liftoff mass</td><td>${fmt(a.liftoff_g, " g")}</td></tr><tr><td>Dry mass</td><td>${fmt(a.dry_g, " g")}</td></tr>
        <tr><td>Motor</td><td>AeroTech H128W (certified, display model)</td></tr>
        <tr><td>Predicted apogee</td><td>${fmt(a.apogee_m, " m")}</td></tr>
        <tr><td>Max speed</td><td>${fmt(a.vmax, " m/s")} · Mach ${fmt(a.mach)}</td></tr>
        <tr><td>Stability</td><td>${fmt(a.stab0)} cal at liftoff</td></tr>
        <tr><td>Descent rate</td><td>${fmt(a.v30, " m/s")} (30 in chute)</td></tr>
      </table>`;
    return;
  }
  const p = parts[subject], f = p.info;
  const rows = [["Section", p.group], ["Material", f.material || p.material], ["Mass", f.mass_g ? f.mass_g + " g" : null],
    ["Envelope", f.size_mm ? `Ø ${f.size_mm[0]} × ${f.size_mm[1]} mm` : null], ["Station", f.station_mm !== undefined ? f.station_mm + " mm from nose tip" : null],
    ["Spec", f.spec], ["Note", f.note]].filter(([, v]) => v);
  el.innerHTML = `<span class="tag">${p.id}</span> <span class="tag ${out ? "o" : "g"}">${out ? "REMOVED" : "SEATED"}</span>
    <h2>${p.name}</h2><div class="sub">${p.group}</div><p>${f.description || ""}</p>
    <table class="kv">${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}</table>
    <div class="note">${selected === subject ? "Selected · click it again in the explorer to clear" : "Hovering · click to keep it here"}</div>`;
}

let panelT = 0;
function updatePanels(t, hovered) {
  const subject = holders.length === 1 && holders[0].part !== null ? holders[0].part : hovered ?? treeHover ?? selected;
  if (inspectorOn) renderInspector(subject);
  if (t - panelT < 0.1) return;
  panelT = t;
  parts.forEach((p, i) => {
    if (!p.row) return;
    p.row.classList.toggle("sel", i === selected);
    p.row.classList.toggle("hot", i === hovered && i !== selected);
    p.row.querySelector(".dot").classList.toggle("out", p.target.length() > 1e-4);
  });
  setText("chipGrab", GRAB_MODES[grabMode].toUpperCase());
  setText("chipView", exploded ? "EXPLODED" : "ASSEMBLED");
  setText("stTrack", handLandmarker ? `${trackFps.toFixed(0)} fps · ${tracked.size} hand${tracked.size === 1 ? "" : "s"}` : "off");
  setText("stRender", `${fps.toFixed(0)} fps`);
  setText("stEyes", !eyeOn ? "off" : faceSeen ? "tracking" : handLandmarker ? "no face" : "–");
  setText("stZoom", `${(pose.scale / HOME.scale).toFixed(1)}×`);
}

// ---------- onboarding tour: a demo hand performs each gesture in the live scene ----------
const demoHand = (key) => ({ key, pt: new THREE.Vector2(-100, -100), cursor: new THREE.Vector2(-100, -100), hpt: new THREE.Vector2(),
  hsize: 1, hrot: new THREE.Quaternion(), holding: false, gripped: false, raw: true, part: null, pinched: false, menuUsed: false,
  squeeze: 0, isDemo: true, visible: false, badge: "" });
const demoHands = [demoHand("demoA"), demoHand("demoB")];
const tour = { on: false, step: 0, t0: 0, ctx: {} };

function setDemo(h, pt, gesture) {  // move a demo hand and set its gesture: open, claw or pinch
  h.visible = true;
  h.pt = h.cursor = h.hpt = pt.clone();
  const claw = gesture === "claw", pinch = gesture === "pinch";
  if (claw && !h.gripped) { h.gripped = true; h.part = pick(pt); h.holding = h.part !== null; }
  if (!claw && h.gripped) { h.gripped = h.holding = false; h.part = null; }
  h.pinched = pinch;
  h.badge = gesture.toUpperCase();
}
const ease3 = (u) => u < 0 ? 0 : u > 1 ? 1 : u * u * (3 - 2 * u);
const lerp2 = (a, b, u) => a.clone().lerp(b, ease3(u));
const seg = (u, a, b) => (u - a) / (b - a);  // progress through [a, b] of the step
const partIndex = (id) => parts.findIndex((p) => p.id === id);
const partScreen = (i) => toScreen(parts[i].holder.localToWorld(parts[i].centre.clone()));
const homeScreen = (i) => toScreen(model.localToWorld(parts[i].centre.clone()));
function menuPoint(origin, cmd) {
  const a = (-90 + STEP * MENU.indexOf(cmd)) * Math.PI / 180;
  return origin.clone().add(new THREE.Vector2(Math.cos(a), Math.sin(a)).multiplyScalar(MENU_RADIUS * 0.8));
}
function instantReset({ explode = false } = {}) {  // put the scene in a known state at the start of a step
  goal.pos.copy(HOME.pos); goal.scale = HOME.scale; goal.quat.copy(HOME.quat);
  pose.pos.copy(HOME.pos); pose.scale = HOME.scale; pose.quat.copy(HOME.quat);
  exploded = explode; grabMode = 0; menu = null; holders = []; anchor = null; setGhost(null);
  parts.forEach((p) => { p.target.copy(explode ? p.explode : new THREE.Vector3()); p.holder.position.copy(p.target); });
  root.position.copy(pose.pos); root.quaternion.copy(pose.quat); root.scale.setScalar(pose.scale);
  root.updateMatrixWorld(true);
  demoHands.forEach((h) => { setDemo(h, new THREE.Vector2(-100, -100), "open"); h.visible = false; });
}

const ICON = {
  logo: `<svg width="44" height="44" viewBox="0 0 44 44"><rect x="12" y="12" width="20" height="20" transform="rotate(45 22 22)" fill="none" stroke="#4c90f0" stroke-width="3"/></svg>`,
  open: `<svg width="56" height="56" viewBox="0 0 56 56" fill="none" stroke="#4c90f0" stroke-width="3" stroke-linecap="round"><path d="M18 48 Q14 36 16 30 L16 26"/><path d="M38 48 Q42 38 42 30"/><path d="M21 30 V10"/><path d="M28 29 V6"/><path d="M35 30 V9"/><path d="M41 32 V15"/><path d="M16 30 L9 21"/><path d="M18 48 H38"/></svg>`,
  claw: `<svg width="56" height="56" viewBox="0 0 56 56" fill="none" stroke="#4c90f0" stroke-width="3" stroke-linecap="round"><path d="M17 48 Q13 38 15 30"/><path d="M39 48 Q43 40 42 32"/><path d="M20 30 Q19 16 26 16 Q30 18 27 24"/><path d="M27 29 Q27 12 34 13 Q38 16 34 22"/><path d="M34 30 Q35 16 41 18 Q44 22 40 26"/><path d="M15 31 Q8 26 12 20 Q16 22 17 26"/><path d="M17 48 H39"/></svg>`,
  pinch: `<svg width="56" height="56" viewBox="0 0 56 56" fill="none" stroke="#4c90f0" stroke-width="3" stroke-linecap="round"><path d="M20 50 Q16 40 18 32"/><path d="M40 50 Q44 40 42 32"/><path d="M18 32 Q12 24 20 18"/><path d="M24 30 Q22 18 22 18"/><circle cx="21" cy="17" r="3"/><path d="M30 31 V10"/><path d="M36 31 V12"/><path d="M42 32 V17"/><path d="M20 50 H40"/></svg>`,
  two: `<svg width="60" height="56" viewBox="0 0 60 56" fill="none" stroke="#4c90f0" stroke-width="3" stroke-linecap="round"><path d="M6 28 H18"/><path d="M42 28 H54"/><path d="M10 22 L4 28 L10 34"/><path d="M50 22 L56 28 L50 34"/><rect x="21" y="20" width="18" height="16" rx="2"/></svg>`,
  info: `<svg width="56" height="56" viewBox="0 0 56 56" fill="none" stroke="#4c90f0" stroke-width="3" stroke-linecap="round"><rect x="10" y="10" width="36" height="36" rx="2"/><path d="M28 24 V38"/><circle cx="28" cy="17" r="1.5" fill="#4c90f0"/></svg>`,
  go: `<svg width="56" height="56" viewBox="0 0 56 56" fill="none" stroke="#4c90f0" stroke-width="3" stroke-linecap="round"><circle cx="28" cy="28" r="18"/><path d="M24 20 L34 28 L24 36"/></svg>`,
};

const STEPS = [
  { glyph: "logo", label: "Welcome", title: "Take the MVP-1 rocket apart with your hands",
    text: "Sistine tracks your hands through the webcam so you can grab, inspect and reassemble every component of the rocket. This 60-second tour shows each gesture.",
    welcome: true, dur: 0 },
  { glyph: "open", label: "Point", title: "Hold up an open hand to point",
    text: "Your hand becomes a pointer. Hover over a part and its name appears.", dur: 3,
    setup(c) { instantReset(); c.nose = partIndex("NC-01"); c.from = new THREE.Vector2(W * 0.7, H * 0.78); },
    tick(u, c) { setDemo(demoHands[0], lerp2(c.from, partScreen(c.nose), seg(u, 0.05, 0.6)), "open"); } },
  { glyph: "claw", label: "Grab", title: "Claw your fingers to grab, then pull",
    text: "Bend your fingers as if gripping a ball. The part follows your hand; open your hand to let go and it stays put.", dur: 3.6,
    setup(c) { instantReset(); c.nose = partIndex("NC-01"); c.a = partScreen(c.nose); c.b = c.a.clone().add(new THREE.Vector2(150, -110)); },
    tick(u, c) {
      const h = demoHands[0];
      if (u < 0.2) setDemo(h, c.a, "open");
      else if (u < 0.82) setDemo(h, lerp2(c.a, c.b, seg(u, 0.28, 0.75)), "claw");
      else setDemo(h, c.b, "open");
    } },
  { glyph: "claw", label: "Reassemble", title: "Bring it back to snap it into place",
    text: "A ghost outline shows where the part belongs and turns green when you're close. Let go there and it seats itself.", dur: 3.6,
    setup(c) {
      instantReset(); c.nose = partIndex("NC-01");
      const g = groupOf(c.nose), off = new THREE.Vector3(0.09, 0.2, 0);
      g.forEach((i) => { parts[i].target.copy(off); parts[i].holder.position.copy(off); });
      root.updateMatrixWorld(true);
      c.a = partScreen(c.nose); c.b = homeScreen(c.nose);
    },
    tick(u, c) {
      const h = demoHands[0];
      if (u < 0.15) setDemo(h, c.a, "open");
      else if (u < 0.75) setDemo(h, lerp2(c.a, c.b, seg(u, 0.2, 0.68)), "claw");
      else setDemo(h, c.b, "open");
    } },
  { glyph: "pinch", label: "Menu", title: "Pinch thumb and index for the menu",
    text: "A ring of tools opens around your hand. Move toward one and release the pinch to run it. Release in the middle to cancel.", dur: 4,
    setup(c) { instantReset(); c.o = new THREE.Vector2(W * 0.5, H * 0.42); c.t = menuPoint(c.o, "Explode"); c.from = new THREE.Vector2(W * 0.62, H * 0.7); },
    tick(u, c) {
      const h = demoHands[0];
      if (u < 0.22) setDemo(h, lerp2(c.from, c.o, seg(u, 0, 0.18)), "open");
      else if (u < 0.75) setDemo(h, lerp2(c.o, c.t, seg(u, 0.4, 0.68)), "pinch");
      else setDemo(h, c.t, "open");
    } },
  { glyph: "info", label: "Inspect", title: "Inspect any component",
    text: "Choose Info in the menu (or the Inspector button) to see what each part does, what it's made of and where it sits.", dur: 4,
    setup(c) { instantReset({ explode: true }); showInspector(true); c.alt = partIndex("PB-07"); c.from = new THREE.Vector2(W * 0.5, H * 0.75); },
    tick(u, c) { setDemo(demoHands[0], lerp2(c.from, partScreen(c.alt), seg(u, 0.05, 0.45)), "open"); } },
  { glyph: "two", label: "Whole rocket", title: "Two hands hold the whole rocket",
    text: "Grab with both hands to carry and turn it; spread them apart to zoom in for detail. Or set Grab mode to whole rocket and use one hand.", dur: 4.4,
    setup(c) {
      instantReset(); const a = partScreen(partIndex("MA-01")), b = partScreen(partIndex("PB-01"));
      c.a = a.clone().add(new THREE.Vector2(-40, 0)); c.b = b.clone().add(new THREE.Vector2(20, 0));
      c.a2 = c.a.clone().add(new THREE.Vector2(-60, 25)); c.b2 = c.b.clone().add(new THREE.Vector2(60, -15));
    },
    tick(u, c) {
      const [ha, hb] = demoHands;
      const g = u < 0.18 || u > 0.86 ? "open" : "claw", k = seg(u, 0.25, 0.75);
      setDemo(ha, lerp2(c.a, c.a2, k), g); setDemo(hb, lerp2(c.b, c.b2, k), g);
    } },
  { glyph: "go", label: "Your turn", title: "You're ready",
    text: "Allow camera access and raise a hand. No camera? Use the mouse instead.", dur: 0, last: true,
    setup() { instantReset(); },
    extra: `<div class="keys"><b>Mouse</b><span>drag a part · drag empty space to turn · scroll to zoom · right-drag for the menu</span>
      <b>Head</b><span>move your head to look around the rocket</span>
      <b>Keys</b><span>+ / − zoom · g grab mode · i inspector · r reset · c recentre view · e eye tracking</span></div>` },
];

function startTour() {
  tour.on = true; $("notice").style.display = "none"; mouse.holding = false; mouse.orbit = null;
  gotoStep(0);
}
function endTour() {
  tour.on = false; $("tour").style.display = "none";
  instantReset(); demoHands.forEach((h) => { h.visible = false; });
  try { localStorage.setItem("sistine-toured", "1"); } catch {}
  showNotice();
}
function gotoStep(i) {
  tour.step = i; tour.t0 = now(); tour.ctx = {};
  const st = STEPS[i];
  demoHands.forEach((h) => { setDemo(h, new THREE.Vector2(-100, -100), "open"); h.visible = false; });
  if (st.setup) st.setup(tour.ctx);
  const el = $("tour");
  el.style.display = "block";
  el.classList.toggle("welcome", !!st.welcome);
  $("tourGlyph").innerHTML = ICON[st.glyph];
  $("tourStep").textContent = st.welcome ? "Onboarding" : `Step ${i} · ${st.label}`;
  $("tourTitle").textContent = st.title;
  $("tourText").textContent = st.text;
  $("tourExtra").innerHTML = st.extra || "";
  $("tourCount").textContent = st.welcome ? "" : `${i} / ${STEPS.length - 1}`;
  $("tourBack").style.display = i > 0 && !st.welcome ? "" : "none";
  $("tourSkip").style.display = st.last ? "none" : "";
  $("tourNext").textContent = st.welcome ? "Start tour" : st.last ? "Start building" : "Next";
  $("tourBar").style.width = "0";
}
function tourTick(t) {
  const st = STEPS[tour.step], el = t - tour.t0;
  if (!st.dur) { $("tourBar").style.width = st.last ? "100%" : "0"; return; }
  const u = Math.min(1, el / st.dur);
  st.tick(u, tour.ctx);
  $("tourBar").style.width = `${u * 100}%`;
  if (el > st.dur + 1.0) gotoStep(tour.step + 1);  // move on by itself after a short pause
}
$("tourNext").onclick = () => tour.step >= STEPS.length - 1 ? endTour() : gotoStep(tour.step + 1);
$("tourBack").onclick = () => gotoStep(Math.max(1, tour.step - 1));
$("tourSkip").onclick = endTour;
$("btnTour").onclick = startTour;

// ---------- main loop ----------
let lastT = now(), fps = 60;
function frame() {
  requestAnimationFrame(frame);
  const t = now(), dt = Math.min(t - lastT, 0.05);
  lastT = t;
  updateCamera();
  track(t);
  if (tour.on) tourTick(t);
  steer(t);
  menuStep(t);

  // ease everything toward its target: smooth and precise, never jumpy
  const kPose = 1 - Math.exp(-dt / POSE_EASE), kPart = 1 - Math.exp(-dt / ease), kEye = 1 - Math.exp(-dt / EYE_EASE);
  pose.pos.lerp(goal.pos, kPose); pose.scale += (goal.scale - pose.scale) * kPose; pose.quat.slerp(goal.quat, kPose);
  const squeeze = holders.length === 2 ? Math.max(...holders.map((h) => h.squeeze)) : 0;
  root.position.copy(pose.pos); root.quaternion.copy(pose.quat); root.scale.setScalar(pose.scale * (1 - 0.04 * squeeze));
  for (const p of parts) p.holder.position.lerp(p.target, kPart);
  shownEye.lerp(eye, kEye);
  updateCamera();

  // what each pointer is over, and highlight it
  const hands = tour.on ? demoHands.filter((h) => h.visible) : [...tracked.values()];
  if (mouse.seen && !tour.on) hands.push(mouse);
  const under = new Map(hands.map((h) => [h, h.holding ? h.part : h.gripped || h.orbit ? null : pick(h.cursor)]));
  const tint = new Map();
  if (holders.length < 2) for (const h of hands) { const p = under.get(h); if (p !== null) for (const j of groupOf(p)) tint.set(j, h.holding ? 0x1d3f73 : 0x14243a); }
  if (selected !== null && !tint.has(selected)) tint.set(selected, 0x12305c);
  if (treeHover !== null) tint.set(treeHover, 0x14243a);
  parts.forEach((p, i) => p.meshes.forEach((m) => m.material.emissive?.setHex(tint.get(i) ?? 0)));
  if (holders.length === 1 && anchor.group) {
    const close = nearHome(anchor.group);
    ghosts.children.forEach((g) => { g.material.color.setHex(close ? 0x72ca9b : 0x8abbff); g.material.opacity = close ? 0.35 : 0.16; });
    ghosts.visible = parts[anchor.group[0]].holder.position.length() * pose.scale / pxw() > 4;
  }
  renderer.render(scene, camera);

  ctx.clearRect(0, 0, W, H);
  if (showMeasure) drawMeasure();
  if (menu) drawMenu(t);
  let hovered = null;
  for (const h of hands) {
    const p = under.get(h);
    if (p !== null && hovered === null) hovered = p;
    if (menu && h === menu.hand) { if (!h.isMouse) drawPointer(menu.centre.clone().add(h.pt).sub(menu.origin), 1.6, "hover", h.badge); continue; }
    if (!h.isMouse) drawPointer(h.pt, 1.6, h.holding ? "grab" : p !== null ? "hover" : "idle", h.badge);
    if (p !== null && holders.length < 2) drawLabel(nameOf(p), h.pt);
  }
  sceneEl.style.cursor = mouse.holding ? "grabbing" : under.get(mouse) != null ? "grab" : "default";
  setText("hint", tour.on ? "Tutorial running · Skip tour to take control"
    : menu ? "Move toward an option and release to choose" : holders.length === 2 ? "Holding the rocket with both hands · spread to zoom"
    : holders.length && nearHome(anchor.group) ? "Release here to snap it back" : holders.length ? "Carrying · open your hand to let go"
    : grabMode === 2 ? "Claw the rocket to move it · pinch for the menu" : "Claw a part to pull it out · pinch for the menu · click a part to inspect");
  fps = 0.95 * fps + 0.05 / Math.max(dt, 1e-3);
  updatePanels(t, hovered);
}

loadRocket().then(() => {
  applyLook(); buildTree(); showInspector(innerWidth > 720); frame(); startTracking();
  let toured = false;
  try { toured = localStorage.getItem("sistine-toured") === "1"; } catch {}
  if (!toured) startTour();
}).catch((e) => { console.error(e); setText("hint", "Couldn't load the rocket: " + e.message); });
