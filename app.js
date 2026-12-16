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
const MENU_RADIUS = 165, MENU_DEAD = 45;
const HEAD_GAIN = 1400;                     // px of virtual eye movement per camera-width of head movement
const GRAB_MARGIN = 22;                     // px around a part that still count as touching it
const SNAP_PX = 40;                         // let go within this many px of its slot and a part snaps home
const PART_EASE = 0.07, EXPLODE_EASE = 0.3, POSE_EASE = 0.09, EYE_EASE = 0.03;
const PALM = [0, 5, 9, 13, 17], TIPS = [8, 12, 16, 20], KNUCKLES = [5, 9, 13, 17];
const MENU = ["Undo", "Home", "Zoom in", "Align", "Display", "Explode", "Measure", "Grab mode", "Zoom out", "Appearance"]; // clockwise from top
const STEP = 360 / MENU.length;            // degrees between menu options
const GRAB_MODES = ["sections", "parts", "whole rocket"];
const MIN_SCALE = 0.15, MAX_SCALE = 12, ZOOM_STEP = 1.6;
const STYLES = ["Shaded", "Shaded + edges", "Wireframe"];
const APPEARANCES = { Original: null, Clay: 0xe6aa78, Steel: 0x91a0af, "Red plastic": 0xd23232, Graphite: 0x3e4246 };
const SCREEN_H = 1.2;                       // world height of the screen plane (metres); the rocket is 1.06 m long
const EYE_DIST = 1.5 * SCREEN_H;            // eye to screen plane
const MODEL_DIR = "models/MVP-1/";

const $ = (id) => document.getElementById(id);
const status = $("status");
const say = (html) => { status.innerHTML = html; status.style.display = html ? "block" : "none"; };

// ---------- scene ----------
const renderer = new THREE.WebGLRenderer({ canvas: $("scene"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b222c);
scene.fog = new THREE.Fog(0x1b222c, 4, 14);
const camera = new THREE.PerspectiveCamera();
scene.add(new THREE.HemisphereLight(0xdde6ff, 0x3a3228, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(-1.5, 3, 2);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2, near: 0.5, far: 8 });
scene.add(sun);
const FLOOR_Y = -SCREEN_H * 0.36;
const grid = new THREE.GridHelper(30, 120, 0x5a6270, 0x3b4250);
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
let parts = [];  // {id, label, group, node, meshes, offset, target, explode}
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
    parts.push({ id: info.id, label: `${info.id} ${info.name}`, group: prettyGroup(info.assembly), holder, meshes,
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
let holders = [], anchor = null, menu = null, toast = ["", 0], history = [];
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
    if (moved) toast = ["Seated " + nameOf(anchor.group[0]), t + 1.4];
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
  const all = [...tracked.values()].filter((h) => h.holding).sort((a, b) => a.pt.x - b.pt.x);
  const nowHolding = all.length ? all.slice(0, 2) : mouse.holding ? [mouse] : [];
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
  const hands = [...tracked.values(), mouse];
  if (!menu) {  // a fresh pinch (not while holding) opens the marking menu at that pointer
    for (const h of hands) if (h.pinched && !h.menuUsed && !h.holding) {
      const at = h.isMouse ? h.downPt : h.pt;
      const c = new THREE.Vector2(Math.min(Math.max(at.x, MENU_RADIUS + 60), W - MENU_RADIUS - 60),
        Math.min(Math.max(at.y, MENU_RADIUS + 60), H - MENU_RADIUS - 60));
      menu = { hand: h, centre: c, origin: (h.isMouse ? h.downPt : h.pt).clone(), opened: t, sel: null }; h.menuUsed = true; break;
    }
  } else {
    const h = menu.hand;
    if (h !== mouse && ![...tracked.values()].includes(h)) menu = null;
    else if (h.pinched) {
      const v = h.pt.clone().sub(menu.origin);
      menu.sel = v.length() < MENU_DEAD ? null : ((Math.round((Math.atan2(v.y, v.x) * 180 / Math.PI + 90) / STEP) % MENU.length) + MENU.length) % MENU.length;
    } else { toast = [menu.sel === null ? "Cancelled" : run(labels()[menu.sel], menu.origin), t + 1.4]; menu = null; }
  }
  for (const h of hands) if (!h.pinched) h.menuUsed = false;
}

// ---------- camera tracking ----------
const video = $("video");
let handLandmarker = null, faceLandmarker = null, lastVideoTime = -1, trackFps = 0, frameNo = 0, faceSeen = false;

async function startTracking() {
  say("Starting the camera… allow access when your browser asks.<br><small>No camera? The mouse works too.</small>");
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
    say("");
  } catch (e) {
    console.warn(e);
    say(`Camera unavailable (${e.name || e.message}). You can still use the mouse.<br><button id="retry">Try the camera again</button>
      <button id="dismiss">Use the mouse</button>`);
    $("retry").onclick = startTracking;
    $("dismiss").onclick = () => say("");
  }
}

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
overlay.style.pointerEvents = "auto";
overlay.addEventListener("contextmenu", (e) => e.preventDefault());
overlay.addEventListener("pointerdown", (e) => {
  overlay.setPointerCapture(e.pointerId);
  mouse.seen = true; mouse.pt = mouse.cursor = mpt(e); mouse.hpt = mpt(e); mouse.downPt = mpt(e);
  if (e.button === 2) { mouse.pinched = true; return; }
  const p = pick(mouse.pt);
  if (p !== null) { mouse.part = p; mouse.holding = mouse.gripped = true; }
  else mouse.orbit = { pt: mpt(e), quat: goal.quat.clone() };
});
overlay.addEventListener("pointermove", (e) => {
  mouse.seen = true; mouse.pt = mouse.cursor = mpt(e); mouse.hpt = mpt(e);
  if (mouse.orbit) {
    const d = mpt(e).sub(mouse.orbit.pt);
    goal.quat.copy(new THREE.Quaternion().setFromEuler(new THREE.Euler(d.y * 0.008, d.x * 0.008, 0)).multiply(mouse.orbit.quat));
  }
});
overlay.addEventListener("pointerup", (e) => {
  if (e.button === 2) mouse.pinched = false;
  else {
    mouse.pt = mouse.cursor = mouse.hpt = mpt(e);
    if (mouse.holding) steer(now());  // place it exactly where the drag ended before letting go
    mouse.holding = mouse.gripped = false; mouse.part = null; mouse.orbit = null;
  }
});
overlay.addEventListener("pointerleave", () => { mouse.seen = false; });
overlay.addEventListener("wheel", (e) => { e.preventDefault(); zoomAt(mpt(e), Math.exp(-e.deltaY * 0.0015)); }, { passive: false });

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
  if (e.key === "h") $("help").classList.toggle("hidden");
  if (e.key === "+" || e.key === "=") zoomAt(new THREE.Vector2(W / 2, H / 2), 1.25);
  if (e.key === "-" || e.key === "_") zoomAt(new THREE.Vector2(W / 2, H / 2), 0.8);
  if (e.key === "g") toast = [run("Grab mode"), now() + 1.4];
});

// ---------- drawing the 2D layer ----------
const ARROW = [[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]];
function drawPointer(pt, size, state) {
  if (state === "grab") size *= 0.85;
  const path = (dx, dy) => { ctx.beginPath(); ARROW.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](pt.x + x * size + dx, pt.y + y * size + dy)); ctx.closePath(); };
  path(2, 3); ctx.fillStyle = "rgba(20,20,20,.8)"; ctx.fill();
  path(0, 0); ctx.fillStyle = { idle: "#f5f5f5", hover: "#ffebaa", grab: "#ffc800" }[state]; ctx.fill();
  ctx.lineWidth = state === "grab" ? 2 : 1; ctx.strokeStyle = "#191919"; ctx.stroke();
}
function drawLabel(text, pt) {
  ctx.font = "13px -apple-system, sans-serif";
  const w = ctx.measureText(text).width, x = pt.x + 22, y = pt.y + 34;
  ctx.fillStyle = "rgba(33,36,40,.9)"; ctx.fillRect(x - 6, y - 15, w + 12, 21);
  ctx.fillStyle = "#ebebeb"; ctx.fillText(text, x, y);
}
function drawMenu(t) {
  const grow = Math.min(1, (t - menu.opened) / 0.12), r = MENU_RADIUS * (0.6 + 0.4 * grow), c = menu.centre;
  ctx.fillStyle = `rgba(22,24,28,${0.55 * grow})`; ctx.beginPath(); ctx.arc(c.x, c.y, r + 48, 0, 7); ctx.fill();
  ctx.strokeStyle = "#5a5a5a"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(c.x, c.y, MENU_DEAD, 0, 7); ctx.stroke();
  ctx.font = "14px -apple-system, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  if (menu.sel !== null) {
    const a = (-90 + STEP * menu.sel) * Math.PI / 180;
    ctx.strokeStyle = "#ffaa00"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(c.x, c.y);
    ctx.lineTo(c.x + Math.cos(a) * (r - 30), c.y + Math.sin(a) * (r - 30)); ctx.stroke();
  }
  labels().forEach((label, i) => {
    const a = (-90 + STEP * i) * Math.PI / 180, x = c.x + Math.cos(a) * r, y = c.y + Math.sin(a) * r;
    const w = ctx.measureText(label).width + 20, on = i === menu.sel;
    ctx.fillStyle = on ? "#ff9600" : "#373a3e"; ctx.fillRect(x - w / 2, y - 14, w, 28);
    ctx.strokeStyle = on ? "#fff" : "#64696e"; ctx.lineWidth = 1; ctx.strokeRect(x - w / 2, y - 14, w, 28);
    ctx.fillStyle = on ? "#fff" : "#dcdcdc"; ctx.fillText(label, x, y + 1);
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
  ctx.strokeStyle = "#00dcff"; ctx.lineWidth = 1;
  for (let i = 0; i < 8; i++) for (let k = 0; k < 3; k++) if (!(i >> k & 1)) {
    ctx.beginPath(); ctx.moveTo(pts[i].x, pts[i].y); ctx.lineTo(pts[i | 1 << k].x, pts[i | 1 << k].y); ctx.stroke();
  }
  const size = box.getSize(new THREE.Vector3()).multiplyScalar(1000);
  ctx.font = "13px -apple-system, sans-serif"; ctx.fillStyle = "#78e6ff";
  ["x", "y", "z"].forEach((ax, k) => {
    const a = pts[0], b = pts[1 << k];
    ctx.fillText(`${ax.toUpperCase()} ${size[ax].toFixed(0)} mm`, (a.x + b.x) / 2 + 6, (a.y + b.y) / 2 - 6);
  });
}

// ---------- main loop ----------
let lastT = now(), fps = 60;
function frame() {
  requestAnimationFrame(frame);
  const t = now(), dt = Math.min(t - lastT, 0.05);
  lastT = t;
  updateCamera();
  track(t);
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
  const hands = [...tracked.values()];
  if (mouse.seen) hands.push(mouse);
  const under = new Map(hands.map((h) => [h, h.holding ? h.part : h.gripped || h.orbit ? null : pick(h.cursor)]));
  const tint = new Map();
  if (holders.length < 2) for (const h of hands) { const p = under.get(h); if (p !== null) for (const j of groupOf(p)) tint.set(j, h.holding ? 0x663300 : 0x333322); }
  parts.forEach((p, i) => p.meshes.forEach((m) => m.material.emissive?.setHex(tint.get(i) ?? 0)));
  if (holders.length === 1 && anchor.group) {
    const close = nearHome(anchor.group);
    ghosts.children.forEach((g) => { g.material.color.setHex(close ? 0x5ae678 : 0xaaaaaa); g.material.opacity = close ? 0.35 : 0.18; });
    ghosts.visible = parts[anchor.group[0]].holder.position.length() * pose.scale / pxw() > 4;
  }
  renderer.render(scene, camera);

  ctx.clearRect(0, 0, W, H);
  if (showMeasure) drawMeasure();
  if (menu) drawMenu(t);
  for (const h of hands) {
    if (menu && h === menu.hand) { if (!h.isMouse) drawPointer(menu.centre.clone().add(h.pt).sub(menu.origin), 1.6, "hover"); continue; }
    const p = under.get(h);
    if (!h.isMouse) drawPointer(h.pt, 1.6, h.holding ? "grab" : p !== null ? "hover" : "idle");
    if (p !== null && holders.length < 2) drawLabel(nameOf(p), h.pt);
  }
  overlay.style.cursor = mouse.holding ? "grabbing" : under.get(mouse) != null ? "grab" : "default";
  ctx.font = "600 17px -apple-system, sans-serif"; ctx.fillStyle = "#f0f0f0";
  const hint = menu ? "move to an option, let go to choose" : holders.length === 2 ? "holding the rocket with both hands"
    : holders.length && nearHome(anchor.group) ? "let go here to snap it back" : holders.length ? "carrying"
    : grabMode === 2 ? "claw the rocket to move it, pinch for the menu" : "claw a part to pull it out, pinch for the menu";
  ctx.fillText(hint, 16, 32);
  fps = 0.95 * fps + 0.05 / Math.max(dt, 1e-3);
  ctx.font = "13px -apple-system, sans-serif"; ctx.fillStyle = "#c8c8c8"; ctx.textAlign = "right";
  ctx.fillText(`render ${fps.toFixed(0)} fps · tracking ${handLandmarker ? trackFps.toFixed(0) : "–"} fps`, W - 16, H - 36);
  ctx.fillText(`eyes: ${!eyeOn ? "off" : faceSeen ? "tracking" : "no face"} · grab: ${GRAB_MODES[grabMode]} · zoom ${(pose.scale / HOME.scale).toFixed(1)}×`, W - 16, H - 16);
  ctx.textAlign = "left";
  if (t < toast[1]) {
    ctx.font = "600 20px -apple-system, sans-serif"; ctx.textAlign = "center"; ctx.fillStyle = "#fff";
    ctx.fillText(toast[0], W / 2, H - 34); ctx.textAlign = "left";
  }
}

loadRocket().then(() => { applyLook(); frame(); startTracking(); })
  .catch((e) => { console.error(e); say("Couldn't load the rocket: " + e.message); });
