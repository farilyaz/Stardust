// Stardust on an isometric board drawn like a pen-and-ink print: black outlines,
// halftone dots for shading, warm paper behind, and a red pen arrow for the last move.
// Every material is an ordinary lit Three.js material whose final colour is turned
// into ink dots, so real lighting and cast shadows come out as halftone.
import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { ask } from '/ask.js';
import { sounds } from '/fx.js';

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const INK = new THREE.Color('#1b1916'), RED = new THREE.Color('#c8352b');
const $ = id => document.getElementById(id);
const name = i => 'abcdefgh'[i % 8] + (1 + (i >> 3));
const index = s => s.charCodeAt(0) - 97 + (s.charCodeAt(1) - 49) * 8;
const at = i => new THREE.Vector3(i % 8 - 3.5, 0, 3.5 - (i >> 3));
function parseFen(fen) {
  const map = new Map();
  fen.split(' ')[0].split('/').forEach((row, r) => {
    let f = 0;
    for (const c of row) {
      if (c >= '1' && c <= '8') f += +c;
      else map.set((7 - r) * 8 + f++, (c < 'a' ? 'w' : 'b') + c.toLowerCase());
    }
  });
  return map;
}

// ---- Renderer, camera and light ----
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setClearColor(0x000000, 0);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
scene.add(new THREE.AmbientLight(0xffffff, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 3.4);
sun.position.set(-6, 11, 5);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7, near: 1, far: 30 });
sun.shadow.bias = -0.0006;
sun.shadow.normalBias = 0.02;
scene.add(sun);

// Halftone: darker light becomes bigger dots on a 45° screen, the way print does it.
// The paper itself is the page behind the canvas, so light areas are left transparent.
const cell = { value: 5 };
const HALFTONE = `
  float lum = dot(gl_FragColor.rgb, vec3(.299, .587, .114));
  float dark = clamp((1. - lum - .1) / .76, 0., 1.);
  vec2 p = mat2(.7071, -.7071, .7071, .7071) * (gl_FragCoord.xy / uCell);
  float d = length(fract(p) - .5);
  float r = sqrt(dark) * .74;
  float aa = fwidth(d) * .8;
  float ink = 1. - smoothstep(r - aa, r + aa, d);
  if (dark > .86) ink = 1.;
  gl_FragColor = vec4(uInk * ink, ink);`;
function inked(color) {
  const m = new THREE.MeshLambertMaterial({ color });
  m.onBeforeCompile = s => {
    s.uniforms.uCell = cell;
    s.uniforms.uInk = { value: INK };
    s.fragmentShader = 'uniform float uCell;\nuniform vec3 uInk;\n' +
      s.fragmentShader.replace('#include <dithering_fragment>', '#include <dithering_fragment>\n' + HALFTONE);
  };
  return m;
}
// Outlines: a slightly fattened copy of each shape, drawn inside out in solid ink.
const outlineMat = new THREE.MeshBasicMaterial({ color: INK, side: THREE.BackSide });
outlineMat.onBeforeCompile = s => {
  s.vertexShader = s.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed = position + normal * .03;');
};
const flat = color => new THREE.MeshBasicMaterial({ color, depthWrite: false, side: THREE.DoubleSide });

const MAT = { w: inked('#f6f3ec'), b: inked('#6b675e'), light: inked('#ffffff'), dark: inked('#8e8a81'), slab: inked('#e4e0d6') };

// ---- Pieces, turned on a lathe like real ones ----
const lathe = pts => new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(r, y)), 40);
const base = (w = .34) => [[0, 0], [w, 0], [w, .06], [w - .05, .1], [w - .06, .15], [w - .14, .21]];
const sphere = (r, y) => new THREE.SphereGeometry(r, 24, 16).translate(0, y, 0);
const box = (w, h, d, x, y, z) => new THREE.BoxGeometry(w, h, d).translate(x, y, z);
function knightHead() {
  const s = new THREE.Shape();
  [[-.22, .18], [.2, .18], [.13, .42], [.3, .6], [.33, .71], [.2, .85], [.07, .9], [.02, 1.0], [-.06, .91],
    [-.19, .83], [-.25, .6], [-.22, .18]].forEach(([x, y], k) => (k ? s.lineTo(x, y) : s.moveTo(x, y)));
  return new THREE.ExtrudeGeometry(s, { depth: .2, bevelEnabled: true, bevelThickness: .035, bevelSize: .035, bevelSegments: 3, curveSegments: 4 }).translate(0, 0, -.1);
}
const SHAPES = {
  p: () => [lathe([...base(.3), [.12, .38], [.19, .42], [.19, .46], [.1, .49], [0, .49]]), sphere(.14, .6)],
  r: () => [lathe([...base(.36), [.22, .62], [.29, .68], [.29, .78], [0, .78]]),
    ...[0, 1, 2, 3].map(k => box(.16, .12, .16, Math.cos(k * Math.PI / 2) * .2, .84, Math.sin(k * Math.PI / 2) * .2))],
  n: () => [lathe([...base(.34), [.18, .24], [0, .24]]), knightHead()],
  b: () => [lathe([...base(.32), [.11, .62], [.19, .66], [.19, .7], [.12, .72], [.17, .82], [.16, .92], [.1, 1.0], [.03, 1.04], [0, 1.05]]), sphere(.05, 1.09)],
  q: () => [lathe([...base(.36), [.12, .9], [.2, .94], [.2, .98], [.13, 1.0], [.21, 1.16], [.17, 1.18], [.1, 1.14], [0, 1.14]]),
    ...Array.from({ length: 8 }, (_, k) => sphere(.04, 1.19).translate(Math.cos(k * Math.PI / 4) * .19, 0, Math.sin(k * Math.PI / 4) * .19)), sphere(.07, 1.24)],
  k: () => [lathe([...base(.37), [.13, .98], [.21, 1.02], [.21, 1.06], [.14, 1.08], [.21, 1.22], [.17, 1.26], [0, 1.27]]),
    box(.07, .28, .07, 0, 1.4, 0), box(.22, .07, .07, 0, 1.44, 0)],
};
const outlineCache = new WeakMap();
function outlineOf(g) {
  if (!outlineCache.has(g)) {
    const o = g.clone();
    for (const a of Object.keys(o.attributes)) if (a !== 'position') o.deleteAttribute(a);
    const m = mergeVertices(o, 1e-4);
    m.computeVertexNormals();
    outlineCache.set(g, m);
  }
  return outlineCache.get(g);
}
const geoCache = {};
function makePiece(code) {
  const group = new THREE.Group(), body = new THREE.Group();
  group.add(body);
  body.scale.setScalar(1.18);
  for (const g of (geoCache[code[1]] ??= SHAPES[code[1]]())) {
    const mesh = new THREE.Mesh(g, MAT[code[0]]);
    mesh.castShadow = mesh.receiveShadow = true;
    body.add(mesh, new THREE.Mesh(outlineOf(g), outlineMat));
  }
  // Knights look across the board at the other army.
  if (code[1] === 'n') body.rotation.y = code[0] === 'w' ? Math.PI / 2 : -Math.PI / 2;
  scene.add(group);
  return { code, group, body };
}

// ---- The board: a thick slab with 64 squares on top ----
const slab = new THREE.Mesh(new THREE.BoxGeometry(8.5, .32, 8.5).translate(0, -.16, 0), MAT.slab);
slab.receiveShadow = true;
const slabLines = new THREE.LineSegments(new THREE.EdgesGeometry(slab.geometry), new THREE.LineBasicMaterial({ color: INK }));
const rim = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(8, 8).rotateX(-Math.PI / 2).translate(0, .003, 0)), new THREE.LineBasicMaterial({ color: INK }));
scene.add(slab, slabLines, rim);
const squares = [];
for (let i = 0; i < 64; i++) {
  const sq = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), (i % 8 + (i >> 3)) % 2 ? MAT.light : MAT.dark);
  sq.position.copy(at(i)).setY(.001);
  sq.receiveShadow = true;
  sq.userData.sq = i;
  squares.push(sq);
  scene.add(sq);
}

// ---- Marks drawn on the board: move dots, the selection, check, and the red pen arrow ----
const marks = new THREE.Group();
scene.add(marks);
function ring(i, inner, outer, color) {
  const m = new THREE.Mesh(new THREE.RingGeometry(inner, outer, 40).rotateX(-Math.PI / 2), flat(color));
  m.position.copy(at(i)).setY(.01);
  m.renderOrder = 2;
  marks.add(m);
}
// A pen stroke: a thin ribbon along a path, a little unsteady like a real hand.
function stroke(points, width, color) {
  const pos = [], idx = [];
  points.forEach((p, k) => {
    const a = points[Math.max(0, k - 1)], b = points[Math.min(points.length - 1, k + 1)];
    const n = new THREE.Vector3(-(b.z - a.z), 0, b.x - a.x).normalize().multiplyScalar(width / 2);
    pos.push(p.x + n.x, .02, p.z + n.z, p.x - n.x, .02, p.z - n.z);
    if (k) idx.push(2 * k - 2, 2 * k - 1, 2 * k, 2 * k - 1, 2 * k + 1, 2 * k);
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  const m = new THREE.Mesh(g, flat(color));
  m.renderOrder = 3;
  return m;
}
let arrow = null;
function penArrow(from, to) {
  if (arrow) scene.remove(arrow);
  arrow = new THREE.Group();
  const a = at(from), b = at(to), d = b.clone().sub(a), len = d.length();
  const side = new THREE.Vector3(-d.z, 0, d.x).normalize();
  const seed = from * 7 + to * 13, wob = k => Math.sin(seed + k * 9.1) * .018;
  // A gently bowed line from a little scribble at the start to an arrowhead at the end.
  const line = [];
  for (let k = 0; k <= 24; k++) {
    const t = k / 24, bow = Math.sin(Math.PI * t) * Math.min(.35, len * .12);
    line.push(a.clone().lerp(b, .08 + t * .8).addScaledVector(side, bow + wob(k)));
  }
  const tip = line.at(-1), back = tip.clone().sub(line.at(-3)).normalize();
  const head = s => [tip.clone().addScaledVector(back, -.24).addScaledVector(side, s * .14), tip.clone().addScaledVector(back, .02)];
  const fwd = d.clone().normalize(), start = line[0];
  const scribble = Array.from({ length: 9 }, (_, k) => start.clone().addScaledVector(fwd, (k - 8) * .035).addScaledVector(side, (k % 2 ? 1 : -1) * (.05 + (k % 3) * .02)));
  arrow.add(stroke(line, .06, RED), stroke(head(1), .06, RED), stroke(head(-1), .06, RED), stroke(scribble, .04, RED));
  scene.add(arrow);
}

// ---- Camera: an isometric view that drifts a little, like a print held in the hand ----
let flipped = false, pointer = { x: 0, y: 0 };
const azimuth = { now: Math.PI / 4, want: Math.PI / 4 };
function frame() {
  const w = innerWidth, h = innerHeight, aspect = w / h;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(w, h, false);
  cell.value = 5 * renderer.getPixelRatio();
  const half = Math.max(6.2 / aspect, 4.9);
  // A little more room at the bottom for the buttons and the status line.
  Object.assign(camera, { left: -half * aspect, right: half * aspect, top: half * .9, bottom: -half * 1.1 });
  camera.updateProjectionMatrix();
}
addEventListener('resize', frame);
frame();
addEventListener('pointermove', e => { pointer = { x: e.clientX / innerWidth - .5, y: e.clientY / innerHeight - .5 }; });

// ---- Motion ----
const tweens = [];
const tween = (ms, step, delay = 0) => new Promise(done => tweens.push({ t0: performance.now() + delay, ms, step, done }));
const ease = t => t < .5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
function slide(p, to, delay = 0) {
  const from = p.group.position.clone(), dest = at(to), hop = p.code[1] === 'n' ? .7 : .28;
  return tween(420, t => {
    const e = ease(t);
    p.group.position.lerpVectors(from, dest, e).setY(Math.sin(Math.PI * e) * hop);
  }, delay);
}
function topple(p, delay) {
  const dir = Math.random() < .5 ? 1 : -1;
  return tween(520, t => {
    p.group.rotation.z = dir * ease(t) * Math.PI / 2.2;
    p.group.position.y = -ease(t) * .5;
  }, delay).then(() => scene.remove(p.group));
}
function pop(p) {
  p.group.scale.setScalar(.01);
  return tween(380, t => p.group.scale.setScalar(.01 + .99 * ease(t)), 300);
}

// Move the pieces on screen to a new position. Pieces that stayed are left alone;
// one that moved slides; one that was taken topples over; a promoted one appears.
const pieces = new Map();
function sync(fen, uci, instant = false) {
  const want = parseFen(fen), old = new Map(pieces);
  pieces.clear();
  const open = [];
  for (const [sq, code] of want) {
    if (old.get(sq)?.code === code) { pieces.set(sq, old.get(sq)); old.delete(sq); } else open.push([sq, code]);
  }
  const from = uci ? index(uci.slice(0, 2)) : -1;
  let moved = false;
  for (const [sq, code] of open) {
    let pick = old.get(from)?.code === code ? from : null;
    if (pick === null) {
      let best = Infinity;
      for (const [o, p] of old) if (p.code === code && at(o).distanceTo(at(sq)) < best) { best = at(o).distanceTo(at(sq)); pick = o; }
    }
    if (pick !== null) {
      const p = old.get(pick);
      old.delete(pick);
      pieces.set(sq, p);
      if (instant) p.group.position.copy(at(sq)); else { slide(p, sq); moved = true; }
    } else {
      const p = makePiece(code);
      p.group.position.copy(at(sq));
      pieces.set(sq, p);
      if (!instant) pop(p);
    }
  }
  for (const p of old.values()) instant ? scene.remove(p.group) : topple(p, moved ? 260 : 0);
  return old.size > 0;
}

// ---- Game ----
let moves = [], st = null, mine = 'w', selected = null, thinking = false, over = false, token = 0;
const body = () => `${START}\n${moves.join(' ')}\n0`;
const play = name => { try { sounds[name](); } catch { /* sound is optional */ } };

function drawMarks() {
  marks.clear();
  const last = st?.sans.at(-1) ?? '';
  if (/[+#]$/.test(last)) {
    for (const [sq, p] of pieces) if (p.code === st.turn + 'k') ring(sq, .36, .46, RED);
  }
  if (selected === null) return;
  ring(selected, .38, .46, INK);
  for (const m of st.legal) {
    if (index(m) !== selected) continue;
    const to = index(m.slice(2));
    pieces.has(to) ? ring(to, .34, .44, INK) : ring(to, .07, .13, INK);
  }
}
function drawText() {
  const n = moves.length, san = st?.sans.at(-1);
  $('move').textContent = !n ? '1. your move' : `${Math.ceil(n / 2)}.${n % 2 ? '' : '..'} ${san}`;
  let s = '';
  if (over) {
    const r = st.status;
    if (r === 'checkmate') s = st.turn === mine ? 'checkmate. <b>stardust wins</b>' : 'checkmate. <b>you win</b>';
    else s = `draw by ${{ stalemate: 'stalemate', material: 'insufficient material', fifty: 'the fifty-move rule', repetition: 'repetition' }[r] ?? r}`;
  } else if (thinking) s = 'stardust is thinking…';
  else if (st && st.turn === mine) s = moves.length ? 'your move' : `you play ${mine === 'w' ? 'white' : 'black'}. tap a piece`;
  $('status').innerHTML = s;
}
async function refresh(me, instant = false) {
  const s = await ask('state', body());
  if (me !== token) return;
  st = s;
  const last = moves.at(-1);
  const took = sync(st.fens.at(-1), last, instant);
  if (last) penArrow(index(last), index(last.slice(2))); else if (arrow) { scene.remove(arrow); arrow = null; }
  if (last && !instant) play(/[+#]$/.test(st.sans.at(-1)) ? 'check' : took ? 'capture' : st.turn === mine ? 'reply' : 'move');
  over = st.status !== 'playing';
  if (over) play(st.status === 'checkmate' ? (st.turn === mine ? 'lost' : 'won') : 'draw');
  drawMarks(); drawText();
  if (!over && st.turn !== mine) think(me);
}
async function think(me) {
  thinking = true; drawText();
  try {
    const [r] = await Promise.all([ask('go', body()), new Promise(r => setTimeout(r, 500))]);
    if (me !== token) return;
    moves.push(r.move);
  } catch (e) {
    $('status').textContent = `stardust could not answer (${e.message})`;
    return;
  } finally { if (me === token) thinking = false; }
  await refresh(me);
}
function newGame() {
  const me = ++token;
  moves = []; selected = null; over = false; thinking = false;
  mine = flipped ? 'b' : 'w';
  for (const p of pieces.values()) scene.remove(p.group);
  pieces.clear();
  if (arrow) { scene.remove(arrow); arrow = null; }
  // Set the pieces out at once; the engine answers a moment later, once it has loaded.
  sync(START, null, true);
  refresh(me, true);
}
$('new').onclick = newGame;
$('flip').onclick = () => { flipped = !flipped; azimuth.want += Math.PI; };

// ---- Input: tap a piece, then tap where it goes ----
const ray = new THREE.Raycaster();
// Tall pieces stand in front of the squares behind them, so a tap has two readings:
// the square of the board under the finger, and the piece the finger touched.
function under(e) {
  ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1), camera);
  const ground = ray.intersectObjects(squares)[0]?.object.userData.sq ?? null;
  const groups = [...pieces.entries()].map(([sq, p]) => (p.group.userData.sq = sq, p.group));
  let touched = null;
  for (let o = ray.intersectObjects(groups, true)[0]?.object; o; o = o.parent) if (o.userData.sq !== undefined) { touched = o.userData.sq; break; }
  return [ground, touched].filter(sq => sq !== null);
}
renderer.domElement.addEventListener('pointerdown', e => {
  if (!st || over || thinking || st.turn !== mine) return;
  const options = under(e);
  if (selected !== null) {
    // A move wins if either reading is a square the picked-up piece can go to.
    for (const sq of options) {
      const m = st.legal.find(m => index(m) === selected && index(m.slice(2)) === sq && (m.length === 4 || m[4] === 'q'));
      if (m) { moves.push(m); selected = null; drawMarks(); refresh(token); return; }
    }
  }
  const own = options.find(sq => pieces.get(sq)?.code[0] === mine);
  selected = own !== undefined && own !== selected ? own : null;
  drawMarks();
});

// ---- Loop ----
function loop(now) {
  for (let k = tweens.length - 1; k >= 0; k--) {
    const tw = tweens[k], t = (now - tw.t0) / tw.ms;
    if (t < 0) continue;
    tw.step(Math.min(1, t));
    if (t >= 1) { tweens.splice(k, 1); tw.done(); }
  }
  // The picked-up piece floats a little above its square.
  for (const [sq, p] of pieces) p.body.position.y += ((sq === selected ? .14 : 0) - p.body.position.y) * .2;
  azimuth.now += (azimuth.want - azimuth.now) * .06;
  const az = azimuth.now + Math.sin(now / 4000) * .035 + pointer.x * .08;
  const el = .6155 + Math.sin(now / 5300) * .015 - pointer.y * .05;
  camera.position.set(Math.sin(az) * Math.cos(el) * 20, Math.sin(el) * 20, Math.cos(az) * Math.cos(el) * 20);
  camera.lookAt(0, .35, 0);
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
newGame();

