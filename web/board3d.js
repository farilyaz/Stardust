// Stardust on an isometric board drawn like a pen-and-ink print: black outlines,
// halftone dots for shading, and warm paper behind.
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
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
scene.add(new THREE.AmbientLight(0xffffff, 1.2));
// Light from the upper left, so every piece has a lit left side and a black right side.
const sun = new THREE.DirectionalLight(0xffffff, 3.2);
sun.position.set(-9, 10, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7, near: 1, far: 30 });
sun.shadow.bias = -0.0006;
sun.shadow.normalBias = 0.02;
scene.add(sun);

// The print look: each surface has a flat tone (bare paper, or a field of dots), and the
// light only decides between that tone and shadow. On a piece, shadow is solid ink with
// a thin band of dots at the edge, like a hard-shaded pen drawing; on the board a shadow
// just thickens the dots. The paper is the page behind the canvas, so it stays transparent.
const cell = { value: 5 };
const HALFTONE = `
  float lum = dot(gl_FragColor.rgb, vec3(.299, .587, .114));
  float dark = uPiece > .5
    ? (lum > .84 ? uTone : lum > .76 ? max(uTone, .5) : 1.)
    : (lum > .8 ? uTone : min(.7, uTone + .26));
  vec2 p = mat2(.7071, -.7071, .7071, .7071) * (gl_FragCoord.xy / uCell);
  float d = length(fract(p) - .5);
  float r = sqrt(dark) * .74;
  float aa = fwidth(d) * .8;
  float ink = dark < .02 ? 0. : 1. - smoothstep(r - aa, r + aa, d);
  if (dark > .9) ink = 1.;
  gl_FragColor = vec4(uInk * ink, ink);`;
function inked(tone, piece = false) {
  const m = new THREE.MeshLambertMaterial({ color: 0xffffff });
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, { uCell: cell, uInk: { value: INK }, uTone: { value: tone }, uPiece: { value: +piece } });
    s.fragmentShader = 'uniform float uCell, uTone, uPiece;\nuniform vec3 uInk;\n' +
      s.fragmentShader.replace('#include <dithering_fragment>', '#include <dithering_fragment>\n' + HALFTONE);
  };
  return m;
}
// Outlines: a slightly fattened copy of each shape, drawn inside out in solid ink.
const outlineMat = new THREE.MeshBasicMaterial({ color: INK, side: THREE.BackSide });
outlineMat.onBeforeCompile = s => {
  s.vertexShader = s.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed = position + normal * .022;');
};
// Flat ink for marks. Move targets are drawn over everything, so a piece standing in
// front never hides where you can go; square frames stay under the pieces.
const flat = (color, onTop = false, opacity = 1) => new THREE.MeshBasicMaterial({ color, depthWrite: false, depthTest: !onTop, transparent: true, opacity, side: THREE.DoubleSide });

// White's pieces are bare paper; Black's are a field of dots. Both throw solid black shade.
const MAT = { w: inked(0, true), b: inked(.42, true), light: inked(0), dark: inked(.3), slab: inked(0) };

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
  body.scale.setScalar(1.08);
  for (const g of (geoCache[code[1]] ??= SHAPES[code[1]]())) {
    const mesh = new THREE.Mesh(g, MAT[code[0]]);
    // Pieces throw shadows on the board but not on each other, which keeps their shading clean.
    mesh.castShadow = true;
    body.add(mesh, new THREE.Mesh(outlineOf(g), outlineMat));
  }
  // Knights look toward the other army, turned so their profile shows.
  if (code[1] === 'n') body.rotation.y = code[0] === 'w' ? Math.PI / 4 : -3 * Math.PI / 4;
  scene.add(group);
  return { code, group, body };
}

// ---- The board: a thick slab with 64 squares on top ----
const slab = new THREE.Mesh(new THREE.BoxGeometry(8.5, .2, 8.5).translate(0, -.1, 0), MAT.slab);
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

// ---- Marks drawn on the board: move dots, the selection and check ----
const marks = new THREE.Group();
scene.add(marks);
function ring(i, inner, outer, color) {
  const m = new THREE.Mesh(new THREE.RingGeometry(inner, outer, 40).rotateX(-Math.PI / 2), flat(color, true));
  m.position.copy(at(i)).setY(.01);
  m.renderOrder = 2;
  marks.add(m);
}
// A frame just inside a square's edge.
const v2 = pts => pts.map(([x, y]) => new THREE.Vector2(x, y));
function frameOf(i, width, opacity = 1) {
  const h = .5 - width, shape = new THREE.Shape(v2([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]));
  shape.holes.push(new THREE.Path(v2([[-h, -h], [-h, h], [h, h], [h, -h]])));
  const m = new THREE.Mesh(new THREE.ShapeGeometry(shape).rotateX(-Math.PI / 2), flat(INK, false, opacity));
  m.position.copy(at(i)).setY(.006);
  m.renderOrder = 1;
  return m;
}
// The square under the pointer, while it is your move.
const hover = new THREE.Group();
scene.add(hover);
// ---- Camera: fixed, sitting behind White's pieces and looking down the board ----
const SLOPE = Math.tan(THREE.MathUtils.degToRad(15)); // half of a 30° view
function frame() {
  const w = innerWidth, h = innerHeight, aspect = w / h;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(w, h, false);
  // Finer dots on small screens, where the squares are small too.
  cell.value = (w < 600 ? 3.5 : 5) * renderer.getPixelRatio();
  // On a tall phone screen the view widens to keep 30° across, and looks down more steeply,
  // so the board stays big instead of the camera backing far away.
  const tall = Math.min(1, aspect), slope = SLOPE / tall, tilt = .9 + (1 - tall) * .35;
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(slope));
  // Back off until the whole board fits both across and up and down the screen.
  const far = Math.max(5.4 / slope, 5.2 / (slope * aspect));
  camera.aspect = aspect;
  camera.position.set(0, Math.sin(tilt) * far, Math.cos(tilt) * far);
  // Aim a little in front of the middle, which lifts the board clear of the buttons.
  camera.lookAt(0, 0, .35);
  camera.updateProjectionMatrix();
}
addEventListener('resize', frame);
frame();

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
const mine = 'w';
let moves = [], st = null, selected = null, thinking = false, over = false, token = 0;
const body = () => `${START}\n${moves.join(' ')}\n0`;
const play = name => { try { sounds[name](); } catch { /* sound is optional */ } };

function drawMarks() {
  marks.clear();
  const last = st?.sans.at(-1) ?? '';
  if (/[+#]$/.test(last)) {
    for (const [sq, p] of pieces) if (p.code === st.turn + 'k') ring(sq, .36, .46, RED);
  }
  // The last move: both of its squares framed, like a pencil box around them.
  const lastUci = moves.at(-1);
  if (lastUci) for (const sq of [index(lastUci), index(lastUci.slice(2))]) marks.add(frameOf(sq, .05, .75));
  if (selected === null) return;
  marks.add(frameOf(selected, .09));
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
  for (const p of pieces.values()) scene.remove(p.group);
  pieces.clear();
  // Set the pieces out at once; the engine answers a moment later, once it has loaded.
  sync(START, null, true);
  refresh(me, true);
}
$('new').onclick = newGame;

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

// Frame the square under the pointer, and show a hand over anything you can pick or play to.
renderer.domElement.addEventListener('pointermove', e => {
  hover.clear();
  const ready = st && !over && !thinking && st.turn === mine;
  const options = ready ? under(e) : [];
  const target = selected !== null && options.some(sq => st.legal.some(m => index(m) === selected && index(m.slice(2)) === sq));
  const own = options.some(sq => pieces.get(sq)?.code[0] === mine);
  if (options.length) hover.add(frameOf(options[0], .04, .45));
  renderer.domElement.style.cursor = target || own ? 'pointer' : '';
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
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
newGame();

