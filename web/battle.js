// The battle board: a chess board seen from the fixed, tilted view of the
// 1988 Macintosh battle game, redrawn as ink line art on paper. Pieces walk
// to their squares, fight for the ones they take, and the room is lit by two
// torches. Click a piece, then a square. Sound starts with the first click.
//
// Geometry was measured from a recording of the original game (542 x 360
// video of a 512 x 342 screen). Rows there follow a true perspective: the
// half-width of the board at a row edge is 1 / (INV0 - row * STEP) video
// pixels, and screen height grows in step with that half-width. Positions
// are in stage units: the Mac screen at 2x (1024 wide), with a little room
// under the board's near edge (720 high). The stage is scaled to fit the
// window and the room around it is drawn out to the window's edges.

const STAGE_W = 1024, STAGE_H = 720;
const INV0 = 1 / 197, STEP = 0.0001534; // 1 / half-width at the far edge, and its step per row
const SLOPE = 0.241;                     // video px of height per px of half-width
const TOP = 102;                          // far edge y, video px
const SX = (512 / 542) * 2, SY = (342 / 360) * 2; // video px -> stage units

// Board point (u across files a..h = 0..8, v from the far edge = 0..8) to
// stage units. Straight lines on the board stay straight on screen.
function project(u, v) {
  const hw = 1 / (INV0 - v * STEP);
  return { x: 512 + (u - 4) / 4 * hw * SX, y: (TOP + (hw - 197) / SLOPE) * SY, scale: hw / 197 };
}
function unproject(x, y) {
  const hw = 197 + (y / SY - TOP) * SLOPE;
  if (hw <= 0) return null;
  return { u: 4 + (x - 512) / SX * 4 / hw, v: (INV0 - 1 / hw) / STEP };
}
// A square by name: its four corners and the point its piece stands on.
function square(name) {
  const f = name.charCodeAt(0) - 97, row = 8 - Number(name[1]);
  return {
    corners: [project(f, row), project(f + 1, row), project(f + 1, row + 1), project(f, row + 1)],
    foot: project(f + .5, row + .5),
  };
}
// `view` maps stage units to CSS pixels: x * scale + left, y * scale + top.
const view = { scale: 1, left: 0, top: 0 };
window.BattleBoard = { width: STAGE_W, height: STAGE_H, project, unproject, square, view };

const PAPER = '#f2eee3', INK = '#171513';
const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status'), soundEl = document.getElementById('sound');

// ============================================================ Sprites
// One sheet of line-art sprites, cut out per piece and view (front, back,
// side; side views face left), in a white version and an inverted black one.
// pieces/sheet/sprites.json holds each one's feet point. Pieces keep one size
// on every row, like the original; HEIGHT is each one's height in stage units.
const HEIGHT = { pawn: 150, knight: 142, bishop: 156, rook: 120, golem: 148, queen: 154, king: 162 };
const NAME = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const SPRITES = {};
fetch('/pieces/sheet/sprites.json').then(r => r.json()).then(meta => {
  for (const [name, m] of Object.entries(meta)) {
    const form = name.split('_')[1];
    const img = new Image(); img.src = `/pieces/sheet/${name}.png`;
    SPRITES[name] = { img, ax: m.ax, ay: m.ay, w: m.w, h: m.h, scale: HEIGHT[form] / meta[`white_${form}_front`].h };
  }
});

// ============================================================ Chess rules
// Squares are 0..63: index = row * 8 + file, row 0 is rank 8 (the far edge).
const sqName = i => 'abcdefgh'[i % 8] + (8 - (i >> 3));
const DIRS = {
  n: [[1, 2], [2, 1], [-1, 2], [-2, 1], [1, -2], [2, -1], [-1, -2], [-2, -1]],
  b: [[1, 1], [1, -1], [-1, 1], [-1, -1]], r: [[1, 0], [-1, 0], [0, 1], [0, -1]],
};
DIRS.q = DIRS.k = [...DIRS.b, ...DIRS.r];
const on = (f, r) => f >= 0 && f < 8 && r >= 0 && r < 8;

let game; // { sq: [piece|null] * 64, turn: 'w' | 'b', ep: index | null, over: text | null }
let nextId = 1;
function newGame() {
  const sq = Array(64).fill(null);
  const back = 'rnbqkbnr';
  for (let f = 0; f < 8; f++) {
    for (const [r, c, t] of [[0, 'b', back[f]], [1, 'b', 'p'], [6, 'w', 'p'], [7, 'w', back[f]]]) {
      sq[r * 8 + f] = { id: nextId++, t, c, moved: false, u: f + .5, v: r + .5, view: c === 'w' ? 'back' : 'front',
        flip: false, rot: 0, alpha: 1, phase: 0, walking: false, hit: 0, form: null };
    }
  }
  game = { sq, turn: 'w', ep: null, over: null };
  actors = sq.filter(Boolean);
}

// Squares the piece on i attacks (pawns: their diagonals only).
function attacks(sq, i) {
  const p = sq[i], f = i % 8, r = i >> 3, out = [];
  if (p.t === 'p') {
    const d = p.c === 'w' ? -1 : 1;
    for (const df of [-1, 1]) if (on(f + df, r + d)) out.push((r + d) * 8 + f + df);
    return out;
  }
  const slide = 'bqr'.includes(p.t);
  for (const [df, dr] of DIRS[p.t]) {
    let ff = f + df, rr = r + dr;
    while (on(ff, rr)) {
      out.push(rr * 8 + ff);
      if (!slide || sq[rr * 8 + ff]) break;
      ff += df; rr += dr;
    }
  }
  return out;
}
const attacked = (sq, i, by) => sq.some((p, j) => p && p.c === by && attacks(sq, j).includes(i));
const kingOf = (sq, c) => sq.findIndex(p => p && p.t === 'k' && p.c === c);
const enemy = c => (c === 'w' ? 'b' : 'w');

function pseudoMoves(g, i) {
  const { sq } = g, p = sq[i], f = i % 8, r = i >> 3, out = [];
  if (p.t === 'p') {
    const d = p.c === 'w' ? -1 : 1, start = p.c === 'w' ? 6 : 1, last = p.c === 'w' ? 0 : 7;
    const one = (r + d) * 8 + f;
    if (on(f, r + d) && !sq[one]) {
      out.push({ from: i, to: one, promo: r + d === last });
      if (r === start && !sq[one + d * 8]) out.push({ from: i, to: one + d * 8, double: true });
    }
    for (const t of attacks(sq, i)) {
      if (sq[t] && sq[t].c !== p.c) out.push({ from: i, to: t, take: t, promo: (t >> 3) === last });
      else if (t === g.ep) out.push({ from: i, to: t, take: t - d * 8 });
    }
    return out;
  }
  for (const t of attacks(sq, i)) {
    if (!sq[t]) out.push({ from: i, to: t });
    else if (sq[t].c !== p.c) out.push({ from: i, to: t, take: t });
  }
  if (p.t === 'k' && !p.moved && !attacked(sq, i, enemy(p.c))) {
    for (const [rf, path, pass] of [[7, [5, 6], [5, 6]], [0, [1, 2, 3], [3, 2]]]) {
      const rook = sq[r * 8 + rf];
      if (!rook || rook.t !== 'r' || rook.moved || rook.c !== p.c) continue;
      if (path.some(ff => sq[r * 8 + ff])) continue;
      if (pass.some(ff => attacked(sq, r * 8 + ff, enemy(p.c)))) continue;
      out.push({ from: i, to: r * 8 + pass[1], castle: { from: r * 8 + rf, to: r * 8 + pass[0] } });
    }
  }
  return out;
}
function applyTo(sq, m) {
  const s = sq.slice(), p = s[m.from];
  if (m.take !== undefined) s[m.take] = null;
  s[m.to] = p; s[m.from] = null;
  if (m.castle) { s[m.castle.to] = s[m.castle.from]; s[m.castle.from] = null; }
  return s;
}
function legalMoves(g, i) {
  const c = g.sq[i].c;
  return pseudoMoves(g, i).filter(m => {
    const s = applyTo(g.sq, m);
    return !attacked(s, kingOf(s, c), enemy(c));
  });
}
const anyLegal = (g, c) => g.sq.some((p, i) => p && p.c === c && legalMoves(g, i).length);

// ============================================================ Sound
// Everything is synthesized with Web Audio: no files to load.
let AC = null, master = null, muted = false, noiseBuf = null;
function startAudio() {
  if (!AC) {
    AC = new (window.AudioContext || window.webkitAudioContext)();
    master = AC.createGain(); master.gain.value = muted ? 0 : .7; master.connect(AC.destination);
    noiseBuf = AC.createBuffer(1, AC.sampleRate * 2, AC.sampleRate);
    const d = noiseBuf.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    ambience();
  }
  if (AC.state === 'suspended') AC.resume();
}
function envGain(t, attack, peak, decay) {
  const g = AC.createGain();
  g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(peak, t + attack);
  g.gain.exponentialRampToValueAtTime(.0001, t + attack + decay);
  g.connect(master); return g;
}
function tone(type, f0, f1, dur, vol, delay = 0) {
  if (!AC) return;
  const t = AC.currentTime + delay, o = AC.createOscillator();
  o.type = type; o.frequency.setValueAtTime(f0, t); o.frequency.exponentialRampToValueAtTime(f1, t + dur);
  o.connect(envGain(t, .005, vol, dur)); o.start(t); o.stop(t + dur + .05);
}
function noise(dur, vol, type, f0, f1 = f0, q = 1, delay = 0) {
  if (!AC) return;
  const t = AC.currentTime + delay, s = AC.createBufferSource(), flt = AC.createBiquadFilter();
  s.buffer = noiseBuf; s.loop = true; flt.type = type; flt.Q.value = q;
  flt.frequency.setValueAtTime(f0, t); flt.frequency.exponentialRampToValueAtTime(f1, t + dur);
  s.connect(flt); flt.connect(envGain(t, .004, vol, dur)); s.start(t, Math.random()); s.stop(t + dur + .05);
}
const sfx = {
  select() { tone('triangle', 520, 700, .14, .12); noise(.05, .05, 'highpass', 4000); },
  deny() { tone('square', 150, 120, .12, .04); },
  step(kind) {
    if (kind === 'heavy') { tone('sine', 70, 32, .3, .55); noise(.25, .3, 'lowpass', 500, 120); }
    else if (kind === 'armour') {
      tone('sine', 120, 60, .08, .25); noise(.04, .06, 'bandpass', 3200 + Math.random() * 1500, 3200, 6);
    } else noise(.09, .1, 'lowpass', 900, 300);
  },
  clash() {
    const base = 1 + Math.random() * .1;
    [523, 1290, 2210, 3150, 4400].forEach((f, i) => tone('sine', f * base, f * base * .985, .7 - i * .1, .09));
    noise(.18, .25, 'highpass', 2500, 5000);
  },
  zap() {
    tone('sawtooth', 180, 1600, .3, .05); tone('sine', 1400, 240, .55, .09, .08);
    noise(.5, .1, 'bandpass', 900, 3500, 2);
  },
  thud() { tone('sine', 85, 30, .45, .6); noise(.35, .3, 'lowpass', 400, 80); },
  death() { tone('sawtooth', 170, 70, .8, .05); noise(.7, .18, 'lowpass', 1400, 150); sfx.thud(.55); },
  transform() { noise(.7, .2, 'bandpass', 200, 1400, 1.5); tone('sine', 55, 40, .7, .3); },
  check() { tone('sine', 880, 880, 1.4, .1); tone('sine', 1318, 1318, 1, .05); },
  gong() { [98, 147, 196, 262, 349].forEach((f, i) => tone('sine', f, f * .99, 3.5 - i * .4, .14 - i * .02)); },
};
sfx.thud = (delay = 0) => { tone('sine', 85, 30, .45, .6, delay); noise(.35, .3, 'lowpass', 400, 80, 1, delay); };
// Ambience: a low room tone, wind in the hall, and the torches crackling.
function ambience() {
  const drone = AC.createGain(); drone.gain.value = .025; drone.connect(master);
  for (const f of [55, 55.4, 82.5]) { const o = AC.createOscillator(); o.frequency.value = f; o.connect(drone); o.start(); }
  const s = AC.createBufferSource(), flt = AC.createBiquadFilter(), wg = AC.createGain();
  s.buffer = noiseBuf; s.loop = true; flt.type = 'bandpass'; flt.frequency.value = 380; flt.Q.value = .8; wg.gain.value = .05;
  const lfo = AC.createOscillator(), lg = AC.createGain(); lfo.frequency.value = .07; lg.gain.value = 180;
  lfo.connect(lg); lg.connect(flt.frequency); lfo.start();
  s.connect(flt); flt.connect(wg); wg.connect(master); s.start();
  (function crackle() {
    noise(.015 + Math.random() * .03, .02 + Math.random() * .05, 'highpass', 1200 + Math.random() * 2500);
    setTimeout(crackle, 40 + Math.random() * (Math.random() < .2 ? 600 : 160));
  })();
}
function setMuted(m) {
  muted = m; soundEl.textContent = m ? 'Sound off' : 'Sound on';
  soundEl.setAttribute('aria-pressed', String(!m));
  if (master) master.gain.setTargetAtTime(m ? 0 : .7, AC.currentTime, .05);
}
soundEl.addEventListener('click', e => { e.stopPropagation(); startAudio(); setMuted(!muted); });
addEventListener('keydown', e => { if (e.key === 'm') { startAudio(); setMuted(!muted); } });

// ============================================================ Animation
let now = performance.now() / 1000, busy = false, shake = 0;
let actors = [], effects = [];
const tweens = [];
const tween = (dur, fn) => new Promise(res => tweens.push({ t0: now, dur, fn, res }));
const wait = s => tween(s, () => {});
const ease = k => (k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2);
const formOf = a => a.form || NAME[a.t];
const stepKind = a => (formOf(a) === 'golem' ? 'heavy' : 'bq'.includes(a.t) ? 'soft' : 'armour');
const centre = i => ({ u: i % 8 + .5, v: (i >> 3) + .5 });

// Turn to face a direction on the board. Side views face left.
function face(a, du, dv) {
  if (Math.abs(du) > Math.abs(dv) * 1.4) { a.view = 'side'; a.flip = du > 0; }
  else { a.view = dv < 0 ? 'back' : 'front'; a.flip = false; }
}
const faceHome = a => { a.view = a.c === 'w' ? 'back' : 'front'; a.flip = false; };

async function walk(a, u, v) {
  const u0 = a.u, v0 = a.v, du = u - u0, dv = v - v0, d = Math.hypot(du, dv);
  if (d < .01) return;
  face(a, du, dv); a.walking = true;
  const heavy = formOf(a) === 'golem', dur = d / (heavy ? 1.05 : 1.6), rate = heavy ? 2.2 : 3.4;
  let last = -1;
  await tween(dur, k => {
    a.u = u0 + du * k; a.v = v0 + dv * k; a.phase = k * dur * rate;
    const s = Math.floor(a.phase);
    if (s !== last) { last = s; sfx.step(stepKind(a)); if (heavy) shake = Math.max(shake, 2.5); }
  });
  a.walking = false; a.phase = 0;
}
// Lean in toward (du, dv) and back, calling `hit` at the furthest point.
async function lunge(a, du, dv, amount, hit) {
  const u0 = a.u, v0 = a.v;
  await tween(.13, k => { const e = ease(k) * amount; a.u = u0 + du * e; a.v = v0 + dv * e; });
  hit && hit();
  await tween(.18, k => { const e = (1 - ease(k)) * amount; a.u = u0 + du * e; a.v = v0 + dv * e; });
}
const stageOf = (a, lift = 0) => { const p = project(a.u, a.v); return { x: p.x, y: p.y - lift }; };
function between(a, b, lift) { const p = stageOf(a, lift), q = stageOf(b, lift); return { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 }; }
function addFx(kind, at, dur, extra = {}) { effects.push({ kind, ...at, t0: now, dur, seed: Math.random() * 1e4, ...extra }); }

async function transform(a, to) {
  sfx.transform(); addFx('puff', stageOf(a, 30), .7); shake = Math.max(shake, 3);
  await tween(.18, k => { a.alpha = 1 - k; });
  a.form = to === 'rook' ? null : to;
  await tween(.18, k => { a.alpha = k; });
}

async function fight(a, v) {
  let du = v.u - a.u, dv = v.v - a.v; const n = Math.hypot(du, dv) || 1; du /= n; dv /= n;
  face(a, du, dv); face(v, -du, -dv);
  await wait(.15);
  const clash = () => { sfx.clash(); addFx('spark', between(a, v, 70), .35); };
  await lunge(a, du, dv, .22, clash);
  await lunge(v, -du, -dv, .18, clash);
  await wait(.08);
  const form = formOf(a);
  if (form === 'bishop' || form === 'queen') {
    // Magic: a crackling bolt from the attacker to the victim.
    for (let i = 0; i < (form === 'queen' ? 2 : 1); i++) {
      sfx.zap(); addFx('zap', stageOf(a, form === 'queen' ? 120 : 140), .45, { to: stageOf(v, 70) });
      v.hit = 1; await wait(.4);
    }
  } else if (form === 'golem') {
    await lunge(a, du, dv, .35, () => { sfx.thud(); shake = 12; v.hit = 1; addFx('dust', stageOf(v), .8); });
  } else {
    await lunge(a, du, dv, .32, () => { sfx.clash(); addFx('spark', stageOf(v, 75), .45, { big: true }); v.hit = 1; });
  }
  await wait(.15);
  // The victim topples away from the blow, fades, and leaves a cloud of dust.
  sfx.death();
  const dir = (du === 0 ? (v.c === 'w' ? 1 : -1) : Math.sign(du)) * (v.flip ? -1 : 1);
  await tween(.75, k => { v.rot = dir * 1.45 * ease(k); v.alpha = 1 - k * k * k; });
  addFx('dust', stageOf(v), .9); shake = Math.max(shake, 4);
  actors = actors.filter(x => x !== v);
  await wait(.2);
}

async function perform(m) {
  busy = true; selected = null; targets = [];
  const g = game, a = g.sq[m.from], to = centre(m.to), victim = m.take !== undefined ? g.sq[m.take] : null;
  setStatus('');
  if (a.t === 'r') await transform(a, 'golem');
  // The knight goes in an L: its long leg first.
  const path = [];
  if (a.t === 'n') {
    const df = (m.to % 8) - (m.from % 8), dr = (m.to >> 3) - (m.from >> 3);
    path.push(Math.abs(df) > Math.abs(dr) ? { u: a.u + df, v: a.v } : { u: a.u, v: a.v + dr });
  }
  path.push(to);
  for (let i = 0; i < path.length; i++) {
    const p = path[i];
    if (i === path.length - 1 && victim) {
      // Stop just short of the victim to fight it, then step onto the square.
      let du = victim.u - a.u, dv = victim.v - a.v; const n = Math.hypot(du, dv);
      if (n > .62) await walk(a, victim.u - du / n * .62, victim.v - dv / n * .62);
      await fight(a, victim);
    }
    await walk(a, p.u, p.v);
  }
  if (m.castle) {
    const r = g.sq[m.castle.from], rt = centre(m.castle.to);
    await transform(r, 'golem'); await walk(r, rt.u, rt.v); faceHome(r); await transform(r, 'rook'); r.moved = true;
  }
  if (a.t === 'r') { faceHome(a); await transform(a, 'rook'); }
  faceHome(a);
  if (m.promo) { sfx.transform(); addFx('puff', stageOf(a, 50), .8); a.t = 'q'; await wait(.3); }
  a.moved = true;
  g.sq = applyTo(g.sq, m);
  g.ep = m.double ? (m.from + m.to) / 2 : null;
  g.turn = enemy(g.turn);
  const inCheck = attacked(g.sq, kingOf(g.sq, g.turn), enemy(g.turn));
  const who = g.turn === 'w' ? 'White' : 'Black', other = g.turn === 'w' ? 'Black' : 'White';
  if (!anyLegal(g, g.turn)) {
    g.over = inCheck ? `Checkmate. ${other} wins` : 'Stalemate';
    sfx.gong(); setStatus(g.over + ' · click to play again');
  } else {
    if (inCheck) sfx.check();
    setStatus(inCheck ? `${who} is in check` : `${who} to move`);
  }
  busy = false;
}

// ============================================================ Input
let selected = null, targets = [], hover = null;
const setStatus = t => { statusEl.textContent = t; statusEl.hidden = !t; };
function toStage(e) { return { x: (e.clientX - view.left) / view.scale, y: (e.clientY - view.top) / view.scale }; }
function spriteOf(a) { return SPRITES[`${a.c === 'w' ? 'white' : 'black'}_${formOf(a)}_${a.view}`]; }
// The piece drawn under a point, nearest first, else the square under it.
function pick(pt) {
  // Tall pieces overlap the row behind them, so of all the drawings under the
  // point, take the one whose body (about mid-height) is closest to it.
  let best = null, bestD = Infinity;
  for (const a of actors) {
    const s = spriteOf(a); if (!s) continue;
    const f = project(a.u, a.v), k = s.scale;
    const x0 = f.x - s.ax * k * .8, x1 = f.x + (s.w - s.ax) * k * .8, y0 = f.y - s.ay * k * .92;
    if (!(pt.x > x0 && pt.x < x1 && pt.y > y0 && pt.y < f.y + 6)) continue;
    const d = Math.abs(pt.x - f.x) * .6 + Math.abs(pt.y - (f.y - s.ay * k * .4));
    if (d < bestD) { bestD = d; best = a; }
  }
  if (best) return { piece: best, index: game.sq.indexOf(best) };
  const b = unproject(pt.x, pt.y);
  if (b && b.u >= 0 && b.u < 8 && b.v >= 0 && b.v < 8) return { index: Math.floor(b.v) * 8 + Math.floor(b.u) };
  return null;
}
canvas.addEventListener('pointerdown', e => {
  startAudio();
  if (busy) return;
  if (game.over) { newGame(); setStatus('White to move'); sfx.select(); return; }
  const hit = pick(toStage(e));
  // A target under the pointer (an enemy piece to take, or a square) moves the selected piece.
  const viaSquare = hit && targets.find(m => m.to === hit.index);
  if (viaSquare) { perform(viaSquare); return; }
  // Clicking a piece's body can land on the square behind it: try the square under the pointer too.
  const b = unproject(toStage(e).x, toStage(e).y);
  const sqHit = b && b.u >= 0 && b.u < 8 && b.v >= 0 && b.v < 8 ? Math.floor(b.v) * 8 + Math.floor(b.u) : -1;
  const viaFloor = targets.find(m => m.to === sqHit);
  if (hit && hit.piece && hit.piece.c === game.turn && hit.index !== selected) {
    selected = hit.index; targets = legalMoves(game, selected); sfx.select(); return;
  }
  if (viaFloor) { perform(viaFloor); return; }
  if (hit && hit.index === selected) return;
  if (selected !== null) sfx.deny();
  selected = null; targets = [];
});
canvas.addEventListener('pointermove', e => {
  const hit = busy || game.over ? null : pick(toStage(e));
  hover = hit ? hit.index : null;
  const live = hit && ((hit.piece && hit.piece.c === game.turn) || targets.some(m => m.to === hit.index));
  canvas.style.cursor = game.over || live ? 'pointer' : 'default';
});

// ============================================================ The room
// Drawn once per resize into its own canvas; each frame starts from it.
const room = document.createElement('canvas');
const TORCHES = [{ x: 58, y: 118 }, { x: 966, y: 118 }];

// Seeded randomness, so the hand-drawn wobble is the same on every redraw.
let seed = 1;
const rand = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
const jit = a => (rand() - .5) * 2 * a;

// An ink line: a few segments with a slight wobble, like a pen stroke.
function ink(x, pts, width, wobble = .5) {
  x.lineWidth = width;
  x.beginPath();
  for (let i = 0; i < pts.length - 1; i++) {
    const [a, b] = [pts[i], pts[i + 1]];
    const n = Math.max(1, Math.round(Math.hypot(b.x - a.x, b.y - a.y) / 40));
    if (i === 0) x.moveTo(a.x + jit(wobble * .5), a.y + jit(wobble * .5));
    for (let k = 1; k <= n; k++) {
      const t = k / n, end = i === pts.length - 2 && k === n;
      x.lineTo(a.x + (b.x - a.x) * t + (end ? 0 : jit(wobble)), a.y + (b.y - a.y) * t + (end ? 0 : jit(wobble)));
    }
  }
  x.stroke();
}
const boardLine = (x, u1, v1, u2, v2, w, wob) => ink(x, [project(u1, v1), project(u2, v2)], w, wob);
const quad = (x, u0, v0, u1, v1) => {
  const p = [project(u0, v0), project(u1, v0), project(u1, v1), project(u0, v1)];
  x.beginPath(); x.moveTo(p[0].x, p[0].y); for (const q of p.slice(1)) x.lineTo(q.x, q.y); x.closePath();
};

function drawRoom(x, s, W, H) {
  x.lineCap = x.lineJoin = 'round';
  x.strokeStyle = INK; x.fillStyle = INK;
  seed = 7;

  // The window's edges in stage units.
  const L = -view.left / s, R = (W - view.left) / s, T = -view.top / s, B = (H - view.top) / s;
  x.fillStyle = PAPER; x.fillRect(L, T, R - L, B - T); x.fillStyle = INK;

  // ---- Back wall: ruled lines, tighter toward the floor ----
  const backV = -.75, wallFoot = project(0, backV).y;
  for (let y = wallFoot - 10, gap = 5.5; y > T; y -= gap, gap *= 1.07) ink(x, [{ x: L, y }, { x: R, y }], 1.3, .35);
  ink(x, [{ x: L, y: wallFoot - 4 }, { x: R, y: wallFoot - 4 }], 3.2, .3);   // skirting
  ink(x, [{ x: L, y: wallFoot }, { x: R, y: wallFoot }], 1.6, .3);

  // ---- Stone floor around the board: brick courses in perspective ----
  const far = unproject(0, B), uSpan = far ? Math.max(4 - far.u, far.u - 4) + 1 : 12;
  const uMin = 4 - Math.min(uSpan, 40), uMax = 4 + Math.min(uSpan, 40), vMax = far ? far.v + .2 : 10;
  const rows = []; for (let v = backV; v < vMax; v += .34) rows.push(v);
  rows.forEach((v0, r) => {
    const v1 = v0 + .34, off = r % 2 ? .25 : 0;
    for (let u0 = Math.floor(uMin) - off; u0 < uMax; u0 += .5) {
      const u1 = u0 + .5, mu = (u0 + u1) / 2, mv = (v0 + v1) / 2;
      if (mu > -.15 && mu < 8.15 && mv > -.15 && mv < 8.15) continue; // under the board
      if (((Math.floor(u0 * 2) + r) & 3) === 1) {                       // every few bricks: stippled
        const n = 40;
        for (let i = 0; i < n; i++) {
          const p = project(u0 + .06 + rand() * .38, v0 + .05 + rand() * .24);
          x.beginPath(); x.arc(p.x, p.y, .85 * p.scale, 0, 6.283); x.fill();
        }
      }
      boardLine(x, u0, v0, u0, v1, 1.1, .4);
    }
    boardLine(x, uMin - 1, v0, uMax + 1, v0, 1.2, .4);
  });

  // ---- The board ----
  // A raised lip, so the board sits on the floor rather than in it.
  x.fillStyle = PAPER; quad(x, -.16, -.16, 8.16, 8.16); x.fill(); x.fillStyle = INK;
  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) {
    if ((r + f) % 2 === 0) continue;
    // Dark square: dense diagonal hatching drawn on the board itself.
    x.save(); quad(x, f, r, f + 1, r + 1); x.clip();
    for (let k = -1.2; k < 1.2; k += .12) {
      const a = project(f + k, r - .1), b = project(f + k + 1.2, r + 1.1);
      ink(x, [a, b], 3.6 * (a.scale + b.scale) / 2, .35);
    }
    x.restore();
  }
  // Square edges: thin, so the hatching reads as the drawing, not a grid.
  for (let i = 1; i < 8; i++) { boardLine(x, 0, i, 8, i, .9, .35); boardLine(x, i, 0, i, 8, .9, .35); }
  // Outline and lip.
  x.lineWidth = 3.2; const o = [project(0, 0), project(8, 0), project(8, 8), project(0, 8), project(0, 0)];
  ink(x, o, 3.4, .4);
  ink(x, [project(-.16, -.16), project(8.16, -.16), project(8.16, 8.16), project(-.16, 8.16), project(-.16, -.16)], 1.6, .4);
  // The lip's front edge, a little shadow under it.
  const fl = project(-.16, 8.16), fr = project(8.16, 8.16);
  ink(x, [{ x: fl.x, y: fl.y + 7 }, { x: fr.x, y: fr.y + 7 }], 2.2, .4);

  // ---- Torch sconces: an iron plate, an arm and a cup on the wall ----
  for (const t of TORCHES) {
    x.fillStyle = PAPER;
    x.beginPath(); x.rect(t.x - 11, t.y + 4, 22, 34); x.fill(); ink(x, [{ x: t.x - 11, y: t.y + 4 }, { x: t.x + 11, y: t.y + 4 }, { x: t.x + 11, y: t.y + 38 }, { x: t.x - 11, y: t.y + 38 }, { x: t.x - 11, y: t.y + 4 }], 2, .3);
    for (const dy of [10, 32]) { x.beginPath(); x.arc(t.x, t.y + dy, 1.8, 0, 6.283); x.fillStyle = INK; x.fill(); }
    ink(x, [{ x: t.x, y: t.y + 22 }, { x: t.x, y: t.y + 8 }], 3.5, .2);
    x.fillStyle = PAPER; x.beginPath(); x.moveTo(t.x - 12, t.y - 4); x.lineTo(t.x + 12, t.y - 4); x.lineTo(t.x + 6, t.y + 9); x.lineTo(t.x - 6, t.y + 9); x.closePath(); x.fill();
    ink(x, [{ x: t.x - 12, y: t.y - 4 }, { x: t.x + 12, y: t.y - 4 }, { x: t.x + 6, y: t.y + 9 }, { x: t.x - 6, y: t.y + 9 }, { x: t.x - 12, y: t.y - 4 }], 2.4, .3);
    for (let k = -9; k <= 9; k += 4.5) ink(x, [{ x: t.x + k, y: t.y - 3 }, { x: t.x + k * .6, y: t.y + 8 }], 1, .2);
  }
}

// ============================================================ Frame
const light = document.createElement('canvas'), lx = light.getContext('2d');
let W = 0, H = 0, dpr = 1;
function resize() {
  dpr = window.devicePixelRatio || 1; W = innerWidth; H = innerHeight;
  for (const c of [canvas, room]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  const s = Math.min(W / STAGE_W, H / STAGE_H);
  Object.assign(view, { scale: s, left: (W - STAGE_W * s) / 2, top: (H - STAGE_H * s) / 2 });
  const x = room.getContext('2d');
  x.setTransform(dpr * s, 0, 0, dpr * s, dpr * view.left, dpr * view.top);
  drawRoom(x, s, W, H);
  light.width = Math.ceil(W / 4); light.height = Math.ceil(H / 4);
}

// Flicker: a few sines at odd rates, so it never quite repeats.
const flicker = (t, k) => .82 + .1 * Math.sin(t * 7.3 + k) + .06 * Math.sin(t * 13.1 + k * 2) + .04 * Math.sin(t * 23.7 + k * 5);

// Dust in the air and embers off the torches.
const motes = Array.from({ length: 46 }, () => ({ x: Math.random() * STAGE_W, y: Math.random() * STAGE_H, r: .6 + Math.random() * 1.4, s: Math.random() * 6.283 }));
const embers = [];

function squareMark(x, i, width, inset, wob) {
  const f = i % 8, r = i >> 3;
  ink(x, [project(f + inset, r + inset), project(f + 1 - inset, r + inset), project(f + 1 - inset, r + 1 - inset), project(f + inset, r + 1 - inset), project(f + inset, r + inset)], width, wob);
}
function dot(x, i, size) {
  const c = project(i % 8 + .5, (i >> 3) + .5), e = project(i % 8 + .5 + size, (i >> 3) + .5), n = project(i % 8 + .5, (i >> 3) + .5 + size);
  x.beginPath(); x.ellipse(c.x, c.y, e.x - c.x, n.y - c.y, 0, 0, 6.283);
  x.fillStyle = PAPER; x.fill(); x.lineWidth = 2.2; x.stroke();
}

function drawActor(x, a) {
  const s = spriteOf(a);
  if (!s || !s.img.complete || !s.img.naturalWidth) return;
  const f = project(a.u, a.v), k = s.scale, heavy = formOf(a) === 'golem';
  const bob = a.walking ? -Math.abs(Math.sin(a.phase * Math.PI)) * (heavy ? 3 : 7) : 0;
  const sway = a.walking ? Math.sin(a.phase * Math.PI) * (heavy ? .03 : .06) : 0;
  const breathe = 1 + Math.sin(now * 2.1 + a.id * 1.7) * .012;
  const jolt = a.hit > 0 ? Math.sin(now * 70) * 5 * a.hit : 0;
  // A soft shadow on the square, flattened to the board's tilt.
  x.save(); x.globalAlpha = a.alpha * .22; x.fillStyle = INK;
  x.beginPath(); x.ellipse(f.x, f.y + 3, 30 - bob, 8, 0, 0, 6.283); x.fill(); x.restore();
  x.save();
  x.globalAlpha = a.alpha;
  x.translate(f.x + jolt, f.y + 4 + bob); x.rotate(sway + a.rot); x.scale(a.flip ? -1 : 1, breathe);
  x.drawImage(s.img, -s.ax * k, -s.ay * k, s.w * k, s.h * k);
  x.restore();
}

function drawEffect(x, e) {
  const k = (now - e.t0) / e.dur;
  if (k >= 1) return false;
  seed = Math.floor(e.seed + now * 12); // the lines boil, like hand-drawn frames
  x.save(); x.strokeStyle = INK; x.lineCap = 'round';
  if (e.kind === 'spark') {
    const n = e.big ? 12 : 8, r0 = 6 + k * 30, r1 = r0 + (e.big ? 34 : 22) * (1 - k);
    for (let i = 0; i < n; i++) {
      const t = i / n * 6.283 + e.seed;
      ink(x, [{ x: e.x + Math.cos(t) * r0, y: e.y + Math.sin(t) * r0 }, { x: e.x + Math.cos(t) * r1, y: e.y + Math.sin(t) * r1 }], 3 * (1 - k) + .8, .5);
    }
    if (k < .3) { x.fillStyle = PAPER; x.beginPath(); x.arc(e.x, e.y, 10 * (1 - k), 0, 6.283); x.fill(); x.lineWidth = 2; x.stroke(); }
  } else if (e.kind === 'zap') {
    const pts = [{ x: e.x, y: e.y }];
    for (let i = 1; i < 9; i++) {
      const t = i / 9; pts.push({ x: e.x + (e.to.x - e.x) * t + jit(14), y: e.y + (e.to.y - e.y) * t + jit(14) });
    }
    pts.push(e.to);
    x.globalAlpha = 1 - k * .6;
    x.strokeStyle = PAPER; ink(x, pts, 9, 1); x.strokeStyle = INK; ink(x, pts, 3, 1);
    for (let i = 0; i < 7; i++) { const t = i / 7 * 6.283; ink(x, [{ x: e.to.x + Math.cos(t) * 10, y: e.to.y + Math.sin(t) * 10 }, { x: e.to.x + Math.cos(t) * (18 + k * 20), y: e.to.y + Math.sin(t) * (18 + k * 20) }], 2, .5); }
  } else if (e.kind === 'dust' || e.kind === 'puff') {
    const n = e.kind === 'puff' ? 9 : 7, R = (e.kind === 'puff' ? 34 : 26) + k * 40;
    x.globalAlpha = 1 - k; x.fillStyle = PAPER; x.lineWidth = 2;
    for (let i = 0; i < n; i++) {
      const t = i / n * 6.283 + e.seed, r = 10 + 8 * Math.sin(e.seed + i) + k * 8;
      const cx = e.x + Math.cos(t) * R, cy = e.y + Math.sin(t) * R * (e.kind === 'dust' ? .35 : .8) - k * 14;
      x.beginPath(); x.arc(cx, cy, r * (1 - k * .5), 0, 6.283); x.fill(); x.stroke();
    }
  }
  x.restore();
  return true;
}

function drawFlame(x, t, i) {
  const f = flicker(now, i * 3), h = 30 * f + 6, sway = Math.sin(now * 5.1 + i) * 4 + Math.sin(now * 11.7 + i) * 2;
  seed = Math.floor(now * 10) + i * 99;
  const b = t.y - 4;
  const shape = (w, hh, s) => {
    x.beginPath(); x.moveTo(t.x - w, b);
    x.bezierCurveTo(t.x - w * 1.3, b - hh * .45, t.x + s - w * .4, b - hh * .7, t.x + s, b - hh);
    x.bezierCurveTo(t.x + s + w * .4, b - hh * .7, t.x + w * 1.3, b - hh * .45, t.x + w, b);
    x.closePath();
  };
  x.save(); x.lineJoin = 'round';
  shape(11, h, sway); x.fillStyle = '#fff8e8'; x.fill(); x.lineWidth = 2.2; x.strokeStyle = INK; x.stroke();
  shape(5, h * .55, sway * .6); x.lineWidth = 1.4; x.stroke();
  x.restore();
  if (Math.random() < .12) embers.push({ x: t.x + jit(6), y: b - h * .8, vx: jit(10), vy: -30 - Math.random() * 30, life: 1 });
}

function frame(ms) {
  const t = ms / 1000, dt = Math.min(.05, t - now); now = t;
  for (const tw of tweens.slice()) {
    const k = Math.min(1, (now - tw.t0) / tw.dur);
    tw.fn(k);
    if (k >= 1) { tweens.splice(tweens.indexOf(tw), 1); tw.res(); }
  }
  for (const a of actors) a.hit = Math.max(0, a.hit - dt * 2.5);
  shake = Math.max(0, shake - dt * 30);

  const s = view.scale, sx = (Math.random() - .5) * shake, sy = (Math.random() - .5) * shake;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(room, sx * s * dpr, sy * s * dpr);
  ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * (view.left + sx * s), dpr * (view.top + sy * s));
  ctx.lineCap = ctx.lineJoin = 'round'; ctx.strokeStyle = INK;

  // Marks on the board: the line boils at 8 drawings a second.
  seed = Math.floor(now * 8) * 31 + 5;
  if (hover !== null && hover !== selected && !busy) { ctx.globalAlpha = .5; squareMark(ctx, hover, 1.6, .08, .8); ctx.globalAlpha = 1; }
  if (selected !== null) { squareMark(ctx, selected, 3.2, .06, 1); squareMark(ctx, selected, 1.4, .14, 1); }
  for (const m of targets) {
    if (m.take !== undefined) { squareMark(ctx, m.to, 2.6, .1, 1.2); }
    else dot(ctx, m.to, .11);
  }
  if (!busy && game.turn && !game.over) {
    const ki = kingOf(game.sq, game.turn);
    if (ki >= 0 && attacked(game.sq, ki, enemy(game.turn))) {
      ctx.globalAlpha = .6 + .4 * Math.sin(now * 6); squareMark(ctx, ki, 3.4, .04, 1.4); squareMark(ctx, ki, 2, .14, 1.4); ctx.globalAlpha = 1;
    }
  }

  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  for (const a of actors.slice().sort((p, q) => p.v - q.v)) drawActor(ctx, a);
  effects = effects.filter(e => drawEffect(ctx, e));

  // ---- Light: darkness everywhere but the board and the torches' pools ----
  const toCss = (X, Y) => ({ x: (view.left + X * s) / 4, y: (view.top + Y * s) / 4 });
  lx.setTransform(1, 0, 0, 1, 0, 0);
  lx.globalCompositeOperation = 'source-over'; lx.clearRect(0, 0, light.width, light.height);
  lx.fillStyle = 'rgba(16,12,8,.66)'; lx.fillRect(0, 0, light.width, light.height);
  lx.globalCompositeOperation = 'destination-out';
  const hole = (X, Y, r, a) => {
    const c = toCss(X, Y), R = r * s / 4, g = lx.createRadialGradient(c.x, c.y, 0, c.x, c.y, R);
    g.addColorStop(0, `rgba(0,0,0,${a})`); g.addColorStop(.55, `rgba(0,0,0,${a * .7})`); g.addColorStop(1, 'rgba(0,0,0,0)');
    lx.fillStyle = g; lx.fillRect(c.x - R, c.y - R, R * 2, R * 2);
  };
  const mid = project(4, 4.6);
  hole(mid.x, mid.y, 600 + 12 * Math.sin(now * .7), .97);
  TORCHES.forEach((tc, i) => hole(tc.x, tc.y - 20, 280 * flicker(now, i * 3), .9));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.drawImage(light, 0, 0, light.width * 4, light.height * 4);
  // A faint warm glow around each torch.
  ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * view.left, dpr * view.top);
  TORCHES.forEach((tc, i) => {
    const r = 170 * flicker(now, i * 3), g = ctx.createRadialGradient(tc.x, tc.y - 20, 0, tc.x, tc.y - 20, r);
    g.addColorStop(0, 'rgba(255,200,120,.16)'); g.addColorStop(1, 'rgba(255,200,120,0)');
    ctx.fillStyle = g; ctx.fillRect(tc.x - r, tc.y - 20 - r, r * 2, r * 2);
  });
  TORCHES.forEach((tc, i) => drawFlame(ctx, tc, i));

  // Embers rise and fade; dust drifts through the light.
  ctx.fillStyle = '#ffe4b0';
  for (const e of embers) {
    e.x += e.vx * dt; e.y += e.vy * dt; e.vx += jit(40) * dt; e.life -= dt * .7;
    ctx.globalAlpha = Math.max(0, e.life); ctx.fillRect(e.x - 1, e.y - 1, 2, 2);
  }
  for (let i = embers.length - 1; i >= 0; i--) if (embers[i].life <= 0) embers.splice(i, 1);
  for (const m of motes) {
    m.s += dt * .4; m.x += Math.sin(m.s) * dt * 6; m.y -= dt * 3;
    if (m.y < -10) { m.y = STAGE_H + 10; m.x = Math.random() * STAGE_W; }
    ctx.globalAlpha = .25 + .25 * Math.sin(m.s * 3);
    ctx.beginPath(); ctx.arc(m.x, m.y, m.r, 0, 6.283); ctx.fillStyle = '#fff6e2'; ctx.fill();
  }
  ctx.globalAlpha = 1;
  requestAnimationFrame(frame);
}

let pending = 0;
addEventListener('resize', () => { clearTimeout(pending); pending = setTimeout(resize, 100); });
newGame();
resize();
setStatus('White to move · click a piece');
requestAnimationFrame(frame);
