import { pieceSvg } from '/pieces.js';

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
// A rough guess: not measured against rated engines yet, hence the '?'.
const BOT = 'Stardust', RATING = '2300?';
const TIMES = [[0, '∞'], [3, '3'], [10, '10'], [30, '30']];
const THEMES = [['nebula', 'Nebula'], ['forest', 'Forest'], ['walnut', 'Walnut'], ['ocean', 'Ocean']];
const SIDES = [['w', 'White'], ['r', 'Random'], ['b', 'Black']];
const $ = id => document.getElementById(id);
const load = (key, fallback) => {
  try { return JSON.parse(localStorage.getItem('stardust.' + key)) ?? fallback; } catch { return fallback; }
};
const save = (key, value) => {
  try { localStorage.setItem('stardust.' + key, JSON.stringify(value)); } catch { /* storage is optional */ }
};

const prefs = { time: 0, side: 'w', theme: 'nebula', sound: true, eval: true, ...load('prefs', {}) };
let game = null;      // { moves, color, side, time, clocks, result }
let state = null;     // latest server view of the game
let view = 0;         // position being shown
let flipped = false;
let selected = null, drag = null;
let marks = [], sketch = null; // planning arrows; from === to marks a square
let thinking = false, busy = false, token = 0, lastTick = 0;
const evals = new Map();

// ---- Server ----
async function api(path, g) {
  const clock = g.time ? Math.max(1, Math.round(g.clocks[g.color === 'w' ? 'b' : 'w'])) : 0;
  const res = await fetch('/api/' + path, { method: 'POST', body: `${START}\n${g.moves.join(' ')}\n${clock}` });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error);
  return data;
}
function showError(e) {
  $('error').hidden = !e;
  if (e) $('error').textContent = `Could not reach Stardust (${e.message}). Is the server still running?`;
}

// ---- Geometry ----
const name = i => 'abcdefgh'[i % 8] + (1 + (i >> 3));
const index = s => s.charCodeAt(0) - 97 + (s.charCodeAt(1) - 49) * 8;
const place = i => flipped ? [7 - i % 8, i >> 3] : [i % 8, 7 - (i >> 3)];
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

// ---- Board ----
const squares = [], pieces = new Map(); // square -> { code, el }
for (let i = 0; i < 64; i++) {
  const el = document.createElement('div');
  $('board').append(el);
  squares.push(el);
}
const currentFen = () => state ? state.fens[view] : START;
const atEnd = () => !state || view === state.fens.length - 1;
const myTurn = () => game && !game.result && state && atEnd() && !thinking && !busy && state.turn === game.color;

function movePiece(p, i) {
  const [x, y] = place(i);
  p.el.style.transform = `translate(${x * 100}%, ${y * 100}%)`;
}
function drawPieces() {
  const want = parseFen(currentFen());
  const loose = [];
  for (const [i, p] of [...pieces]) if (want.get(i) !== p.code) { loose.push([i, p]); pieces.delete(i); }
  for (const [i, code] of want) {
    if (pieces.has(i)) continue;
    // Reuse a piece that left its square, so it slides to the new one.
    const k = loose.findIndex(([, p]) => p.code === code);
    let p;
    if (k >= 0) p = loose.splice(k, 1)[0][1];
    else {
      p = { code, el: document.createElement('div') };
      p.el.className = 'piece';
      p.el.innerHTML = pieceSvg(code);
      $('board').append(p.el);
    }
    pieces.set(i, p);
  }
  for (const [, p] of loose) p.el.remove();
  for (const [i, p] of pieces) if (drag?.piece !== p) movePiece(p, i);
}
function drawSquares() {
  const last = game && view > 0 ? game.moves[view - 1] : null;
  const map = parseFen(currentFen());
  const targets = selected === null ? [] : state.legal.filter(m => index(m) === selected).map(m => index(m.slice(2)));
  const turn = currentFen().split(' ')[1];
  // The server's check flag covers the final position; SAN covers earlier ones.
  const inCheck = state && (atEnd() ? state.check : /[+#]$/.test(state.sans[view - 1] || ''));
  squares.forEach((el, i) => {
    const [x, y] = place(i);
    el.style.left = x * 12.5 + '%';
    el.style.top = y * 12.5 + '%';
    const cls = ['sq'];
    if ((x + y) % 2) cls.push('dark');
    if (last && (index(last) === i || index(last.slice(2)) === i)) cls.push('last');
    if (selected === i) cls.push('sel');
    if (inCheck && map.get(i) === turn + 'k') cls.push('check');
    if (targets.includes(i)) cls.push(map.has(i) ? 'ring' : 'dot');
    if (drag?.over === i) cls.push('over');
    el.className = cls.join(' ');
    el.innerHTML = (x === 0 ? `<i class="coord rank">${1 + (i >> 3)}</i>` : '') +
      (y === 7 ? `<i class="coord file">${'abcdefgh'[i % 8]}</i>` : '');
  });
}

// ---- Panels ----
const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9 };
function material(color) {
  const count = {};
  for (const code of parseFen(currentFen()).values()) count[code] = (count[code] || 0) + 1;
  const other = color === 'w' ? 'b' : 'w';
  let html = '', lead = 0;
  for (const k of 'pnbrq') {
    const start = { p: 8, n: 2, b: 2, r: 2, q: 1 }[k];
    html += pieceSvg(other + k).repeat(Math.max(0, start - (count[other + k] || 0)));
    lead += ((count[color + k] || 0) - (count[other + k] || 0)) * VALUE[k];
  }
  return `<div class="captured">${html}${lead > 0 ? `<em>+${lead}</em>` : ''}</div>`;
}
function clockText(ms) {
  const s = Math.max(0, Math.ceil(ms / 1000));
  return ms < 20000 ? (Math.max(0, ms) / 1000).toFixed(1) : `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
function drawClocks() {
  for (const c of 'wb') {
    const el = document.querySelector(`.clock[data-c=${c}]`);
    if (!el) continue;
    el.textContent = clockText(game.clocks[c]);
    el.classList.toggle('active', !game.result && state?.turn === c);
    el.classList.toggle('low', game.clocks[c] < 20000);
  }
}
function drawPlayers() {
  const bottom = flipped ? 'b' : 'w', mine = game?.color ?? 'w';
  for (const [id, c] of [['topPlayer', bottom === 'w' ? 'b' : 'w'], ['bottomPlayer', bottom]]) {
    const bot = c !== mine;
    const who = bot ? `${BOT} <small title="Rough estimate, not measured yet">(${RATING})</small>` : 'You';
    $(id).innerHTML = `<span class="who${bot && thinking ? ' thinking' : ''}">${who}</span>${material(c)}
      ${game?.time ? `<span class="clock" data-c="${c}"></span>` : ''}`;
  }
  if (game?.time) drawClocks();
}
function drawMoves() {
  const list = $('moves');
  list.replaceChildren();
  (state?.sans ?? []).forEach((san, i) => {
    if (i % 2 === 0) {
      const li = document.createElement('li');
      li.innerHTML = `<span>${i / 2 + 1}.</span>`;
      list.append(li);
    }
    const b = document.createElement('button');
    b.textContent = san;
    if (view === i + 1) b.className = 'now';
    b.onclick = () => show(i + 1);
    list.lastChild.append(b);
  });
  list.querySelector('.now')?.scrollIntoView({ block: 'nearest' });
}
// White's point of view, as +1.3 or -0.4; M3 or -M3 for forced mates.
function evalLabel(e) {
  if (e.text) return e.text;
  if (e.mate != null) return (e.mate < 0 ? '-M' : '+M') + Math.abs(e.mate);
  const v = (e.score / 100).toFixed(1);
  return v === '0.0' || v === '-0.0' ? '0.0' : e.score > 0 ? '+' + v : v;
}
function drawEval() {
  const e = evals.get(view);
  if (!e) return;
  const pct = e.mate != null ? (e.mate > 0 ? 100 : 0) : Math.min(Math.max(100 / (1 + Math.exp(-e.score / 250)), 4), 96);
  $('evalFill').style.height = pct + '%';
  $('evalText').textContent = evalLabel(e);
  $('evalText').classList.toggle('losing', pct < 50);
}

// ---- Arrows ----
const COLORS = { orange: '#f5a524', green: '#6cbf4b', blue: '#4ba3e3', red: '#e5534b', hint: '#22c3c9' };
const center = i => place(i).map(v => v + .5);
function arrowPath(from, to) {
  const a = center(from), b = center(to), dx = b[0] - a[0], dy = b[1] - a[1];
  const pts = [a];
  // Knight moves bend: the long leg first, like the piece moves.
  if (Math.abs(dx * dy) === 2) pts.push(Math.abs(dx) > Math.abs(dy) ? [b[0], a[1]] : [a[0], b[1]]);
  pts.push(b);
  const toward = (p, q, d) => { const l = Math.hypot(q[0] - p[0], q[1] - p[1]); return [p[0] + (q[0] - p[0]) / l * d, p[1] + (q[1] - p[1]) / l * d]; };
  const prev = pts[pts.length - 2], neck = toward(b, prev, .36);
  const u = toward([0, 0], [b[0] - prev[0], b[1] - prev[1]], 1);
  pts[0] = toward(a, pts[1], .3);
  pts[pts.length - 1] = neck;
  const head = [b, [neck[0] - u[1] * .24, neck[1] + u[0] * .24], [neck[0] + u[1] * .24, neck[1] - u[0] * .24]];
  return [pts.join(' '), head.join(' ')];
}
function drawMarks() {
  const all = sketch && sketch.to !== null ? [...marks, sketch] : marks;
  const squareArt = [], arrowArt = [];
  for (const m of all) {
    const c = COLORS[m.color];
    if (m.from === m.to) {
      const [x, y] = place(m.from);
      if (m !== sketch) squareArt.push(`<rect x="${x}" y="${y}" width="1" height="1" fill="${c}" opacity=".7"/>`);
      continue;
    }
    const [line, head] = arrowPath(m.from, m.to);
    arrowArt.push(`<g opacity=".82"><polyline points="${line}" fill="none" stroke="${c}" stroke-width=".17" stroke-linejoin="round"/><polygon points="${head}" fill="${c}"/></g>`);
  }
  $('marks').innerHTML = squareArt.join('');
  $('arrows').innerHTML = arrowArt.join('');
}
function addMark(m) {
  const same = marks.findIndex(o => o.from === m.from && o.to === m.to);
  const old = same >= 0 ? marks.splice(same, 1)[0] : null;
  // Drawing the same mark again erases it; another colour replaces it.
  if (old?.color !== m.color) marks.push(m);
}
function clearMarks() { marks = []; drawMarks(); }

function draw() {
  document.documentElement.dataset.theme = prefs.theme;
  document.body.classList.toggle('flipped', flipped);
  document.body.classList.toggle('no-eval', !prefs.eval);
  $('navEval').setAttribute('aria-pressed', prefs.eval);
  $('navSound').setAttribute('aria-pressed', prefs.sound);
  drawSquares(); drawPieces(); drawMarks(); drawPlayers(); drawMoves(); drawEval();
  $('statusText').textContent = game?.result?.text ?? '';
  for (const id of ['hint', 'undo', 'resign']) $(id).disabled = !game || !!game.result;
  if (!game || game.result) return;
  $('hint').disabled = !myTurn();
  $('undo').disabled = busy || thinking || game.moves.length < (game.color === 'w' ? 2 : 3);
  $('resign').disabled = !game.moves.length;
}
function show(i) {
  if (!state) return;
  view = Math.max(0, Math.min(state.fens.length - 1, i));
  selected = null;
  marks = [];
  draw();
  requestEval();
}

// ---- Sound ----
let audio;
function beep(freq, time = 0.07, volume = 0.14) {
  if (!prefs.sound) return;
  try {
    audio ??= new AudioContext();
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = 'triangle';
    o.frequency.setValueAtTime(freq, audio.currentTime);
    o.frequency.exponentialRampToValueAtTime(freq * .55, audio.currentTime + time);
    g.gain.setValueAtTime(volume, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(.001, audio.currentTime + time);
    o.connect(g).connect(audio.destination);
    o.start();
    o.stop(audio.currentTime + time);
  } catch { /* sound is optional */ }
}
function moveSound() {
  const san = state.sans.at(-1) ?? '';
  if (game.result) { beep(520, .25); setTimeout(() => beep(390, .35), 140); }
  else if (/[+#]/.test(san)) beep(760, .12);
  else if (san.includes('x')) beep(230, .1, .25);
  else beep(340);
}

// ---- Game flow ----
const persist = () => save('game', game);
async function refresh(mine) {
  const s = await api('state', game);
  if (mine !== token) return false;
  state = s;
  view = s.fens.length - 1;
  selected = null;
  if (s.status !== 'playing' && !game.result) {
    const text = { stalemate: 'Draw by stalemate', material: 'Draw by insufficient material', fifty: 'Draw by the fifty-move rule', repetition: 'Draw by repetition' }[s.status];
    if (text) game.result = { score: '1/2-1/2', text };
    else win(s.turn === 'w' ? 'b' : 'w', 'checkmate');
  }
  return true;
}
function win(color, how) {
  game.result = { score: color === 'w' ? '1-0' : '0-1', text: `${color === 'w' ? 'White' : 'Black'} wins by ${how}` };
}
function finish() {
  persist();
  draw();
  const r = game.result.score;
  $('resultTitle').textContent = r === '1/2-1/2' ? 'Draw' : (r === '1-0') === (game.color === 'w') ? 'You won!' : 'Stardust won';
  $('resultText').textContent = game.result.text;
  if (!$('result').open) $('result').showModal();
}
async function requestEval() {
  if (!prefs.eval || !game || !state || evals.has(view)) return;
  const at = view, mine = token;
  // Finished positions have an exact result instead of an estimate.
  if (atEnd() && state.status !== 'playing') {
    evals.set(at, state.status === 'checkmate' ? { mate: state.turn === 'w' ? -1 : 1, text: '#' } : { score: 0 });
    return drawEval();
  }
  try {
    const e = await api('eval', { moves: game.moves.slice(0, at) });
    if (mine !== token || e.move == null) return;
    evals.set(at, e);
    drawEval();
  } catch (e) { showError(e); }
}
async function engineMove() {
  const mine = token;
  if (game.result || state.turn === game.color) return;
  thinking = true;
  draw();
  try {
    const [r] = await Promise.all([api('go', game), new Promise(r => setTimeout(r, 350))]);
    if (mine !== token || game.result) return;
    game.moves.push(r.move);
    thinking = false;
    if (!await refresh(mine)) return;
    afterMove();
  } catch (e) {
    if (mine !== token) return;
    thinking = false;
    showError(e);
    draw();
  }
}
function afterMove() {
  showError(null);
  persist();
  draw();
  moveSound();
  requestEval();
  if (game.result) setTimeout(finish, 500);
}
async function userMove(uci) {
  const mine = token;
  busy = true;
  selected = null;
  game.moves.push(uci);
  try {
    if (!await refresh(mine)) return;
    busy = false;
    afterMove();
    engineMove();
  } catch (e) {
    if (mine !== token) return;
    game.moves.pop();
    busy = false;
    showError(e);
    draw();
  }
}
function tryMove(from, to) {
  const options = state.legal.filter(m => m.startsWith(name(from) + name(to)));
  if (!options.length) return false;
  if (options.length === 1) userMove(options[0]);
  else choosePromotion(to, options);
  return true;
}
function choosePromotion(to, options) {
  selected = null;
  draw();
  const [x, y] = place(to);
  const shade = document.createElement('div'), box = document.createElement('div');
  shade.className = 'shade';
  box.className = 'promo';
  box.style.left = x * 12.5 + '%';
  box.style[y === 0 ? 'top' : 'bottom'] = 0;
  const close = () => { shade.remove(); box.remove(); };
  for (const k of 'qnrb') {
    const b = document.createElement('button');
    b.innerHTML = pieceSvg(game.color + k);
    b.setAttribute('aria-label', { q: 'Queen', n: 'Knight', r: 'Rook', b: 'Bishop' }[k]);
    b.onclick = () => { close(); if (myTurn()) userMove(options.find(m => m.endsWith(k))); };
    box.append(b);
  }
  shade.onclick = close;
  $('board').append(shade, box);
}
function reset() {
  token++;
  thinking = busy = false;
  selected = drag = sketch = null;
  marks = [];
  evals.clear();
  $('evalFill').style.height = '50%';
  $('evalText').textContent = '';
  document.querySelectorAll('.promo, .shade').forEach(e => e.remove());
}
async function begin(g) {
  reset();
  game = g;
  state = null;
  view = 0;
  flipped = game.color === 'b';
  lastTick = performance.now();
  const mine = token;
  try {
    if (!await refresh(mine)) return;
    showError(null);
    persist();
    draw();
    requestEval();
    engineMove();
  } catch (e) {
    game = null;
    draw();
    showError(e);
  }
}
function newGame(opts) {
  const color = opts.side === 'r' ? (Math.random() < .5 ? 'w' : 'b') : opts.side;
  begin({ moves: [], color, side: opts.side, time: opts.time, clocks: { w: opts.time * 60000, b: opts.time * 60000 }, result: null });
}
// ---- Board input ----
function squareAt(e) {
  const r = $('board').getBoundingClientRect();
  const x = Math.floor((e.clientX - r.left) / r.width * 8), y = Math.floor((e.clientY - r.top) / r.height * 8);
  if (x < 0 || y < 0 || x > 7 || y > 7) return null;
  return flipped ? y * 8 + 7 - x : (7 - y) * 8 + x;
}
function dragTo(e) {
  const r = $('board').getBoundingClientRect(), s = r.width / 8;
  drag.piece.el.style.transform = `translate(${e.clientX - r.left - s / 2}px, ${e.clientY - r.top - s / 2}px)`;
}
$('board').addEventListener('contextmenu', e => e.preventDefault());
$('board').addEventListener('pointerdown', e => {
  if (e.button === 2) {
    if (drag) return cancelDrag();
    const i = squareAt(e);
    const color = e.shiftKey && e.altKey ? 'red' : e.shiftKey ? 'green' : e.altKey ? 'blue' : 'orange';
    sketch = { from: i, to: i, color };
    $('board').setPointerCapture(e.pointerId);
    return;
  }
  if (e.button === 0 && marks.length) clearMarks();
  if (e.button !== 0 || !myTurn() || e.target.closest('.promo, .shade')) return;
  const i = squareAt(e);
  if (selected !== null && selected !== i && tryMove(selected, i)) return;
  const piece = pieces.get(i);
  if (piece?.code[0] !== game.color) { selected = null; return draw(); }
  drag = { from: i, piece, over: i, wasSelected: selected === i };
  selected = i;
  $('board').setPointerCapture(e.pointerId);
  piece.el.classList.add('drag');
  dragTo(e);
  drawSquares();
});
$('board').addEventListener('pointermove', e => {
  if (sketch) {
    const to = squareAt(e);
    if (to !== sketch.to) { sketch.to = to; drawMarks(); }
    return;
  }
  if (!drag) return;
  dragTo(e);
  const over = squareAt(e);
  if (over !== drag.over) { drag.over = over; drawSquares(); }
});
function cancelDrag() {
  drag.piece.el.classList.remove('drag');
  drag = selected = null;
  draw();
}
function drop(e) {
  if (sketch && (e.type !== 'pointerup' || e.button === 2)) {
    const m = sketch;
    sketch = null;
    // A plain right-click marks a square, in red unless a modifier is held.
    if (e.type === 'pointerup' && m.to !== null) addMark(m.from === m.to && m.color === 'orange' ? { ...m, color: 'red' } : m);
    return drawMarks();
  }
  if (!drag) return;
  const d = drag, to = e.type === 'pointerup' ? squareAt(e) : null;
  drag = null;
  d.piece.el.classList.remove('drag');
  if (to !== null && to !== d.from && myTurn() && tryMove(d.from, to)) return;
  if (to === d.from && d.wasSelected) selected = null;
  draw();
}
$('board').addEventListener('pointerup', drop);
$('board').addEventListener('pointercancel', drop);

// ---- Controls ----
function options(id, items, key) {
  const paint = () => $(id).replaceChildren(...items.map(([value, label]) => {
    const b = document.createElement('button');
    b.textContent = label;
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', prefs[key] === value);
    b.onclick = () => { prefs[key] = value; save('prefs', prefs); paint(); draw(); };
    return b;
  }));
  paint();
}
options('times', TIMES, 'time');
options('sides', SIDES, 'side');
options('themes', THEMES, 'theme');
const toggle = key => { prefs[key] = !prefs[key]; save('prefs', prefs); draw(); requestEval(); };
$('start').onclick = () => { $('setup').close(); newGame(prefs); };
$('navNew').onclick = () => $('setup').showModal();
$('navSettings').onclick = () => $('settings').showModal();
// Clicking outside a dialog closes it.
document.querySelectorAll('dialog').forEach(d => d.addEventListener('click', e => { if (e.target === d) d.close(); }));
$('navFlip').onclick = () => { flipped = !flipped; draw(); };
$('navEval').onclick = () => toggle('eval');
$('navSound').onclick = () => toggle('sound');
$('rematch').onclick = () => { $('result').close(); newGame(game); };
$('review').onclick = () => $('result').close();
$('resign').onclick = () => {
  token++;
  thinking = busy = false;
  win(game.color === 'w' ? 'b' : 'w', 'resignation');
  finish();
};
$('undo').onclick = async () => {
  if (busy || thinking) return;
  const mine = ++token;
  const keep = game.moves;
  // Back to the previous position where it was your turn.
  game.moves = keep.slice(0, keep.length - (state.turn === game.color ? 2 : 1));
  for (const k of [...evals.keys()]) if (k > game.moves.length) evals.delete(k);
  try { if (await refresh(mine)) { persist(); draw(); requestEval(); } } catch (e) { game.moves = keep; showError(e); }
};
$('hint').onclick = async () => {
  const mine = token, at = game.moves.length;
  try {
    const e = await api('eval', { moves: game.moves });
    if (mine === token && at === game.moves.length) { marks = [...marks.filter(m => m.color !== 'hint'), { from: index(e.move), to: index(e.move.slice(2)), color: 'hint' }]; drawMarks(); }
  } catch (e) { showError(e); }
};
$('pgn').onclick = async () => {
  const me = 'You', bot = BOT, w = game.color === 'w';
  const score = game.result?.score ?? '*';
  const date = new Date().toISOString().slice(0, 10).replaceAll('-', '.');
  const tags = { Event: 'Casual game', Site: 'Stardust', Date: date, Round: '-', White: w ? me : bot, Black: w ? bot : me, Result: score };
  const text = Object.entries(tags).map(([k, v]) => `[${k} "${v}"]`).join('\n') + '\n\n' +
    state.sans.map((s, i) => (i % 2 ? '' : `${i / 2 + 1}. `) + s).join(' ') + ` ${score}\n`;
  try { await navigator.clipboard.writeText(text); $('pgn').textContent = 'Copied'; } catch { $('pgn').textContent = 'Copy blocked'; }
  setTimeout(() => $('pgn').textContent = 'Copy PGN', 1500);
};
const steps = { first: () => 0, prev: () => view - 1, next: () => view + 1, last: () => Infinity };
document.querySelectorAll('[data-go]').forEach(b => b.onclick = () => show(steps[b.dataset.go]()));
addEventListener('keydown', e => {
  if (document.querySelector('dialog[open]')) return;
  const go = { ArrowLeft: 'prev', ArrowRight: 'next', ArrowUp: 'first', ArrowDown: 'last' }[e.key];
  if (go && game) { e.preventDefault(); show(steps[go]()); }
});
setInterval(() => {
  const now = performance.now(), dt = now - lastTick;
  lastTick = now;
  // Clocks start after the first move.
  if (!game?.time || game.result || !state || !game.moves.length) return;
  game.clocks[state.turn] -= dt;
  if (game.clocks[state.turn] <= 0) {
    game.clocks[state.turn] = 0;
    token++;
    thinking = busy = false;
    win(state.turn === 'w' ? 'b' : 'w', 'timeout');
    finish();
  } else drawClocks();
}, 100);
addEventListener('pagehide', () => { if (game) persist(); });

draw();
const saved = load('game', null);
if (saved?.moves) begin(saved);
else newGame(prefs);
