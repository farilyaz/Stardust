import { pieceSvg } from '/pieces.js';

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const LEVELS = [['Spark', 'Just learning'], ['Comet', 'Casual'], ['Meteor', 'Club player'],
  ['Nova', 'Quick thinker'], ['Quasar', 'Strong'], ['Supernova', 'Full strength']];
const TIMES = [[0, 'No clock'], [3, '3 min'], [10, '10 min'], [30, '30 min']];
const SIDES = [['w', 'White'], ['r', 'Random'], ['b', 'Black']];
const $ = id => document.getElementById(id);
const load = (key, fallback) => {
  try { return JSON.parse(localStorage.getItem('stardust.' + key)) ?? fallback; } catch { return fallback; }
};
const save = (key, value) => {
  try { localStorage.setItem('stardust.' + key, JSON.stringify(value)); } catch { /* storage is optional */ }
};

const prefs = { level: 2, time: 0, side: 'w', theme: 'nebula', sound: true, eval: true, ...load('prefs', {}) };
let game = null;      // { moves, color, level, time, clocks, result }
let state = null;     // latest server view of the game
let view = 0;         // position being shown
let flipped = false;
let selected = null, drag = null, hint = null;
let thinking = false, busy = false, token = 0, lastTick = 0;
const evals = new Map();

// ---- Server ----
async function api(path, g) {
  const res = await fetch('/api/' + path, { method: 'POST', body: `${START}\n${g.moves.join(' ')}\n${g.level}` });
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
    if (hint && atEnd() && (index(hint) === i || index(hint.slice(2)) === i)) cls.push('hint');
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
    const title = bot ? `Stardust · ${LEVELS[game?.level ?? prefs.level][0]}` : 'You';
    $(id).innerHTML = `<div class="avatar">${bot ? '<img src="/mascot.png" alt="">' : '♟'}</div>
      <div class="who">${title}${bot && thinking ? '<span class="thinking">thinking…</span>' : ''}${material(c)}</div>
      ${game?.time ? `<div class="clock" data-c="${c}"></div>` : ''}`;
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
function drawEval() {
  const e = evals.get(view);
  if (!e) return;
  const pct = e.mate != null ? (e.mate > 0 ? 100 : 0) : 100 / (1 + Math.exp(-e.score / 250));
  $('evalFill').style.height = Math.min(Math.max(pct, 3), e.mate > 0 ? 100 : 97) + '%';
  $('evalText').textContent = e.text ?? (e.mate != null ? 'M' + Math.abs(e.mate) : (Math.abs(e.score) / 100).toFixed(1));
  $('evalText').className = pct < 50 ? 'losing' : '';
}
function draw() {
  document.documentElement.dataset.theme = prefs.theme;
  document.body.classList.toggle('flipped', flipped);
  document.body.classList.toggle('no-eval', !prefs.eval);
  $('navEval').setAttribute('aria-pressed', prefs.eval);
  $('navSound').setAttribute('aria-pressed', prefs.sound);
  $('theme').value = prefs.theme;
  $('setup').hidden = !!game;
  $('game').hidden = !game;
  drawSquares(); drawPieces(); drawPlayers(); drawMoves(); drawEval();
  if (!game) return;
  $('gameTitle').textContent = `vs ${LEVELS[game.level][0]}`;
  $('statusText').textContent = game.result ? game.result.text : thinking ? 'Stardust is thinking' : 'Your move';
  for (const id of ['undo', 'hint', 'resign', 'pgn']) $(id).hidden = !!game.result && id !== 'pgn';
  $('hint').disabled = !myTurn();
  $('undo').disabled = busy || thinking || game.moves.length < (game.color === 'w' ? 2 : 3);
  $('again').hidden = !game.result;
}
function show(i) {
  if (!state) return;
  view = Math.max(0, Math.min(state.fens.length - 1, i));
  selected = null;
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
  selected = hint = null;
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
    const e = await api('eval', { moves: game.moves.slice(0, at), level: 5 });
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
  selected = drag = hint = null;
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
  begin({ moves: [], color, side: opts.side, level: opts.level, time: opts.time, clocks: { w: opts.time * 60000, b: opts.time * 60000 }, result: null });
}
function toSetup() {
  reset();
  game = state = null;
  view = 0;
  flipped = false;
  persist();
  draw();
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
$('board').addEventListener('pointerdown', e => {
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
  if (!drag) return;
  dragTo(e);
  const over = squareAt(e);
  if (over !== drag.over) { drag.over = over; drawSquares(); }
});
function drop(e) {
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
function options(id, items, key, label) {
  $(id).setAttribute('role', 'radiogroup');
  const paint = () => $(id).replaceChildren(...items.map((item, i) => {
    const value = key === 'level' ? i : item[0], b = document.createElement('button');
    b.innerHTML = label(item);
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', prefs[key] === value);
    b.onclick = () => { prefs[key] = value; save('prefs', prefs); paint(); draw(); };
    return b;
  }));
  paint();
}
options('levels', LEVELS, 'level', ([n, d]) => `<b>${n}</b><small>${d}</small>`);
options('times', TIMES, 'time', ([, n]) => n);
options('sides', SIDES, 'side', ([, n]) => n);
const toggle = key => { prefs[key] = !prefs[key]; save('prefs', prefs); draw(); requestEval(); };
$('start').onclick = () => newGame(prefs);
$('navNew').onclick = $('again').onclick = toSetup;
$('navFlip').onclick = () => { flipped = !flipped; draw(); };
$('navEval').onclick = () => toggle('eval');
$('navSound').onclick = () => toggle('sound');
$('theme').onchange = e => { prefs.theme = e.target.value; save('prefs', prefs); draw(); };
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
    const e = await api('eval', { moves: game.moves, level: 5 });
    if (mine === token && at === game.moves.length) { hint = e.move; draw(); }
  } catch (e) { showError(e); }
};
$('pgn').onclick = async () => {
  const me = 'You', bot = `Stardust (${LEVELS[game.level][0]})`, w = game.color === 'w';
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
  if (e.target.matches('select') || $('result').open) return;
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
