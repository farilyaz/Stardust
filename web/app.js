import { ask } from '/ask.js';
import { LOCAL } from '/host.js';
import { pieceSvg } from '/pieces.js';
import { party, raise, sounds, vanish } from '/fx.js';
import { GRADES, accuracy, grade, icon, openingName, ratingFor, winChance } from '/review.js';

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
// Measured natively, see the README. In a browser it is somewhat weaker.
const BOT = 'Stardust', RATING = '~3514';
// Counts an event in GoatCounter (loaded in index.html). Does nothing if it is blocked.
const track = name => { try { window.goatcounter?.count({ path: name, title: name, event: true }); } catch {} };
// Minutes and seconds added per move.
const TIMES = [
  ['Bullet', 'bullet', [[1, 0], [1, 1], [2, 1]]],
  ['Blitz', 'blitz', [[3, 0], [3, 2], [5, 0]]],
  ['Rapid', 'rapid', [[10, 0], [15, 10], [30, 0]]],
];
const ICON = {
  bullet: '<path d="M4 20l5-1 10-10c2-2 2-5 1-6-1-1-4-1-6 1L4 14l-1 5zM8 10l6 6"/>',
  blitz: '<path d="M13 2 5 14h6l-1 8 9-13h-7z"/>',
  rapid: '<circle cx="12" cy="13.500" r="8"/><path d="M12 13.500V9M9.500 2h5M12 2v3.500"/>',
  none: '<path d="M12 12c-2-2.700-3.500-4-5.500-4a4 4 0 0 0 0 8c2 0 3.500-1.300 5.500-4s3.500-4 5.500-4a4 4 0 0 1 0 8c-2 0-3.500-1.300-5.500-4z"/>',
  custom: '<path d="M4 7h9M19 7h1M4 17h1M11 17h9"/><circle cx="16" cy="7" r="2.500"/><circle cx="8" cy="17" r="2.500"/>',
};
const svg = key => `<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">${ICON[key]}</svg>`;
const THEMES = [['brown', 'Brown'], ['green', 'Green'], ['blue', 'Blue'], ['purple', 'Purple'], ['gray', 'Gray']];
const SIDES = [['w', 'White'], ['r', 'Random'], ['b', 'Black']];
const $ = id => document.getElementById(id);
const load = (key, fallback) => {
  try { return JSON.parse(localStorage.getItem('stardust.' + key)) ?? fallback; } catch { return fallback; }
};
const save = (key, value) => {
  try { localStorage.setItem('stardust.' + key, JSON.stringify(value)); } catch { /* storage is optional */ }
};

const prefs = { tc: document.documentElement.classList.contains('from-x') ? 'none' : '10+0', min: 10, inc: 5, side: 'w', theme: 'brown', sound: true, eval: true, ...load('prefs', {}) };
// Saved themes from the old bitmap sets fall back to the default brown board.
if (prefs.look !== 5) { prefs.theme = 'brown'; prefs.look = 5; }
if (!THEMES.some(([id]) => id === prefs.theme)) prefs.theme = 'brown';
let game = null;      // { moves, color, side, time, clocks, result }
let state = null;     // latest server view of the game
let view = 0;         // position being shown
let flipped = false;
let selected = null, drag = null;
let marks = [], sketch = null; // planning arrows; from === to marks a square
let thinking = false, busy = false, token = 0, lastTick = 0;
const evals = new Map();
let premoves = [];    // { from, to }, played in order on your turns
let review = null;    // { grades, seconds } once the game has been analysed
let progress = null;  // 0 to 1 while analysing
let speech = '';
let tab = 'moves';    // review panel: 'report' or 'moves'
// Side lines explored after a game live in game.lines as { base, moves, sans },
// so the game itself never changes. `line` is the one on the board.
let line = null;      // { own, at, state }
let spot = null;      // { key, legal, turn } of the position, once the game is over
const lineEvals = new Map();

// ---- Engine ----
async function api(path, g) {
  const clock = g.time ? Math.max(1, Math.round(g.clocks[g.color === 'w' ? 'b' : 'w'])) : 0;
  return ask(path, `${START}\n${g.moves.join(' ')}\n${clock}`);
}
function showError(e) {
  $('error').hidden = !e;
  if (e) $('error').textContent = LOCAL
    ? `Could not reach Stardust (${e.message}). Is the server still running?`
    : `Stardust could not answer (${e.message}). Reload the page to try again.`;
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

// ---- Premoves ----
const ownTurn = () => state.turn === game.color;
const canPremove = () => game && !game.result && state && atEnd() && !busy && !ownTurn();
// The position on screen: the real one with any premoves played on top.
function shown() {
  const map = parseFen(currentFen());
  if (atEnd()) for (const { from, to } of premoves) {
    const code = map.get(from);
    if (!code) continue;
    map.delete(from);
    map.set(to, code[1] === 'p' && (to < 8 || to > 55) ? code[0] + 'q' : code);
    if (code[1] === 'k' && Math.abs(to - from) === 2) {
      const rook = to > from ? to + 1 : to - 2;
      map.set((from + to) / 2, code[0] + 'r');
      map.delete(rook);
    }
  }
  return map;
}
// Every square the piece could reach if the board changed, as premoves allow.
function reach(map, from) {
  const code = map.get(from), out = [], x = from % 8, y = from >> 3;
  for (let to = 0; to < 64; to++) {
    const dx = to % 8 - x, dy = (to >> 3) - y, ax = Math.abs(dx), ay = Math.abs(dy);
    if (!ax && !ay) continue;
    const line = !ax || !ay, diagonal = ax === ay, up = code[0] === 'w' ? 1 : -1, home = code[0] === 'w' ? 0 : 7;
    const ok = {
      p: dy === up && ax <= 1 || !dx && dy === 2 * up && y === home + up,
      n: ax * ay === 2,
      b: diagonal, r: line, q: line || diagonal,
      k: Math.max(ax, ay) === 1 || from === home * 8 + 4 && !dy && ax === 2 && map.get(dx > 0 ? to + 1 : to - 2) === code[0] + 'r',
    }[code[1]];
    if (ok) out.push(to);
  }
  return out;
}
function addPremove(from, to) {
  if (!reach(shown(), from).includes(to)) return false;
  premoves.push({ from, to });
  selected = null;
  play('tick');
  draw();
  return true;
}
function runPremove() {
  if (!premoves.length || !myTurn()) return;
  const { from, to } = premoves.shift();
  const options = state.legal.filter(m => m.startsWith(name(from) + name(to)));
  if (options.length) return userMove(options.find(m => m.endsWith('q') && m.length === 5) ?? options[0]);
  premoves = [];
  draw();
}

const canExplore = () => game?.result && state && !busy && progress === null && spot?.key === keyOf(here());
const canMove = () => game?.result ? canExplore() : myTurn();
// The position's moves load a moment after the game ends, hence the fallback.
const legalNow = () => game.result ? (canExplore() ? spot.legal : []) : state.legal;
const moverColor = () => game.result ? spot?.turn : game.color;

// ---- Board ----
const squares = [], pieces = new Map(); // square -> { code, el }
const square = (x, y) => flipped ? y * 8 + 7 - x : (7 - y) * 8 + x;
const colorName = c => c === 'w' ? 'White' : 'Black';
const kinds = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const pieceName = code => code ? `${colorName(code[0])} ${kinds[code[1]]}` : 'empty';
let cursor;

function buildGrid() {
  $('grid').replaceChildren();
  cursor = index(flipped ? 'e7' : 'e2');
  for (let y = 0; y < 8; y++) {
    const row = document.createElement('div');
    row.setAttribute('role', 'row');
    for (let x = 0; x < 8; x++) {
      const i = square(x, y), cell = document.createElement('div'), el = document.createElement('button');
      cell.setAttribute('role', 'gridcell');
      cell.append(el);
      if (i === cursor) el.setAttribute('aria-describedby', 'keys');
      el.tabIndex = i === cursor ? 0 : -1;
      el.onfocus = () => {
        squares[cursor].tabIndex = -1;
        cursor = i;
        el.tabIndex = 0;
      };
      el.onclick = e => {
        if (e.detail) return; // Pointer moves are handled on the board.
        el.focus();
        chooseSquare(i);
      };
      el.innerHTML = (x === 0 ? `<i class="coord rank">${1 + (i >> 3)}</i>` : '') +
        (y === 7 ? `<i class="coord file">${'abcdefgh'[i % 8]}</i>` : '');
      squares[i] = el;
      row.append(cell);
    }
    $('grid').append(row);
  }
}
// The moves on screen: the game, or a side line branching off it.
function here() {
  if (line) return { moves: [...game.moves.slice(0, line.own.base), ...line.own.moves], sans: line.state.sans, sacs: line.state.sacs, fens: line.state.fens, at: line.at };
  return { moves: game?.moves ?? [], sans: state?.sans ?? [], sacs: state?.sacs ?? [], fens: state?.fens ?? [START], at: view };
}
const keyOf = (h, at = h.at) => h.moves.slice(0, at).join(' ');
const evalAt = (h, at = h.at) => !line || at <= line.own.base ? evals.get(at) : lineEvals.get(keyOf(h, at));
function gradeAt(h, i) {
  if (!review || i < 0) return null;
  if (!line || i < line.own.base) return review.grades[i];
  const known = new Map();
  for (const k of [i - 1, i, i + 1]) if (k >= 0 && evalAt(h, k)) known.set(k, evalAt(h, k));
  if (!known.has(i) || !known.has(i + 1) || (i > 0 && !known.has(i - 1))) return null;
  return grade(i, { ...h, evals: known });
}
const currentFen = () => here().fens[here().at];
const atEnd = () => !line && (!state || view === state.fens.length - 1);
const myTurn = () => game && !game.result && state && atEnd() && !thinking && !busy && state.turn === game.color;

function movePiece(p, i) {
  const [x, y] = place(i);
  p.el.style.transform = `translate(${x * 100}%, ${y * 100}%)`;
  p.at = i; p.flip = flipped;
}
function drawPieces() {
  const want = shown();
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
      p.el.dataset.code = code;
      p.el.innerHTML = pieceSvg(code);
      $('board').append(p.el);
    }
    pieces.set(i, p);
  }
  // Captured pieces dissolve; a jump across the game just clears the board.
  for (const [, p] of loose) loose.length <= 2 ? vanish(p.el) : p.el.remove();
  for (const [i, p] of pieces) if (drag?.piece !== p) movePiece(p, i);
}
function drawSquares() {
  const h = here(), last = h.moves[h.at - 1] ?? null;
  const map = shown();
  const pre = atEnd() ? premoves : [];
  const played = gradeAt(h, h.at - 1);
  $('board').classList.toggle('premoving', selected !== null && canPremove());
  const targets = selected === null || !map.has(selected) ? [] : canPremove() ? reach(map, selected) : legalNow().filter(m => index(m) === selected).map(m => index(m.slice(2)));
  const turn = currentFen().split(' ')[1];
  const inCheck = /[+#]$/.test(h.sans[h.at - 1] ?? '');
  squares.forEach((el, i) => {
    const [x, y] = place(i);
    el.style.left = x * 12.5 + '%';
    el.style.top = y * 12.5 + '%';
    const cls = ['sq'];
    if ((x + y) % 2) cls.push('dark');
    if (last && (index(last) === i || index(last.slice(2)) === i)) cls.push('last');
    if (pre.some(p => p.from === i || p.to === i)) cls.push('pre');
    if (selected === i) cls.push('sel');
    if (inCheck && map.get(i) === turn + 'k') cls.push('check');
    if (targets.includes(i)) cls.push(map.has(i) ? 'ring' : 'dot');
    if (drag?.over === i) cls.push('over');
    el.className = cls.join(' ');
    const target = targets.includes(i) ? ', destination' : '';
    el.setAttribute('aria-label', `${name(i)}, ${pieceName(map.get(i))}${target}`);
    el.setAttribute('aria-pressed', selected === i);
    el.style.setProperty('--mark', played && !['book', 'excellent', 'good', 'best'].includes(played) ? GRADES[played][1] + '99' : '');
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
    // Replacing both clock labels every tick can drown out move announcements.
    const text = clockText(game.clocks[c]);
    if (el.textContent !== text) el.textContent = text;
    el.classList.toggle('active', !game.result && state?.turn === c);
    el.classList.toggle('low', game.clocks[c] < 20000);
  }
}
const stats = c => {
  const moves = game.moves.filter((_, i) => (i % 2 ? 'b' : 'w') === c).length;
  const acc = accuracy(evals, game.moves.length, c);
  const r = game.result?.score, won = r === (c === 'w' ? '1-0' : '0-1');
  const outcome = !r ? null : r === '1/2-1/2' ? 'draw' : won ? 'won' : 'lost';
  return { acc, rating: ratingFor({ acc, moves, grades: review?.grades, color: c, outcome, helped: c === game.color && game.helped }) };
};
const avatar = bot => `<img class="pfp${bot ? ' logo' : ''}" src="${bot ? '/logo.png' : '/player.png'}" alt="">`;
function drawPlayers() {
  const bottom = flipped ? 'b' : 'w', mine = game?.color ?? 'w';
  for (const [id, c] of [['topPlayer', bottom === 'w' ? 'b' : 'w'], ['bottomPlayer', bottom]]) {
    const bot = c !== mine, s = game ? stats(c) : {};
    $(id).classList.toggle('bot', bot);
    const rating = bot ? RATING : game?.result && s.rating ? s.rating + '?' : '';
    const tip = bot ? 'CCRL 40/15 estimate for v5' : 'Estimated from this game only';
    const html = `${avatar(bot)}<div class="id"><span class="who${bot && thinking ? ' thinking' : ''}">${bot ? BOT : 'You'}
      ${rating ? `<small title="${tip}">(${rating})</small>` : ''}</span>${material(c)}</div>
      ${game?.time ? `<span class="clock" data-c="${c}"></span>` : ''}`;
    if ($(id).dataset.html !== html) $(id).dataset.html = $(id).innerHTML = html;
  }
  if (game?.time) drawClocks();
}
const notable = g => g && !['excellent', 'good', 'best', 'book'].includes(g);
function moveButton(san, g, now, go) {
  const b = document.createElement('button');
  b.innerHTML = `<span></span>${notable(g) ? icon(g) : ''}`;
  b.firstChild.textContent = san;
  if (now) b.className = 'now';
  b.onclick = go;
  return b;
}
function drawMoves() {
  const list = $('moves'), h = here();
  list.replaceChildren();
  const sideLines = row => (game.lines ?? []).filter(l => l.base >> 1 === row).forEach(l => {
    const li = document.createElement('li');
    li.className = 'line';
    l.sans.forEach((san, k) => {
      const ply = l.base + k;
      if (ply % 2 === 0 || k === 0) {
        const n = document.createElement('i');
        n.textContent = `${(ply >> 1) + 1}${ply % 2 ? '…' : '.'}`;
        li.append(n);
      }
      const on = line?.own === l;
      li.append(moveButton(san, on ? gradeAt(h, ply) : null, on && line.at === ply + 1, () => showLine(l, ply + 1)));
    });
    const x = document.createElement('button');
    x.textContent = '✕';
    x.className = 'remove';
    x.title = 'Delete line';
    x.setAttribute('aria-label', 'Delete line');
    x.onclick = () => {
      game.lines.splice(game.lines.indexOf(l), 1);
      persist();
      if (line?.own === l) show(l.base); else draw();
    };
    li.append(x);
    list.append(li);
  });
  const sans = state?.sans ?? [];
  sans.forEach((san, i) => {
    if (i % 2 === 0) {
      const li = document.createElement('li');
      li.innerHTML = `<i>${i / 2 + 1}.</i>`;
      list.append(li);
    }
    list.lastChild.append(moveButton(san, review?.grades[i], !line && view === i + 1, () => show(i + 1)));
    if (i % 2 || i === sans.length - 1) sideLines(i >> 1);
  });
  // A line after the last move of a full row starts a row of its own.
  if (sans.length && sans.length % 2 === 0) sideLines(sans.length >> 1);
  const now = list.querySelector('.now');
  if (now) { list.scrollTop = now.offsetTop - list.clientHeight / 2; list.scrollLeft = now.offsetLeft - list.clientWidth / 2; }
  $('opening').textContent = openingName(h.sans.slice(0, h.at)) || (game && !h.at ? 'Starting position' : '');
}
// White's point of view, as +1.3 or -0.4; M3 or -M3 for forced mates.
function evalLabel(e) {
  if (e.text) return e.text;
  if (e.mate != null) return (e.mate < 0 ? '-M' : '+M') + Math.abs(e.mate);
  const s = e.score / 100;
  if (Math.abs(s) >= 9.95) return (s > 0 ? '+' : '-') + Math.round(Math.abs(s));
  const v = s.toFixed(1);
  return v === '0.0' || v === '-0.0' ? '0.0' : e.score > 0 ? '+' + v : v;
}
function setEvalFill(pct) {
  $('evalFill').style.setProperty('--fill', pct + '%');
}
function drawEval() {
  const e = evalAt(here());
  if (!e) return;
  const pct = e.mate != null ? (e.mate > 0 ? 100 : 0) : Math.min(Math.max(100 / (1 + Math.exp(-e.score / 250)), 4), 96);
  setEvalFill(pct);
  const label = evalLabel(e);
  $('evalText').textContent = label;
  $('evalText').classList.toggle('long', label.length > 4);
  $('evalText').classList.toggle('losing', pct < 50);
}

// ---- Badges, coach and review panel ----
let lastBadge = '';
function badge(i, key, delay = 0) {
  const [x, y] = place(i);
  // Kept inside the board at its top and right edges.
  return `<div class="badge" style="left:${Math.min((x + 1) * 12.5, 97.6)}%;top:${Math.max(y * 12.5, 2.4)}%;animation-delay:${delay}ms">${icon(key)}</div>`;
}
function drawBadges() {
  let html = '';
  const h = here(), g = gradeAt(h, h.at - 1);
  if (g) html = badge(index(landing(h, h.at - 1)), g);
  else if (game?.result && state && !review && atEnd()) {
    const r = game.result.score, kings = { w: 0, b: 0 };
    for (const [i, code] of parseFen(currentFen())) if (code[1] === 'k') kings[code[0]] = i;
    const lost = state.status === 'checkmate' ? 'mated' : 'flagged';
    for (const c of 'wb') html += badge(kings[c], r === '1/2-1/2' ? 'drawn' : (r === '1-0') === (c === 'w') ? 'winner' : lost, 150);
  }
  // Redrawing the same badge would replay its animation.
  if (html !== lastBadge) $('badges').innerHTML = lastBadge = html;
}
// Castling moves may be written as the king taking its rook.
function landing(h, i) {
  const san = h.sans[i], rank = h.moves[i][1];
  return san.startsWith('O-O-O') ? 'c' + rank : san.startsWith('O-O') ? 'g' + rank : h.moves[i].slice(2, 4);
}
const VERDICT = {
  brilliant: 'is brilliant! Honestly, a little show-offy.', great: 'is a great move!', best: 'is the best move. Suspiciously sensible.',
  excellent: 'is excellent.', good: 'is good.', book: 'is book theory. You’ve done homework.',
  inaccuracy: 'is a small inaccuracy. We’ll pretend not to notice.', mistake: 'is a mistake. Character-building.',
  miss: 'misses a chance. Tragic.', blunder: 'is a blunder. Let’s talk about it.',
};
// The mascot gives a little shake whenever it has something new to say.
function wobble() {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const at = (x, r, s = 1) => ({ transform: `translateX(${x}px) rotate(${r}deg) scale(${s})` });
  $('mascot')?.animate([at(0, 0), at(-4, -9, 1.06), at(4, 8, 1.08), at(-3, -6, 1.05), at(2, 4, 1.02), at(0, 0)], { duration: 520, easing: 'ease-out' });
}
function say(text) { speech = text; drawSpeech(); }
function drawSpeech() {
  let html = speech;
  if (progress !== null) html = `Reviewing the crime scene…<div class="bar"><i style="width:${progress * 100}%"></i></div>`;
  else if (review || line) {
    const h = here(), g = gradeAt(h, h.at - 1), best = evalAt(h, h.at - 1), next = evalAt(h);
    if (!h.at) html = 'Step through the moves — or rewrite history on the board.';
    else if (!g) html = line ? `<b>${h.sans[h.at - 1]}</b>${next ? ` gives ${evalLabel(next)}.` : '…'}` : speech;
    else {
      html = `${icon(g)} <span><b>${h.sans[h.at - 1]}</b> ${VERDICT[g]}`;
      if (showsBest(g) && best?.san) html += ` <span class="alt">Best was <b>${best.san}</b>. I’m just saying.</span>`;
      else if (line && next?.san) html += ` <span class="alt">Next I’d play <b>${next.san}</b>. Bold choice.</span>`;
      html += '</span>';
    }
  }
  if ($('speech').dataset.html !== html) {
    $('speech').dataset.html = $('speech').innerHTML = html;
    if (progress === null) wobble();
  }
}
const showsBest = g => !['brilliant', 'great', 'best', 'book'].includes(g);
function table() {
  const [left, right] = ['w', 'b'].map(c => ({ c, ...stats(c), bot: c !== game.color }));
  const cell = p => `<td>${avatar(p.bot)}</td>`;
  const rating = p => p.bot ? `<span title="CCRL 40/15 estimate for v5">${RATING}</span>` : p.rating ?? '–';
  let html = `<table><tr><th></th>${cell(left)}<td></td>${cell(right)}</tr>
    <tr><th>Accuracy</th><td><b class="pill">${left.acc?.toFixed(1) ?? '–'}</b></td><td></td><td><b class="pill">${right.acc?.toFixed(1) ?? '–'}</b></td></tr>
    <tr><th title="Estimated; one game says little">Est. rating</th><td>${rating(left)}</td><td></td><td>${rating(right)}</td></tr>`;
  for (const [key, [label, color]] of Object.entries(GRADES)) {
    const n = k => review.grades.filter((g, i) => g === key && i % 2 === k).length;
    if (!n(0) && !n(1)) continue;
    html += `<tr style="--c:${color}"><th>${label}</th><td class="n">${n(0)}</td><td>${icon(key)}</td><td class="n">${n(1)}</td></tr>`;
  }
  return html + '</table>';
}
function drawReview() {
  $('reviewPane').hidden = !review;
  $('reviewBtn').hidden = !game?.result || !!review || progress !== null;
  $('reviewPane').classList.toggle('compact', tab === 'moves');
  $('play').classList.toggle('reporting', !!review && tab === 'report');
  for (const id of ['moves', 'opening']) $(id).hidden = !!review && tab === 'report';
  $('startReview').hidden = !review || tab !== 'report';
  $('explore').hidden = !line;
  document.querySelectorAll('[data-tab]').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === tab));
  if (!review) return;
  const n = game.moves.length, X = i => i / n * 100, Y = i => 100 - winChance(evals.get(i));
  const curve = Array.from({ length: n + 1 }, (_, i) => `${X(i)},${Y(i)}`).join(' ');
  $('graph').innerHTML = `<polygon points="0,100 ${curve} 100,100" fill="#e9e5da"/><path d="M0 50H100" stroke="#8d8896" stroke-width="1" vector-effect="non-scaling-stroke" opacity=".6"/>
    <path d="M${X(line ? line.own.base : view)} 0V100" stroke="#c8453b" stroke-width="2" vector-effect="non-scaling-stroke"/>` +
    review.grades.map((g, i) => ['brilliant', 'great', 'mistake', 'miss', 'blunder'].includes(g)
      ? `<path d="M${X(i + 1)} ${Math.max(4, Math.min(96, Y(i + 1)))}h0" stroke="${GRADES[g][1]}" stroke-width="7" stroke-linecap="round" vector-effect="non-scaling-stroke"/>` : '').join('');
  $('report').innerHTML = table();
}
// Fills in missing evaluations, then grades every move.
async function analyse() {
  if (review || progress !== null) return;
  line = null;
  const mine = token, n = game.moves.length, seconds = new Map();
  const step = v => { progress = v; drawSpeech(); drawSummary(); };
  step(0);
  drawReview();
  try {
    for (let i = 0; i <= n; i++) {
      await evaluate(i);
      if (mine !== token) return;
      step((i + 1) / (n + 1) * .85);
    }
    // Best replies to a slip may be "great": the only move that works.
    const data = { moves: game.moves, sans: state.sans, sacs: state.sacs, evals };
    const main = { moves: game.moves, sans: state.sans };
    const grades = game.moves.map((_, i) => grade(i, data));
    for (let i = 1; i < n; i++) {
      if (grades[i] !== 'best' || !['inaccuracy', 'mistake', 'miss', 'blunder'].includes(grades[i - 1])) continue;
      // Taking back on the same square is obvious, not great.
      if (state.sans[i].includes('x') && landing(main, i) === landing(main, i - 1)) continue;
      const r = await api('second', { moves: game.moves.slice(0, i) });
      if (mine !== token) return;
      seconds.set(i, r.score);
      step(.85 + i / n * .15);
    }
    review = { grades: game.moves.map((_, i) => grade(i, { ...data, seconds })) };
    showError(null);
  } catch (e) {
    if (mine !== token) return;
    showError(e);
  }
  progress = null;
  draw();
  drawSummary();
}
function drawSummary() {
  $('review').disabled = progress !== null;
  if (progress !== null) {
    $('summary').innerHTML = `<div class="bar"><i style="width:${progress * 100}%"></i></div>`;
    return;
  }
  if (!review) { $('summary').innerHTML = '<p>The analysis failed.</p>'; return; }
  const me = stats(game.color);
  $('summary').innerHTML = `<div class="tiles in">
      <div><b>${me.acc?.toFixed(1) ?? '–'}</b><span>Accuracy</span></div>
      <div><b>${me.rating ? me.rating + '?' : '–'}</b><span>${me.rating ? 'Est. rating' : 'Too short to rate'}</span></div>
    </div>`;
}
const LINES = {
  start: ['Fresh board. Try not to blunder before move three.', 'White, black, or chaos? I’m ready either way.', 'Pieces out. Ego in check. Let’s play.', 'I warmed up my neural network. Mostly.'],
  check: ['Check! Your king has entered its villain era.', 'Check. Bold strategy — let’s see if it survives.', 'Your king is feeling the pressure.'],
  capture: ['Yoink. That’s mine now.', 'I’ll take that piece as a consulting fee.', 'Thank you for the donation.', 'Nom nom, free real estate.'],
  taken: ['Hey! That was load-bearing!', 'Rude. I was using that.', 'That one’s going in the blunder report.', 'My insurance does not cover this.'],
  ahead: ['I like my position. Not that I’m bragging.', 'Things are going suspiciously well for me.', 'The evaluation bar is smiling at me.'],
  behind: ['Hmm. This is awkward.', 'You’re better here. I blame the opening.', 'A minor setback. A very visible one.', 'I’m not losing. I’m doing a long-term experiment.'],
  won: ['Good game! Let’s see where you slipped.', 'I won. I’m as surprised as you are.', 'That’s going in my highlight reel.'],
  lost: ['Well played. I’ll update my priors.', 'You beat me. I’m telling my neural network.', 'Good game. Rematch after my ego recovers?'],
  draw: ['A draw. Extremely civilised chaos.', 'Nobody wins. Everybody pretends to be fine.'],
};
const pick = key => say(LINES[key][Math.floor(Math.random() * LINES[key].length)]);
function react() {
  const san = state.sans.at(-1) ?? '', bots = state.turn === game.color;
  const e = evals.get(view - 1), lead = e?.mate != null ? e.mate * 1000 : e?.score ?? 0, mine = game.color === 'w' ? -lead : lead;
  if (game.result) return;
  if (bots && san.includes('+')) pick('check');
  else if (san.includes('x') && Math.random() < .5) pick(bots ? 'capture' : 'taken');
  else if (bots && mine > 250 && Math.random() < .3) pick('ahead');
  else if (bots && mine < -200 && Math.random() < .3) pick('behind');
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
  const all = sketch && sketch.to !== null ? [...marks, sketch] : [...marks];
  const h = here(), g = gradeAt(h, h.at - 1);
  if (g && showsBest(g)) {
    const best = evalAt(h, h.at - 1)?.move;
    if (best) all.push({ from: index(best), to: index(best.slice(2)), color: 'green' });
  }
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

function announcePosition() {
  if (!game || !state) return;
  const h = here(), m = h.moves[h.at - 1], san = h.sans[h.at - 1] ?? '';
  let move = '';
  if (m) {
    const before = parseFen(h.fens[h.at - 1]), piece = before.get(index(m));
    move = `${pieceName(piece)} ${m.slice(0, 2)} ${san.includes('x') ? 'takes' : 'to'} ${m.slice(2, 4)}`;
    if (san.startsWith('O-O')) move += san.startsWith('O-O-O') ? ', queenside castle' : ', kingside castle';
    if (san.includes('x') && !before.has(index(m.slice(2)))) move += ' en passant';
    if (m[4]) move += `, promotes to ${kinds[m[4]]}`;
    move += san.endsWith('+') ? '. Check. ' : '. ';
  }
  const turn = colorName(currentFen().split(' ')[1]);
  const result = atEnd() ? game.result?.text : null;
  const text = move + (result ?? (san.endsWith('#') ? 'Checkmate.' : `${turn} to move.`));
  if ($('position').textContent !== text) $('position').textContent = text;
}

function draw() {
  document.documentElement.dataset.theme = prefs.theme;
  document.body.classList.toggle('flipped', flipped);
  document.body.classList.toggle('no-eval', !prefs.eval);
  $('navEval').setAttribute('aria-checked', prefs.eval);
  $('navSound').setAttribute('aria-checked', prefs.sound);
  drawSquares(); drawPieces(); drawMarks(); drawPlayers(); drawMoves(); drawEval(); drawBadges(); drawSpeech(); drawReview();
  $('statusText').textContent = game?.result?.text ?? '';
  document.querySelectorAll('[data-go]').forEach(b => b.disabled = !state || (['first', 'prev'].includes(b.dataset.go) ? here().at === 0 : here().at === here().fens.length - 1));
  for (const id of ['hint', 'undo', 'resign']) $(id).disabled = !game || !!game.result;
  announcePosition();
  if (game?.result) $('hint').disabled = !canExplore() || !spot.legal.length;
  if (!game || game.result) return;
  $('hint').disabled = !myTurn();
  $('undo').disabled = busy || thinking || game.moves.length < (game.color === 'w' ? 2 : 3);
  $('resign').disabled = !game.moves.length;
}
function show(i) {
  if (!state) return;
  line = null;
  view = Math.max(0, Math.min(state.fens.length - 1, i));
  arrive();
}
function arrive() {
  selected = null;
  marks = [];
  draw();
  requestEval();
  loadSpot();
}
// ---- Side lines ----
// Finished games can be explored from any position.
async function loadSpot() {
  if (!game?.result || !state) return;
  const mine = token, h = here(), key = keyOf(h);
  if (spot?.key === key) return;
  try {
    const s = await api('state', { moves: h.moves.slice(0, h.at) });
    if (mine !== token || keyOf(here()) !== key) return;
    spot = { key, legal: s.legal, turn: s.turn };
    draw();
  } catch (e) { if (mine === token) showError(e); }
}
async function showLine(own, at) {
  const mine = token, same = line?.own === own && line.state.fens.length > at ? line.state : null;
  try {
    const s = same ?? await api('state', { moves: [...game.moves.slice(0, own.base), ...own.moves] });
    if (mine !== token) return;
    line = { own, at, state: s };
    own.sans = s.sans.slice(own.base);
    tab = 'moves';
    persist();
    arrive();
  } catch (e) { if (mine === token) showError(e); }
}
async function exploreMove(uci) {
  const h = here(), played = [...h.moves.slice(0, h.at), uci], starts = moves => played.every((m, i) => m === moves[i]);
  tab = 'moves';
  if (starts(game.moves)) { show(played.length); return moveSound(); }
  game.lines ??= [];
  let own = game.lines.find(l => starts([...game.moves.slice(0, l.base), ...l.moves]));
  if (!own && line && line.at === h.moves.length) {
    own = line.own;
    own.moves.push(uci);
  } else if (!own) {
    // Branching inside a line keeps the old one.
    const base = line ? line.own.base : view;
    own = { base, moves: played.slice(base), sans: [] };
    game.lines.push(own);
  }
  busy = true;
  await showLine(own, played.length);
  busy = false;
  if (line?.own === own) moveSound();
  draw();
}
function go(where) {
  calm();
  if (review) tab = 'moves';
  const h = here();
  const at = { first: 0, prev: h.at - 1, next: h.at + 1, last: h.fens.length - 1 }[where];
  if (!line) return show(at);
  if (at <= line.own.base) return show(at);
  line.at = Math.min(at, h.fens.length - 1);
  arrive();
}

// ---- Sound ----
const play = name => { if (prefs.sound) try { sounds[name](); } catch { /* sound is optional */ } };
function moveSound() {
  const h = here(), i = h.at - 1, san = h.sans[i] ?? '';
  const mine = game && (i % 2 ? 'b' : 'w') === game.color;
  if (/\+|#/.test(san)) play('check');
  else if (san.includes('=')) play('promote');
  else if (san.startsWith('O-O')) play('castle');
  else if (san.includes('x')) play('capture');
  else play(mine ? 'move' : 'reply');
}

// ---- Game flow ----
const persist = () => save('game', { ...game, evals: Object.fromEntries(evals) });
async function refresh(mine) {
  const s = await api('state', game);
  if (mine !== token) return false;
  state = s;
  view = s.fens.length - 1;
  // Keep the piece you picked while the opponent moved, if it is still yours.
  const pick = drag ? drag.from : selected;
  selected = pick !== null && shown().get(pick)?.[0] === game.color ? pick : null;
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
  premoves = [];
  // The clock can run out in the middle of a move.
  if (drag) drag.piece.el.classList.remove('drag');
  drag = selected = sketch = null;
  document.querySelectorAll('.promo, .shade').forEach(e => e.remove());
  draw();
  const r = game.result.score, mine = token;
  const how = r === '1/2-1/2' ? 'draw' : (r === '1-0') === (game.color === 'w') ? 'won' : 'lost';
  pick({ draw: 'draw', won: 'lost', lost: 'won' }[how]);
  track(game.result.text.endsWith('resignation') ? 'game-resigned' : `game-${how}`);
  // The losing king fades to half its pixels.
  const loser = how === 'draw' ? null : (r === '1-0' ? 'b' : 'w');
  if (loser) document.querySelector(`.piece[data-code=${loser}k]`)?.classList.add('fallen');
  play(how);
  party(how, $('board'));
  // A moment to see the final position before the result covers it.
  setTimeout(() => {
    if (mine !== token) return;
    $('resultTitle').textContent = { draw: 'Draw', won: 'You won!', lost: 'Stardust won' }[how];
    $('resultText').textContent = game.result.text;
    $('result').className = how;
    // Your score first. A half is drawn as a stacked fraction, not the ½ glyph.
    const points = r.split('-'), figure = p => p === '1/2' ? '<span class="half"><sup>1</sup><sub>2</sub></span>' : `<span>${p}</span>`;
    if (game.color === 'b') points.reverse();
    $('versus').innerHTML = `<div>${avatar(false)}<span>You</span></div><strong class="score">${points.map(figure).join('<i></i>')}</strong><div>${avatar(true)}<span>${BOT}</span></div>`;
    loadSpot();
    analyse();
    if (!$('result').open) $('result').showModal();
    raise();
  }, 1100);
}
async function evaluate(at) {
  if (evals.has(at)) return;
  // Finished positions have an exact result instead of an estimate.
  if (at === game.moves.length && state.status !== 'playing') {
    evals.set(at, state.status === 'checkmate' ? { mate: state.turn === 'w' ? -1 : 1, text: '#' } : { score: 0 });
    return;
  }
  const mine = token, e = await api('eval', { moves: game.moves.slice(0, at) });
  if (mine === token && e.move != null) evals.set(at, e);
}
// Runs even with the bar hidden, since accuracy needs it.
async function requestEval() {
  const h = here();
  if (!game || !state || evalAt(h)) return;
  const mine = token, key = keyOf(h), at = h.at, side = line && at > line.own.base;
  try {
    if (!side) await evaluate(at);
    else {
      const e = await api('eval', { moves: h.moves.slice(0, at) });
      if (mine !== token) return;
      // Finished positions: checkmate by whoever just moved, or a draw.
      lineEvals.set(key, e.move != null ? e : h.sans[at - 1].endsWith('#') ? { mate: at % 2 ? 1 : -1, text: '#' } : { score: 0 });
    }
    if (mine !== token || keyOf(here()) !== key) return;
    // Grades also need the position before.
    if (side && !evalAt(here(), at - 1)) {
      lineEvals.set(keyOf(h, at - 1), await api('eval', { moves: h.moves.slice(0, at - 1) }));
      if (mine !== token) return;
    }
    if (game.result) draw();
    else { drawEval(); drawPlayers(); }
  } catch (e) { if (mine === token) showError(e); }
}
const bonus = c => { if (game.time) game.clocks[c] += (game.inc ?? 0) * 1000; };
async function engineMove() {
  const mine = token;
  if (game.result || state.turn === game.color) return;
  thinking = true;
  draw();
  try {
    const [r] = await Promise.all([api('go', game), new Promise(r => setTimeout(r, 350))]);
    if (mine !== token || game.result) return;
    game.moves.push(r.move);
    bonus(state.turn);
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
  react();
  if (game.result) finish();
  else runPremove();
}
async function userMove(uci) {
  const mine = token;
  busy = true;
  selected = null;
  game.moves.push(uci);
  try {
    if (!await refresh(mine)) return;
    busy = false;
    bonus(game.color);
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
const makeMove = uci => game.result ? exploreMove(uci) : userMove(uci);
function tryMove(from, to) {
  const options = legalNow().filter(m => m.startsWith(name(from) + name(to)));
  if (!options.length) return false;
  if (options.length === 1) makeMove(options[0]);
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
  box.setAttribute('role', 'toolbar');
  box.setAttribute('aria-orientation', 'vertical');
  box.setAttribute('aria-label', `Promote pawn on ${name(to)}`);
  const close = () => { shade.remove(); box.remove(); squares[to].focus(); };
  box.onkeydown = e => {
    e.stopPropagation();
    if (e.key === 'Escape' || e.key === 'Tab') return close();
    const down = e.key === 'ArrowDown';
    if (!down && e.key !== 'ArrowUp') return;
    e.preventDefault();
    const next = down ? e.target.nextElementSibling ?? box.firstChild : e.target.previousElementSibling ?? box.lastChild;
    e.target.tabIndex = -1;
    next.tabIndex = 0;
    next.focus();
  };
  for (const k of 'qnrb') {
    const b = document.createElement('button');
    b.tabIndex = k === 'q' ? 0 : -1;
    b.innerHTML = pieceSvg(moverColor() + k);
    b.setAttribute('aria-label', { q: 'Queen', n: 'Knight', r: 'Rook', b: 'Bishop' }[k]);
    b.onclick = () => { close(); if (canMove()) makeMove(options.find(m => m.endsWith(k))); };
    box.append(b);
  }
  shade.onclick = close;
  $('board').append(shade, box);
  requestAnimationFrame(() => box.firstChild.focus());
}
function reset() {
  token++;
  thinking = busy = false;
  if (drag) drag.piece.el.classList.remove('drag');
  selected = drag = sketch = review = progress = line = spot = null;
  lineEvals.clear();
  tab = 'moves';
  marks = [];
  premoves = [];
  if ($('result').open) $('result').close();
  evals.clear();
  setEvalFill(50);
  $('evalText').textContent = '';
  document.querySelectorAll('.promo, .shade').forEach(e => e.remove());
}
const calm = () => document.querySelectorAll('.fallen').forEach(e => e.classList.remove('fallen'));
async function begin(g) {
  calm();
  reset();
  const { evals: known, ...rest } = g;
  game = rest;
  for (const [k, e] of Object.entries(known ?? {})) if (+k <= game.moves.length) evals.set(+k, e);
  state = null;
  view = 0;
  flipped = game.color === 'b';
  buildGrid();
  drawSquares();
  lastTick = performance.now();
  if (game.result) say('Want to review the crime scene?');
  else pick('start');
  const mine = token;
  try {
    if (!await refresh(mine)) return;
    showError(null);
    persist();
    draw();
    requestEval();
    loadSpot();
    engineMove();
  } catch (e) {
    game = null;
    draw();
    showError(e);
  }
}
function newGame(opts) {
  const color = opts.side === 'r' ? (Math.random() < .5 ? 'w' : 'b') : opts.side;
  begin({ moves: [], color, side: opts.side, time: opts.time, inc: opts.inc ?? 0, clocks: { w: opts.time * 60000, b: opts.time * 60000 }, result: null });
  track('game-start');
}
// ---- Board input ----
function chooseSquare(i) {
  if (drag || !canMove()) return;
  if (marks.length) clearMarks();
  const own = pieces.get(i)?.code[0] === moverColor();
  if (selected !== null && tryMove(selected, i)) return;
  selected = own && i !== selected ? i : null;
  drawSquares();
}

$('grid').onkeydown = e => {
  if (e.altKey || e.ctrlKey || e.metaKey || drag) return;
  const [x, y] = place(cursor);
  const next = { ArrowLeft: [x - 1, y], ArrowRight: [x + 1, y], ArrowUp: [x, y - 1], ArrowDown: [x, y + 1] }[e.key];
  if (!next && !['Enter', ' ', 'Escape'].includes(e.key)) return;
  e.preventDefault();
  e.stopPropagation(); // Leave the history shortcuts to the rest of the page.
  if (next) {
    if (next.every(n => n >= 0 && n < 8)) squares[square(...next)].focus();
  } else if (e.key === 'Escape') {
    selected = null;
    premoves = [];
    marks = [];
    draw();
  } else if (!e.repeat) chooseSquare(cursor);
};

function squareAt(e) {
  const r = $('board').getBoundingClientRect();
  const x = Math.floor((e.clientX - r.left) / r.width * 8), y = Math.floor((e.clientY - r.top) / r.height * 8);
  if (x < 0 || y < 0 || x > 7 || y > 7) return null;
  return square(x, y);
}
function dragTo(e) {
  const r = $('board').getBoundingClientRect(), s = r.width / 8;
  drag.piece.el.style.transform = `translate(${e.clientX - r.left - s / 2}px, ${e.clientY - r.top - s / 2}px)`;
}
$('board').addEventListener('contextmenu', e => e.preventDefault());
$('board').addEventListener('pointerdown', e => {
  if (e.button === 2) {
    if (drag) return cancelDrag();
    if (premoves.length) { premoves = []; selected = null; return draw(); }
    const i = squareAt(e);
    const color = e.shiftKey && e.altKey ? 'red' : e.shiftKey ? 'green' : e.altKey ? 'blue' : 'orange';
    sketch = { from: i, to: i, color };
    $('board').setPointerCapture(e.pointerId);
    return;
  }
  if (e.button === 0 && marks.length) clearMarks();
  if (e.button !== 0 || (!canMove() && !canPremove()) || e.target.closest('.promo, .shade')) return;
  const i = squareAt(e);
  const piece = pieces.get(i), own = piece?.code[0] === moverColor();
  if (selected !== null && selected !== i && (canPremove() ? !own && addPremove(selected, i) : tryMove(selected, i))) return;
  if (!own) { selected = null; return draw(); }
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
  if (to !== null && to !== d.from) {
    if (canMove() ? tryMove(d.from, to) : canPremove() && pieces.get(d.from)?.code[0] === game.color && addPremove(d.from, to)) return;
  }
  if (to === d.from && d.wasSelected) selected = null;
  draw();
}
$('board').addEventListener('pointerup', drop);
$('board').addEventListener('pointercancel', drop);

// ---- Controls ----
// Fills a group of radio buttons from [value, html, label] items.
function options(id, items, key) {
  $(id).replaceChildren(...items.map(([value, html, label]) => {
    const b = document.createElement('button');
    b.innerHTML = html;
    b.title = label;
    b.setAttribute('aria-label', label);
    b.setAttribute('role', 'radio');
    b.dataset.value = value;
    b.dataset.key = key;
    b.onclick = () => { prefs[key] = value; save('prefs', prefs); check(); draw(); };
    return b;
  }));
}
function check() {
  document.querySelectorAll('[data-key]').forEach(b => b.setAttribute('aria-checked', prefs[b.dataset.key] === b.dataset.value));
  $('custom').hidden = prefs.tc !== 'custom';
  for (const k of ['min', 'inc']) $(k).value = prefs[k];
  $('minText').textContent = `${prefs.min} min`;
  $('incText').textContent = `${prefs.inc} sec`;
}
const KIND = { w: pieceSvg('wk'), r: '<b>?</b>', b: pieceSvg('bk') };
options('sides', SIDES.map(([v, l]) => [v, `<span class="side ${v}">${KIND[v]}</span>${l}`, l]), 'side');
options('themes', THEMES.map(([v, l]) => [v, `<span class="swatch" data-theme="${v}"></span>${l}`, l]), 'theme');
for (const [label, key, list] of TIMES) {
  const row = document.createElement('div');
  row.innerHTML = `<h4>${svg(key)}${label}</h4><div class="choices" id="tc-${key}"></div>`;
  $('times').append(row);
  options('tc-' + key, list.map(([m, i]) => [`${m}+${i}`, i ? `${m} | ${i}` : `${m} min`, i ? `${m} minutes, ${i} seconds per move` : `${m} minutes`]), 'tc');
}
{
  const row = document.createElement('div');
  row.innerHTML = '<div class="choices" id="tc-more"></div>';
  $('times').append(row);
  options('tc-more', [['none', svg('none') + 'No clock', 'No clock'], ['custom', svg('custom') + 'Custom', 'Custom']], 'tc');
}
for (const k of ['min', 'inc']) $(k).oninput = () => { prefs[k] = +$(k).value; save('prefs', prefs); check(); };
check();
function chosen() {
  const [time, inc] = prefs.tc === 'none' ? [0, 0] : prefs.tc === 'custom' ? [prefs.min, prefs.inc] : prefs.tc.split('+').map(Number);
  return { side: prefs.side, time, inc };
}
const toggle = key => { prefs[key] = !prefs[key]; save('prefs', prefs); draw(); requestEval(); };
$('start').onclick = () => { $('setup').close(); newGame(chosen()); };
$('navNew').onclick = () => $('setup').showModal();
$('navSettings').onclick = () => $('settings').showModal();
// Clicking outside a dialog closes it.
document.querySelectorAll('dialog').forEach(d => d.addEventListener('click', e => { if (e.target === d) d.close(); }));
$('navEval').onclick = () => toggle('eval');
$('navSound').onclick = () => toggle('sound');
$('rematch').onclick = () => { $('result').close(); newGame(game); };
const openReview = async () => {
  $('result').close();
  await analyse();
  if (!review) return;
  tab = 'report';
  show(0);
};
$('review').onclick = $('reviewBtn').onclick = openReview;
$('startReview').onclick = () => { tab = 'moves'; show(1); track('game-review'); };
$('backToGame').onclick = () => show(line.own.base);
document.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => { tab = b.dataset.tab; draw(); });
document.querySelectorAll('[data-close]').forEach(b => b.onclick = () => b.closest('dialog').close());
$('newAfter').onclick = () => { $('result').close(); $('setup').showModal(); };
$('graph').onclick = e => {
  const b = $('graph').getBoundingClientRect();
  tab = 'moves';
  show(Math.round((e.clientX - b.left) / b.width * game.moves.length));
};
$('resign').onclick = () => {
  token++;
  thinking = busy = false;
  win(game.color === 'w' ? 'b' : 'w', 'resignation');
  finish();
};
$('undo').onclick = async () => {
  if (busy || thinking) return;
  const mine = ++token;
  premoves = [];
  game.helped = true;
  const keep = game.moves;
  // Back to the previous position where it was your turn.
  game.moves = keep.slice(0, keep.length - (state.turn === game.color ? 2 : 1));
  for (const k of [...evals.keys()]) if (k > game.moves.length) evals.delete(k);
  try { if (await refresh(mine)) { persist(); draw(); requestEval(); } } catch (e) { game.moves = keep; showError(e); }
};
$('hint').onclick = async () => {
  track('hint');
  if (!game.result) game.helped = true;
  const mine = token, h = here(), key = keyOf(h);
  try {
    const e = await api('eval', { moves: h.moves.slice(0, h.at) });
    if (mine === token && e.move && key === keyOf(here())) { marks = [...marks.filter(m => m.color !== 'hint'), { from: index(e.move), to: index(e.move.slice(2)), color: 'hint' }]; drawMarks(); }
  } catch (e) { showError(e); }
};
$('pgn').onclick = async () => {
  const me = 'You', bot = BOT, w = game.color === 'w';
  const score = game.result?.score ?? '*';
  const date = new Date().toISOString().slice(0, 10).replaceAll('-', '.');
  const tags = { Event: 'Casual game', Site: 'Stardust', Date: date, Round: '-', White: w ? me : bot, Black: w ? bot : me, Result: score };
  const text = Object.entries(tags).map(([k, v]) => `[${k} "${v}"]`).join('\n') + '\n\n' +
    state.sans.map((s, i) => (i % 2 ? '' : `${i / 2 + 1}. `) + s).join(' ') + ` ${score}\n`;
  try { await navigator.clipboard.writeText(text); $('pgnText').textContent = 'Copied'; } catch { $('pgnText').textContent = 'Copy blocked'; }
  setTimeout(() => $('pgnText').textContent = 'Copy PGN', 1500);
};
document.querySelectorAll('[data-go]').forEach(b => b.onclick = () => go(b.dataset.go));
addEventListener('keydown', e => {
  if (location.hash === '#arena' || document.querySelector('dialog[open]')) return;
  const where = { ArrowLeft: 'prev', ArrowRight: 'next', ArrowUp: 'first', ArrowDown: 'last' }[e.key];
  if (where && game) { e.preventDefault(); go(where); }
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
// Safari ignores the page's request not to zoom.
for (const type of ['gesturestart', 'gesturechange']) addEventListener(type, e => e.preventDefault(), { passive: false });
addEventListener('pagehide', () => { if (game) persist(); });

draw();
const saved = load('game', null);
if (saved?.moves) begin(saved);
else newGame(chosen());
