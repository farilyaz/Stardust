// The Arena tab: Stardust against other engines, live.
import { LOCAL } from '/host.js';
import { pieceSvg } from '/pieces.js';
import { winChance } from '/review.js';
import { party, sounds, vanish } from '/fx.js';

const $ = id => document.getElementById(id);
function setArenaFill(pct) {
  $('arenaFill').style.setProperty('--fill', pct + '%');
}
const TIMES = [[100, '0.1 s'], [500, '0.5 s'], [1000, '1 s'], [3000, '3 s']];
const GAMES = [2, 10, 20, 50];
let data = null, chosen = { id: null, ms: 500, games: 10 };
let watched = -1;       // index of a finished game, or -1 for the live one
let shownKey = '', states = new Map(), ply = null; // ply null follows the end
let timer = 0, squares = [], pieces = new Map();

async function post(path, body = '') {
  const res = await fetch('/api/' + path, { method: 'POST', body });
  const out = await res.json();
  if (!res.ok) throw new Error(out.error);
  return out;
}
function error(text) {
  $('arenaError').hidden = !text;
  $('arenaError').textContent = text ?? '';
}

// ---- Board ----
for (let i = 0; i < 64; i++) {
  const el = document.createElement('div'), x = i % 8, y = 7 - (i >> 3);
  el.className = 'sq' + ((x + y) % 2 ? ' dark' : '');
  el.style.left = x * 12.5 + '%';
  el.style.top = y * 12.5 + '%';
  el.innerHTML = (x === 0 ? `<i class="coord rank">${1 + (i >> 3)}</i>` : '') + (y === 7 ? `<i class="coord file">${'abcdefgh'[x]}</i>` : '');
  $('arenaBoard').append(el);
  squares.push(el);
}
const index = s => s.charCodeAt(0) - 97 + (s.charCodeAt(1) - 49) * 8;
function drawBoard(fen, last) {
  const want = new Map();
  fen.split(' ')[0].split('/').forEach((row, r) => {
    let f = 0;
    for (const c of row) {
      if (c >= '1' && c <= '8') f += +c;
      else want.set((7 - r) * 8 + f++, (c < 'a' ? 'w' : 'b') + c.toLowerCase());
    }
  });
  const loose = [];
  for (const [i, p] of [...pieces]) if (want.get(i) !== p.code) { loose.push(p); pieces.delete(i); }
  for (const [i, code] of want) {
    let p = pieces.get(i);
    if (!p) {
      const k = loose.findIndex(l => l.code === code);
      if (k >= 0) p = loose.splice(k, 1)[0];
      else {
        p = { code, el: document.createElement('div') };
        p.el.className = 'piece';
        p.el.innerHTML = pieceSvg(code);
        $('arenaBoard').append(p.el);
      }
      pieces.set(i, p);
    }
    const x = i % 8, y = 7 - (i >> 3);
    p.el.style.transform = `translate(${x * 100}%, ${y * 100}%)`;
    p.at = i;
  }
  // Captured pieces dissolve; a jump across a game just clears the board.
  loose.forEach(p => loose.length <= 2 ? vanish(p.el) : p.el.remove());
  squares.forEach((el, i) => el.classList.toggle('last', !!last && (index(last) === i || index(last.slice(2)) === i)));
}

// ---- Panels ----
function radio(id, items, key, note) {
  $(id).replaceChildren(...items.map(([value, label, title]) => {
    const b = document.createElement('button');
    b.textContent = label;
    if (title) b.title = title;
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', chosen[key] === value);
    b.onclick = () => { chosen[key] = value; setup(); draw(); };
    return b;
  }));
}
// Opponents as a list: logo, name, and their rating small and grey.
function roster() {
  $('arenaOpponents').replaceChildren(...data.opponents.map(o => {
    const b = document.createElement('button');
    b.title = o.note;
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', chosen.id === o.id);
    b.innerHTML = badge(o) + '<span class="name"></span><small></small>';
    b.querySelector('.name').textContent = o.name;
    b.querySelector('small').textContent = o.rating ?? '';
    b.onclick = () => { chosen.id = o.id; setup(); draw(); };
    return b;
  }));
}
function setup() {
  chosen.id ??= data.opponents.find(o => o.id === 'stockfish')?.id ?? data.opponents[0]?.id;
  roster();
  radio('arenaTimes', TIMES, 'ms');
  radio('arenaGames', GAMES.map(n => [n, String(n)]), 'games');
  $('arenaHint').hidden = data.opponents.length > 0;
}
const current = () => watched >= 0 ? data.games[watched] : { start: data.start, moves: data.moves, white: data.white };
// Opponents with a picture of their own; the rest get their initial.
const LOGOS = ['stockfish', 'reckless', 'lc0', 'viridithas', 'stormphrax'];
const badge = o => LOGOS.includes(o?.id.split('-')[0])
  ? `<img class="pfp logo" src="/${o.id.split('-')[0]}.png" alt="">`
  : `<span class="pfp engine" aria-hidden="true">${(o?.name ?? '?')[0]}</span>`;
function strip(id, stardust, points) {
  // During a match the one playing (the server gives its id), before it the one picked.
  const o = data.opponents.find(o => o.id === ($('arenaSetup').hidden ? data.opponent : chosen.id));
  const rating = stardust ? 3514 : o?.rating;
  $(id).innerHTML = (stardust ? '<img class="pfp logo" src="/logo.png" alt="">' : badge(o))
    + '<div class="id"><span class="who"><span></span> <small></small></span></div>';
  $(id).querySelector('.who span').textContent = stardust ? 'Stardust' : o?.name ?? 'Opponent';
  $(id).querySelector('.who small').textContent = rating ? `(${rating})` : '';
  const score = document.createElement('span');
  score.className = 'clock';
  score.textContent = points;
  $(id).append(score);
}
function scoreboard() {
  const points = data.games.map(g => g.points), n = points.length;
  const w = points.filter(p => p === 1).length, d = points.filter(p => p === .5).length, l = n - w - d;
  let text = n ? `${n} of ${data.total} games` : 'No games finished yet';
  if (n >= 4) {
    // Elo difference with a 95% margin, ignoring that openings repeat.
    const mean = (w + d / 2) / n, sd = Math.sqrt(points.reduce((s, p) => s + (p - mean) ** 2, 0) / n / n);
    const elo = s => -400 * Math.log10(1 / Math.min(.999, Math.max(.001, s)) - 1);
    if (mean === 0 || mean === 1) text += mean ? ' · too strong to rate this opponent' : ' · outclassed';
    else text += ` · ${elo(mean) >= 0 ? '+' : ''}${Math.round(elo(mean))} Elo ± ${Math.round((elo(mean + 1.96 * sd) - elo(mean - 1.96 * sd)) / 2)}`;
  }
  $('arenaScore').innerHTML = `<div class="tiles"><div><b class="win">${w}</b><span>Wins</span></div><div><b>${d}</b><span>Draws</span></div><div><b class="loss">${l}</b><span>Losses</span></div></div>
    <div class="wdl">${n ? `<i style="flex:${w}" class="w"></i><i style="flex:${d}" class="d"></i><i style="flex:${l}" class="l"></i>` : ''}</div>`;
  const p = document.createElement('p');
  p.textContent = text;
  $('arenaScore').append(p);
  return { us: w + d / 2, them: l + d / 2 };
}
async function draw() {
  $('arenaSetup').hidden = data.running || (data.games.length > 0 && !$('arenaSetup').dataset.open);
  $('arenaMatch').hidden = !$('arenaSetup').hidden;
  $('arenaStart').hidden = $('arenaSetup').hidden;
  $('arenaStop').hidden = !data.running;
  $('arenaAgain').hidden = data.running || !$('arenaSetup').hidden;
  error(data.error);
  const score = scoreboard(), g = current();
  const top = g.white ? [false, score.them] : [true, score.us], bottom = g.white ? [true, score.us] : [false, score.them];
  strip('arenaTop', ...top);
  strip('arenaBottom', ...bottom);
  // Games list
  $('arenaList').replaceChildren(...[...data.games.keys(), ...(data.running ? [-1] : [])].reverse().map(i => {
    const li = document.createElement('li'), b = document.createElement('button');
    if (i < 0) b.innerHTML = `<b class="live">Live</b><span>Game ${data.games.length + 1}</span>`;
    else {
      const f = data.games[i], r = f.points === 1 ? ['Won', 'win'] : f.points === 0 ? ['Lost', 'loss'] : ['Draw', ''];
      b.innerHTML = `<b class="${r[1]}">${r[0]}</b><span>Game ${i + 1} · as ${f.white ? 'White' : 'Black'}</span><small></small>`;
      b.lastChild.textContent = REASON[f.reason] ?? f.reason;
    }
    b.className = watched === i ? 'now' : '';
    b.onclick = () => { watched = i; ply = null; draw(); };
    li.append(b);
    return li;
  }));
  // Board and moves
  const key = g.start + '|' + g.moves, n = g.moves ? g.moves.split(' ').length : 0;
  if (!states.has(key)) {
    try { states.set(key, await post('state', `${g.start}\n${g.moves}\n`)); } catch (e) { return error(e.message); }
    if (states.size > 60) states.delete(states.keys().next().value);
  }
  const s = states.get(key), at = ply === null ? n : Math.min(ply, n);
  react(watched < 0 ? s : null);
  drawBoard(s.fens[at], g.moves.split(' ')[at - 1]);
  shownKey = key;
  const black = g.start.split(' ')[1] === 'b' ? 1 : 0, first = +g.start.split(' ')[5] || 1;
  const list = $('arenaMoves');
  list.replaceChildren();
  s.sans.forEach((san, i) => {
    const slot = i + black;
    if (slot % 2 === 0 || i === 0) {
      const li = document.createElement('li');
      li.innerHTML = `<i>${first + (slot >> 1)}.</i>${i === 0 && black ? '<span></span>' : ''}`;
      list.append(li);
    }
    const b = document.createElement('button');
    b.textContent = san;
    if (at === i + 1) b.className = 'now';
    b.onclick = () => { ply = i + 1 === n && watched < 0 ? null : i + 1; draw(); };
    list.lastChild.append(b);
  });
  const now = list.querySelector('.now');
  if (now) list.scrollTop = now.offsetTop - list.clientHeight / 2;
  // The bar follows the live game only; its score comes from the engines.
  const e = watched < 0 ? data.score : null;
  setArenaFill(e ? Math.max(2, Math.min(98, winChance(e))) : 50);
  let label = '';
  if (e) {
    if (e.mate != null) label = (e.mate < 0 ? '-M' : '+M') + Math.abs(e.mate);
    else {
      const s = e.score / 100;
      label = Math.abs(s) >= 9.95 ? (s > 0 ? '+' : '-') + Math.round(Math.abs(s)) : (e.score > 0 ? '+' : '') + s.toFixed(1);
    }
  }
  $('arenaEval').textContent = label;
  $('arenaEval').classList.toggle('long', label.length > 4);
  $('arenaEval').classList.toggle('losing', !!e && winChance(e) < 50);
}
// ---- Commentary and sound ----
const soundOn = () => { try { return JSON.parse(localStorage.getItem('stardust.prefs'))?.sound ?? true; } catch { return true; } };
const play = name => { if (soundOn()) try { sounds[name](); } catch { /* sound is optional */ } };
const pickOne = list => list[Math.random() * list.length | 0];
const QUIPS = {
  idle: ['Pick someone for me to fight.', 'Who am I playing today?', 'Line them up. I’m feeling dangerous.'],
  start: ['Here we go!', 'Gloves on. Ego off.', 'Watch this.'],
  check: ['Check! Your king is having a bad day.', 'Mind your king.'],
  capture: ['Nom.', 'I’ll take that as a tip.', 'Thanks for the piece.'],
  taken: ['Hey! I needed that.', 'Rude. That was load-bearing.'],
  won: ['Got one!', 'That’s a point for me.', 'Too easy. Well, not really.'],
  lost: ['Ow. That one hurt.', 'I’ll get you next game.', 'Okay, that was good. Annoyingly good.'],
  drawn: ['Fine, we’ll share it.', 'Even. For now.'],
};
let said = '', seen = null;
function say(text) { if (text !== said) { said = text; $('arenaSpeech').textContent = text; wiggle(); } }
function wiggle() {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  $('arenaMascot')?.animate([{ transform: 'none' }, { transform: 'rotate(-8deg) scale(1.06)' }, { transform: 'rotate(6deg) scale(1.06)' }, { transform: 'none' }], { duration: 480, easing: 'ease-out' });
}
// Reacts to what changed since the last poll: a new move in the live game, a
// finished game, or the end of the match.
function react(s) {
  const now = { running: data.running, games: data.games.length, moves: data.moves ? data.moves.split(' ').length : 0 };
  const was = seen;
  seen = now;
  if (!was) { if (!data.running && !data.games.length) say(pickOne(QUIPS.idle)); return; }
  if (data.running && !was.running) say(pickOne(QUIPS.start));
  if (now.games > was.games) {
    const g = data.games[data.games.length - 1], how = g.points === 1 ? 'won' : g.points === 0 ? 'lost' : 'drawn';
    say(pickOne(QUIPS[how]));
    play(how === 'won' ? 'promote' : how === 'lost' ? 'draw' : 'tick');
  }
  if (was.running && !data.running && data.games.length) {
    const sc = scoreboard(), how = sc.us > sc.them ? 'won' : sc.us < sc.them ? 'lost' : 'draw';
    say(how === 'won' ? `Match won, ${sc.us}–${sc.them}!` : how === 'lost' ? `Match lost, ${sc.us}–${sc.them}. Rematch?` : `A drawn match, ${sc.us}–${sc.them}.`);
    play(how); party(how, $('arenaBoard'));
    return;
  }
  // A move in the live game, while it is being followed.
  if (watched < 0 && ply === null && now.games === was.games && now.moves > was.moves && s) {
    // Stardust plays White when `data.white` is set; the game may start with Black to move.
    const san = s.sans[s.sans.length - 1] ?? '';
    const whiteMoved = ((now.moves - 1) % 2 === 0) === (data.start.split(' ')[1] === 'w');
    const stardust = whiteMoved === !!data.white;
    if (/[+#]/.test(san)) { play('check'); if (stardust && Math.random() < .5) say(pickOne(QUIPS.check)); }
    else if (san.includes('=')) play('promote');
    else if (san.startsWith('O-O')) play('castle');
    else if (san.includes('x')) { play('capture'); if (Math.random() < .3) say(pickOne(stardust ? QUIPS.capture : QUIPS.taken)); }
    else play(stardust ? 'move' : 'reply');
  }
}
const REASON = { checkmate: 'Checkmate', stalemate: 'Stalemate', material: 'Insufficient material', fifty: 'Fifty-move rule', repetition: 'Repetition', 'move limit': 'Move limit' };

async function poll() {
  clearTimeout(timer);
  if (location.hash !== '#arena') return;
  try {
    const first = !data;
    data = await post('arena');
    if (first) setup();
    await draw();
  } catch (e) { error(`Could not reach Stardust (${e.message}). Is the server still running?`); }
  timer = setTimeout(poll, data?.running ? 400 : 3000);
}
$('arenaStart').onclick = async () => {
  try {
    await post('arena/start', `${chosen.id} ${chosen.ms} ${chosen.games}`);
    watched = -1;
    ply = null;
    delete $('arenaSetup').dataset.open;
    poll();
  } catch (e) { error(e.message); }
};
$('arenaStop').onclick = async () => { await post('arena/stop').catch(() => {}); poll(); };
$('arenaAgain').onclick = () => { $('arenaSetup').dataset.open = 1; draw(); };
function step(to) {
  if (!data) return;
  const n = current().moves ? current().moves.split(' ').length : 0, at = ply ?? n;
  const next = Math.max(0, Math.min(n, { first: 0, prev: at - 1, next: at + 1, last: n }[to]));
  ply = next === n && watched < 0 ? null : next;
  draw();
}
document.querySelectorAll('[data-arena]').forEach(b => b.onclick = () => step(b.dataset.arena));
addEventListener('keydown', e => {
  if (location.hash !== '#arena' || document.querySelector('dialog[open]')) return;
  const to = { ArrowLeft: 'prev', ArrowRight: 'next', ArrowUp: 'first', ArrowDown: 'last' }[e.key];
  if (to) { e.preventDefault(); step(to); }
});

// ---- Tabs ----
// Arena stays local-only and is hidden while the public site is being redesigned.
const SHOW_ARENA = false;
function route() {
  $('pages').hidden = !LOCAL || !SHOW_ARENA;
  if ((!LOCAL || !SHOW_ARENA) && location.hash === '#arena') history.replaceState(null, '', '#play');
  const on = LOCAL && SHOW_ARENA && location.hash === '#arena';
  $('play').hidden = on;
  $('arena').hidden = !on;
  $('tabArena').toggleAttribute('aria-current', on);
  $('tabPlay').toggleAttribute('aria-current', !on);
  if (on) poll();
}
addEventListener('hashchange', route);
route();
