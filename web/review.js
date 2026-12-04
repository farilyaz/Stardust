// Move grades, accuracy and opening names for game review.

const THUMB = 'M1 21h4V9H1zm22-11a2 2 0 0 0-2-2h-6.300l1-4.600v-.3c0-.4-.2-.8-.5-1.100L14.200 1 7.600 7.600C7.200 8 7 8.500 7 9v10a2 2 0 0 0 2 2h9c.8 0 1.500-.5 1.800-1.200l3-7.100c.1-.2.2-.5.2-.7z';
const STAR = 'M12 1.500l3.200 6.600 7.300 1-5.300 5.100 1.300 7.200L12 18l-6.500 3.400 1.300-7.200L1.500 9.100l7.300-1z';
const BOOK = 'M11 5.500C9 4 6 3.500 2 3.500v14c4 0 7 .5 9 2zM13 5.500c2-1.500 5-2 9-2v14c-4 0-7 .5-9 2z';
const CHECK = 'M9 20.500 1.500 13l3-3L9 14.500 19.500 4l3 3z';
const CROSS = 'M5.500 2.500 12 9l6.500-6.500 3 3L15 12l6.500 6.500-3 3L12 15l-6.500 6.500-3-3L9 12 2.500 5.500z';
const CROWN = 'M2 6l5.500 4.500L12 3l4.500 7.500L22 6l-2 13H4z';
const FLAG = 'M5 2h3v1h12l-3 5 3 5H8v9H5z';

// Path data starts with M; anything else is drawn as text.
export const GRADES = {
  brilliant: ['Brilliant', '#1baca6', '!!'],
  great: ['Great', '#5b8bb0', '!'],
  best: ['Best', '#81b64c', STAR],
  excellent: ['Excellent', '#81b64c', THUMB],
  good: ['Good', '#77915f', CHECK],
  book: ['Book', '#a88865', BOOK],
  inaccuracy: ['Inaccuracy', '#f0c15c', '?!'],
  mistake: ['Mistake', '#e6912c', '?'],
  miss: ['Miss', '#ee6b55', CROSS],
  blunder: ['Blunder', '#e02828', '??'],
};
const EXTRA = { winner: ['Winner', '#81b64c', CROWN], mated: ['Checkmated', '#e02828', '#'], flagged: ['Lost', '#e02828', FLAG], drawn: ['Draw', '#8d8896', '½'] };
export function icon(key) {
  const [label, color, mark] = GRADES[key] ?? EXTRA[key];
  const art = mark[0] === 'M'
    ? `<path d="${mark}" transform="translate(7.600 7.400) scale(.7)"/>`
    : `<text x="16" y="${mark.length > 1 ? 23.5 : 24}" font-size="${mark.length > 1 ? 21 : 23}" text-anchor="middle">${mark}</text>`;
  return `<svg class="grade" viewBox="0 0 32 32" role="img" aria-label="${label}"><circle cx="16" cy="16" r="15.500" fill="${color}"/><g fill="#fff">${art}</g></svg>`;
}

// White's winning chances, 0 to 100.
export function winChance(e) {
  if (e.mate != null) return e.mate > 0 ? 100 : 0;
  return 100 / (1 + Math.exp(-.00368208 * e.score));
}
// Chance lost by the player who made move `i`.
export function loss(evals, i) {
  const d = winChance(evals.get(i)) - winChance(evals.get(i + 1));
  return Math.max(0, i % 2 ? -d : d);
}

// Lichess' published formula: the mean of a weighted and a harmonic mean, with
// moves in sharp positions weighing more.
export function accuracy(evals, count, color) {
  const win = [];
  for (let i = 0; i <= count && evals.has(i); i++) win.push(winChance(evals.get(i)));
  const n = win.length - 1, size = Math.max(2, Math.min(8, Math.round(n / 10)));
  let sum = 0, weights = 0, inverse = 0, moves = 0;
  for (let i = color === 'w' ? 0 : 1; i < n; i += 2) {
    const a = Math.min(100, Math.max(1, 103.1668 * Math.exp(-.04354 * loss(evals, i)) - 3.1669 + 1));
    const part = win.slice(Math.max(0, i + 2 - size), i + 2), mean = part.reduce((x, y) => x + y) / part.length;
    const w = Math.min(12, Math.max(.5, Math.sqrt(part.reduce((x, y) => x + (y - mean) ** 2, 0) / part.length)));
    sum += a * w; weights += w; inverse += 1 / a; moves++;
  }
  return moves ? (sum / weights + moves / inverse) / 2 : null;
}

// A rough curve from accuracy to rating, the starting point of an estimate.
const CURVE = [[0, 100], [40, 250], [60, 700], [70, 1050], [80, 1550], [85, 1850], [90, 2200], [95, 2600], [100, 3000]];
function fromAccuracy(acc) {
  const k = Math.max(1, CURVE.findIndex(([a]) => a >= acc));
  const [a0, r0] = CURVE[k - 1], [a1, r1] = CURVE[k];
  return r0 + (r1 - r0) * (acc - a0) / (a1 - a0);
}
// One game says little, so accuracy is only where the estimate starts. It is
// then moved by what the moves were: how often they were errors, how often
// they were the engine's own choice, and whether anything was found that only
// strong players find. Errors also set a ceiling, since even accurate players
// who blunder rarely rate high. A result against the engine counts if no
// hints or takebacks helped, and short games lean toward the middle.
//   acc      accuracy, 0 to 100
//   moves    moves the player made
//   grades   every move's grade, once reviewed, from White's first move
//   color    'w' or 'b'
//   outcome  'won', 'draw' or 'lost', once the game is over
//   helped   whether hints or takebacks were used
export function ratingFor({ acc, moves, grades, color, outcome, helped }) {
  if (acc == null || moves < 5) return null;
  let rating = fromAccuracy(acc);
  if (grades) {
    const mine = grades.filter((g, i) => g && (i % 2 ? 'b' : 'w') === color && g !== 'book');
    const n = Math.max(1, mine.length), count = (...keys) => mine.filter(g => keys.includes(g)).length;
    const blunders = count('blunder') / n, mistakes = count('mistake', 'miss') / n, slips = count('inaccuracy') / n;
    const top = count('best', 'great', 'brilliant') / n;
    rating += -2500 * blunders - 900 * mistakes - 250 * slips;
    rating += 350 * (top - .4);
    rating += 120 * Math.min(2, count('brilliant')) + 50 * Math.min(3, count('great'));
    if (!helped) rating += { won: 200, draw: 100 }[outcome] ?? 0;
    rating = Math.min(rating, 3000 - 8000 * blunders - 2500 * mistakes);
    rating = 1500 + (rating - 1500) * n / (n + 5);
  }
  if (helped) rating -= 150;
  return Math.round(Math.min(3200, Math.max(100, rating)) / 50) * 50;
}

// `seconds` maps a move index to the score of the best alternative.
export function grade(i, { moves, sans, sacs, evals, seconds }) {
  if (bookLength(sans) > i) return 'book';
  const before = evals.get(i), lost = loss(evals, i);
  const white = i % 2 === 0, mine = w => white ? w : 100 - w;
  const was = mine(winChance(before)), now = mine(winChance(evals.get(i + 1)));
  const best = before.move === moves[i] || /#$/.test(sans[i]);
  // Getting out of check leaves few choices, so it is never brilliant or great.
  const forced = i > 0 && /[+#]$/.test(sans[i - 1]);
  if ((best || lost <= 1) && sacs[i] && !forced && now >= 45 && was < 92) return 'brilliant';
  if (best && !forced && seconds?.get(i) != null && was - mine(winChance({ score: seconds.get(i) })) >= 15 && now >= 45) return 'great';
  if (best) return 'best';
  if (lost <= 2) return 'excellent';
  if (lost <= 5) return 'good';
  if (lost <= 10) return 'inaccuracy';
  // The opponent had just slipped, and the chance went unused.
  if (i > 0 && loss(evals, i - 1) >= 10 && now >= 45) return 'miss';
  return lost <= 20 ? 'mistake' : 'blunder';
}

// ---- Openings ----
const OPENINGS = `
e4|King's Pawn
e4 e5|Open Game
e4 e5 Nf3 Nc6 Bb5|Ruy Lopez
e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O|Ruy Lopez: Closed
e4 e5 Nf3 Nc6 Bb5 a6 Bxc6 dxc6|Ruy Lopez: Exchange
e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4|Ruy Lopez: Berlin
e4 e5 Nf3 Nc6 Bc4|Italian Game
e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3|Italian: Giuoco Pianissimo
e4 e5 Nf3 Nc6 Bc4 Bc5 b4|Evans Gambit
e4 e5 Nf3 Nc6 Bc4 Nf6|Italian: Two Knights
e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Na5|Italian: Two Knights
e4 e5 Nf3 Nc6 d4 exd4 Nxd4|Scotch Game
e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6|Scotch: Mieses
e4 e5 Nf3 Nc6 Nc3 Nf6|Four Knights
e4 e5 Nf3 Nf6|Petrov Defence
e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5|Petrov Defence
e4 e5 Nf3 d6|Philidor Defence
e4 e5 Nc3|Vienna Game
e4 e5 Nc3 Nf6 f4 d5|Vienna Gambit
e4 e5 Bc4|Bishop's Opening
e4 e5 f4|King's Gambit
e4 e5 f4 exf4 Nf3|King's Gambit Accepted
e4 c5|Sicilian Defence
e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6|Sicilian: Najdorf
e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6|Sicilian: Dragon
e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6|Sicilian: Classical
e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 e6|Sicilian: Scheveningen
e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5|Sicilian: Sveshnikov
e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6|Sicilian: Accelerated Dragon
e4 c5 Nf3 Nc6 Bb5|Sicilian: Rossolimo
e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6|Sicilian: Kan
e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6|Sicilian: Taimanov
e4 c5 c3|Sicilian: Alapin
e4 c5 Nc3|Sicilian: Closed
e4 c5 d4 cxd4 c3|Sicilian: Smith-Morra
e4 e6|French Defence
e4 e6 d4 d5 Nc3 Bb4|French: Winawer
e4 e6 d4 d5 Nc3 Nf6|French: Classical
e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3|French: Advance
e4 e6 d4 d5 exd5 exd5|French: Exchange
e4 e6 d4 d5 Nd2|French: Tarrasch
e4 c6|Caro-Kann Defence
e4 c6 d4 d5 e5 Bf5|Caro-Kann: Advance
e4 c6 d4 d5 exd5 cxd5|Caro-Kann: Exchange
e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5|Caro-Kann: Classical
e4 d5 exd5 Qxd5 Nc3 Qa5|Scandinavian Defence
e4 d5 exd5 Nf6|Scandinavian: Modern
e4 d6 d4 Nf6 Nc3 g6|Pirc Defence
e4 g6 d4 Bg7|Modern Defence
e4 Nf6 e5 Nd5 d4 d6|Alekhine Defence
e4 Nc6|Nimzowitsch Defence
d4|Queen's Pawn
d4 d5 c4|Queen's Gambit
d4 d5 c4 e6|Queen's Gambit Declined
d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7|Queen's Gambit Declined
d4 d5 c4 e6 Nc3 Nf6 cxd5 exd5|QGD: Exchange
d4 d5 c4 dxc4|Queen's Gambit Accepted
d4 d5 c4 c6|Slav Defence
d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4|Slav Defence
d4 d5 c4 c6 Nf3 Nf6 Nc3 e6|Semi-Slav Defence
d4 d5 Bf4|London System
d4 d5 Nf3 Nf6 Bf4|London System
d4 d5 Nf3 Nf6 e3|Colle System
d4 Nf6|Indian Defence
d4 Nf6 Bf4|London System
d4 Nf6 Bg5|Trompowsky Attack
d4 Nf6 c4 e6 Nc3 Bb4|Nimzo-Indian Defence
d4 Nf6 c4 e6 Nf3 b6|Queen's Indian Defence
d4 Nf6 c4 e6 g3 d5|Catalan Opening
d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O|King's Indian Defence
d4 Nf6 c4 g6 Nc3 d5|Grünfeld Defence
d4 Nf6 c4 c5 d5 e6|Benoni Defence
d4 Nf6 c4 c5 d5 b5|Benko Gambit
d4 Nf6 c4 e5|Budapest Gambit
d4 f5|Dutch Defence
d4 e5|Englund Gambit
c4|English Opening
c4 e5|English: Reversed Sicilian
c4 c5|English: Symmetrical
Nf3|Réti Opening
Nf3 d5 c4|Réti Opening
Nf3 d5 g3|King's Indian Attack
g3|King's Fianchetto
b3|Larsen's Opening
f4|Bird's Opening
b4|Polish Opening
Nc3|Van Geet Opening
g4|Grob Opening`.trim().split('\n').map(l => { const [m, n] = l.split('|'); return [m.split(' '), n]; });

export function bookLength(sans) {
  let best = 0;
  for (const [line] of OPENINGS) {
    let k = 0;
    while (k < line.length && line[k] === sans[k]) k++;
    best = Math.max(best, k);
  }
  return best;
}
export function openingName(sans) {
  let best = null;
  for (const o of OPENINGS) if (o[0].every((m, k) => m === sans[k]) && o[0].length > (best?.[0].length ?? 0)) best = o;
  return best?.[1] ?? '';
}
