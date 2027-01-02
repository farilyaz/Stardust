// Tests for the game-review logic in web/review.js: `node --test tests/review.test.js`.
// They live outside web/, so they are not uploaded with the site.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { accuracy, grade, loss, openingName, ratingFor, winChance } from '../web/review.js';

// The centipawn score that gives White a winning chance of `w` percent.
const cp = w => -Math.log(100 / w - 1) / .00368208;
// Evaluations, from White's point of view, for the given winning chances.
const evalsOf = (...chances) => new Map(chances.map((w, i) => [i, { score: cp(w) }]));
const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} is not ${expected}`);
// What one move that lost `lost` percent is worth.
const moveAccuracy = lost => 103.1668 * Math.exp(-.04354 * lost) - 3.1669 + 1;

test('winChance: level, extremes and mate', () => {
  assert.equal(winChance({ score: 0 }), 50);
  near(winChance({ score: 300 }) + winChance({ score: -300 }), 100);
  assert.equal(winChance({ score: 1e6 }), 100);
  near(winChance({ score: -1e6 }), 0);
  assert.equal(winChance({ mate: 3 }), 100);
  assert.equal(winChance({ mate: -3 }), 0);
  assert.equal(winChance({ mate: 1, score: -900 }), 100);
});

test('winChance: rises with the score', () => {
  const chances = [-2000, -500, -100, -1, 0, 1, 100, 500, 2000].map(score => winChance({ score }));
  for (let i = 1; i < chances.length; i++) assert.ok(chances[i] > chances[i - 1]);
});

test('loss: counted for the side that moved, never negative', () => {
  const evals = evalsOf(60, 40, 70);
  near(loss(evals, 0), 20);
  near(loss(evals, 1), 30);
  const gains = evalsOf(40, 60, 30);
  assert.equal(loss(gains, 0), 0);
  assert.equal(loss(gains, 1), 0);
});

test('accuracy: no moves or no evaluations gives null', () => {
  assert.equal(accuracy(new Map(), 10, 'w'), null);
  assert.equal(accuracy(evalsOf(50), 10, 'w'), null);
  assert.equal(accuracy(evalsOf(50, 50), 0, 'w'), null);
  assert.equal(accuracy(evalsOf(50, 50), 1, 'b'), null);
});

test('accuracy: a single move scores what that move is worth', () => {
  near(accuracy(evalsOf(70, 50), 1, 'w'), moveAccuracy(20));
  near(accuracy(evalsOf(50, 50, 70), 2, 'b'), moveAccuracy(20));
  assert.equal(accuracy(evalsOf(50, 50), 1, 'w'), 100);
  // A move's worth never drops below 1.
  assert.equal(accuracy(evalsOf(100, 0), 1, 'w'), 1);
});

test('accuracy: each colour, with sharp positions weighing more', () => {
  const evals = evalsOf(50, 50, 70, 40, 40);
  // The mean of the weighted and the harmonic mean of two moves.
  const mix = (a, wa, b, wb) => ((a * wa + b * wb) / (wa + wb) + 2 / (1 / a + 1 / b)) / 2;
  near(accuracy(evals, 4, 'w'), mix(100, .5, moveAccuracy(30), 12));
  near(accuracy(evals, 4, 'b'), mix(moveAccuracy(20), 10, 100, .5));
});

test('accuracy: stops at the move count or the first missing evaluation', () => {
  const evals = evalsOf(60, 55, 55);
  const full = accuracy(evals, 2, 'w');
  evals.set(4, { score: -900 }).set(5, { score: 900 });
  assert.equal(accuracy(evals, 5, 'w'), full);
  assert.equal(accuracy(evalsOf(60, 55, 55, 10), 2, 'w'), full);
});

test('ratingFor: short games and missing accuracy give null', () => {
  assert.equal(ratingFor({ acc: 90, moves: 4, color: 'w' }), null);
  assert.equal(ratingFor({ acc: null, moves: 30, color: 'w' }), null);
  assert.equal(ratingFor({ acc: undefined, moves: 30, color: 'w' }), null);
  assert.equal(ratingFor({ acc: 90, moves: 5, color: 'w' }), 2200);
});

test('ratingFor: follows the curve, rounded to 50 and kept from 100 up', () => {
  const rate = acc => ratingFor({ acc, moves: 30, color: 'w' });
  assert.equal(rate(0), 100);
  assert.equal(rate(80), 1550);
  assert.equal(rate(81), 1600); // 1610
  assert.equal(rate(83), 1750); // 1730
  assert.equal(rate(100), 3000);
  assert.equal(ratingFor({ acc: 0, moves: 30, color: 'w', helped: true }), 100);
});

// Twenty moves by `color` with the given grades, the rest of them 'good'; the
// other side only blunders, so counting its moves would show.
const graded = (color, ...mine) => Array.from({ length: 40 }, (_, i) =>
  (i % 2 ? 'b' : 'w') === color ? mine[i >> 1] ?? 'good' : 'blunder');
const rate = (extra, color = 'w') => ratingFor({ acc: 80, moves: 20, color, grades: graded(color), ...extra });

test('ratingFor: grades move the estimate, for either colour', () => {
  assert.equal(rate({}), 1450);
  assert.equal(rate({}, 'b'), 1450);
  assert.equal(rate({ grades: graded('w', ...Array(10).fill('best')) }), 1550);
  assert.equal(rate({ grades: graded('w', 'brilliant', 'brilliant') }), 1650);
  assert.equal(rate({ grades: graded('w', 'great') }), 1500);
  // The bonuses stop at two brilliant moves and three great ones.
  assert.equal(rate({ grades: graded('w', ...Array(3).fill('brilliant')) }), 1650);
  assert.equal(rate({ grades: graded('w', ...Array(5).fill('great')) }), 1600);
  assert.equal(rate({ grades: graded('w', ...Array(4).fill('inaccuracy')) }), 1400);
  assert.equal(rate({ grades: graded('w', 'mistake', 'miss') }), 1350);
});

test('ratingFor: book and ungraded moves are left out', () => {
  // Three moves are left, so the estimate leans much further to the middle.
  assert.equal(rate({ acc: 95, grades: ['best', '', 'best', '', 'best', '', 'book', '', null] }), 2000);
});

test('ratingFor: results count only without help, and help costs 150', () => {
  assert.equal(rate({ outcome: 'won' }), 1600);
  assert.equal(rate({ outcome: 'draw' }), 1500);
  assert.equal(rate({ outcome: 'lost' }), 1450);
  assert.equal(rate({ outcome: 'won', helped: true }), 1300);
  assert.equal(ratingFor({ acc: 80, moves: 20, color: 'w', helped: true }), 1400);
});

test('ratingFor: blunders and mistakes cap the rating', () => {
  // Without the ceiling these would be 2400 and 2450.
  assert.equal(rate({ acc: 100, grades: graded('w', 'blunder', 'blunder') }), 2050);
  assert.equal(rate({ acc: 100, grades: graded('w', 'mistake', 'mistake', 'mistake', 'mistake') }), 2300);
});

// Grades move `i`, which takes White's winning chance from `before` to `after`.
// No move here matches the opening book unless `sans` says so.
function judge({ i = 2, before = 60, after = 60, previous = before, best, sans, check, sac, second }) {
  const evals = new Map([[i, { score: cp(before), move: 'a1a2' }], [i + 1, { score: cp(after) }]]);
  if (i > 0) evals.set(i - 1, { score: cp(previous) });
  const names = sans ?? Array(i + 1).fill('a3');
  if (check) names[i - 1] = 'Qh5+';
  const moves = Array(i + 1).fill('h2h3');
  if (best) moves[i] = 'a1a2';
  const seconds = second == null ? undefined : new Map([[i, cp(second)]]);
  return grade(i, { moves, sans: names, sacs: { [i]: sac }, evals, seconds });
}

test('grade: book moves', () => {
  assert.equal(judge({ sans: ['e4', 'e5', 'Nf3'], after: 1 }), 'book');
  assert.equal(judge({ sans: ['e4', 'e5', 'a3'] }), 'excellent');
});

test('grade: best moves and mate', () => {
  assert.equal(judge({ best: true, after: 30 }), 'best');
  assert.equal(judge({ sans: ['a3', 'a3', 'Qf7#'] }), 'best');
});

test('grade: thresholds by chance lost', () => {
  const lost = n => judge({ after: 60 - n });
  assert.equal(lost(1.9), 'excellent');
  assert.equal(lost(2.1), 'good');
  assert.equal(lost(4.9), 'good');
  assert.equal(lost(5.1), 'inaccuracy');
  assert.equal(lost(9.9), 'inaccuracy');
  assert.equal(lost(10.1), 'mistake');
  assert.equal(lost(19.9), 'mistake');
  assert.equal(lost(20.1), 'blunder');
  // Black loses when White's chance goes up.
  assert.equal(judge({ i: 3, before: 40, after: 70 }), 'blunder');
  assert.equal(judge({ i: 0, after: 20 }), 'blunder');
});

test('grade: miss, when the opponent had just slipped', () => {
  // Black's last move gave White 30; White gives back 15 and is still fine.
  assert.equal(judge({ previous: 40, before: 70, after: 55 }), 'miss');
  assert.equal(judge({ previous: 62, before: 70, after: 55 }), 'mistake');
  assert.equal(judge({ previous: 40, before: 70, after: 44 }), 'blunder');
  assert.equal(judge({ previous: 40, before: 70, after: 62 }), 'inaccuracy');
});

test('grade: brilliant is a sound sacrifice that was needed', () => {
  assert.equal(judge({ sac: true, best: true }), 'brilliant');
  assert.equal(judge({ sac: true, after: 59.5 }), 'brilliant');
  assert.equal(judge({ sac: true, after: 58 }), 'excellent');
  assert.equal(judge({ sac: true, best: true, check: true }), 'best');
  assert.equal(judge({ sac: true, best: true, after: 44 }), 'best');
  assert.equal(judge({ sac: true, best: true, before: 93, after: 93 }), 'best');
  assert.equal(judge({ i: 3, sac: true, best: true, before: 40, after: 40 }), 'brilliant');
});

test('grade: great is the only good move', () => {
  assert.equal(judge({ best: true, second: 44 }), 'great');
  assert.equal(judge({ best: true, second: 46 }), 'best');
  assert.equal(judge({ second: 44 }), 'excellent');
  assert.equal(judge({ best: true, second: 44, check: true }), 'best');
  assert.equal(judge({ best: true, second: 20, after: 44 }), 'best');
  assert.equal(judge({ i: 3, best: true, before: 40, after: 40, second: 56 }), 'great');
});

test('openingName: the longest line that the game follows', () => {
  assert.equal(openingName([]), '');
  assert.equal(openingName(['a3']), '');
  assert.equal(openingName(['e4']), "King's Pawn");
  assert.equal(openingName(['e4', 'e5']), 'Open Game');
  assert.equal(openingName(['e4', 'e5', 'Nf3', 'Nc6', 'Bb5']), 'Ruy Lopez');
  // An unfinished longer line does not count, and leaving the book keeps the name.
  assert.equal(openingName(['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6']), 'Ruy Lopez');
  assert.equal(openingName(['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Bxc6', 'dxc6', 'O-O']), 'Ruy Lopez: Exchange');
});
