// Sounds and end-of-game effects, kept as plain as the rest of the page:
// short clicks and soft tones, and a ring of dither rather than confetti.
// Every sound is synthesised on the spot, so there are no files to load.

let ctx = null;
const audio = () => {
  ctx ??= new AudioContext();
  if (ctx.state === 'suspended') ctx.resume();
  return ctx;
};

// A soft tone: a sine (or triangle) with a quick attack and a smooth decay.
function tone(hz, { at = 0, length = .5, volume = .08, type = 'sine' } = {}) {
  const a = audio(), t = a.currentTime + at;
  const o = a.createOscillator(), g = a.createGain();
  o.type = type; o.frequency.value = hz;
  g.gain.setValueAtTime(.0001, t);
  g.gain.exponentialRampToValueAtTime(volume, t + .012);
  g.gain.exponentialRampToValueAtTime(.0001, t + length);
  o.connect(g).connect(a.destination);
  o.start(t); o.stop(t + length + .02);
}
// A piece set down on wood: a short burst of filtered noise over a low thump.
function click({ at = 0, volume = .5, tone: hz = 1800, body = 150 } = {}) {
  const a = audio(), t = a.currentTime + at, length = .045;
  const buf = a.createBuffer(1, Math.ceil(a.sampleRate * length), a.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length) ** 4;
  const s = a.createBufferSource(), f = a.createBiquadFilter(), g = a.createGain();
  s.buffer = buf; f.type = 'bandpass'; f.frequency.value = hz; f.Q.value = 1.2; g.gain.value = volume;
  s.connect(f).connect(g).connect(a.destination);
  s.start(t);
  tone(body, { at, length: .08, volume: volume * .35 });
}
const NOTE = n => 440 * 2 ** ((n - 69) / 12);

export const sounds = {
  // Your move, and Stardust's a touch lower.
  move() { click(); },
  reply() { click({ tone: 1400, body: 120 }); },
  capture() { click({ volume: .7, tone: 1200, body: 110 }); click({ at: .035, volume: .35, tone: 2200 }); },
  check() { click({ tone: 1600 }); tone(NOTE(81), { at: .02, length: .35, volume: .05 }); },
  castle() { click(); click({ at: .09, tone: 1500 }); },
  promote() { click(); tone(NOTE(76), { at: .03, length: .3, volume: .05 }); tone(NOTE(83), { at: .13, length: .45, volume: .05 }); },
  tick() { click({ volume: .18, tone: 3000, body: 400 }); },
  // Endings: a rising chord, a falling pair, or two level notes.
  won() { [72, 76, 79, 84].forEach((n, i) => tone(NOTE(n), { at: i * .11, length: i === 3 ? 1.4 : .7, volume: .06 })); },
  lost() { [[69, 0], [64, .22]].forEach(([n, at], i) => tone(NOTE(n), { at, length: i ? 1.2 : .6, volume: .06, type: 'triangle' })); },
  draw() { [[67, 0], [67, .22]].forEach(([n, at], i) => tone(NOTE(n), { at, length: i ? .9 : .5, volume: .05, type: 'triangle' })); },
};

// ---- End of game ----
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
// Kept as no-ops so callers do not need special cases.
export function raise() {}
export function party() {}

// ---- Board ----
export function vanish(el) {
  if (still()) { el.remove(); return; }
  el.classList.add('vanish');
  setTimeout(() => el.remove(), 320);
}
