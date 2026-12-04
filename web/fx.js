// Silly sounds and end-of-game parties. Every sound is synthesised on the
// spot, so there are no files to load.

let ctx = null;
const audio = () => {
  ctx ??= new AudioContext();
  if (ctx.state === 'suspended') ctx.resume();
  return ctx;
};
const vary = (x, by = .08) => x * (1 + (Math.random() * 2 - 1) * by);

// One voice: a waveform whose pitch follows `bend`, a list of [seconds, Hz],
// under a quick attack and a decay to silence.
function voice({ type = 'sine', bend, at = 0, length = .15, volume = .2, vibrato = 0, rate = 6, filter = 0 }) {
  const a = audio(), t = a.currentTime + at;
  const o = a.createOscillator(), g = a.createGain();
  o.type = type;
  o.frequency.setValueAtTime(bend[0][1], t);
  for (const [s, hz] of bend.slice(1)) o.frequency.exponentialRampToValueAtTime(hz, t + s);
  g.gain.setValueAtTime(.0001, t);
  g.gain.exponentialRampToValueAtTime(volume, t + .008);
  g.gain.setValueAtTime(volume, t + length * .6);
  g.gain.exponentialRampToValueAtTime(.0001, t + length);
  let out = o.connect(g);
  if (vibrato) {
    const l = a.createOscillator(), d = a.createGain();
    l.frequency.value = rate; d.gain.value = vibrato;
    l.connect(d).connect(o.frequency);
    l.start(t); l.stop(t + length);
  }
  if (filter) {
    const f = a.createBiquadFilter();
    f.type = 'lowpass'; f.frequency.value = filter; f.Q.value = 4;
    out = g.connect(f);
  }
  out.connect(a.destination);
  o.start(t); o.stop(t + length + .02);
}
// A short burst of noise, for chomps and claps.
function noise({ at = 0, length = .05, volume = .15, tone = 2000 }) {
  const a = audio(), t = a.currentTime + at;
  const buf = a.createBuffer(1, Math.ceil(a.sampleRate * length), a.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length) ** 2;
  const s = a.createBufferSource(), f = a.createBiquadFilter(), g = a.createGain();
  s.buffer = buf; f.type = 'bandpass'; f.frequency.value = tone; g.gain.value = volume;
  s.connect(f).connect(g).connect(a.destination);
  s.start(t);
}
const NOTE = n => 440 * 2 ** ((n - 69) / 12);

export const sounds = {
  // Your move: a springy poink. Stardust's: a lower, rounder boop.
  poink() { const f = vary(520); voice({ bend: [[0, f], [.035, f * 2.3], [.16, f * 1.5]], length: .17, volume: .22 }); },
  boop() { const f = vary(300); voice({ type: 'triangle', bend: [[0, f * 1.6], [.05, f], [.14, f * .8]], length: .15, volume: .24 }); },
  // Captures: a chomp, or now and then a slurp.
  capture() {
    if (Math.random() < .7) {
      voice({ type: 'square', bend: [[0, vary(420)], [.09, 90]], length: .1, volume: .09, filter: 1800 });
      noise({ length: .06, volume: .25, tone: 1400 });
      voice({ type: 'square', bend: [[0, vary(380)], [.08, 80]], at: .11, length: .09, volume: .07, filter: 1600 });
    } else {
      voice({ bend: [[0, 200], [.22, 1300]], length: .24, volume: .16, vibrato: 60, rate: 28 });
    }
  },
  // Check: a clown horn.
  check() {
    for (const hz of [330, 338]) voice({ type: 'sawtooth', bend: [[0, hz], [.18, hz * .97]], length: .2, volume: .09, filter: 1400 });
    for (const hz of [330, 338]) voice({ type: 'sawtooth', bend: [[0, hz * 1.26], [.18, hz * 1.22]], at: .22, length: .22, volume: .09, filter: 1400 });
  },
  // Castling: ba-dum.
  castle() { this.poink(); setTimeout(() => this.boop(), 90); },
  // Promotion: a sparkle up the scale.
  promote() { [72, 76, 79, 84, 88].forEach((n, i) => voice({ type: 'triangle', bend: [[0, NOTE(n)]], at: i * .055, length: .16, volume: .14 })); },
  tick() { voice({ type: 'triangle', bend: [[0, 300], [.05, 165]], length: .05, volume: .08 }); },
  // Endings.
  won() {
    // An eight-bit fanfare, then a slide whistle.
    const tune = [[72, 0, .12], [76, .12, .12], [79, .24, .12], [84, .36, .3], [79, .7, .1], [84, .82, .55]];
    for (const [n, at, len] of tune) {
      voice({ type: 'square', bend: [[0, NOTE(n)]], at, length: len, volume: .07 });
      voice({ type: 'triangle', bend: [[0, NOTE(n - 12)]], at, length: len, volume: .1 });
    }
    voice({ bend: [[0, 500], [.5, 2200]], at: 1.4, length: .55, volume: .12, vibrato: 18, rate: 9 });
    for (let i = 0; i < 6; i++) noise({ at: 1.45 + i * .09 + Math.random() * .04, length: .04, volume: .2, tone: 2500 });
  },
  lost() {
    // The sad trombone: wah, wah, wah, waaaah.
    [[67, 0, .38], [66, .42, .38], [65, .84, .38], [64, 1.26, 1.3]].forEach(([n, at, len], i) =>
      voice({ type: 'sawtooth', bend: i < 3 ? [[0, NOTE(n) * 1.02], [len, NOTE(n) * .98]] : [[0, NOTE(n)], [len, NOTE(n) * .94]],
        at, length: len, volume: .14, filter: 900, vibrato: i === 3 ? 7 : 0, rate: 5 }));
  },
  draw() {
    // A shrug on a kazoo: meh, meh.
    for (const [at, hz] of [[0, 392], [.28, 349]]) voice({ type: 'sawtooth', bend: [[0, hz], [.24, hz * .96]], at, length: .24, volume: .1, filter: 1200, vibrato: 12, rate: 22 });
  },
};

// ---- Parties ----
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
let layer = null;
// Confetti goes in a popover so it can sit above an open dialog. Showing it
// again brings it back on top after a dialog opens.
export function raise() { if (layer?.isConnected) { layer.hidePopover?.(); layer.showPopover?.(); } }
export function party(how) {
  if (still()) return;
  layer?.remove();
  const c = layer = document.createElement('canvas');
  c.className = 'party';
  c.setAttribute('aria-hidden', 'true');
  if ('popover' in c) c.popover = 'manual';
  document.body.append(c);
  c.showPopover?.();
  const PX = 2, w = c.width = Math.ceil(innerWidth / PX), h = c.height = Math.ceil(innerHeight / PX);
  const x = c.getContext('2d');
  const css = getComputedStyle(document.documentElement);
  const hot = css.getPropertyValue('--hot').trim() || '#ff5b2e';
  const bits = [];
  if (how === 'won') {
    const colors = [hot, '#f3efe4', '#8fd16a', '#ffd23f', '#4ba3e3', '#151513'];
    // Two cannons, one at each lower corner.
    for (let i = 0; i < 220; i++) {
      const left = i % 2 === 0, a = (left ? -1 : -2.14) + (Math.random() - .5) * .7, v = 4 + Math.random() * 6;
      bits.push({ x: left ? 0 : w, y: h, vx: Math.cos(a) * v, vy: Math.sin(a) * v, s: 2 + (Math.random() * 3 | 0), c: colors[i % colors.length], spin: Math.random() * 6, delay: Math.random() * 20, g: .12 });
    }
  } else if (how === 'lost') {
    // A slow grey drizzle.
    for (let i = 0; i < 140; i++) bits.push({ x: Math.random() * w, y: -Math.random() * h, vx: -.3, vy: 2 + Math.random() * 2, s: 1, len: 4 + (Math.random() * 6 | 0), c: i % 3 ? '#7d7a71' : '#4ba3e3', spin: 0, delay: 0, g: 0 });
  } else {
    // A few pieces of confetti, without much enthusiasm.
    for (let i = 0; i < 24; i++) bits.push({ x: Math.random() * w, y: -Math.random() * 40, vx: 0, vy: .6, s: 2, c: '#96938b', spin: Math.random() * 6, delay: Math.random() * 60, g: .005 });
  }
  const end = performance.now() + (how === 'won' ? 4200 : how === 'lost' ? 3200 : 3000);
  function frame(now) {
    x.clearRect(0, 0, w, h);
    for (const b of bits) {
      if (b.delay > 0) { b.delay--; continue; }
      b.vy += b.g; b.vx *= .99; b.x += b.vx + (b.g ? Math.sin(now / 300 + b.spin) * .3 : 0); b.y += b.vy;
      if (b.g > .05 && b.vy > 2.5) b.vy = 2.5;
      x.fillStyle = b.c;
      if (b.len) x.fillRect(b.x | 0, b.y | 0, 1, b.len);
      else x.fillRect(b.x | 0, b.y | 0, b.s, Math.max(1, Math.round(b.s * Math.abs(Math.cos(now / 120 + b.spin)))));
    }
    if (now < end) requestAnimationFrame(frame);
    else c.remove();
  }
  requestAnimationFrame(frame);
}

// ---- Board flourishes ----
// `x` and `y` are in squares from the board's top left.
const BITS = ['#f3efe4', '#d6cfbd', '#a8a196'];
// A landing kicks up a little pixel dust.
export function dust(board, x, y) {
  if (still()) return;
  const box = document.createElement('div');
  box.className = 'dust';
  box.style.left = `${(x + .5) * 12.5}%`;
  box.style.top = `${(y + .86) * 12.5}%`;
  for (let i = 0; i < 9; i++) {
    const a = Math.PI * (1 + i / 8) + (Math.random() - .5) * .3, d = 14 + Math.random() * 16;
    box.insertAdjacentHTML('beforeend', `<i style="--x:${Math.cos(a) * d}px;--y:${Math.sin(a) * d * .55}px;background:${BITS[i % 3]}"></i>`);
  }
  board.append(box);
  setTimeout(() => box.remove(), 520);
}
// A piece that lands squashes and springs back.
export function squash(el) {
  if (still()) return;
  el.querySelector('.art')?.animate([
    { transform: 'scale(1)' }, { transform: 'scale(1.14, .84)' }, { transform: 'scale(.94, 1.08)' }, { transform: 'scale(1)' },
  ], { duration: 260, easing: 'ease-out' });
}
// A captured piece dissolves through the same Bayer masks as a theme change.
export function vanish(el) {
  if (still()) { el.remove(); return; }
  el.classList.add('vanish');
  setTimeout(() => el.remove(), 420);
}
// Dragging leaves a short trail of twinkles.
let lastTwinkle = 0;
export function twinkle(board, clientX, clientY) {
  const now = performance.now();
  if (still() || now - lastTwinkle < 40) return;
  lastTwinkle = now;
  const r = board.getBoundingClientRect(), i = document.createElement('i');
  i.className = 'twinkle';
  i.style.left = `${clientX - r.left + (Math.random() - .5) * 18}px`;
  i.style.top = `${clientY - r.top + (Math.random() - .5) * 18}px`;
  board.append(i);
  setTimeout(() => i.remove(), 600);
}
