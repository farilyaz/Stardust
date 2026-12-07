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
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map(v => (v + .5) / 16);
let layer = null;
// The effect goes in a popover so it can sit above an open dialog. Showing it
// again brings it back on top after a dialog opens.
export function raise() { if (layer?.isConnected) { layer.hidePopover?.(); layer.showPopover?.(); } }
// A ring of ordered dither spreads out from `from` (an element, usually the
// board) and fades: bright for a win, grey for a loss, faint for a draw.
export function party(how, from = document.querySelector('.board:not([hidden])')) {
  if (still()) return;
  layer?.remove();
  const c = layer = document.createElement('canvas');
  c.className = 'party';
  c.setAttribute('aria-hidden', 'true');
  if ('popover' in c) c.popover = 'manual';
  document.body.append(c);
  c.showPopover?.();
  const PX = 4, w = c.width = Math.ceil(innerWidth / PX), h = c.height = Math.ceil(innerHeight / PX);
  const x = c.getContext('2d'), img = x.createImageData(w, h), px = img.data;
  const box = from?.getBoundingClientRect() ?? { left: 0, top: 0, width: innerWidth, height: innerHeight };
  const cx = (box.left + box.width / 2) / PX, cy = (box.top + box.height / 2) / PX;
  const [r, g, b, peak] = { won: [243, 239, 228, .9], lost: [125, 122, 113, .7], draw: [125, 122, 113, .4] }[how] ?? [125, 122, 113, .4];
  const far = Math.hypot(Math.max(cx, w - cx), Math.max(cy, h - cy)), band = 14;
  const length = how === 'won' ? 1400 : 1800, start = performance.now();
  // Distances are fixed, so work them out once.
  const dist = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) dist[j * w + i] = Math.hypot(i - cx, j - cy);
  function frame(now) {
    const t = Math.min(1, (now - start) / length), e = 1 - (1 - t) ** 3;
    const front = e * (far + band), fade = peak * (1 - t);
    for (let k = 0; k < w * h; k++) {
      const behind = front - dist[k];
      // Strongest at the ring's front edge, thinning out behind it.
      const v = behind < 0 || behind > band * 3 ? 0 : fade * (1 - behind / (band * 3));
      const on = v > BAYER[(k % w & 3) + ((k / w & 3) << 2)];
      const o = k * 4;
      px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = on ? 255 : 0;
    }
    x.putImageData(img, 0, 0);
    if (t < 1) requestAnimationFrame(frame);
    else c.remove();
  }
  requestAnimationFrame(frame);
}

// ---- Board ----
// A captured piece dissolves through the same Bayer masks as a theme change.
export function vanish(el) {
  if (still()) { el.remove(); return; }
  el.classList.add('vanish');
  setTimeout(() => el.remove(), 420);
}
