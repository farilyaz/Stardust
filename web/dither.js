// The look of the site: a dithered sky behind everything, a light and a dark
// theme that dissolve into each other, and pictures redrawn in a few tones
// with ordered dithering. None of it is needed to play.

const root = document.documentElement;
const still = matchMedia('(prefers-reduced-motion: reduce)');
const BAYER = [
  0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26,
  12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30, 54, 22,
  3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25,
  15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21,
].map(v => (v + .5) / 64);

// ---- Theme ----
const stored = () => { try { return localStorage.getItem('stardust.ui'); } catch { return null; } };
const toggle = document.getElementById('uiToggle');
const sync = () => {
  const dark = root.dataset.ui !== 'light';
  toggle?.setAttribute('aria-checked', dark);
  document.querySelector('meta[name=theme-color]')?.setAttribute('content', dark ? '#0c0c0b' : '#e8e4d8');
};
// Masks that show 0 to 16 of the 16 pixels in a 4 by 4 Bayer tile.
const ORDER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const mask = k => `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns='http://www.w3.org/2000/svg' width='4' height='4' shape-rendering='crispEdges'>${
  ORDER.map((t, i) => t < k ? `<rect x='${i & 3}' y='${i >> 2}' width='1' height='1'/>` : '').join('')}</svg>`)}")`;
{
  const style = document.createElement('style');
  const frames = Array.from({ length: 17 }, (_, k) => `${(k / 16 * 100).toFixed(2)}% { mask-image: ${mask(k)}; }`).join('\n');
  style.textContent = `@keyframes dither-in {\n${frames}\n}
::view-transition-old(root) { animation: none; }
::view-transition-new(root) { animation: dither-in .42s linear both; mask-size: 8px 8px; mask-repeat: repeat; }`;
  document.head.append(style);
}
function setTheme(ui) {
  const apply = () => { root.dataset.ui = ui; sync(); sky.recolor(); };
  try { localStorage.setItem('stardust.ui', ui); } catch { /* storage is optional */ }
  if (document.startViewTransition && !still.matches) document.startViewTransition(apply);
  else apply();
}
toggle?.addEventListener('click', () => setTheme(root.dataset.ui === 'light' ? 'dark' : 'light'));
// Follow the system until a choice is made here.
matchMedia('(prefers-color-scheme: light)').addEventListener('change', e => {
  if (!stored()) { root.dataset.ui = e.matches ? 'light' : 'dark'; sync(); sky.recolor(); }
});

// ---- Sky ----
// A slow nebula and twinkling stars, drawn in two colours through an 8 by 8
// Bayer matrix at a few screen pixels to each of its pixels.
const sky = (() => {
  const canvas = document.getElementById('sky');
  const gl = canvas?.getContext('webgl', { antialias: false, alpha: false, preserveDrawingBuffer: false });
  if (!gl) return { recolor() {} };
  const PX = 3;
  const vs = 'attribute vec2 p; void main() { gl_Position = vec4(p, 0., 1.); }';
  const fs = `precision mediump float;
uniform vec2 res; uniform float t; uniform vec2 mouse; uniform vec3 bg; uniform vec3 fg; uniform float bayer[64];
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { float v = 0., a = .5; for (int i = 0; i < 5; i++) { v += a * noise(p); p = p * 2.03 + 7.1; a *= .5; } return v; }
float threshold(vec2 c) {
  int i = int(mod(c.x, 8.)) + int(mod(c.y, 8.)) * 8; float v = 0.;
  for (int k = 0; k < 64; k++) if (k == i) v = bayer[k];
  return v;
}
void main() {
  vec2 c = gl_FragCoord.xy, uv = (c - .5 * res) / res.y;
  // A loose spiral: the field turns more slowly the further out it is.
  float r = length(uv), a = atan(uv.y, uv.x) + t * .02 + 1.6 / (r + .6);
  vec2 q = vec2(cos(a), sin(a)) * r;
  float n = fbm(q * 2.4 + vec2(t * .015, -t * .01));
  float band = smoothstep(.95, .1, abs(r - .55 - .12 * sin(a * 2. + t * .05)));
  float v = n * (.25 + .75 * band) * smoothstep(1.5, .15, r) * 1.1;
  v += .22 * smoothstep(.35, 0., length(uv - mouse));
  // Stars, each on its own cell and blinking at its own pace.
  vec2 cell = floor(c / 2.); float h = hash(cell);
  if (h > .9965) v += .6 + .4 * sin(t * (1. + 3. * hash(cell + 3.)) + h * 40.);
  // Now and then a shooting star, a different one every few seconds.
  float slot = floor(t / 5.), ph = fract(t / 5.) * 5.;
  if (ph < 1.1 && hash(vec2(slot, 9.)) > .3) {
    float aspect = res.x / res.y;
    vec2 from = vec2((hash(vec2(slot, 1.)) - .2) * aspect * .6, .25 + hash(vec2(slot, 2.)) * .3);
    vec2 dir = normalize(vec2(-1., -.35 - hash(vec2(slot, 3.)) * .4));
    vec2 d = uv - (from + dir * ph * 1.1);
    float behind = dot(d, -dir), across = abs(d.x * dir.y - d.y * dir.x);
    if (behind > 0. && behind < .3) v += (1. - behind / .3) * step(across, .004) * (1. - ph / 1.1) * 1.6;
  }
  float on = step(threshold(c), clamp(v, 0., 1.));
  gl_FragColor = vec4(mix(bg, fg, on), 1.);
}`;
  const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return { recolor() {} };
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const at = gl.getAttribLocation(prog, 'p');
  gl.enableVertexAttribArray(at);
  gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
  const u = name => gl.getUniformLocation(prog, name);
  gl.uniform1fv(u('bayer'), BAYER);
  const mouse = { x: .35, y: .2, tx: .35, ty: .2 };
  const rgb = name => {
    const v = getComputedStyle(root).getPropertyValue(name).trim();
    const m = v.match(/^#(..)(..)(..)$/);
    return m ? m.slice(1).map(h => parseInt(h, 16) / 255) : [0, 0, 0];
  };
  const resize = () => {
    canvas.width = Math.ceil(innerWidth / PX);
    canvas.height = Math.ceil(innerHeight / PX);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(u('res'), canvas.width, canvas.height);
  };
  addEventListener('resize', () => { resize(); paint(performance.now()); });
  addEventListener('pointermove', e => {
    mouse.tx = (e.clientX - innerWidth / 2) / innerHeight;
    mouse.ty = (innerHeight / 2 - e.clientY) / innerHeight;
  }, { passive: true });
  const t0 = performance.now();
  let last = 0, running = false;
  function paint(now) {
    mouse.x += (mouse.tx - mouse.x) * .05;
    mouse.y += (mouse.ty - mouse.y) * .05;
    gl.uniform1f(u('t'), (now - t0) / 1000 + 40);
    gl.uniform2f(u('mouse'), mouse.x, mouse.y);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  // One loop at most, at about 30 frames a second, and none while hidden.
  function loop(now) {
    if (still.matches) { running = false; return; }
    requestAnimationFrame(loop);
    if (document.hidden || now - last < 33) return;
    last = now;
    paint(now);
  }
  const start = () => { if (!running && !still.matches) { running = true; requestAnimationFrame(loop); } };
  // A new theme is painted at once, even in a background tab.
  const recolor = () => {
    gl.uniform3fv(u('bg'), rgb('--sky'));
    gl.uniform3fv(u('fg'), rgb('--sky-ink'));
    paint(performance.now());
  };
  resize(); recolor(); start();
  still.addEventListener('change', start);
  return { recolor };
})();
sync();

// ---- Pictures ----
// Pictures are redrawn in four greys, with any soft edge dithered to fully on
// or fully off, at `data-dither` pixels across. Players' pictures are left as
// they are.
const done = new Map(), ready = new Map();
function dither(src, width) {
  const key = src + '@' + width;
  if (!done.has(key)) done.set(key, new Promise(resolve => {
    const img = new Image();
    img.onload = () => {
      const w = Math.min(width || img.width, img.width), h = Math.round(img.height * w / img.width);
      const c = Object.assign(document.createElement('canvas'), { width: w, height: h });
      const x = c.getContext('2d', { willReadFrequently: true });
      x.drawImage(img, 0, 0, w, h);
      const d = x.getImageData(0, 0, w, h), p = d.data;
      for (let i = 0; i < w * h; i++) {
        const t = BAYER[(i % w & 7) + ((Math.floor(i / w) & 7) << 3)];
        const lum = (p[i * 4] * .299 + p[i * 4 + 1] * .587 + p[i * 4 + 2] * .114) / 255;
        const level = Math.min(3, Math.floor(lum * 3 + t));
        const g = [14, 92, 178, 244][level];
        p[i * 4] = p[i * 4 + 1] = p[i * 4 + 2] = g;
        p[i * 4 + 3] = p[i * 4 + 3] / 255 > t ? 255 : 0;
      }
      x.putImageData(d, 0, 0);
      ready.set(key, c.toDataURL());
      resolve(ready.get(key));
    };
    img.onerror = () => resolve(src);
    img.src = src;
  }));
  return done.get(key);
}
async function redraw(img) {
  const src = img.dataset.src || img.getAttribute('src');
  const width = +img.dataset.dither;
  if (!width || img.dataset.src) return;
  img.dataset.src = src;
  img.classList.add('dithered');
  img.src = ready.get(src + '@' + width) ?? await dither(src, width);
}
const scan = node => {
  if (node.nodeType !== 1) return;
  if (node.tagName === 'IMG') redraw(node);
  else node.querySelectorAll?.('img').forEach(redraw);
};
scan(document.body);
new MutationObserver(list => list.forEach(m => m.addedNodes.forEach(scan))).observe(document.body, { childList: true, subtree: true });

// ---- Lettering ----
// Words marked `data-scramble` shuffle through block glyphs on hover.
const GLYPHS = '░▒▓█▚▞▖▗▘▝';
document.querySelectorAll('[data-scramble]').forEach(el => {
  const word = el.textContent;
  let busy = false;
  el.addEventListener('pointerenter', () => {
    if (busy || still.matches) return;
    busy = true;
    let step = 0;
    const id = setInterval(() => {
      step++;
      el.textContent = [...word].map((ch, i) => i < step / 2 ? ch : GLYPHS[Math.random() * GLYPHS.length | 0]).join('');
      if (step / 2 >= word.length) { clearInterval(id); el.textContent = word; busy = false; }
    }, 28);
  });
});
