// The look of the site: pictures redrawn in a few tones with ordered
// dithering, and the masks that dissolve captured pieces. None of it is
// needed to play.

const still = matchMedia('(prefers-reduced-motion: reduce)');
const BAYER = [
  0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26,
  12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30, 54, 22,
  3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25,
  15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21,
].map(v => (v + .5) / 64);

// ---- Masks ----
// Masks that show 0 to 16 of the 16 pixels in a 4 by 4 Bayer tile.
const ORDER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const mask = k => `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns='http://www.w3.org/2000/svg' width='4' height='4' shape-rendering='crispEdges'>${
  ORDER.map((t, i) => t < k ? `<rect x='${i & 3}' y='${i >> 2}' width='1' height='1'/>` : '').join('')}</svg>`)}")`;
{
  const style = document.createElement('style');
  const frames = Array.from({ length: 17 }, (_, k) => `${(k / 16 * 100).toFixed(2)}% { mask-image: ${mask(k)}; }`).join('\n');
  style.textContent = `@keyframes dither-in {\n${frames}\n}`;
  document.head.append(style);
}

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
  if ('swirl' in img.dataset) swirl(img);
}

// ---- Swirl ----
// The logo turns like a galaxy: the whole of it slowly, and its middle
// further than its rim, by an amount that ebbs and flows so the arms wind
// up and loosen again. Each frame samples the dithered picture pixel by
// pixel, so it stays crisp.
function swirl(img) {
  if (still.matches) return;
  const src = new Image();
  src.onload = () => {
    const w = src.width, h = src.height;
    const from = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d', { willReadFrequently: true });
    from.drawImage(src, 0, 0);
    const pixels = new Uint32Array(from.getImageData(0, 0, w, h).data.buffer);
    const canvas = Object.assign(document.createElement('canvas'), { width: w, height: h, className: img.className + ' swirl' });
    canvas.setAttribute('aria-hidden', 'true');
    const x = canvas.getContext('2d'), frame = x.createImageData(w, h), out = new Uint32Array(frame.data.buffer);
    img.replaceWith(canvas);
    const cx = (w - 1) / 2, cy = (h - 1) / 2, rim = Math.min(cx, cy);
    let last = 0;
    const draw = now => {
      requestAnimationFrame(draw);
      // About 20 frames a second is enough for pixels, and none while hidden.
      if (document.hidden || now - last < 50) return;
      last = now;
      const t = now / 1000, turn = t * .35, twist = 1.1 + .9 * Math.sin(t * .5);
      for (let py = 0; py < h; py++) for (let px = 0; px < w; px++) {
        const dx = px - cx, dy = py - cy, r = Math.hypot(dx, dy) / rim;
        if (r > 1.02) { out[py * w + px] = 0; continue; }
        const a = Math.atan2(dy, dx) - turn - twist * (1 - r) ** 2;
        const sx = Math.round(cx + Math.cos(a) * r * rim), sy = Math.round(cy + Math.sin(a) * r * rim);
        out[py * w + px] = sx >= 0 && sx < w && sy >= 0 && sy < h ? pixels[sy * w + sx] : 0;
      }
      x.putImageData(frame, 0, 0);
    };
    requestAnimationFrame(draw);
  };
  src.src = img.src;
}
const scan = node => {
  if (node.nodeType !== 1) return;
  if (node.tagName === 'IMG') redraw(node);
  else node.querySelectorAll?.('img').forEach(redraw);
};
scan(document.body);
new MutationObserver(list => list.forEach(m => m.addedNodes.forEach(scan))).observe(document.body, { childList: true, subtree: true });
