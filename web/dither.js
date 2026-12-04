// The look of the site: pictures redrawn in a few tones with ordered
// dithering, like newspaper halftone, and the masks that dissolve captured
// pieces. None of it is needed to play.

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

// ---- Dateline ----
// Today's date in the masthead, as a paper would print it.
{
  const line = document.getElementById('dateline');
  if (line) line.textContent = new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' }) + ' · Free to play';
}
