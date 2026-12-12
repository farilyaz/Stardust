// The battle board: a chess board seen from the fixed, tilted view of the
// 1988 Macintosh battle game, drawn in one bit. Nothing moves on it yet; it
// is the stage for black and white 2D animations.
//
// Geometry was measured from a recording of the original game (542 x 360
// video of a 512 x 342 screen). Rows there follow a true perspective: the
// half-width of the board at a row edge is 1 / (INV0 - row * STEP) video
// pixels, and screen height grows in step with that half-width. Everything
// below works in stage units: the Mac screen at 2x (1024 wide), with a
// little room under the board's near edge (720 high).

const STAGE_W = 1024, STAGE_H = 720;
const INV0 = 1 / 197, STEP = 0.0001534; // 1 / half-width at the far edge, and its step per row
const SLOPE = 0.241;                     // video px of height per px of half-width
const TOP = 102, MID = 271;               // far edge y and centre x, video px
const SX = (512 / 542) * 2, SY = (342 / 360) * 2; // video px -> stage units

// Board point (u across files a..h = 0..8, v from the far edge = 0..8) to stage units.
function project(u, v) {
  const hw = 1 / (INV0 - v * STEP);
  return { x: 512 + (u - 4) / 4 * hw * SX, y: (TOP + (hw - 197) / SLOPE) * SY, scale: hw / 197 };
}
// Stage point back to the board, for drawing pixel by pixel.
function unproject(x, y) {
  const hw = 197 + (y / SY - TOP) * SLOPE;
  if (hw <= 0) return null;
  return { u: 4 + (x - 512) / SX * 4 / hw, v: (INV0 - 1 / hw) / STEP };
}
// A square by name: its four corners, the point its piece stands on, and how
// large a piece drawn for the far row should be there.
function square(name) {
  const f = name.charCodeAt(0) - 97, row = 8 - Number(name[1]);
  return {
    corners: [project(f, row), project(f + 1, row), project(f + 1, row + 1), project(f, row + 1)],
    foot: project(f + .5, row + .5),
  };
}
window.BattleBoard = { width: STAGE_W, height: STAGE_H, project, unproject, square };

// Dark squares: black with short white diagonal flecks, fixed to the screen
// the way the Mac drew its patterns. 1 = black.
const FLECK = [
  '11110111',
  '11101111',
  '11111111',
  '10111111',
  '01111110',
  '11111101',
  '11111111',
  '11011111',
];

const board = document.getElementById('board');
const sky = document.getElementById('sky');
const still = matchMedia('(prefers-reduced-motion: reduce)');

function drawBoard() {
  const dpr = window.devicePixelRatio || 1;
  const css = Math.min(innerWidth * .9, innerHeight * .9 * STAGE_W / STAGE_H);
  board.style.width = css + 'px';
  board.style.height = css * STAGE_H / STAGE_W + 'px';
  const W = Math.round(css * dpr), H = Math.round(css * STAGE_H / STAGE_W * dpr);
  board.width = W; board.height = H;
  const k = STAGE_W / W;                      // stage units per backing pixel
  const cell = Math.max(1, Math.round(2 / k / 2)); // one Mac pixel, in backing pixels
  const x = board.getContext('2d');
  const img = x.createImageData(W, H), p = img.data;
  const rim = 0.07, rimIn = 0.035; // a thin white rim just outside the board, in squares
  const near = project(0, 8).y / k, face = 16 / k; // the board's front face under the near edge
  for (let py = 0; py < H; py++) {
    for (let px = 0; px < W; px++) {
      const b = unproject((px + .5) * k, (py + .5) * k);
      let on = -1; // -1 = clear, 0 = black, 1 = white
      if (b) {
        const { u, v } = b;
        const fx = Math.floor(px / cell) & 7, fy = Math.floor(py / cell) & 7;
        if (u >= 0 && u < 8 && v >= 0 && v < 8) {
          const dark = (Math.floor(u) + Math.floor(v)) % 2 === 1;
          on = dark ? (FLECK[fy][fx] === '0' ? 1 : 0) : 1;
        } else if (u > -rim && u < 8 + rim && v > -rim && v < 8 + rim &&
                   !(u > -rimIn && u < 8 + rimIn && v > -rimIn && v < 8 + rimIn)) {
          on = 1;
        } else if (py > near && py < near + face && u >= -rim && u <= 8 + rim) {
          // Front face: a 50% checker, darker toward the floor.
          const t = (py - near) / face;
          on = ((fx + fy) & 1) === 0 && ((fx * 3 + fy * 5) & 7) >= t * 8 ? 1 : 0;
        } else if (u > -.6 && u < 8.6 && v > -.5 && v < 8.9) {
          on = 0; // a black margin, so the board sits in its own shadow
        }
      }
      const i = (py * W + px) * 4, c = on > 0 ? 255 : 0;
      p[i] = p[i + 1] = p[i + 2] = c; p[i + 3] = on < 0 ? 0 : 255;
    }
  }
  x.putImageData(img, 0, 0);
}

// ---- Atmosphere ----
// A dithered pool of light around the board and a slow drift of specks,
// all in the same one bit as the board.
const BAYER = [
  0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26,
  12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30, 54, 22,
  3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25,
  15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21,
].map(v => (v + .5) / 64);
let glow = null, specks = [];

function drawGlow() {
  const dpr = window.devicePixelRatio || 1;
  sky.width = Math.round(innerWidth * dpr); sky.height = Math.round(innerHeight * dpr);
  const cell = Math.max(2, Math.round(3 * dpr));
  const gw = Math.ceil(sky.width / cell), gh = Math.ceil(sky.height / cell);
  const g = Object.assign(document.createElement('canvas'), { width: gw, height: gh });
  const gx = g.getContext('2d'), d = gx.createImageData(gw, gh), q = d.data;
  const cx = gw / 2, cy = gh * .52, rx = gw * .8, ry = gh * .85;
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const r = Math.hypot((x - cx) / rx, (y - cy) / ry);
    const beam = Math.max(0, 1 - Math.abs(x - cx) / (gw * (.12 + .3 * y / gh))) * (1 - y / gh) * .5; // light falling from above
    const level = Math.max(0, .2 * Math.max(0, 1 - r) ** 1.8) + beam * .26;
    const on = level > BAYER[(y & 7) * 8 + (x & 7)];
    const i = (y * gw + x) * 4;
    q[i] = q[i + 1] = q[i + 2] = on ? 255 : 0; q[i + 3] = 255;
  }
  gx.putImageData(d, 0, 0);
  glow = { canvas: g, cell };
  specks = Array.from({ length: Math.round(gw * gh / 900) }, () => ({
    x: Math.random() * gw, y: Math.random() * gh, vy: -(.02 + Math.random() * .06),
    vx: (Math.random() - .5) * .02, phase: Math.random() * 6.28,
  }));
}

function drawSky(t) {
  const x = sky.getContext('2d');
  x.imageSmoothingEnabled = false;
  x.drawImage(glow.canvas, 0, 0, glow.canvas.width * glow.cell, glow.canvas.height * glow.cell);
  x.fillStyle = '#fff';
  const gh = glow.canvas.height, gw = glow.canvas.width;
  for (const s of specks) {
    if (!still.matches) {
      s.y += s.vy; s.x += s.vx;
      if (s.y < 0) { s.y = gh; s.x = Math.random() * gw; }
    }
    if (Math.sin(t / 900 + s.phase) > -.2) x.fillRect(Math.floor(s.x) * glow.cell, Math.floor(s.y) * glow.cell, glow.cell, glow.cell);
  }
}

let last = 0;
function tick(t) {
  if (t - last > 1000 / 12) { drawSky(t); last = t; } // a low frame rate, like the old machine
  requestAnimationFrame(tick);
}

function layout() { drawBoard(); drawGlow(); drawSky(performance.now()); }
let pending = 0;
addEventListener('resize', () => { clearTimeout(pending); pending = setTimeout(layout, 120); });
layout();
requestAnimationFrame(tick);
