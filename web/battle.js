// The battle board: a chess board seen from the fixed, tilted view of the
// 1988 Macintosh battle game, redrawn as ink line art on paper for black and
// white 2D animation. Nothing moves on it yet; it is the stage.
//
// Geometry was measured from a recording of the original game (542 x 360
// video of a 512 x 342 screen). Rows there follow a true perspective: the
// half-width of the board at a row edge is 1 / (INV0 - row * STEP) video
// pixels, and screen height grows in step with that half-width. Positions
// are in stage units: the Mac screen at 2x (1024 wide), with a little room
// under the board's near edge (720 high). The stage is scaled to fit the
// window and the room around it is drawn out to the window's edges.

const STAGE_W = 1024, STAGE_H = 720;
const INV0 = 1 / 197, STEP = 0.0001534; // 1 / half-width at the far edge, and its step per row
const SLOPE = 0.241;                     // video px of height per px of half-width
const TOP = 102;                          // far edge y, video px
const SX = (512 / 542) * 2, SY = (342 / 360) * 2; // video px -> stage units

// Board point (u across files a..h = 0..8, v from the far edge = 0..8) to
// stage units. Straight lines on the board stay straight on screen.
function project(u, v) {
  const hw = 1 / (INV0 - v * STEP);
  return { x: 512 + (u - 4) / 4 * hw * SX, y: (TOP + (hw - 197) / SLOPE) * SY, scale: hw / 197 };
}
function unproject(x, y) {
  const hw = 197 + (y / SY - TOP) * SLOPE;
  if (hw <= 0) return null;
  return { u: 4 + (x - 512) / SX * 4 / hw, v: (INV0 - 1 / hw) / STEP };
}
// A square by name: its four corners and the point its piece stands on.
// `scale` is how much bigger things look there than on the far edge.
function square(name) {
  const f = name.charCodeAt(0) - 97, row = 8 - Number(name[1]);
  return {
    corners: [project(f, row), project(f + 1, row), project(f + 1, row + 1), project(f, row + 1)],
    foot: project(f + .5, row + .5),
  };
}
// `view` maps stage units to CSS pixels: x * scale + left, y * scale + top.
const view = { scale: 1, left: 0, top: 0 };
window.BattleBoard = { width: STAGE_W, height: STAGE_H, project, unproject, square, view };

const PAPER = '#f2eee3', INK = '#171513';
const canvas = document.getElementById('board');

// ---- Pieces ----
// Each drawing is placed by its feet: (ax, ay) is the point between the
// feet in the drawing's own pixels, and `scale` turns drawing pixels into
// stage units. Like the original game, a piece is the same size on every row.
const SPRITES = {
  black_pawn: { src: '/pieces/black_pawn.png', ax: 195, ay: 810, scale: .14 },
};
// Stand-ins for pieces not drawn yet: cut-outs from the original game, kept
// on this machine only (pieces/ref is not in git), so the page simply skips
// them anywhere else. Each is a 512 x 512 cell with the feet at (256, 496),
// at 4x the recording's pixels.
const REF = .472; // stage units per cut-out pixel
for (const p of ['pawn', 'knight', 'bishop', 'rook_tower', 'queen', 'king']) {
  SPRITES['white_' + p] = { src: `/pieces/ref/white_${p}_back.png`, ax: 256, ay: 496, scale: REF };
  SPRITES['ref_black_' + p] = { src: `/pieces/ref/black_${p}_front.png`, ax: 256, ay: 496, scale: REF };
}
const BACK = ['rook_tower', 'knight', 'bishop', 'queen', 'king', 'bishop', 'knight', 'rook_tower'];
const SETUP = [...'abcdefgh'].flatMap((f, i) => [
  { sq: f + '8', sprite: 'ref_black_' + BACK[i] },
  { sq: f + '7', sprite: 'black_pawn' },          // your own drawing
  { sq: f + '2', sprite: 'white_pawn' },
  { sq: f + '1', sprite: 'white_' + BACK[i] },
]);
for (const s of Object.values(SPRITES)) {
  s.img = new Image();
  s.img.onload = () => { clearTimeout(pending); pending = setTimeout(draw, 30); };
  s.img.src = s.src;
}

function drawPieces(x) {
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
  // Back rows first, so nearer pieces overlap the ones behind them.
  const placed = SETUP.map(p => ({ ...p, at: square(p.sq).foot })).sort((a, b) => a.at.y - b.at.y);
  for (const p of placed) {
    const s = SPRITES[p.sprite];
    if (!s.img.complete || !s.img.naturalWidth) continue;
    const { x: fx, y: fy } = p.at;
    // A soft ink shadow on the square, flattened to the board's tilt.
    x.save(); x.fillStyle = 'rgba(23,21,19,.18)';
    x.beginPath(); x.ellipse(fx, fy + 2, 24, 7, 0, 0, 6.283); x.fill(); x.restore();
    const w = s.img.naturalWidth * s.scale, h = s.img.naturalHeight * s.scale;
    x.drawImage(s.img, fx - s.ax * s.scale, fy - s.ay * s.scale + 4, w, h);
  }
}

// Seeded randomness, so the hand-drawn wobble is the same on every redraw.
let seed = 1;
const rand = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
const jit = a => (rand() - .5) * 2 * a;

// An ink line: a few segments with a slight wobble, like a pen stroke.
function ink(x, pts, width, wobble = .5) {
  x.lineWidth = width;
  x.beginPath();
  for (let i = 0; i < pts.length - 1; i++) {
    const [a, b] = [pts[i], pts[i + 1]];
    const n = Math.max(1, Math.round(Math.hypot(b.x - a.x, b.y - a.y) / 40));
    if (i === 0) x.moveTo(a.x + jit(wobble * .5), a.y + jit(wobble * .5));
    for (let k = 1; k <= n; k++) {
      const t = k / n, end = i === pts.length - 2 && k === n;
      x.lineTo(a.x + (b.x - a.x) * t + (end ? 0 : jit(wobble)), a.y + (b.y - a.y) * t + (end ? 0 : jit(wobble)));
    }
  }
  x.stroke();
}
// A line between two board points.
const boardLine = (x, u1, v1, u2, v2, w, wob) => ink(x, [project(u1, v1), project(u2, v2)], w, wob);
const quad = (x, u0, v0, u1, v1) => {
  const p = [project(u0, v0), project(u1, v0), project(u1, v1), project(u0, v1)];
  x.beginPath(); x.moveTo(p[0].x, p[0].y); for (const q of p.slice(1)) x.lineTo(q.x, q.y); x.closePath();
};

function draw() {
  const dpr = window.devicePixelRatio || 1, W = innerWidth, H = innerHeight;
  canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  const s = Math.min(W / STAGE_W, H / STAGE_H);
  Object.assign(view, { scale: s, left: (W - STAGE_W * s) / 2, top: (H - STAGE_H * s) / 2 });
  const x = canvas.getContext('2d');
  x.setTransform(dpr * s, 0, 0, dpr * s, dpr * view.left, dpr * view.top);
  x.lineCap = x.lineJoin = 'round';
  x.strokeStyle = INK; x.fillStyle = INK;
  seed = 7;

  // The window's edges in stage units.
  const L = -view.left / s, R = (W - view.left) / s, T = -view.top / s, B = (H - view.top) / s;
  x.fillStyle = PAPER; x.fillRect(L, T, R - L, B - T); x.fillStyle = INK;

  // ---- Back wall: ruled lines, tighter toward the floor ----
  const backV = -.75, wallFoot = project(0, backV).y;
  for (let y = wallFoot - 10, gap = 5.5; y > T; y -= gap, gap *= 1.07) ink(x, [{ x: L, y }, { x: R, y }], 1.3, .35);
  ink(x, [{ x: L, y: wallFoot - 4 }, { x: R, y: wallFoot - 4 }], 3.2, .3);   // skirting
  ink(x, [{ x: L, y: wallFoot }, { x: R, y: wallFoot }], 1.6, .3);

  // ---- Stone floor around the board: brick courses in perspective ----
  const far = unproject(0, B), uSpan = far ? Math.max(4 - far.u, far.u - 4) + 1 : 12;
  const uMin = 4 - Math.min(uSpan, 40), uMax = 4 + Math.min(uSpan, 40), vMax = far ? far.v + .2 : 10;
  const rows = []; for (let v = backV; v < vMax; v += .34) rows.push(v);
  rows.forEach((v0, r) => {
    const v1 = v0 + .34, off = r % 2 ? .25 : 0;
    for (let u0 = Math.floor(uMin) - off; u0 < uMax; u0 += .5) {
      const u1 = u0 + .5, mu = (u0 + u1) / 2, mv = (v0 + v1) / 2;
      if (mu > -.15 && mu < 8.15 && mv > -.15 && mv < 8.15) continue; // under the board
      if (((Math.floor(u0 * 2) + r) & 3) === 1) {                       // every few bricks: stippled
        const n = 40;
        for (let i = 0; i < n; i++) {
          const p = project(u0 + .06 + rand() * .38, v0 + .05 + rand() * .24);
          x.beginPath(); x.arc(p.x, p.y, .85 * p.scale, 0, 6.283); x.fill();
        }
      }
      boardLine(x, u0, v0, u0, v1, 1.1, .4);
    }
    boardLine(x, uMin - 1, v0, uMax + 1, v0, 1.2, .4);
  });

  // ---- The board ----
  // A raised lip, so the board sits on the floor rather than in it.
  x.fillStyle = PAPER; quad(x, -.16, -.16, 8.16, 8.16); x.fill(); x.fillStyle = INK;
  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) {
    if ((r + f) % 2 === 0) continue;
    // Dark square: dense diagonal hatching drawn on the board itself.
    x.save(); quad(x, f, r, f + 1, r + 1); x.clip();
    for (let k = -1.2; k < 1.2; k += .12) {
      const a = project(f + k, r - .1), b = project(f + k + 1.2, r + 1.1);
      ink(x, [a, b], 3.6 * (a.scale + b.scale) / 2, .35);
    }
    x.restore();
  }
  // Square edges: thin, so the hatching reads as the drawing, not a grid.
  for (let i = 1; i < 8; i++) { boardLine(x, 0, i, 8, i, .9, .35); boardLine(x, i, 0, i, 8, .9, .35); }
  // Outline and lip.
  x.lineWidth = 3.2; const o = [project(0, 0), project(8, 0), project(8, 8), project(0, 8), project(0, 0)];
  ink(x, o, 3.4, .4);
  ink(x, [project(-.16, -.16), project(8.16, -.16), project(8.16, 8.16), project(-.16, 8.16), project(-.16, -.16)], 1.6, .4);
  // The lip's front edge, a little shadow under it.
  const fl = project(-.16, 8.16), fr = project(8.16, 8.16);
  ink(x, [{ x: fl.x, y: fl.y + 7 }, { x: fr.x, y: fr.y + 7 }], 2.2, .4);

  drawPieces(x);

  // ---- Light: a soft falloff toward the window's corners ----
  x.setTransform(dpr, 0, 0, dpr, 0, 0);
  const g = x.createRadialGradient(W / 2, H * .5, Math.min(W, H) * .35, W / 2, H * .5, Math.hypot(W, H) * .62);
  g.addColorStop(0, 'rgba(23,21,19,0)'); g.addColorStop(1, 'rgba(23,21,19,.32)');
  x.fillStyle = g; x.fillRect(0, 0, W, H);
}

let pending = 0;
addEventListener('resize', () => { clearTimeout(pending); pending = setTimeout(draw, 100); });
draw();
