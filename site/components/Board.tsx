'use client';
// A chess board: tap a piece and then a square, or drag it there. Pieces keep
// their identity from one position to the next, so a move slides the piece
// that made it instead of redrawing the board.
import { useEffect, useMemo, useRef, useState } from 'react';
import { parseFen, squareIndex, squareName } from '@/lib/engine';
import { pieceShape } from '@/lib/pieces';

type Piece = { id: number; code: string; sq: number };
type Props = {
  fen: string;
  orientation?: 'w' | 'b';
  lastMove?: string | null;
  check?: boolean;
  /** The moves you may play, in UCI. Leave out to make the board look-only. */
  legal?: string[];
  onMove?: (uci: string) => void;
  coords?: boolean;
};

export function PieceArt({ code }: { code: string }) {
  return <svg viewBox="0 0 45 45" className={`art ${code[0] === 'w' ? 'white' : 'black'}`} aria-hidden="true"
    dangerouslySetInnerHTML={{ __html: pieceShape(code) }} />;
}

// Match the new position's pieces to the old ones: those that stayed keep their id,
// the one that moved keeps its id at its new square, and anything else is new.
function follow(old: Piece[], fen: string, lastMove: string | null | undefined, ids: { n: number }) {
  const want = parseFen(fen), left = [...old], out: Piece[] = [];
  const open: [number, string][] = [];
  for (const [sq, code] of want) {
    const k = left.findIndex(p => p.sq === sq && p.code === code);
    if (k >= 0) out.push(left.splice(k, 1)[0]); else open.push([sq, code]);
  }
  const from = lastMove ? squareIndex(lastMove) : -1;
  const dist = (a: number, b: number) => Math.hypot(a % 8 - b % 8, (a >> 3) - (b >> 3));
  for (const [sq, code] of open) {
    let k = left.findIndex(p => p.sq === from && p.code === code);
    if (k < 0) {
      let best = Infinity;
      left.forEach((p, j) => { if (p.code === code && dist(p.sq, sq) < best) { best = dist(p.sq, sq); k = j; } });
    }
    out.push(k >= 0 ? { ...left.splice(k, 1)[0], sq } : { id: ids.n++, code, sq });
  }
  return out;
}

export default function Board({ fen, orientation = 'w', lastMove, check, legal, onMove, coords = true }: Props) {
  const ids = useRef({ n: 0 });
  const [pieces, setPieces] = useState<Piece[]>(() => follow([], fen, null, ids.current));
  const [selected, setSelected] = useState<number | null>(null);
  const [drag, setDrag] = useState<{ sq: number; x: number; y: number } | null>(null);
  const [promo, setPromo] = useState<{ from: number; to: number } | null>(null);
  const el = useRef<HTMLDivElement>(null);

  useEffect(() => { setPieces(p => follow(p, fen, lastMove, ids.current)); setSelected(null); setPromo(null); }, [fen, lastMove]);

  const flip = orientation === 'b';
  const place = (sq: number) => flip ? [7 - sq % 8, sq >> 3] : [sq % 8, 7 - (sq >> 3)];
  const at = useMemo(() => new Map(pieces.map(p => [p.sq, p])), [pieces]);
  const mover = fen.split(' ')[1];
  const targets = useMemo(() => new Set((legal ?? []).filter(m => selected !== null && squareIndex(m) === selected).map(m => squareIndex(m.slice(2)))), [legal, selected]);
  const lastSquares = lastMove ? [squareIndex(lastMove), squareIndex(lastMove.slice(2))] : [];
  const kingInCheck = check ? pieces.find(p => p.code === mover + 'k')?.sq : undefined;

  const squareAt = (x: number, y: number) => {
    const r = el.current!.getBoundingClientRect();
    const fx = Math.floor((x - r.left) / r.width * 8), fy = Math.floor((y - r.top) / r.height * 8);
    if (fx < 0 || fy < 0 || fx > 7 || fy > 7) return null;
    return flip ? fy * 8 + 7 - fx : (7 - fy) * 8 + fx;
  };
  const tryMove = (from: number, to: number) => {
    const options = (legal ?? []).filter(m => squareIndex(m) === from && squareIndex(m.slice(2)) === to);
    if (!options.length) return false;
    if (options.length > 1) setPromo({ from, to }); else onMove?.(options[0]);
    setSelected(null);
    return true;
  };
  const own = (sq: number) => !!legal?.some(m => squareIndex(m) === sq);

  const down = (e: React.PointerEvent) => {
    if (!legal || promo) return;
    const sq = squareAt(e.clientX, e.clientY);
    if (sq === null) return;
    if (selected !== null && tryMove(selected, sq)) return;
    if (own(sq)) {
      setSelected(sq);
      setDrag({ sq, x: e.clientX, y: e.clientY });
      el.current!.setPointerCapture(e.pointerId);
    } else setSelected(null);
  };
  const moveP = (e: React.PointerEvent) => { if (drag) setDrag({ ...drag, x: e.clientX, y: e.clientY }); };
  const up = (e: React.PointerEvent) => {
    if (!drag) return;
    const sq = squareAt(e.clientX, e.clientY);
    setDrag(null);
    if (sq !== null && sq !== drag.sq) tryMove(drag.sq, sq);
  };

  const dragStyle = (p: Piece): React.CSSProperties | undefined => {
    if (drag?.sq !== p.sq || !el.current) return undefined;
    const r = el.current.getBoundingClientRect(), s = r.width / 8;
    return { transform: `translate(${drag.x - r.left - s / 2}px, ${drag.y - r.top - s / 2}px) scale(1.08)`, transition: 'none', zIndex: 5 };
  };

  return (
    <div ref={el} className="board" onPointerDown={down} onPointerMove={moveP} onPointerUp={up} onPointerCancel={() => setDrag(null)}
      onContextMenu={e => e.preventDefault()} role="grid" aria-label="Chess board">
      {Array.from({ length: 64 }, (_, sq) => {
        const [x, y] = place(sq);
        const cls = ['sq', (x + y) % 2 ? 'dark' : 'light'];
        if (lastSquares.includes(sq)) cls.push('last');
        if (selected === sq) cls.push('sel');
        if (kingInCheck === sq) cls.push('check');
        if (targets.has(sq)) cls.push(at.has(sq) ? 'capture' : 'target');
        return (
          <div key={sq} className={cls.join(' ')} style={{ left: `${x * 12.5}%`, top: `${y * 12.5}%` }}>
            {coords && x === 0 && <span className="coord rank">{squareName(sq)[1]}</span>}
            {coords && y === 7 && <span className="coord file">{squareName(sq)[0]}</span>}
          </div>
        );
      })}
      {pieces.map(p => {
        const [x, y] = place(p.sq);
        return (
          <div key={p.id} className="piece" style={dragStyle(p) ?? { transform: `translate(${x * 100}%, ${y * 100}%)` }}>
            <PieceArt code={p.code} />
          </div>
        );
      })}
      {promo && (() => {
        const [x] = place(promo.to), color = mover;
        return (
          <div className="promo" style={{ left: `${x * 12.5}%` }}>
            {['q', 'r', 'b', 'n'].map(k => (
              <button key={k} onClick={() => { onMove?.(squareName(promo.from) + squareName(promo.to) + k); setPromo(null); }} aria-label={`Promote to ${k}`}>
                <PieceArt code={color + k} />
              </button>
            ))}
          </div>
        );
      })()}
    </div>
  );
}
