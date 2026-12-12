'use client';
// Stardust playing itself, for the home page. Each game opens with a few random
// moves so no two look alike, and it only plays while it is on screen.
import { useEffect, useRef, useState } from 'react';
import Board from './Board';
import { Engine, START, State, Report, scoreLabel, whiteShare } from '@/lib/engine';

const wait = (ms: number) => new Promise(r => setTimeout(r, ms));

export default function LiveGame() {
  const [st, setSt] = useState<State | null>(null);
  const [moves, setMoves] = useState<string[]>([]);
  const [score, setScore] = useState<Report | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const visible = useRef(true);

  useEffect(() => {
    const engine = new Engine();
    let alive = true;
    const io = new IntersectionObserver(([e]) => { visible.current = e.isIntersecting; });
    io.observe(box.current!);
    (async () => {
      while (alive) {
        let m: string[] = [];
        setMoves([]); setScore(null);
        let s = await engine.state(m);
        if (!alive) return;
        setSt(s);
        for (let ply = 0; alive && s.status === 'playing' && ply < 160; ply++) {
          await wait(1100);
          while (alive && (!visible.current || document.hidden)) await wait(400);
          if (!alive) return;
          let move: string | null;
          if (ply < 4) move = s.legal[Math.floor(Math.random() * s.legal.length)];
          else {
            const r = await engine.go(m, 24000);
            move = r.move;
            setScore(r);
          }
          if (!move || !alive) break;
          m = [...m, move];
          s = await engine.state(m);
          if (!alive) return;
          setMoves(m); setSt(s);
        }
        await wait(4000);
      }
    })().catch(() => {});
    return () => { alive = false; io.disconnect(); engine.stop(); };
  }, []);

  const n = moves.length;
  const status = !st ? 'Waking the engine' : st.status === 'checkmate' ? `Checkmate · ${st.turn === 'w' ? 'Black' : 'White'} wins`
    : st.status !== 'playing' ? 'Draw' : n ? `Move ${Math.ceil(n / 2)} · ${st.sans.at(-1)}` : 'New game';
  return (
    <div className="live" ref={box}>
      <div className="live-head">
        <span className="dot" aria-hidden="true" /> <span>Live</span>
        <span className="sep">Stardust vs Stardust</span>
        <span className="score mono">{scoreLabel(score)}</span>
      </div>
      <div className="live-board">
        <Board fen={st?.fens.at(-1) ?? START} lastMove={moves.at(-1)} check={st?.check} coords={false} />
        <div className="live-bar" aria-hidden="true"><i style={{ width: `${whiteShare(score) * 100}%` }} /></div>
      </div>
      <div className="live-foot mono">{status}</div>
    </div>
  );
}
