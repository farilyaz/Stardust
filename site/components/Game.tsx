'use client';
// A game against Stardust: the board in the middle, the moves and controls beside it.
import { useCallback, useEffect, useRef, useState } from 'react';
import Board, { PieceArt } from './Board';
import { Engine, START, State, Report, scoreLabel, whiteShare } from '@/lib/engine';

type Side = 'w' | 'b';
type Result = { title: string; text: string } | null;
const DRAWS: Record<string, string> = { stalemate: 'stalemate', material: 'insufficient material', fifty: 'the fifty-move rule', repetition: 'repetition' };

export default function Game() {
  const engine = useRef<Engine | null>(null);
  const token = useRef(0);
  const [me, setMe] = useState<Side>('w');
  const [flipped, setFlipped] = useState(false);
  const [moves, setMoves] = useState<string[]>([]);
  const [st, setSt] = useState<State | null>(null);
  const [score, setScore] = useState<Report | null>(null);
  const [thinking, setThinking] = useState(false);
  const [result, setResult] = useState<Result>(null);
  const [choosing, setChoosing] = useState(false);
  const list = useRef<HTMLOListElement>(null);

  useEffect(() => { engine.current = new Engine(); return () => engine.current?.stop(); }, []);

  // Show the position after `m`, and let Stardust answer when it is its turn.
  const advance = useCallback(async (m: string[], side: Side) => {
    const t = ++token.current, e = engine.current!;
    let s = await e.state(m);
    if (t !== token.current) return;
    setMoves(m); setSt(s);
    if (s.status === 'playing' && s.turn !== side) {
      setThinking(true);
      try {
        const [r] = await Promise.all([e.go(m), new Promise(r => setTimeout(r, 350))]);
        if (t !== token.current || !r.move) return;
        m = [...m, r.move];
        setScore(r);
        s = await e.state(m);
        if (t !== token.current) return;
        setMoves(m); setSt(s);
      } finally { if (t === token.current) setThinking(false); }
    }
    if (s.status !== 'playing') {
      if (s.status === 'checkmate') setResult(s.turn === side ? { title: 'Stardust wins', text: 'by checkmate' } : { title: 'You win', text: 'by checkmate. Remarkable.' });
      else setResult({ title: 'Draw', text: `by ${DRAWS[s.status] ?? s.status}` });
    }
  }, []);

  const newGame = useCallback((side: Side | 'r') => {
    const pick: Side = side === 'r' ? (Math.random() < .5 ? 'w' : 'b') : side;
    setMe(pick); setFlipped(false); setResult(null); setScore(null); setThinking(false); setChoosing(false);
    advance([], pick);
  }, [advance]);

  useEffect(() => { newGame('w'); }, [newGame]);
  useEffect(() => { list.current?.lastElementChild?.scrollIntoView({ block: 'nearest' }); }, [moves]);

  const play = (uci: string) => advance([...moves, uci], me);
  const undo = () => {
    if (!moves.length || result) return;
    // Take back your last move and Stardust's answer to it.
    const keep = moves.slice(0, moves.length - (st?.turn === me ? 2 : 1));
    token.current++; setThinking(false);
    advance(keep, me);
  };
  const resign = () => { token.current++; setThinking(false); setResult({ title: 'Stardust wins', text: 'by resignation' }); };

  const orientation: Side = flipped ? (me === 'w' ? 'b' : 'w') : me;
  const yourTurn = !!st && st.status === 'playing' && st.turn === me && !thinking && !result;
  const pairs: [string, string | undefined][] = [];
  st?.sans.forEach((s, i) => { if (i % 2 === 0) pairs.push([s, st.sans[i + 1]]); });
  const status = result ? `${result.title} ${result.text}` : thinking ? 'Stardust is thinking' : yourTurn ? (moves.length ? 'Your move' : `You play ${me === 'w' ? 'White' : 'Black'}. Your move.`) : '';
  const share = whiteShare(score);
  const mine = me === 'w' ? share : 1 - share;

  const Seat = ({ bot }: { bot: boolean }) => (
    <div className={`seat${bot && thinking ? ' busy' : ''}`}>
      {bot ? <img src="/galaxy.gif" alt="" className="seat-pic galaxy" /> : <span className="seat-pic you"><PieceArt code={me + 'k'} /></span>}
      <span className="seat-name">{bot ? 'Stardust' : 'You'}</span>
      {bot && <span className="seat-rating mono">~2950</span>}
      {bot && thinking && <span className="seat-dots" aria-label="thinking"><i /><i /><i /></span>}
    </div>
  );

  return (
    <div className="game">
      <div className="table">
        <Seat bot={orientation === me} />
        <div className="board-wrap">
          <Board fen={st?.fens.at(-1) ?? START} orientation={orientation} lastMove={moves.at(-1)} check={st?.check}
            legal={yourTurn ? st!.legal : undefined} onMove={play} />
          {result && (
            <div className="verdict">
              <div className="verdict-card">
                <p className="eyebrow mono">Game over</p>
                <h2 className="serif">{result.title}</h2>
                <p className="muted">{result.text}</p>
                <div className="row">
                  <button className="btn primary" onClick={() => newGame(me)}>Play again</button>
                  <button className="btn ghost" onClick={() => setResult(null)}>See the board</button>
                </div>
              </div>
            </div>
          )}
        </div>
        <Seat bot={orientation !== me} />
      </div>

      <aside className="panel">
        <div className="panel-head">
          <p className="eyebrow mono">You vs Stardust</p>
          <p className="status" aria-live="polite">{status}</p>
          <div className="eval" title="Evaluation from your side">
            <div className="eval-track"><i style={{ width: `${mine * 100}%` }} /></div>
            <span className="mono">{score ? (me === 'w' ? scoreLabel(score) : scoreLabel(score.mate != null ? { ...score, mate: -score.mate } : { ...score, score: -(score.score ?? 0) })) : '0.0'}</span>
          </div>
        </div>
        <ol className="moves mono" ref={list}>
          {pairs.length === 0 && <li className="empty">No moves yet.</li>}
          {pairs.map(([a, b], i) => (
            <li key={i}><span className="n">{i + 1}</span><span>{a}</span><span>{b ?? ''}</span></li>
          ))}
        </ol>
        <div className="controls">
          <button className="btn" onClick={() => setChoosing(true)}>New game</button>
          <button className="btn" onClick={undo} disabled={!moves.length || !!result}>Undo</button>
          <button className="btn" onClick={() => setFlipped(f => !f)}>Flip</button>
          <button className="btn" onClick={resign} disabled={!!result || moves.length < 2}>Resign</button>
        </div>
      </aside>

      {choosing && (
        <div className="modal" onClick={e => { if (e.target === e.currentTarget) setChoosing(false); }}>
          <div className="modal-card" role="dialog" aria-label="New game">
            <h2 className="serif">New game</h2>
            <p className="muted">Pick your side.</p>
            <div className="sides">
              {([['w', 'White'], ['r', 'Random'], ['b', 'Black']] as const).map(([v, label]) => (
                <button key={v} className="side" onClick={() => newGame(v)}>
                  <span className={`side-chip ${v}`}>{v === 'r' ? '?' : <PieceArt code={v + 'k'} />}</span>
                  <span>{label}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
