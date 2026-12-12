// Talks to Stardust, compiled to WebAssembly and running in a web worker
// (public/engine.js). Each Engine has its own worker, so the live demo on the
// home page and a real game never wait on each other.

export const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

export type Status = 'playing' | 'checkmate' | 'stalemate' | 'material' | 'fifty' | 'repetition';
export type State = {
  fens: string[];
  sans: string[];
  turn: 'w' | 'b';
  check: boolean;
  status: Status;
  legal: string[];
};
// Scores are from White's side: positive is good for White.
export type Report = { move: string | null; san?: string; score?: number; mate?: number | null; depth?: number };

export class Engine {
  private worker: Worker | null = null;
  private next = 0;
  private waiting = new Map<number, (d: { ok: boolean; text: string }) => void>();

  private start() {
    const w = new Worker('/engine.js');
    w.onmessage = ({ data }) => {
      this.waiting.get(data.id)?.(data);
      this.waiting.delete(data.id);
    };
    w.onerror = () => {
      // A crashed engine cannot go on, so the next question starts a new one.
      w.terminate();
      this.worker = null;
      for (const done of this.waiting.values()) done({ ok: false, text: '{"error":"the engine stopped"}' });
      this.waiting.clear();
    };
    this.worker = w;
    return w;
  }

  private async ask<T>(question: string, moves: string[], clockMs = 0): Promise<T> {
    const w = this.worker ?? this.start();
    const id = this.next++;
    const { ok, text } = await new Promise<{ ok: boolean; text: string }>(done => {
      this.waiting.set(id, done);
      w.postMessage({ id, question, body: `${START}\n${moves.join(' ')}\n${clockMs}` });
    });
    const data = JSON.parse(text);
    if (!ok) throw new Error(data.error);
    return data as T;
  }

  state(moves: string[]) { return this.ask<State>('state', moves); }
  /** Stardust's move. With no clock it takes its usual time; a clock makes it quicker. */
  go(moves: string[], clockMs = 0) { return this.ask<Report>('go', moves, clockMs); }

  stop() {
    this.worker?.terminate();
    this.worker = null;
    this.waiting.clear();
  }
}

// ---- Board helpers ----
export const squareName = (i: number) => 'abcdefgh'[i % 8] + (1 + (i >> 3));
export const squareIndex = (s: string) => s.charCodeAt(0) - 97 + (s.charCodeAt(1) - 49) * 8;

/** The pieces on a position, as square → code such as "wn" or "bk". */
export function parseFen(fen: string) {
  const map = new Map<number, string>();
  fen.split(' ')[0].split('/').forEach((row, r) => {
    let f = 0;
    for (const c of row) {
      if (c >= '1' && c <= '8') f += +c;
      else map.set((7 - r) * 8 + f++, (c < 'a' ? 'w' : 'b') + c.toLowerCase());
    }
  });
  return map;
}

/** A score as people read it: +1.4, -0.3, #5. */
export function scoreLabel(r: Report | null) {
  if (!r) return '0.0';
  if (r.mate != null) return `${r.mate > 0 ? '' : '-'}#${Math.abs(r.mate)}`;
  const s = (r.score ?? 0) / 100;
  return (s > 0 ? '+' : '') + s.toFixed(1);
}
/** White's share of the eval bar, from 0 to 1. */
export function whiteShare(r: Report | null) {
  if (!r) return .5;
  if (r.mate != null) return r.mate > 0 ? 1 : 0;
  return Math.min(.97, Math.max(.03, 1 / (1 + Math.exp(-(r.score ?? 0) / 250))));
}
