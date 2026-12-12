import Link from 'next/link';
import LiveGame from '@/components/LiveGame';

export default function Home() {
  return (
    <main className="home">
      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow mono">Neural network chess engine · written in Rust</p>
          <h1 className="serif">Chess against something made of <em>stardust</em>.</h1>
          <p className="lede">
            Stardust is a chess engine I wrote from scratch, with its own neural network and no libraries.
            It runs entirely in your browser. Play it, lose gracefully, and maybe learn something.
          </p>
          <div className="row">
            <Link href="/play" className="btn primary big">Play Stardust <span aria-hidden="true">→</span></Link>
            <a href="https://github.com/farilyaz/Stardust" target="_blank" rel="noopener" className="btn ghost big">Read the code</a>
          </div>
          <dl className="facts">
            <div><dt className="mono">Strength</dt><dd className="serif">~2950</dd></div>
            <div><dt className="mono">Libraries</dt><dd className="serif">None</dd></div>
            <div><dt className="mono">Sign-up</dt><dd className="serif">Never</dd></div>
          </dl>
        </div>
        <LiveGame />
      </section>

      <section className="about" id="about">
        <p className="eyebrow mono">About</p>
        <div className="about-grid">
          <h2 className="serif">Built to beat the best, <em>one idea at a time</em>.</h2>
          <div className="about-text">
            <p>I made Stardust to be better than Stockfish, Reckless, Leela and all the others. That&apos;s the goal, and it isn&apos;t there yet.</p>
            <p>It&apos;s written from scratch in Rust, with no libraries. Instead of copying how the top engines search, I&apos;m teaching it to decide for itself which moves deserve a deeper look.</p>
          </div>
        </div>
      </section>

      <footer className="foot mono">
        <span>Stardust</span>
        <span>Pieces by Colin M. L. Burnett, BSD licence</span>
      </footer>
    </main>
  );
}
