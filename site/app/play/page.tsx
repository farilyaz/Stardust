import type { Metadata } from 'next';
import Game from '@/components/Game';

export const metadata: Metadata = { title: 'Play · Stardust' };

export default function Play() {
  return (
    <main className="play">
      <Game />
    </main>
  );
}
