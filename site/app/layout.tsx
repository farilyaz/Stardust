import type { Metadata, Viewport } from 'next';
import Link from 'next/link';
import { Geist, Geist_Mono, Instrument_Serif } from 'next/font/google';
import Starfield from '@/components/Starfield';
import './globals.css';

const sans = Geist({ subsets: ['latin'], variable: '--font-sans' });
const mono = Geist_Mono({ subsets: ['latin'], variable: '--font-mono' });
const serif = Instrument_Serif({ subsets: ['latin'], weight: '400', style: ['normal', 'italic'], variable: '--font-serif' });

const description = 'Play chess free in your browser against Stardust, a neural network chess engine written from scratch in Rust. No sign-up.';
export const metadata: Metadata = {
  metadataBase: new URL('https://www.stardustchess.online'),
  title: 'Stardust: play chess against a neural network engine',
  description,
  openGraph: { type: 'website', siteName: 'Stardust', title: 'Stardust: play chess against a neural network engine', description, images: ['/og.jpg'] },
  twitter: { card: 'summary_large_image', images: ['/og.jpg'] },
  icons: { icon: '/favicon.png' },
};
export const viewport: Viewport = { themeColor: '#07080d', colorScheme: 'dark' };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable} ${serif.variable}`}>
      <body>
        <Starfield />
        <div className="glow" aria-hidden="true" />
        <header className="top">
          <Link href="/" className="brand" aria-label="Stardust home">
            <img src="/galaxy.gif" alt="" />
            <span className="serif">Stardust</span>
          </Link>
          <nav>
            <Link href="/play">Play</Link>
            <Link href="/#about">About</Link>
            <a href="https://github.com/farilyaz/Stardust" target="_blank" rel="noopener">GitHub</a>
          </nav>
        </header>
        {children}
      </body>
    </html>
  );
}
