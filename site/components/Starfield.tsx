'use client';
// A faint field of stars behind the whole site. A few of them breathe slowly;
// with reduced motion asked for, they hold still.
import { useEffect, useRef } from 'react';

export default function Starfield() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!, ctx = c.getContext('2d')!;
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let stars: { x: number; y: number; r: number; a: number; speed: number; phase: number }[] = [];
    let frame = 0;
    const size = () => {
      const dpr = Math.min(devicePixelRatio, 2);
      c.width = innerWidth * dpr; c.height = innerHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const n = Math.round(innerWidth * innerHeight / 5200);
      stars = Array.from({ length: n }, () => ({
        x: Math.random() * innerWidth, y: Math.random() * innerHeight,
        r: Math.random() < .08 ? 1.1 + Math.random() * .6 : .35 + Math.random() * .55,
        a: .15 + Math.random() * .55, speed: .3 + Math.random() * .9, phase: Math.random() * 6.28,
      }));
    };
    const draw = (t: number) => {
      ctx.clearRect(0, 0, innerWidth, innerHeight);
      for (const s of stars) {
        const a = still ? s.a : s.a * (.55 + .45 * Math.sin(t / 1000 * s.speed + s.phase));
        ctx.globalAlpha = a;
        ctx.fillStyle = s.r > 1 ? '#f6e7c1' : '#dfe4ff';
        ctx.beginPath(); ctx.arc(s.x, s.y, s.r, 0, 6.283); ctx.fill();
      }
      if (!still) frame = requestAnimationFrame(draw);
    };
    size(); frame = requestAnimationFrame(draw);
    addEventListener('resize', size);
    return () => { cancelAnimationFrame(frame); removeEventListener('resize', size); };
  }, []);
  return <canvas ref={ref} className="starfield" aria-hidden="true" />;
}
