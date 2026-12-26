# Changes

What changed in the engine, newest first. Elo is from matches at 60 s + 0.6 s against the version before, with 95% margins; a match that stops at a pass overstates its gain somewhat. "Same moves" means the search is identical and only faster. Ideas that were tried and dropped, with their results, are in [AGENTS.md](AGENTS.md); money is in [SPENDING.md](SPENDING.md).

## After 2.0.0

### 2026-12-26

- With several threads, the position count and speed shown during a search now include every thread. Before, only the main thread was counted, so the display was too low. The other threads were always working. Same moves with one thread.

## 2.0.0 (2026-12-26)

**Everything together against version 1.0.0: +151.6 ± 36.2** at 60 s + 0.6 s (`eaa4e8d6` against `ba5e482f`, SPRT passed, 25 December). The match stopped as soon as it passed, so the true gain may be somewhat smaller.

### 2026-12-25

- **All speedups of 24 and 25 December together: +54.0 ± 18.7.** They are:
  - Network output on Intel and AMD with a better instruction, and network values aligned in memory: 14 to 16% more positions a second there. Same moves.
  - Attack tables built at compile time, faster move picking and history lookups, hash entries loaded early, large memory pages on Linux: 17 to 21% more positions a second on Intel, 27% fewer cycles a position on an M2. Nearly the same moves.
- Added after that match, same moves: network output with byte instructions on M2 and later (6% fewer cycles a position), and faster move generation (about 1%).
- New tool `pruning-slopes`: measures which way each of the 41 search settings should go.

### 2026-12-24

- The other search limits narrowed to fit the Leela-trained networks' smaller scores: +14.3 ± 12.1 and +12.8 ± 11.7 in two matches.
- Pruning margins narrowed for the same reason: +14.6 ± 9.5 and +9.2 ± 11.5 in two matches.

### 2026-12-23

- Network round 3, trained 5 more hours on Leela data: +17.3 ± 9.8.
- Uses more of its clock: +16.3 ± 9.4.
- Material scaling removed again, because it hurt the newer network: the version with it lost by 9.7 ± 8.9.

### 2026-12-22

- Network round 2, the first shipped network trained on Leela data, together with material scaling: +79.4 ± 23.3.
- 10% more positions a second on an M-series Mac. Same moves.

### 2026-12-12 to 2026-12-21

- UCI: `MultiPV`, `go searchmoves`, `go mate`, `Clear Hash`, `Move Overhead`.
- Stardust (hand-written pruning) and StarWanderer (learned pruning) became two programs.
- Matches start from a book of known openings instead of random moves.

## 1.0.0 (2026-12-12)

First release.
