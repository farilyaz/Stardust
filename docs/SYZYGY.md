# Syzygy endgame tables

Syzygy gives Stardust the exact result of an endgame. Use the native engine.
The browser version has no tablebase support.

## Try one ending

For king and queen against king, download
[KQvK.rtbw](https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/KQvK.rtbw)
and [KQvK.rtbz](https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/KQvK.rtbz)
from Lichess. Save both files in the same folder, keeping their names.

In your chess GUI, open Stardust's engine options and set `SyzygyPath` to the
full path of that folder. Keep spaces in the path and leave off the quotes.

- On macOS, right-click the folder in Finder, hold Option and choose
  **Copy as Pathname**.
- On Android, if you run Stardust in Termux, save the files in `$HOME/syzygy`
  and paste the output of `realpath "$HOME/syzygy"`. A separate chess app
  needs a folder it can read outside Termux's private home.

## Check that Stardust uses the tables

With just this ending installed, look in the GUI's engine log for
`info string tablebases loaded, up to 3 pieces`. The number counts both
kings and reflects the largest table found. The message can appear with
just the `.rtbw` file.

To check both files, load the FEN from the `position fen` line below in
your GUI and have Stardust play White with a clock. Or start Stardust in a
terminal and enter these UCI commands, replacing the example path with yours.

```text
uci
setoption name SyzygyPath value /Users/alex/Chess tables
isready
position fen k7/8/8/8/8/8/4Q3/4K3 w - - 0 1
go movetime 1000
```

Look for `info depth 1` with `nodes 0`, followed by `bestmove`. Stardust took
the move directly from the tables. Fixed-depth and infinite analysis skip
this shortcut. If the timed search visits nodes, check that the matching
`.rtbz` file is present.

## Cover more endings

Start with the full three- to five-piece sets from Lichess, about 938 MiB
together. The six- and seven-piece sets are much larger.

- [WDL](https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/) (`.rtbw`)
  tells Stardust whether a position is won, drawn or lost.
- [DTZ](https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/) (`.rtbz`)
  helps it choose a move by tracking the distance to a capture or pawn move
  that resets the 50-move counter.

Stardust looks directly in each folder. If you keep the sets in separate
folders, list both in `SyzygyPath`. Use `:` on Linux, macOS and Termux
(`/chess/wdl:/chess/dtz`) or `;` on Windows (`C:\chess\wdl;D:\chess\dtz`).
