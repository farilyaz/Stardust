# Headroom tests, 1 January 2027

How much could a new idea win, measured before building it? Results: "Headroom" in `docs/EXPERIMENTS.md` on `main`.
Experimental code; it is not meant to be merged.

- `stardust probe --net N --out full.bin --roots 300 --skip 10`, then `tree_error.py full.bin`, `forecast.py`, `cut_rule.py`
- `stardust probe-moves --net N --out m1.bin --roots 80 --skip 20` and `--out m2.bin --skip 400`, then `replies.py`
- `stardust harvest --net N --roots 40`: lessons one search leaves in its table, and how true they are
- `stardust endgames --net N --syzygy DIR --games 250`
- `FAM=8 FAMW=40 FAMR=0 stardust depths --net N --depth 15 --n 60`: evaluating every reply at deep nodes

Run the scripts in the folder with the data.

Evening of 1 January 2027, results under "Headroom, second part":

- `stardust risks --net N --roots 60 --nodes 600000 --rate 48 > risks.csv`, then `rule_errors.py`: how often each pruning rule is wrong
- `stardust games --pgn FILE`: every position of recorded games; `surprises.py`, `seven_pieces.py` (asks the public tablebase) and `seven_pieces_result.py`
- `stardust probe ... --out w0.bin` and `w1.bin`, then `router.py` and `what_it_knows.py`
- `PR=1|2|4` tries a pruning change, `NX=2.6` multiplies the positions a move
