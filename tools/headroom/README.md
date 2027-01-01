# Headroom tests, 1 January 2027

How much could a new idea win, measured before building it? Results: "Headroom" in `docs/EXPERIMENTS.md` on `main`.
Experimental code; it is not meant to be merged.

- `stardust probe --net N --out full.bin --roots 300 --skip 10`, then `tree_error.py full.bin`, `forecast.py`, `cut_rule.py`
- `stardust probe-moves --net N --out m1.bin --roots 80 --skip 20` and `--out m2.bin --skip 400`, then `replies.py`
- `stardust harvest --net N --roots 40`: lessons one search leaves in its table, and how true they are
- `stardust endgames --net N --syzygy DIR --games 250`
- `FAM=8 FAMW=40 FAMR=0 stardust depths --net N --depth 15 --n 60`: evaluating every reply at deep nodes

Run the scripts in the folder with the data.
