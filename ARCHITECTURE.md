# Stardust's evaluator: the Nova architecture

The design for Stardust's next network (file format `SDNNUE05`), built on what the
strongest engines converged on in 2026 ([LEARNINGS.md](LEARNINGS.md)) and on
Stardust's own idea, a network that also predicts its own error. The current
network (`SDNNUE03`: 768 × 8 king buckets → 1024 → 8 × 2 outputs, one layer)
stays the default until Nova beats it at 60+0.6.

## Why a new network

The top engines are no wider than Stardust: Stockfish's first layer is 1024 per
side too. They are stronger because of what comes before and after that layer:
richer inputs, a small deep head, more output buckets, and tens to hundreds of
billions of training positions. Stardust goes straight from 1024 neurons to the
output, which can only add up features and never combine them.

## The network

```
inputs, per side:  768 piece-squares × 16 king buckets (mirrored)        [phase 1]
                 + threat features: which piece attacks which             [phase 2]
                 + pawn pairs                                             [phase 3]
L1      1024 per side, int16, updated incrementally
        pairwise product: the first 512 times the last 512, clipped → 512 per side
        stm half then other half → 1024 values, int8 in [0, 127]
        16 output buckets (8 by piece count × queens on the board or not) choose the head
L2      1024 → 16, int8 weights, only the non-zero inputs are visited (sparse)
        dual activation: clipped x and clipped x², → 32
L3      32 → 32, float, clipped ReLU
L4      32 → 32, the same again: the third hidden layer, optional (26 December)
out     the last hidden layer (32) and L2's dual activation (32, a skip connection) → 2 outputs:
        score, and the expected absolute error of the score (uncertainty)
```

### What is taken from the top engines

- **Pairwise product** after L1 (Stockfish, Reckless, Viridithas and others): it
  halves the width going into the head while letting neurons gate each other,
  and makes the head's input sparse (many products are zero).
- **A small deep head** (16 → 32 → out) in each output bucket: the first layer
  can combine features, such as "this piece is hanging *and* the king is open".
- **Dual activation** at L2 (PlentyChess, Obsidian, Stockfish) and a **skip
  connection** to the output (PlentyChess, Stockfish).
- **More king buckets** (16, mirrored; the top engines use 10 to 32) and **output
  buckets keyed on material and queens** (Caissa uses 16 like this; Stockfish 192).
- **Factorised king buckets** in training: a shared table every bucket adds to.
- **Quantisation-aware training**: the pairwise product is rounded to the engine's
  int8 grid during training, so the trained and the quantised network agree.

### What is Stardust's own

- **The uncertainty output comes from the deep head.** No other engine's network
  predicts its own error (LEARNINGS.md, research directions). In the old network it
  was a second linear output; in Nova it shares the L2 and L3 features, so it can
  learn *which kinds of positions* are hard, not only which pieces are on the board.
  Search uses it to scale pruning margins.
- **Warm start across architectures (in doubt since 26 December, see below).** Nova's first layer starts from the old
  network's trained feature weights (each new king bucket copies the old bucket
  that covered its squares), so training refines a working evaluator instead of
  starting from noise. The head starts small and random.
- Phase 2 and later: threat features designed for incremental updates in a
  single-pass make/unmake engine, and uncertainty trained as a proper likelihood
  (the error's distribution, not only its mean).

## The warm start may have held Nova back

The plain network's neurons are mostly silent in any one position. Nova multiplies them in pairs, so with copied neurons almost every product is zero. Measured on 20,000 positions on 26 December: **1.2% of the inputs to L2 were in use after a copied start, 70% after a random one.** Neurons that give zero also learn nothing. December's Nova was trained from a copied start and ended with a higher error than the plain network did on Leela data, though on other held-out positions. `kaggle/shapes.ipynb` trains both starts, two and three hidden layers, and the plain network on the same positions to settle it.

## Phases

1. **Nova core (this change):** king buckets 16, L1 1024 with the pairwise product,
   16 output buckets, the deep head with the uncertainty output, the `SDNNUE05`
   file, the trainer (`kaggle/train_gpu.py --arch nova`), engine inference, and a
   check that the engine and the trainer give the same evaluations.
2. **Speed:** SIMD for L1 updates and the sparse L2 product (NEON and AVX2).
3. **Threat features:** about 60k inputs, int8, updated incrementally.
4. **Pawn pairs, more output buckets**, and the uncertainty likelihood loss.

Each phase is judged by games at 60+0.6 against the current network, never by
loss alone.

## Training

Leela-scored data converted with `tools/binpack-text` (TRAINING.md), plus
Stardust's own positions; warm start as above; learning rate 0.0004 with cosine
decay over a fixed time budget; held-out positions from a separate file.

## File format `SDNNUE05` (little endian)

| Field | Type |
|---|---|
| magic `SDNNUE05` | 8 bytes |
| hidden size H (1024) | u32 |
| king bucket of each of the 32 king squares | 32 × u8 |
| output buckets B, L2 size, L3 size, L4 size (0: no third hidden layer) | 4 × u8 |
| L1 weights [768 × kings][H], L1 biases [H] | i16, scale 255 |
| L2 weights [B][H][L2] (input-major, for the sparse product) | i8, scale 64 |
| L2 biases [B][L2] | f32 |
| L3 weights [B][L3][2 × L2], biases [B][L3] | f32 |
| L4 weights [B][L4][L3], biases [B][L4], if there is one | f32 |
| output weights [B][2][L3 + 2 × L2], biases [B][2] | f32 |
