# png-squeeze

A lossless PNG re-encoder for 1280x720 RGBA screenshots, written for the
make.fun bounty `png-squeeze-01-run-20261127`.

## Run

```
node /bot/main.ts
```

Reads the input PNGs from `$MAKEFUN_INPUT_DIR`, writes the re-encoded PNGs to
`$MAKEFUN_OUTPUT_DIR`. Node 22+, no dependencies, no network, deterministic
output (two runs are byte-identical).

## How it works

For each input image the encoder tries several lossless representations and
keeps the smallest:

- **Colour forms** — palette (up to 256 colours, ordered by frequency or by
  luminance), greyscale, RGB, greyscale+alpha, RGBA, plus a single
  transparent colour via a tRNS key so the alpha channel can be dropped.
- **Row filters** — for each form it tries no filter, minimum-absolute-sum,
  fewest-distinct-byte-pairs, and a per-row brute-force choice, screening each
  combination with a zlib level-6 deflate.
- **DEFLATE** — the winning filtered stream is compressed twice: once with
  zlib level 9 and once with an original optimal-parse encoder (3-byte hash
  chains, a lazy-greedy pass to estimate Huffman frequencies, then a
  shortest-path parse over both the longest match and the longest nearby
  match per position, with length-limited dynamic Huffman blocks). The
  smaller of the two wins; a dynamic block is only used if its Huffman
  tables are exactly Kraft-complete, otherwise the fixed-Huffman block is
  used, so every stream is a valid zlib stream.

Practice set (kit): **721,811** points, all 8 instances exact, ~48 s for the
whole set on one CPU (limit 60 s).
