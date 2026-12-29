# ADR-0023: PNG filters are tried on sampled rows at fast levels

Status: Accepted · 2026-12-29

## Context

PNG filters each row with one of five filters before DEFLATE. The encoder
tried all five on every row, at every level, one pass and one buffer each,
and kept the one with the least sum of absolute differences (PNG §12.8).
TreeFrame measured that at about 44 ms of a 62 ms social card (1200 × 630,
opaque RGBA): two thirds of the time from a tree to a file, at levels meant
to be fast as well.

What others do:
- The `png` crate (0.18) writes no filter when it does not compress, `Up` on
  every row at `Fastest`, and tries filters per row at its other settings.
- libspng turns filtering off at level 0. libpng uses one filter for every
  row if the caller allows one, and otherwise a heuristic per row.

## Decision

1. The sums of all five filters come from one pass over the row, in blocks
   of 32 bytes that vectorize (ADR-0011), with no buffer: a filter is then
   applied once, straight into the stream. Paeth is computed without
   leaving 8 bits. Tests hold both to the specification's formulas for
   every input.
2. The level sets which rows try the filters:

   | Level | Rows that try all five |
   |---|---|
   | 0 | none; rows are not filtered, since stored data is as long either way |
   | 1–3 | the first two, then one in four; the others take the last choice |
   | 4–9 | every row |

   The second row is tried because the first has nothing above it, so its
   choice says little about the next ones.

Measured at level 1, in bytes against trying every row:

| Rule | drawn card | TreeFrame's card | overlay | noisy picture | photo |
|---|---:|---:|---:|---:|---:|
| none on any row | +43% | −14% | +607% | +38% | +5% |
| `Up` on every row | +3% | +5% | +16% | +6% | +5% |
| `Sub` on every row | +60% | +8% | +147% | +3% | −1% |
| `Paeth` on every row | +2% | +6% | 0% | +5% | 0% |
| one row in 16 | +15% | +5% | +10% | 0% | 0% |
| **first two, then one in 4** | +4% | +2% | +7% | 0% | 0% |

One fixed filter is a millisecond or two faster still, but which one is
right depends on the picture. Sampling is never far off.

## Consequences

- Times in ms and sizes in bytes, single-threaded, i7-8700K, 1200 × 630
  (`tsr bench:png`; the best of several runs on a busy machine):

  | Picture | Level | Before | After | Size before | Size after |
  |---|---:|---:|---:|---:|---:|
  | Card | 0 | 42.5 | 6.8 | 3,024,928 | 3,024,928 |
  | | 1 | 44.8 | 11.7 | 53,294 | 55,441 |
  | | 3 | 44.9 | 12.2 | 52,157 | 54,439 |
  | | 7 (default) | 63.4 | 33.0 | 49,806 | 49,806 |
  | | 9 | 106.3 | 77.3 | 47,542 | 47,542 |
  | Photo-like | 0 | 34.5 | 5.3 | 2,268,868 | 2,268,868 |
  | | 1 | 89.9 | 67.2 | 978,679 | 978,679 |
  | | 7 | 532.7 | 532.3 | 889,985 | 889,985 |
  | Overlay | 0 | 39.4 | 5.9 | 3,024,928 | 3,024,928 |
  | | 1 | 47.0 | 14.7 | 82,526 | 88,018 |
  | | 7 | 105.8 | 78.1 | 62,342 | 62,342 |

- Files at levels 4–9 are the same bytes as before. At 0–3 they change, as
  SPEC §Guarantees 2 allows across versions, and decode to the same pixels.
- What we gave up: up to 7% of size at levels 1–3 on pictures whose best
  filter changes from row to row.
- What is left at the default level is DEFLATE's, in `otf-compress`.
