# ADR-0022: Use `otf-compress` instead of `otf-pixels-compress`

Status: Accepted · 2026-12-09 · Supersedes ADR-0012

## Context

ADR-0012 moved deflate, zlib, LZW, the checksums and palette quantization
into `otf-pixels-compress`. The compression parts then became their own
project, `otf-compress`, for otf-pdf, otf-fonts and ES-Runtime as well as
Pixels. ES-Runtime shipped both copies, about 3,600 lines twice.

## Decision

PNG, GIF and TIFF use `otf-compress` (0.3, features `deflate` and `lzw`
only). `otf-pixels-compress` is removed from the workspace and no longer
published; 0.6.0 stays on crates.io. Palette quantization, which is not
compression, moves to `otf-pixels-ops`, which PNG and GIF now depend on.

Behaviour kept:
- Every compression error still maps to `Malformed`, as before.
- PNG's zlib stays lenient about bytes after the stream (libpng is too):
  `otf-compress`'s strict `exact()` mode is not used.
- The PNG codec still re-exports the compression API (`Crc32`, `Level`,
  `ZlibStream`, ...), now `otf-compress`'s types.

## Consequences

- Output changes, as SPEC §Guarantees 2 allows across versions: the shared
  encoder finds better matches. On a 2.8 MP photo, PNG encodes 20% faster
  and 22% smaller, TIFF deflate 9% smaller; decoding is unchanged within
  noise. On incompressible noise the encoder is about 20% slower and inflate
  about 12% slower (it drains output in 64 KiB pieces to bound streaming
  memory), so no part of the old code was faster on real images and none
  was moved into `otf-compress`.
- All reference tests (TIFF against libtiff byte for byte, PNG against
  libpng) pass unchanged.
- Compression fixes and fuzzing now happen in one place.
