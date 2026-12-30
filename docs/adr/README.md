# Architecture Decision Records

One record per significant decision. Records are **append-only**: a decision
is never edited after acceptance — it is superseded by a new record that
links back. Status values: `Proposed`, `Accepted`, `Superseded by ADR-NNNN`.

Format per record: Context → Decision → Consequences (including what we gave
up). Deviations discovered during implementation get their own ADR rather
than silent divergence — this replaces the previous DECISIONS.md practice.

## Index

| ADR | Title | Status |
|---|---|---|
| [0001](0001-libvips-style-demand-driven-engine.md) | libvips-style demand-driven engine | Accepted |
| [0002](0002-hybrid-pixel-typing.md) | Hybrid pixel typing | Accepted |
| [0003](0003-negotiated-tile-shapes.md) | Negotiated tile shapes | Accepted |
| [0004](0004-codec-ownership-split.md) | Codec ownership split | Accepted · superseded in part by [ADR-0013](0013-own-avif.md), [ADR-0014](0014-own-webp.md) and [ADR-0018](0018-own-progressive-jpeg.md) |
| [0005](0005-streaming-io-sync-core.md) | Streaming-only I/O, sync core | Accepted |
| [0006](0006-naming-and-crate-layout.md) | Naming and crate layout | Accepted |
| [0007](0007-gpu-deferred-to-v2.md) | GPU compute deferred to v2, opt-in | Accepted |
| [0008](0008-crossbeam-deque-for-work-stealing.md) | crossbeam-deque for work stealing | Superseded by 0017 |
| [0009](0009-scheduler-inserted-materialization.md) | Scheduler-inserted materialization at order-incompatible seams | Accepted |
| [0010](0010-own-inflate-and-deflate.md) | Own inflate and deflate | Accepted |
| [0011](0011-autovectorization-and-fixed-point.md) | SIMD by autovectorization; fixed-point arithmetic at 8 bits | Accepted |
| [0012](0012-extract-compression-crate.md) | Extract `otf-pixels-compress` | Superseded by 0022 |
| [0013](0013-own-avif.md) | Own AVIF, container and AV1 bitstream both | Accepted |
| [0014](0014-own-webp.md) | Own WebP, lossy and lossless, decode and encode | Accepted |
| [0015](0015-icc-to-srgb.md) | ICC profiles: preserve always, convert matrix/TRC to sRGB | Accepted |
| [0016](0016-global-scheduler-by-default.md) | One process-wide scheduler by default | Accepted |
| [0017](0017-own-task-queue.md) | Our own task queue, replacing crossbeam-deque | Accepted |
| [0018](0018-own-progressive-jpeg.md) | Own progressive JPEG decode | Accepted |
| [0019](0019-own-jpeg-xl.md) | Own JPEG XL, encoder first | Accepted |
| [0020](0020-animation-as-per-frame-replay.md) | Animation as a per-frame replay of one graph | Accepted |
| [0021](0021-cooperative-cancellation.md) | Cooperative cancellation through one `Cancel` | Accepted |
| [0022](0022-use-otf-compress.md) | Use `otf-compress` instead of `otf-pixels-compress` | Accepted |
| [0023](0023-png-filter-choice-by-level.md) | PNG filters are tried on sampled rows at fast levels | Accepted |
| [0024](0024-lut-icc-profiles.md) | LUT-based ICC profiles, and CMYK as something to convert from | Accepted |
| [0025](0025-cmyk-files.md) | CMYK files become sRGB on opening, and say how | Accepted |
| [0026](0026-png-opaque-and-unfiltered.md) | PNG drops a full alpha, and filters only where that helps | Accepted |

Deferred (no ADR yet, decide when reached): tile cache eviction policy
details, fusion pass design, error taxonomy granularity.
