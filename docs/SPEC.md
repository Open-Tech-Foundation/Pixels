# Specification

Behavioral contracts for `otf-pixels` v1. Anything not specified here is an
implementation detail and may change without notice.

## Formats

| Format | Decode | Encode | Ownership (v1) | Streaming decode |
|---|---|---|---|---|
| Raw pixels | ✅ | ✅ | own | yes |
| PNG | ✅ | ✅ | own | yes (interlaced: internal buffer) |
| GIF | ✅ | ✅ | own | yes (per frame) |
| TIFF | ✅ | ✅ | own | yes; tiled TIFF = region random access |
| JPEG (baseline) | ✅ | ✅ | own | yes |
| JPEG (progressive) | ✅ | ✅ | own (ADR-0018) | coefficient buffer; scaled decode |
| WebP | ✅ | ✅ lossy and lossless | own (ADR-0014) | internal buffer |
| AVIF | ✅ | ✅ lossy, 8-bit 4:2:0 | own | internal buffer |
| JPEG XL | ✅ | ✅ lossy VarDCT, lossless Modular | own (ADR-0019) | internal buffer |

- Format detection is by magic bytes only; extensions and MIME are ignored.
- Raw pixel contract: caller supplies width, height, pixel format, stride.
- TIFF: baseline tag set + none/LZW/deflate compression; exotic tags are
  skipped, not errors.
- Multi-page TIFF: every page is counted at open (`Image::pages`) and any one
  can be opened (`OpenOptions::page`); a page past the end is
  `InvalidArgument`. Counting reads each directory's size and link only, and
  stops quietly at a broken link, a loop or 65,535 pages, so a file whose
  first page is sound always opens. Writing multi-page files is not in v1.
- Metadata: `Image::source_metadata()` reports what sharp's `metadata()`
  does, from the headers alone (SPEC §Guarantees 3): stored size, depth,
  alpha, orientation, pages, animation, density, interlace/progressive,
  palette, chroma subsampling, background, compression, text comments, and
  the ICC, EXIF and XMP bytes. Metadata never fails a decode: a malformed
  block or chunk is reported as absent. EXIF and XMP are written only when
  an output keeps them, density when set or kept; see EMBEDDING.md for
  where each format puts them. PNG text after the image data is not read.
- JPEG headers: `read_jpeg_header` describes a JPEG without decoding it,
  CMYK and YCCK included, with the Adobe
  APP14 transform and whether CMYK is stored inverted, for containers that
  embed JPEG data unchanged.
- CMYK: JPEG (CMYK and YCCK, baseline and progressive) and TIFF (`Separated`,
  8 and 16 bits) open as sRGB whatever `OpenOptions::to_srgb` says, through
  their profile. Without a CMYK profile the colours are assumed, by
  `R = (1 − C)(1 − K)` as in Chrome, and `SourceMetadata::cmyk_conversion`
  says so. A CMYK profile that is damaged or too large counts as none, and
  `SourceMetadata::cmyk_profile_error` says why. `SourceMetadata::icc` keeps
  the profile, used or not; no output carries it. JPEG ink is taken as
  inverted with an Adobe marker or without, and
  `JpegHeader::ink_inversion` says which (ADR-0025). CMYK is not written.
- Image diff: `Image::diff(other, options)` is pixelmatch 8's comparison
  (same counts and diff image), on RGBA8 sRGB, for visual regression tests.
- Renderer pixels: `Image::to_linear_premultiplied` and
  `Image::from_linear_premultiplied` convert to and from 8-bit RGBA/BGRA
  premultiplied in linear light (sRGB of linear × alpha; not sRGB × alpha),
  the form otf-2d-engine samples and writes for a linear-light scene.
  `Image::from_srgb_premultiplied` takes the usual sRGB × alpha, which
  Canvas 2D and an sRGB scene give.
- Perceptual hashes: `Image::image_hash` gives `imagehash`'s aHash, dHash
  or pHash (64-bit, same hex form); `ImageHash::distance` is the Hamming
  distance.
- Placeholders: `Image::thumbhash()` returns a ThumbHash (about 25 bytes,
  matching the reference implementation's) of the result scaled to fit
  100×100; `Image::from_thumbhash` decodes one to an RGBA8 image whose
  longer side is 32 pixels. BlurHash is not provided.
- Animation (GIF, WebP, JPEG XL): opened plainly, the **first frame** is the
  image, as sharp does by default, and `Image::animation` reports what the
  file holds (frame count, loop count, per-frame durations). With
  `OpenOptions::animated`, the pipeline replays one graph per frame
  (ADR-0020); `OpenOptions::with_frames` picks frames. An animated pipeline
  written to a format of one image is `Unsupported` until `first_frame`,
  `frame(i)` or `into_strip` says which still; `trim` and `stats` cover every
  frame; an animated overlay is refused. The file is held in memory,
  compressed (at most 512 MiB), and decoded afresh per pass; counting GIF
  frames reads the whole stream at open. Every animated decoder yields each
  frame composited onto the canvas through `Decoder::advance_frame`,
  matching libgif, libwebp and libjxl frame by frame.
- GIF scope: full decode (all frames, disposal handled); encode quantizes
  to a palette, a still or an animation. An animation's frames hold only
  the rectangle that changed, unchanged pixels transparent; a frame that
  must clear pixels has the previous frame restore to background; the
  first frame's palette is global and reused within
  `inter_palette_max_error`; delays round on the running total; duplicate
  frames merge unless `keep_duplicate_frames`.
- WebP v1 scope: decode covers lossy, lossless and alpha, owned and matching
  libwebp exactly (colour conversion included). Encode is **lossy by default**
  at `EncodeOptions::quality`, mapped to the quantizer as libwebp maps it,
  and lossless with `EncodeOptions::lossless`; alpha is always coded
  losslessly, even in a lossy file. Greyscale has no native WebP mode and
  returns as RGB. Animation decodes frame by frame
  (`Decoder::advance_frame`), composited exactly as libwebp's animation
  decoder does. Animated encode writes `ANIM` and `ANMF`:
  each frame the changed rectangle at even offsets, blended over the frame
  before when every changed pixel is opaque (unchanged pixels transparent;
  lossy only in whole unchanged 8x8 blocks), otherwise overwriting it, so no
  frame needs disposal; repeated frames merge.
- AVIF v1 scope: owned outright, container and AV1 bitstream both (ADR-0013).
  Still images only — an AVIF still is an AV1 **key frame**, so inter-coded
  content is out of scope. Image *sequences* (the `avis` brand) are animation
  and report `Unsupported` in v1. 8/10/12-bit and 4:2:0/4:2:2/4:4:4/monochrome
  decode into `Rgb8`/`Rgb16` (plus alpha via an auxiliary item, un-premultiplied
  when a `prem` reference marks it premultiplied), through the BT.601/709/2020
  matrices or YCgCo at either range; grid-derived
  images give region random access, the payoff owning the container buys.
  Every intra coding tool encoders use for stills decodes; the few that do
  not (film grain, intra block copy) are refused as `Unsupported`, never
  decoded wrong, and the codec crate's `tests/unsupported.rs` lists them.
  Encode writes one 8-bit 4:2:0 key frame (monochrome for grey input) at
  `EncodeOptions::quality`, BT.601 full range with sRGB `colr`, and
  transparency as an auxiliary alpha item; opaque alpha is dropped. Lossless
  AVIF and deeper or 4:4:4 encoding are `Unsupported`. libaom, dav1d and
  libgav1 must decode every emitted file to our decoder's pixels
  (`scripts/check-avif-interop.sh`).
- JPEG XL v1 scope: owned outright (ADR-0019). Decode accepts every coding
  tool in bare codestreams and the container and yields each displayed
  frame in turn (`Decoder::advance_frame`), composited from the reference
  frames as libjxl shows it, as Gray/GrayA/RGB/RGBA at 8 or 16 bits (float samples as F32),
  straight alpha (premultiplied files are divided out); XYB images come out
  as sRGB and report no ICC profile, others report theirs; the codestream's
  orientation and the `Exif` box are reported. Lossless files must decode to
  libjxl's pixels exactly, lossy ones within one level
  (`otf-pixels-codec-jxl/tests/reference.rs`). Encode writes lossy VarDCT
  (the default) or lossless Modular; alpha forces lossless for now. An
  animation is one codestream with millisecond ticks: the first frame
  covers the canvas, each later one is cropped to what changed and
  replaces it over reference slot 1, which every frame but the last saves;
  repeated frames merge.

## Pixel formats

v1 supports: `Gray8`, `Gray16`, `GrayA8`, `Rgb8`, `Rgba8`, `Rgb16`,
`Rgba16`, `RgbF32`, `RgbaF32` (f32 used internally for filter math).
`Cmyk8` and `Cmyk16` (full scale is full ink) exist only to be converted to
sRGB: no other op takes them and no encoder writes them (ADR-0024).
Color space: pixels without a profile are sRGB. An embedded ICC profile is
read from PNG (`iCCP`), JPEG (`APP2`), WebP (`ICCP`), TIFF (tag 34675) and
AVIF (`colr`), carried through the pipeline (`Image::icc_profile`), and
written into any output format with a place for one; GIF and raw drop it.
Opening converts matrix/TRC RGB and grey profiles to sRGB (relative
colorimetric, clipped, within one step of lcms2) and drops the profile
(`OpenOptions::to_srgb`, default on; ADR-0015). RGB and CMYK profiles with
an `A2B0` table (`lut8`, `lut16`, `mAB`, `mBA`; XYZ or Lab) convert through
it, perceptual, tetrahedrally interpolated, without black point compensation
and also within one step of lcms2 (ADR-0024). A table may hold 4 194 304
values; a larger one is refused before it is allocated. Other profiles, and
ones that are damaged or too large, are kept unconverted. A colour space stated without a profile, AVIF's CICP code
points (`nclx`, else the AV1 sequence header) and JPEG XL's colour
encoding, converts the same way (`Image::to_srgb` uses it when no profile
is set): any RGB primaries with sRGB, linear, gamma or BT.709 curves. HDR
curves (PQ, HLG) need tone mapping and are left unconverted. PNG's `cICP`
is read too, and overrides its `iCCP` as the PNG third edition requires;
`cHRM` and `gAMA` are not read (as in sharp: old files often pair a 1/2.2
gamma with sRGB's chromaticities, and converting them would shift colours).
`Image::colour_space()` reports the pixels' space (sRGB, Display P3,
Rec.2020, Adobe RGB or other) and `SourceMetadata::colour_space` the
file's, from the profile or stated encoding.
Alpha is
unassociated (straight) at API boundaries; ops that require premultiplied
alpha convert internally.

## Core ops (v1)

| Op | Notes |
|---|---|
| `resize(w, h, opts)` | `fit: fill \| inside \| outside \| cover \| contain` (sharp's meanings; cover crops centred, contain pads centred with `background`); `without_enlargement`; filters: lanczos3 (default), lanczos2, mitchell, catmull-rom, box, bilinear, nearest |
| `crop(x, y, w, h)` | zero-cost region remap |
| `rotate(deg)` | multiples of 90 are exact; any other angle resamples (nearest, bilinear default, bicubic) onto the rotated bounding box, uncovered corners in `background` |
| `flip()` / `flop()` | vertical / horizontal mirror |
| `affine(matrix, opts)` | any non-singular 2x2 matrix onto its bounding box; input/output offsets, `background`, nearest/bilinear/bicubic |
| `modulate(opts)` | brightness, saturation, hue |
| `convolve(kernel)` | arbitrary small kernels (up to 63×63); sharpen preset |
| `blur(sigma)` | separable Gaussian, sigma up to 1000 (as sharp); cost grows with sigma, not its square |
| `composite(other, x, y, blend)` | source-over minimum; more blend modes as capacity allows |
| `extract_channel` / `flatten(bg)` | channel ops |

JPEG fast path: when the source is JPEG and the target size is ≤ ½ source,
decode at the nearest M/8 IDCT scale — a thumbnail from a 24 MP photo never
materializes the full-resolution image.

**Status**: implemented. `Image` pipelines select the scale automatically —
`from_stream(jpeg).resize(200, 150)` decodes at 1/8 — and
`Output::write_with_stats` reports which reduction was applied, so a pipeline
that expected the fast path and did not get it is diagnosable rather than
merely slow.

The choice is made by a graph rewrite (`shrink_on_load`) once the pipeline is
complete, because the useful size is the pipeline's target and that does not
exist when the source is opened. It applies only when all three hold:

- The graph has **one source**. With two, only one would shrink.
- Every op is willing to be **rescaled** (`Op::rescaled`). `crop` and
  `composite` carry coordinates in source pixels and `convolve` carries a
  kernel in pixels — a 3x3 blur over a 1/8 decode is eight times the blur
  relative to image content — so all three decline.
- Re-deriving every descriptor from the reduced source leaves the **root
  unchanged**, which is what distinguishes `resize(200, 150)`, that pins its
  output size, from a bare `flip`, that would simply emit a smaller image.

A pipeline that does not qualify decodes at full resolution rather than
failing: cropping a JPEG is a legal thing to do, and refusing it to protect an
optimization would be the wrong trade.

## API surface (Rust)

```rust
// Construction — no decode work yet
let img = Image::open(source)?;              // Source: path, bytes, mmap, reader
let img = Image::from_raw(desc, bytes)?;     // raw pixel input

// Metadata — header parse only, no pixel decode
let meta = img.metadata()?;                  // { width, height, format, pixel }

// Chaining — builds the graph, executes nothing
let g = img.resize(800, 600, Fit::Inside).modulate(m);

// Terminals — pull the graph
g.output(Format::WebP, opts).write(sink)?;   // streaming write
g.output(Format::Png, opts).bytes()?;        // Vec<u8>
```

`Image` is `Clone` (cheap; shares graph nodes) and `Send + Sync`.

## Embedding notes

- `output(format, options)` is the single encode terminal with format as
  data — host bindings can expose it directly, and unsupported formats are
  a stable, catchable error detectable at runtime.
- Path-string sources are filesystem paths; hosts exposing them to
  untrusted input must validate (arbitrary-file-read caution) — documented
  for binding authors.

## Safety and limits

- `max_pixels` (default 268 MP, Sharp-compatible, per open via
  `OpenOptions::with_limits`): checked at header parse,
  before pixel allocation. Exceeding it is an error, not a truncation.
- `max_frames` (default 10,000) and `max_animation_pixels` (frames ×
  canvas, default 2^32): checked before an animation is processed frame by
  frame (ADR-0020). One frame is held at a time, so these bound work, not
  memory. `Limits::check_animation` applies both.
- `auto_orient` (default on, `OpenOptions`): the orientation the file
  declares is applied before any op — EXIF `Orientation` in JPEG, TIFF, PNG
  (an `eXIf` chunk before `IDAT`) and WebP, `irot`/`imir` in AVIF. Decoders
  report it (`Decoder::orientation`) and never apply it themselves, so turning
  it off yields the pixels as stored; `Image::orient` applies one by hand. A
  quarter turn over a sequential source is the reverse-order exception of
  §Guarantees 1, at the shrink-on-load size when that applies.
- Cancellation (ADR-0021): `Image::with_cancel(&Cancel)` stops every run
  of a pipeline when the flag is cancelled or its deadline passes, at the
  next check — between tiles and rows, and inside every buffering codec per
  macroblock row, group, superblock row, scan or frame — with
  `ErrorCode::Cancelled`.
- Malformed input never panics and never aborts the process; all codec
  parsers are fuzzed in CI.
- Decompression bombs beyond dimensions (e.g. malicious deflate streams)
  are bounded by tile-granular allocation: the engine never allocates
  output proportional to claimed-but-undelivered input.

## Guarantees

1. **Constant memory** where the format *and pipeline order* allow. For
   pipelines whose formats stream (see table), memory is bounded by tiles in
   flight; otherwise it is bounded by the buffering codec's need, never by
   downstream ops. One documented exception: reverse-order ops (`flip`,
   `rotate`) over a sequential source buffer one full intermediate, because
   demand order and a forward-only source are incompatible (ADR-0009). The
   same pipeline over a random-access source streams in constant memory.
2. **Determinism**: identical input + pipeline + version ⇒ byte-identical
   output on every platform and backend (scalar and SIMD paths must agree
   exactly; this is CI-enforced).
3. **Laziness**: no source bytes are read before `metadata()` (header only)
   or a terminal (pixels).
4. **Error stability**: error codes are part of the public API and follow
   semver.

## Versioning

Semver. The `Op` trait, backend trait, and codec traits are `pub` but
`#[non_exhaustive]` where forward compatibility demands; kernel internals
are not public API.
