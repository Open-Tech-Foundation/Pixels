# ADR-0024: LUT-based ICC profiles, and CMYK as something to convert from

Status: Accepted · 2026-12-30 · Extends 0015

## Context
ADR-0015 converts matrix/TRC profiles and leaves the rest attached. The rest
is every CMYK profile there is, as well as scanner, printer and some display
profiles: ones that describe a device by a table (`A2B`) from its channels to
the profile connection space. CMYK JPEGs and TIFFs cannot be decoded to
anything an op can use without them.

## Decision
**What is read.** The `A2B0` tag as `lut8Type`, `lut16Type`, `lutAToBType` or
`lutBToAType`, from 3 or 4 channels, to XYZ or Lab. No library: about 400
lines in `otf-pixels-ops/src/icc/lut.rs`. `lut16Type` Lab uses the ICC v2
encoding in v4 profiles too, as §10.10 of the specification says.

**Which table.** `A2B0`, the perceptual one, whenever an RGB or CMYK profile
has it. Without it, ICC.1 §8.10 goes to the matrix and tone curves, which an
RGB profile may have and a CMYK one cannot: that is `Unsupported`. A profile
with a damaged `A2B0` is damaged; its matrix is not tried instead, which
would show other colours than its author meant without saying so.

**From there to sRGB** as in ADR-0015: sRGB's matrix, clip, sRGB's curve.
Black point compensation is not applied, so black ink on paper comes out as
the dark grey it is. lcms2 does not apply it either unless asked, or unless
the perceptual intent meets a v4 destination profile.

**Interpolation** is lcms2's: tetrahedral over three channels, and for four,
linear along the first between two tetrahedral results.

**Size.** A table's values (grid points to the power of channels, times 3)
may not exceed 4 194 304. The product is checked before the tag's length is,
and that before anything is allocated. 33 points over CMYK, the largest in
common use, are 3 557 763. Beyond it `Unconvertible::ClutTooLarge`, which as
an error is `LimitExceeded` with `Limit::IccClut`.

**CMYK pixels** are `PixelFormat::Cmyk8` and `Cmyk16`, full scale being full
ink. They exist to be converted: the graph gives them only to an op that says
`Op::accepts_cmyk`, which is `ToSrgb`, and no encoder writes them. Brightening
or blending ink amounts as if they were light would be quietly wrong.
`PixelFormat::ALL` leaves them out, being the formats ops work in.

## Reference
lcms2, through `scripts/regenerate-icc-lut-reference.py`, which also builds
the profiles. The reference's destination is a v2 sRGB profile, so that black
point compensation is off. Our result may differ by at most 1 of 255 in any
sample. On the seven fixture profiles fewer than 1% of samples differ at all,
and on the 16 table-based profiles that colord and Ghostscript install, all
of them CMYK, fewer than 0.4% do.

## Consequences
- An RGB image with a table profile is now converted on opening, where before
  its pixels were left and the profile kept.
- An RGB or grey image whose profile is damaged or too large still opens, with
  the profile attached, as before.
- `A2B1` and `A2B2` (the other intents), `D2B0` (float tables), other channel
  counts and named colours are not read.
