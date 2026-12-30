# ADR-0025: CMYK files become sRGB on opening, and say how

Status: Accepted · 2026-12-30, unusable profiles revised the same day · Builds on 0024

## Context
JPEG and TIFF files made for print hold ink amounts, not light. They were
refused. With ADR-0024 a CMYK profile can be converted through, which leaves
three questions: what the four stored numbers mean, what to do when there is
no profile, and what to do when the profile cannot be used.

What others do, from their source (read 2026-12-30):

| | Stored values | No profile | A profile that is not CMYK |
|---|---|---|---|
| libvips (sharp) | every CMYK JPEG is inverted; `jpeg2vips.c` ignores the Adobe marker on purpose | sharp converts from libvips' built-in CMYK profile (`pipeline.cc`, `input_profile "cmyk"`), or without lcms by formula (`CMYK2XYZ.c`) | sharp logs a warning |
| Chrome | every CMYK JPEG is inverted (`SkSwizzler.cpp`, `SkJpegCodec.cpp`) | `R = C × K / 255` on the inverted values | ignored (Blink's `jpeg_image_decoder.cc`) |
| libjpeg | as stored; Adobe transform 0 is CMYK, 2 is YCCK, any other is taken as YCCK | — | — |

## Decision
**On opening, always.** `Image::open` gives `Rgb8` or `Rgb16` for a CMYK
file, with `OpenOptions::to_srgb` on or off, since no op works on inks. The
result carries no profile, so no output does either: the profile describes
inks, and the pixels are sRGB. `SourceMetadata` keeps the file's, with
`colour_space` `Cmyk`.

**Stored values.** A four-component JPEG is inverted, 255 being no ink, with
an Adobe marker or without, as libvips, Chrome and Pillow read them. The
marker's transform says CMYK (0) or YCCK (anything else), and without a marker
it is CMYK. TIFF's `Separated` is stored plain, as TIFF 6.0 §16 has it.

**With a CMYK profile**: through it (ADR-0024).

**Without one**: Chrome's formula, `R = (1 − C)(1 − K)` and so on, taken as
sRGB. It is an assumption and is reported as one:
`SourceMetadata::cmyk_conversion` is `CmykConversion::Formula`, where a
converted profile gives `Profile`. We do not follow sharp here. Its answer
needs a press profile shipped inside the library, a hundred kilobytes or more
under someone's licence, and is as much a guess: which press is not in the
file either. The formula makes pure inks brighter than print does. A caller
who knows the press can decode with `JpegDecoder` or `TiffDecoder`, declare
its profile with `Image::with_icc_profile`, and call `Image::to_srgb`.

**With a profile of another colour space** (sRGB left on a CMYK file): as
without one, as Chrome does.

**With a CMYK profile that cannot be used** (damaged, without a perceptual
table, or with one over ADR-0024's limit): by the formula too, so the file
still opens. `cmyk_conversion` is `Formula`, and
`SourceMetadata::cmyk_profile_error` says why: `Malformed`, `Unsupported`, or
`ClutTooLarge` with the size asked for and the limit, for which nothing was
allocated. `SourceMetadata::icc` keeps the profile. Unlike an RGB image's
unconverted profile it does not stay with the pixels, which it does not
describe. This was first an error, on the ground that a fallback shows wrong
colours silently; with the field it is not silent, and an image is of more
use than none.

## Consequences
- `read_jpeg_header`'s `inverted()` goes by the marker alone, as PDF readers
  do. `ink_inversion()` says what the decoder does, `Marked` or `Assumed`, so
  that a PDF embedding the file can invert where Pixels does.
- Writing CMYK is not offered, nor TIFF with spot colours, alpha beside CMYK,
  or inks other than CMYK (`InkSet` 2).
- Our ink amounts are within 1 of libjpeg-turbo's for CMYK and 2 for YCCK, as
  undoing the transform multiplies a step of chroma by up to 1.77. On the same
  inks our colours are within 1 of lcms2's. From file to sRGB the two add up,
  to 5 at most in fewer than 1% of the fixtures' samples.
