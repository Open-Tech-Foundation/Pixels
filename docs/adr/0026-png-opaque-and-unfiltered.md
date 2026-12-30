# ADR-0026: PNG drops a full alpha, and filters only where that helps

Status: Accepted · 2026-12-31

## Context

Renderers hand over RGBA whether or not anything is translucent, and the PNG
encoder wrote it as such, where the WebP and AVIF encoders drop an alpha
channel that is full everywhere. And from level 4 it tried all five filters on
every row (ADR-0023), by a sum that says how close to zero a row gets, not how
well it repeats. In flat artwork (text, icons, tables) copies of a shape are
what compresses, and filters chosen row by row tell the copies apart: with no
filter such files are often 10-25% smaller. On other pictures no filter is
much worse, seven times the size on a translucent overlay.

## Decision

1. **Nothing is written until `finish`.** Both questions depend on every
   pixel. `write_header` checks its arguments; rows are kept as they come, in
   the memory that filtered rows took before; `finish` writes the file.
2. **If every alpha is full, the image is written without it**, at every
   level: RGBA as RGB, 8 and 16-bit, and grey with alpha as grey. The pixels
   are packed and filtered in place.
3. **From level 4, each image is written with ADR-0023's filters or with
   none:**
   - Level 9 compresses every image whole, both ways, and keeps the smaller.
   - At levels 4-8, if under half the pixels are the same as the one to the
     left or above, it is filtered, and compressed once. That is photographs
     and noise, where filters nearly always win, thumbnails among them.
   - Otherwise an image of 256 rows or fewer is compressed whole, both ways,
     and the smaller kept. So one of so few rows is never larger than with
     filters, nor is any at level 9.
   - Otherwise a sample is compressed both ways, **at the output's level**:
     64 rows of every 512, from the middle of each 512, or of the image if
     that is shorter. No filter is used if that makes the sample over 5%
     smaller.

### The sample's level

Every run behind this decision compressed the sample at the output's level, 6
for level 6 and 7 for level 7; none used level 1 or 2 for it. A fast level
would cost less, but does not choose the same. For output at level 7, on
the pictures of over 256 rows among the three of `tsr bench:png`,
TreeFrame's 21 goldens and Pixels' 7 of `draw` (21 known pictures), and 136
other PNGs:

| Sample at level | Known: other choice | Known: total size | Others: other choice | Others: total size |
|---|---:|---:|---:|---:|
| 1 | 2 | +0.5% | 9 | +0.7% |
| 2 | 3 | +0.7% | 9 | +0.6% |
| 3 | 2 | +0.3% | 3 | +0.2% |

Every other choice was to filter. That was right once, for `shadow-card`;
elsewhere it made files up to 28% larger, among them `icons`, `tables` and the
`bench:png` card. The fast levels' short searches miss the repeats that the
choice is about.

### The sample's size

- 48 rows of every 192 was built first. It chose best for every known picture,
  but compresses a quarter of the rows twice, which made the default level
  slower than before. 64 of 512 is half as much or less on a tall image.
- From the middle of 512 rows and no less, images of 129-224 rows would have
  had no sample, so on a shorter image it is from the image's middle.
- One band can mislead. A 256-row icon came out 17% larger for it, so images
  of so few rows are not sampled.
- 48 rows in 288 or 384, and 32 in 192 or 256, picked no filter where it was
  3-27% larger on more pictures.

## Consequences

- Sizes in bytes, before (0.11.0) and after:

  | Picture | Level 1 | | Level 7 (default) | | Level 9 | |
  |---|---:|---:|---:|---:|---:|---:|
  | | before | after | before | after | before | after |
  | `bench:png` card | 54,271 | 54,052 | 47,912 | 38,949 | 47,535 | 38,426 |
  | `bench:png` photo | 931,911 | 931,911 | 885,398 | 885,398 | 885,519 | 885,519 |
  | `bench:png` overlay | 103,196 | 103,196 | 64,764 | 64,764 | 61,076 | 61,076 |
  | `article` | 50,680 | 50,847 | 45,667 | 36,717 | 45,662 | 36,676 |
  | `badge` | 28,871 | 28,670 | 26,018 | 21,057 | 26,019 | 20,908 |
  | `blend-modes` | 61,921 | 57,429 | 44,966 | 42,007 | 44,639 | 41,786 |
  | `browser-defaults` | 46,799 | 49,572 | 44,668 | 39,255 | 44,734 | 39,122 |
  | `cast-shadows` | 57,661 | 53,056 | 53,170 | 49,251 | 53,167 | 49,208 |
  | `certificate` | 55,444 | 56,082 | 52,529 | 42,339 | 52,693 | 42,348 |
  | `icons` | 56,744 | 56,747 | 53,837 | 41,524 | 53,131 | 40,792 |
  | `inline-boxes` | 35,695 | 33,908 | 32,981 | 27,252 | 33,042 | 27,149 |
  | `inset-shadows` | 21,420 | 19,959 | 19,609 | 18,183 | 19,745 | 18,290 |
  | `invoice` | 84,073 | 83,785 | 80,467 | 64,180 | 80,629 | 64,028 |
  | `masks` | 134,081 | 121,468 | 113,169 | 105,261 | 110,999 | 103,764 |
  | `radial-gradients` | 118,950 | 102,987 | 90,016 | 79,778 | 85,026 | 76,760 |
  | `report` | 67,454 | 67,101 | 65,862 | 55,990 | 66,180 | 54,990 |
  | `scheme-card-dark` | 12,816 | 12,828 | 12,142 | 9,676 | 12,135 | 9,482 |
  | `scheme-card-light` | 12,680 | 12,580 | 12,011 | 9,526 | 12,068 | 9,519 |
  | `shadow-card` | 47,042 | 44,335 | 41,334 | 40,917 | 41,168 | 38,620 |
  | `social-card` | 137,426 | 127,669 | 83,696 | 56,008 | 84,133 | 54,393 |
  | `span-blocks` | 15,772 | 15,192 | 14,204 | 11,019 | 14,246 | 10,862 |
  | `span-icons` | 17,587 | 16,894 | 16,162 | 12,873 | 16,210 | 12,645 |
  | `span-images` | 18,702 | 17,607 | 16,036 | 14,698 | 16,098 | 14,072 |
  | `tables` | 29,558 | 28,711 | 28,188 | 23,690 | 28,295 | 23,133 |
  | **The 21 goldens** | **1,111,376** | **1,057,427** | **946,732** | **801,201** | **940,019** | **788,547** |

  At level 7 the goldens are 15.4% smaller in all, and none is larger. Pixels'
  own `draw` goldens keep their size. The goldens are TreeFrame's at commit
  `2182d5b`.
- Times are to be added from a full `tsr bench:png` on an idle machine. What
  is known without: a picture that is sampled pays for up to a quarter of its
  rows twice, and less the taller it is; a flat one of 256 rows or
  fewer, and any at level 9, is compressed twice. Photographs are compressed
  once.
- Above 256 rows, a sample can still choose wrongly. At level 7 it did for one
  known picture: `shadow-card` is 5.8% larger than with filters, though
  smaller than before, as it has no alpha now. Of the 136 others none was
  over 1% larger than with filters, and 16 missed a saving of over 5%.
- An opaque `Rgba8`, `Rgba16` or `GrayA8` image decodes as `Rgb8`, `Rgb16` or
  `Gray8`. The pixels are the same.
- A sink gets nothing before `finish`, and rows are filtered there, no longer
  while others are still being computed.
- At levels 1-3, whose filters are sampled, RGB can come out larger than RGBA
  did. Of the goldens `browser-defaults` does by 5.9% at level 1 and 2.2% at
  level 3, and `certificate` by 1.2% at level 1. Of 232 other PNGs three did
  by more than 1% at level 1, one of them by 11%, and none at level 3. From
  level 4 no picture was larger than before.
- What we gave up: a choice for each row, or by part of the image, for
  pictures that are part artwork and part photograph.
