# ADR-0026: PNG drops a full alpha, and filters only where that helps

Status: Accepted · 2026-12-30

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
   - If under half the pixels are the same as the one to the left or above,
     it is filtered. That is photographs and noise, where filters always won.
   - Levels 4-8 compress a sample both ways at the output's level: 48 rows of
     every 192, from the middle of each 192. No filter is used if that makes
     the sample over 5% smaller. An image of 96 rows or fewer is compressed
     whole, both ways, and the smaller kept.
   - Level 9 compresses every image whole, both ways, and keeps the smaller,
     so the choice never makes a file larger there.

### The sample's level

A sample at a fast level would cost less, but does not choose the same. On 31
known pictures (the three of `tsr bench:png`, TreeFrame's 21 goldens and
Pixels' 7 of `draw`) and 149 other PNGs, against a sample at the output's
level 7:

| Sample at level | Known: other choice | Known: total size | Others: other choice | Others: total size |
|---|---:|---:|---:|---:|
| 1 | 5 | +1.4% | 7 | +0.5% |
| 2 | 4 | +1.2% | 8 | +0.5% |
| 3 | 1 | +0.3% | 3 | +0.3% |

Every other choice was to filter where no filter is 7-28% smaller, among them
the `bench:png` card, `icons` and `tables`. The fast levels' short searches
miss the repeats that the choice is about. So the sample is at the output's
level.

Smaller samples were tried too. 48 rows in 288 or 384, and 32 in 192 or 256,
picked no filter where it was 3-27% larger on a few pictures; 64 in 512 did
not at level 7, but missed 3 of the known pictures and 17 of the others.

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
  | `shadow-card` | 47,042 | 44,335 | 41,334 | 38,683 | 41,168 | 38,620 |
  | `social-card` | 137,426 | 127,669 | 83,696 | 56,008 | 84,133 | 54,393 |
  | `span-blocks` | 15,772 | 15,192 | 14,204 | 11,019 | 14,246 | 10,862 |
  | `span-icons` | 17,587 | 16,894 | 16,162 | 12,873 | 16,210 | 12,645 |
  | `span-images` | 18,702 | 17,607 | 16,036 | 14,268 | 16,098 | 14,072 |
  | `tables` | 29,558 | 28,711 | 28,188 | 23,690 | 28,295 | 23,133 |
  | **The 21 goldens** | **1,111,376** | **1,057,427** | **946,732** | **798,537** | **940,019** | **788,547** |

  At level 7 the goldens are 15.7% smaller in all, and none is larger. Pixels'
  own `draw` goldens keep their size. The goldens are TreeFrame's at commit
  `2182d5b`.
- Times in ms, single-threaded, i7-8700K, both encoders built for x86-64-v3:
  `tsr bench:png` on an idle machine, 2026-12-31, the mean of two runs of
  each. ADR-0023's were not built for x86-64-v3, so they do not compare.

  | Picture | Level 1 | | Level 7 (default) | | Level 9 | |
  |---|---:|---:|---:|---:|---:|---:|
  | | before | after | before | after | before | after |
  | `bench:png` card | 3.2 | 3.3 | 11.6 | 14.0 | 19.8 | 30.1 |
  | `bench:png` photo | 14.8 | 14.5 | 138.9 | 140.8 | 162.8 | 224.5 |
  | `bench:png` overlay | 5.1 | 5.3 | 37.4 | 52.2 | 95.3 | 120.3 |
  | `article` | 2.1 | 2.1 | 6.3 | 6.8 | 10.8 | 15.1 |
  | `badge` | 1.1 | 1.1 | 3.2 | 3.7 | 5.7 | 7.7 |
  | `blend-modes` | 2.4 | 2.3 | 7.8 | 8.6 | 15.9 | 18.5 |
  | `browser-defaults` | 2.9 | 2.9 | 8.4 | 10.3 | 13.6 | 21.2 |
  | `cast-shadows` | 2.0 | 1.9 | 6.8 | 9.1 | 10.9 | 14.1 |
  | `certificate` | 3.7 | 3.6 | 11.8 | 14.9 | 18.4 | 27.9 |
  | `icons` | 2.2 | 2.2 | 6.8 | 8.4 | 12.8 | 21.7 |
  | `inline-boxes` | 1.2 | 1.1 | 3.5 | 3.8 | 6.3 | 8.8 |
  | `inset-shadows` | 1.1 | 1.1 | 3.4 | 4.0 | 5.7 | 8.1 |
  | `invoice` | 4.1 | 4.0 | 12.5 | 14.7 | 19.7 | 29.7 |
  | `masks` | 4.2 | 3.8 | 22.6 | 27.2 | 50.4 | 49.5 |
  | `radial-gradients` | 3.7 | 3.3 | 23.5 | 27.2 | 59.8 | 55.3 |
  | `report` | 4.0 | 4.0 | 12.4 | 15.6 | 19.5 | 31.1 |
  | `scheme-card-dark` | 0.8 | 0.8 | 2.1 | 2.7 | 3.5 | 5.2 |
  | `scheme-card-light` | 0.8 | 0.8 | 2.0 | 2.6 | 3.3 | 5.2 |
  | `shadow-card` | 2.0 | 1.9 | 7.6 | 9.2 | 15.8 | 19.8 |
  | `social-card` | 5.1 | 5.0 | 22.2 | 20.8 | 56.8 | 59.3 |
  | `span-blocks` | 0.8 | 0.7 | 2.0 | 2.5 | 3.5 | 5.0 |
  | `span-icons` | 0.8 | 0.7 | 2.0 | 2.6 | 3.6 | 5.2 |
  | `span-images` | 0.9 | 0.8 | 2.2 | 2.8 | 3.9 | 5.7 |
  | `tables` | 1.4 | 1.3 | 4.1 | 5.2 | 7.2 | 10.6 |
  | **The 21 goldens** | **47.1** | **45.4** | **173.5** | **202.7** | **347.3** | **425.0** |

  In all, the goldens take 14% less time at level 3, and 19% more at 6, 17%
  more at 7 and 22% more at 9. **The default level is slower**, not faster: compressing a
  quarter of the rows twice costs more than leaving out the filters and the
  alpha saves, except on the largest flat picture, `social-card`. A picture that
  is sampled and then filtered pays the most, up to 40% on the translucent
  overlay; one that is not flat, like the photo, pays next to nothing. Level 9
  compresses everything twice.
- An opaque `Rgba8`, `Rgba16` or `GrayA8` image decodes as `Rgb8`, `Rgb16` or
  `Gray8`. The pixels are the same.
- A sink gets nothing before `finish`, and rows are filtered there, no longer
  while others are still being computed.
- At levels 1-3, whose filters are sampled, RGB can come out larger than RGBA
  did. Of the goldens `browser-defaults` does by 5.9% at level 1 and 2.2% at
  level 3, and `certificate` by 1.2% at level 1. Of 232 other PNGs three did at level 1, by up to
  11%, and none at level 3. From level 4 none was, by more than 1%.
- What we gave up: a choice for each row, or by part of the image, for
  pictures that are part artwork and part photograph.
