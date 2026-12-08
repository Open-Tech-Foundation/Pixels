//! Image diff for visual regression tests: a port of pixelmatch 8
//! (<https://github.com/mapbox/pixelmatch>, ISC), kept arithmetic for
//! arithmetic so that counts and diff images match the reference.
//!
//! Each pixel pair is compared by its OKLab HyAB distance (0 equal, 1 black
//! against white); a pair over the threshold counts as a difference unless
//! it looks like anti-aliasing in either image. The diff image shows the
//! first image faded to grey, differences in red (or the alternative
//! colour where the second image is darker) and anti-aliasing in yellow.

#![allow(
    clippy::indexing_slicing,
    reason = "offsets are bounded by width * height, checked on entry"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    reason = "byte channels and pixel indices into lookup tables, as the reference"
)]
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    reason = "the colour maths keeps the reference's names"
)]

use std::sync::OnceLock;

/// Options for [`Image::diff`](crate::Image::diff), pixelmatch's options
/// under their Rust names; the defaults are pixelmatch's.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DiffOptions {
    /// Matching threshold, 0 to 1: the largest OKLab HyAB distance (1 is
    /// black against white) at which two pixels still match. Smaller is
    /// stricter. Default 0.1.
    pub threshold: f64,
    /// Count anti-aliased pixels as differences instead of detecting and
    /// ignoring them. Default false.
    pub include_anti_aliasing: bool,
    /// Opacity of the first image under the diff image's markings. Default
    /// 0.1.
    pub alpha: f64,
    /// Colour of anti-aliased pixels in the diff image. Default yellow.
    pub anti_aliasing_colour: [u8; 3],
    /// Colour of differing pixels. Default red.
    pub diff_colour: [u8; 3],
    /// Colour of differing pixels that are darker in the second image, to
    /// tell added from removed; `None` uses `diff_colour`.
    pub diff_colour_darker: Option<[u8; 3]>,
    /// Draw only the differences, over transparency (a mask). Default
    /// false.
    pub diff_mask: bool,
    /// Blend semi-transparent pixels over a per-pixel checkerboard (true)
    /// or over white (false) when comparing. Default true.
    pub checkerboard: bool,
    /// When set, also report the most differing pixels in any N×N window
    /// ([`ImageDiff::window_max`]): a small but dense change scores high
    /// where scattered noise does not.
    pub window: Option<u32>,
    /// One byte per pixel; a non-zero byte skips that pixel. Its length
    /// must be the pixel count.
    pub ignore_mask: Option<Vec<u8>>,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            threshold: 0.1,
            include_anti_aliasing: false,
            alpha: 0.1,
            anti_aliasing_colour: [255, 255, 0],
            diff_colour: [255, 0, 0],
            diff_colour_darker: None,
            diff_mask: false,
            checkerboard: true,
            window: None,
            ignore_mask: None,
        }
    }
}

impl DiffOptions {
    /// These options with `threshold`.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    /// These options counting anti-aliased pixels as differences.
    #[must_use]
    pub fn including_anti_aliasing(mut self, include: bool) -> Self {
        self.include_anti_aliasing = include;
        self
    }

    /// These options with the diff image drawn as a mask.
    #[must_use]
    pub fn as_mask(mut self, mask: bool) -> Self {
        self.diff_mask = mask;
        self
    }

    /// These options with an N×N window maximum reported.
    #[must_use]
    pub fn with_window(mut self, size: u32) -> Self {
        self.window = Some(size);
        self
    }

    /// These options skipping the pixels `mask` marks non-zero.
    #[must_use]
    pub fn with_ignore_mask(mut self, mask: Vec<u8>) -> Self {
        self.ignore_mask = Some(mask);
        self
    }
}

/// What [`Image::diff`](crate::Image::diff) found.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ImageDiff {
    /// Pixels that differ, anti-aliasing excluded unless asked for.
    pub mismatched: u64,
    /// Pixels compared: width × height.
    pub total: u64,
    /// With [`DiffOptions::window`], the most mismatched pixels in any one
    /// window.
    pub window_max: Option<u64>,
    /// The diff image, RGBA8, the size of the inputs.
    pub image: crate::Image,
}

impl ImageDiff {
    /// Whether nothing differs.
    #[must_use]
    pub const fn is_match(&self) -> bool {
        self.mismatched == 0
    }

    /// The share of pixels that differ, 0 to 1.
    #[must_use]
    pub fn ratio(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.mismatched as f64 / self.total as f64
        }
    }
}

/// The counts [`compare`] returns.
pub(crate) struct Counts {
    pub mismatched: u64,
    pub window_max: Option<u64>,
}

/// Compare two `width` × `height` RGBA8 buffers, drawing into `output`.
/// The caller checks that all three hold `width * height * 4` bytes and the
/// ignore mask `width * height`.
pub(crate) fn compare(
    img1: &[u8],
    img2: &[u8],
    output: &mut [u8],
    width: usize,
    height: usize,
    options: &DiffOptions,
) -> Counts {
    let len = width * height;
    let word = |img: &[u8], i: usize| -> u32 {
        u32::from_le_bytes([img[i * 4], img[i * 4 + 1], img[i * 4 + 2], img[i * 4 + 3]])
    };
    let a32: Vec<u32> = (0..len).map(|i| word(img1, i)).collect();
    let b32: Vec<u32> = (0..len).map(|i| word(img2, i)).collect();
    let ignored = |i: usize| options.ignore_mask.as_ref().is_some_and(|m| m[i] != 0);
    let draw_mask = !options.diff_mask;

    if (0..len).all(|i| a32[i] == b32[i] || ignored(i)) {
        if draw_mask {
            for pos in (0..len).map(|i| i * 4) {
                draw_grey(output, pos, img1, options.alpha);
            }
        }
        return Counts {
            mismatched: 0,
            window_max: options.window.map(|_| 0),
        };
    }

    let [aa_r, aa_g, aa_b] = options.anti_aliasing_colour;
    let [diff_r, diff_g, diff_b] = options.diff_colour;
    let [alt_r, alt_g, alt_b] = options.diff_colour_darker.unwrap_or(options.diff_colour);
    let tables = tables();
    let mut diff = 0_u64;
    let mut mask = options.window.map(|_| vec![0_u8; len]);
    let (mut first_y, mut last_y) = (None, 0);

    for i in 0..len {
        let pos = i * 4;
        let delta = if a32[i] == b32[i] || ignored(i) {
            0
        } else {
            colour_delta(
                tables,
                img1,
                img2,
                pos,
                options.checkerboard,
                options.threshold,
            )
        };
        if delta != 0 {
            let (x, y) = (i % width, i / width);
            let excluded = !options.include_anti_aliasing
                && (antialiased(img1, x, y, width, height, &a32, &b32)
                    || antialiased(img2, x, y, width, height, &b32, &a32));
            if excluded {
                if draw_mask {
                    draw(output, pos, aa_r, aa_g, aa_b);
                }
                if let Some(mask) = &mut mask {
                    mask[i] = 2;
                }
            } else {
                if delta < 0 {
                    draw(output, pos, alt_r, alt_g, alt_b);
                } else {
                    draw(output, pos, diff_r, diff_g, diff_b);
                }
                if let Some(mask) = &mut mask {
                    mask[i] = 1;
                    first_y.get_or_insert(y);
                    last_y = y;
                }
                diff += 1;
            }
        } else if draw_mask {
            draw_grey(output, pos, img1, options.alpha);
        }
    }

    let window_max = match (options.window, mask, first_y) {
        (Some(size), Some(mask), Some(first_y)) => Some(window_max(
            &mask,
            width,
            height,
            size as usize,
            first_y,
            last_y,
        )),
        (Some(_), _, _) => Some(0),
        _ => None,
    };
    Counts {
        mismatched: diff,
        window_max,
    }
}

/// The most mismatched pixels (mask value 1) in any `size` × `size` window,
/// by column sums slid down the rows that can hold one.
fn window_max(
    mask: &[u8],
    width: usize,
    height: usize,
    size: usize,
    first_y: usize,
    last_y: usize,
) -> u64 {
    let n = size.max(1).min(width).min(height);
    let mut column = vec![0_i64; width];
    let (mut best, mut band) = (0_i64, 0_i64);
    let end = (height - 1).min(last_y + n - 1);
    for y in first_y..=end {
        let row = y * width;
        if y >= n {
            let leaving = (y - n) * width;
            for x in 0..width {
                let d = i64::from(mask[row + x] & 1) - i64::from(mask[leaving + x] & 1);
                column[x] += d;
                band += d;
            }
        } else {
            for x in 0..width {
                let e = i64::from(mask[row + x] & 1);
                column[x] += e;
                band += e;
            }
            if y < n - 1 {
                continue;
            }
        }
        if band <= best {
            continue;
        }
        let mut sum: i64 = column[..n - 1].iter().sum();
        for x in n - 1..width {
            sum += column[x];
            best = best.max(sum);
            sum -= column[x + 1 - n];
        }
    }
    best as u64
}

/// Whether the pixel at `(x1, y1)` of `img` is likely anti-aliasing (after
/// Vysniauskas 2009): its neighbours hold both a darker and a brighter
/// pixel, one of which sits in a flat area of both images.
fn antialiased(
    img: &[u8],
    x1: usize,
    y1: usize,
    width: usize,
    height: usize,
    a32: &[u32],
    b32: &[u32],
) -> bool {
    let x0 = x1.saturating_sub(1);
    let y0 = y1.saturating_sub(1);
    let x2 = (x1 + 1).min(width - 1);
    let y2 = (y1 + 1).min(height - 1);
    let pos4 = (y1 * width + x1) * 4;
    let centre = [img[pos4], img[pos4 + 1], img[pos4 + 2], img[pos4 + 3]];
    let mut zeroes = u32::from(x1 == x0 || x1 == x2 || y1 == y0 || y1 == y2);
    let (mut min, mut max) = (0.0_f64, 0.0_f64);
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (0, 0, 0, 0);
    for x in x0..=x2 {
        for y in y0..=y2 {
            if x == x1 && y == y1 {
                continue;
            }
            let delta = brightness_delta(img, (y * width + x) * 4, centre);
            if delta == 0.0 {
                zeroes += 1;
                if zeroes > 2 {
                    return false;
                }
            } else if delta < min {
                min = delta;
                min_x = x;
                min_y = y;
            } else if delta > max {
                max = delta;
                max_x = x;
                max_y = y;
            }
        }
    }
    if min == 0.0 || max == 0.0 {
        return false;
    }
    (many_siblings(a32, min_x, min_y, width, height)
        && many_siblings(b32, min_x, min_y, width, height))
        || (many_siblings(a32, max_x, max_y, width, height)
            && many_siblings(b32, max_x, max_y, width, height))
}

/// Whether the pixel at `(x1, y1)` has three or more identical neighbours,
/// an image edge counting as one.
fn many_siblings(img: &[u32], x1: usize, y1: usize, width: usize, height: usize) -> bool {
    let value = img[y1 * width + x1];
    let x0 = x1.saturating_sub(1);
    let y0 = y1.saturating_sub(1);
    let x2 = (x1 + 1).min(width - 1);
    let y2 = (y1 + 1).min(height - 1);
    let mut zeroes = u32::from(x1 == x0 || x1 == x2 || y1 == y0 || y1 == y2);
    for x in x0..=x2 {
        for y in y0..=y2 {
            if x == x1 && y == y1 {
                continue;
            }
            zeroes += u32::from(value == img[y * width + x]);
            if zeroes > 2 {
                return true;
            }
        }
    }
    false
}

/// Rec.601 luma difference of the neighbour at `m` against `centre`, over
/// white where either is translucent; an alpha-only change gives its sign.
fn brightness_delta(img: &[u8], m: usize, centre: [u8; 4]) -> f64 {
    let [r1, g1, b1, a1] = centre.map(f64::from);
    let (r2, g2, b2, a2) = (
        f64::from(img[m]),
        f64::from(img[m + 1]),
        f64::from(img[m + 2]),
        f64::from(img[m + 3]),
    );
    let (mut dr, mut dg, mut db) = (r1 - r2, g1 - g2, b1 - b2);
    let da = a1 - a2;
    if dr == 0.0 && dg == 0.0 && db == 0.0 && da == 0.0 {
        return 0.0;
    }
    if a1 < 255.0 || a2 < 255.0 {
        dr = (r1 * a1 - r2 * a2 - 255.0 * da) / 255.0;
        dg = (g1 * a1 - g2 * a2 - 255.0 * da) / 255.0;
        db = (b1 * a1 - b2 * a2 - 255.0 * da) / 255.0;
        let d = dr * 0.298_895_31 + dg * 0.586_622_47 + db * 0.114_482_23;
        return if d == 0.0 && da != 0.0 { da / 2.0 } else { d };
    }
    dr * 0.298_895_31 + dg * 0.586_622_47 + db * 0.114_482_23
}

/// The reference's lookup tables: sRGB byte to linear (with a 257th entry
/// for interpolation), and the cube root over 0..=1 in 4096 steps.
struct Tables {
    linear: [f64; 257],
    cbrt: Vec<f64>,
}

const CBRT_STEPS: usize = 4096;
const CBRT_EXACT: usize = 8;

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut linear = [0.0; 257];
        for (i, value) in linear.iter_mut().enumerate().take(256) {
            let c = i as f64 / 255.0;
            *value = if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        linear[256] = linear[255];
        let cbrt = (0..=CBRT_STEPS + 1)
            .map(|i| (i as f64 / CBRT_STEPS as f64).cbrt())
            .collect();
        Tables { linear, cbrt }
    })
}

impl Tables {
    /// sRGB to linear for a fractional 0..=255 channel, interpolated.
    fn linear_at(&self, x: f64) -> f64 {
        let i = x as usize;
        self.linear[i] + (self.linear[i + 1] - self.linear[i]) * (x - i as f64)
    }

    /// The cube root, interpolated except near zero where it curves hardest.
    fn cbrt_at(&self, x: f64) -> f64 {
        let t = x * CBRT_STEPS as f64;
        let i = t as usize;
        if i < CBRT_EXACT {
            return x.cbrt();
        }
        self.cbrt[i] + (self.cbrt[i + 1] - self.cbrt[i]) * (t - i as f64)
    }

    /// Cube-rooted LMS and toe-corrected lightness of linear RGB.
    fn oklab(&self, r: f64, g: f64, b: f64) -> [f64; 4] {
        let l = self.cbrt_at(0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b);
        let m = self.cbrt_at(0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b);
        let s = self.cbrt_at(0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b);
        [l, m, s, lightness(l, m, s)]
    }
}

/// 0 if the pixels at `k` are within `max_delta` (OKLab HyAB), else -1
/// where the second is lighter and 1 where it is darker.
fn colour_delta(
    tables: &Tables,
    img1: &[u8],
    img2: &[u8],
    k: usize,
    checkerboard: bool,
    max_delta: f64,
) -> i8 {
    let [r1, g1, b1, a1] = [img1[k], img1[k + 1], img1[k + 2], img1[k + 3]].map(f64::from);
    let [r2, g2, b2, a2] = [img2[k], img2[k + 1], img2[k + 2], img2[k + 3]].map(f64::from);
    let (one, two) = if a1 == 255.0 && a2 == 255.0 {
        // Byte values index the table exactly; the products sum in the
        // order the reference's per-channel tables do.
        let lin = |v: f64| tables.linear[v as usize];
        (
            tables.oklab(lin(r1), lin(g1), lin(b1)),
            tables.oklab(lin(r2), lin(g2), lin(b2)),
        )
    } else {
        let (mut rb, mut gb, mut bb) = (255.0, 255.0, 255.0);
        if checkerboard {
            let h = ((k >> 2) as u32).wrapping_mul(0x9e37_79b1);
            rb = 48.0 + 159.0 * f64::from(h >> 31);
            gb = 48.0 + 159.0 * f64::from((h >> 30) & 1);
            bb = 48.0 + 159.0 * f64::from((h >> 29) & 1);
        }
        let blend = |c: f64, a: f64, bg: f64| (c * a + bg * (255.0 - a)) / 255.0;
        let lin = |c: f64| tables.linear_at(c);
        (
            tables.oklab(
                lin(blend(r1, a1, rb)),
                lin(blend(g1, a1, gb)),
                lin(blend(b1, a1, bb)),
            ),
            tables.oklab(
                lin(blend(r2, a2, rb)),
                lin(blend(g2, a2, gb)),
                lin(blend(b2, a2, bb)),
            ),
        )
    };
    hyab_delta(
        one[3] - two[3],
        one[0] - two[0],
        one[1] - two[1],
        one[2] - two[2],
        max_delta,
    )
}

/// HyAB against `max_delta` without the square root: within iff
/// `|ΔL| <= max` and `Δa² + Δb² <= (max - |ΔL|)²`.
fn hyab_delta(d_lr: f64, dl: f64, dm: f64, ds: f64, max_delta: f64) -> i8 {
    let rest = max_delta - d_lr.abs();
    if rest >= 0.0 {
        let da = 1.977_998_495_1 * dl - 2.428_592_205 * dm + 0.450_593_709_9 * ds;
        let db = 0.025_904_037_1 * dl + 0.782_771_766_2 * dm - 0.808_675_766 * ds;
        if da * da + db * db <= rest * rest {
            return 0;
        }
    }
    if d_lr > 0.0 { -1 } else { 1 }
}

/// Ottosson's toe-corrected OKLab lightness from cube-rooted LMS.
fn lightness(l: f64, m: f64, s: f64) -> f64 {
    const K1: f64 = 0.206;
    const K2: f64 = 0.03;
    const K3: f64 = (1.0 + K1) / (1.0 + K2);
    let big_l = 0.210_454_255_3 * l + 0.793_617_785 * m - 0.004_072_046_8 * s;
    let x = K3 * big_l - K1;
    0.5 * (x + (x * x + 4.0 * K2 * K3 * big_l).sqrt())
}

fn draw(output: &mut [u8], pos: usize, r: u8, g: u8, b: u8) {
    output[pos..pos + 4].copy_from_slice(&[r, g, b, 255]);
}

/// The first image's pixel as grey, faded toward white by `alpha`.
fn draw_grey(output: &mut [u8], i: usize, img: &[u8], alpha: f64) {
    let luma = f64::from(img[i]) * 0.298_895_31
        + f64::from(img[i + 1]) * 0.586_622_47
        + f64::from(img[i + 2]) * 0.114_482_23;
    let value = 255.0 + (luma - 255.0) * alpha * f64::from(img[i + 3]) / 255.0;
    // A `Uint8Array` store truncates.
    let v = value as u8;
    draw(output, i, v, v, v);
}
