//! ThumbHash: a compact (about 25-byte) placeholder for an image, carrying
//! its colours, alpha and approximate aspect ratio.
//!
//! A port of Evan Wallace's reference implementation
//! (<https://github.com/evanw/thumbhash>, MIT), kept arithmetic for
//! arithmetic so that hashes match the reference: `f64` throughout, and
//! JavaScript's `Math.round` (half up) where it rounds. Only a term that is
//! zero in exact arithmetic, sitting on a rounding boundary, may land one
//! level apart, where this platform's `cos` and V8's differ in the last bit.

#![allow(
    clippy::indexing_slicing,
    reason = "indices are bounded by the dimensions and the validated hash length"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    reason = "the reference format quantizes small, bounded floats to bit fields"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the DCT loops index several tables by the same term, as the reference does"
)]

use std::f64::consts::PI;

use otf_pixels_core::{PixelsError, Result};

/// The largest side the encoder accepts, as in the reference: larger inputs
/// cost time and change nothing.
pub(crate) const MAX_SIDE: u32 = 100;

/// Side of the longer edge of a decoded placeholder.
const DECODED_SIDE: f64 = 32.0;

/// JavaScript's `Math.round`: halves round up.
fn round(value: f64) -> f64 {
    (value + 0.5).floor()
}

/// The AC coefficient count of an `nx` by `ny` channel: the triangle of
/// `(cx, cy)` with `cx * ny < nx * (ny - cy)`, less the DC term.
fn ac_count(nx: usize, ny: usize) -> usize {
    (0..ny)
        .map(|cy| (0..).take_while(|cx| cx * ny < nx * (ny - cy)).count())
        .sum::<usize>()
        - 1
}

/// Encode `width` by `height` RGBA8 pixels (not premultiplied), each side at
/// most [`MAX_SIDE`], to a ThumbHash.
pub(crate) fn encode(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return Err(PixelsError::invalid_argument(
            "thumbhash",
            format!("{width}x{height} must be 1..=100 on each side"),
        ));
    }
    let (w, h) = (width as usize, height as usize);
    if rgba.len() != w * h * 4 {
        return Err(PixelsError::invalid_argument(
            "thumbhash",
            format!("{} bytes is not {w}x{h} RGBA8", rgba.len()),
        ));
    }

    // The average colour, weighted by alpha.
    let (mut avg_r, mut avg_g, mut avg_b, mut avg_a) = (0.0, 0.0, 0.0, 0.0);
    for pixel in rgba.chunks_exact(4) {
        let alpha = pixel[3] as f64 / 255.0;
        avg_r += alpha / 255.0 * pixel[0] as f64;
        avg_g += alpha / 255.0 * pixel[1] as f64;
        avg_b += alpha / 255.0 * pixel[2] as f64;
        avg_a += alpha;
    }
    if avg_a > 0.0 {
        avg_r /= avg_a;
        avg_g /= avg_a;
        avg_b /= avg_a;
    }

    let has_alpha = avg_a < (w * h) as f64;
    let l_limit = if has_alpha { 5.0 } else { 7.0 };
    let longest = w.max(h) as f64;
    let lx = round(l_limit * w as f64 / longest).max(1.0) as usize;
    let ly = round(l_limit * h as f64 / longest).max(1.0) as usize;

    // RGBA to LPQA, composited over the average colour.
    let count = w * h;
    let (mut l, mut p, mut q, mut a) = (
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
        Vec::with_capacity(count),
    );
    for pixel in rgba.chunks_exact(4) {
        let alpha = pixel[3] as f64 / 255.0;
        let r = avg_r * (1.0 - alpha) + alpha / 255.0 * pixel[0] as f64;
        let g = avg_g * (1.0 - alpha) + alpha / 255.0 * pixel[1] as f64;
        let b = avg_b * (1.0 - alpha) + alpha / 255.0 * pixel[2] as f64;
        l.push((r + g + b) / 3.0);
        p.push((r + g) / 2.0 - b);
        q.push(r - g);
        a.push(alpha);
    }

    let (l_dc, l_ac, l_scale) = encode_channel(&l, lx.max(3), ly.max(3), w, h);
    let (p_dc, p_ac, p_scale) = encode_channel(&p, 3, 3, w, h);
    let (q_dc, q_ac, q_scale) = encode_channel(&q, 3, 3, w, h);

    let is_landscape = w > h;
    let header24 = round(63.0 * l_dc) as u32
        | (round(31.5 + 31.5 * p_dc) as u32) << 6
        | (round(31.5 + 31.5 * q_dc) as u32) << 12
        | (round(31.0 * l_scale) as u32) << 18
        | u32::from(has_alpha) << 23;
    let header16 = (if is_landscape { ly } else { lx }) as u32
        | (round(63.0 * p_scale) as u32) << 3
        | (round(63.0 * q_scale) as u32) << 9
        | u32::from(is_landscape) << 15;
    let mut hash = vec![
        header24 as u8,
        (header24 >> 8) as u8,
        (header24 >> 16) as u8,
        header16 as u8,
        (header16 >> 8) as u8,
    ];

    let mut channels = vec![l_ac, p_ac, q_ac];
    if has_alpha {
        let (a_dc, a_ac, a_scale) = encode_channel(&a, 5, 5, w, h);
        hash.push(round(15.0 * a_dc) as u8 | (round(15.0 * a_scale) as u8) << 4);
        channels.push(a_ac);
    }

    // The AC terms, four bits each, low nibble first.
    let start = hash.len();
    for (index, factor) in channels.iter().flatten().enumerate() {
        let at = start + index / 2;
        if at == hash.len() {
            hash.push(0);
        }
        hash[at] |= (round(15.0 * factor) as u8) << ((index & 1) * 4);
    }
    Ok(hash)
}

/// The DCT of `channel` into its DC term, its AC terms normalized to
/// `0..=1`, and the scale that undoes the normalization.
fn encode_channel(
    channel: &[f64],
    nx: usize,
    ny: usize,
    w: usize,
    h: usize,
) -> (f64, Vec<f64>, f64) {
    let (mut dc, mut ac, mut scale) = (0.0, Vec::new(), 0.0_f64);
    let mut fx = vec![0.0; w];
    for cy in 0..ny {
        let mut cx = 0;
        while cx * ny < nx * (ny - cy) {
            for (x, f) in fx.iter_mut().enumerate() {
                *f = (PI / w as f64 * cx as f64 * (x as f64 + 0.5)).cos();
            }
            let mut f = 0.0;
            for y in 0..h {
                let fy = (PI / h as f64 * cy as f64 * (y as f64 + 0.5)).cos();
                for x in 0..w {
                    f += channel[x + y * w] * fx[x] * fy;
                }
            }
            f /= (w * h) as f64;
            if cx > 0 || cy > 0 {
                ac.push(f);
                scale = scale.max(f.abs());
            } else {
                dc = f;
            }
            cx += 1;
        }
    }
    if scale > 0.0 {
        for f in &mut ac {
            *f = 0.5 + 0.5 / scale * *f;
        }
    }
    (dc, ac, scale)
}

/// A hash's header fields.
struct Header {
    l_dc: f64,
    p_dc: f64,
    q_dc: f64,
    l_scale: f64,
    p_scale: f64,
    q_scale: f64,
    has_alpha: bool,
    /// Luminance terms across and down, as stored (1..=7).
    lx: usize,
    ly: usize,
}

fn malformed(detail: impl Into<String>) -> PixelsError {
    PixelsError::malformed("ThumbHash", detail)
}

fn header(hash: &[u8]) -> Result<Header> {
    if hash.len() < 5 {
        return Err(malformed(format!(
            "{} bytes is shorter than the header",
            hash.len()
        )));
    }
    let header24 = u32::from(hash[0]) | u32::from(hash[1]) << 8 | u32::from(hash[2]) << 16;
    let header16 = u32::from(hash[3]) | u32::from(hash[4]) << 8;
    let has_alpha = header24 >> 23 != 0;
    let is_landscape = header16 >> 15 != 0;
    let stored = (header16 & 7) as usize;
    let limit = if has_alpha { 5 } else { 7 };
    let (lx, ly) = if is_landscape {
        (limit, stored)
    } else {
        (stored, limit)
    };
    if stored == 0 {
        return Err(malformed("the luminance size is 0"));
    }
    Ok(Header {
        l_dc: (header24 & 63) as f64 / 63.0,
        p_dc: ((header24 >> 6) & 63) as f64 / 31.5 - 1.0,
        q_dc: ((header24 >> 12) & 63) as f64 / 31.5 - 1.0,
        l_scale: ((header24 >> 18) & 31) as f64 / 31.0,
        p_scale: ((header16 >> 3) & 63) as f64 / 63.0,
        q_scale: ((header16 >> 9) & 63) as f64 / 63.0,
        has_alpha,
        lx,
        ly,
    })
}

/// The approximate aspect ratio (width over height) `hash` records.
///
/// # Errors
///
/// [`PixelsError::Malformed`] if the header is short or invalid.
pub(crate) fn aspect_ratio(hash: &[u8]) -> Result<f64> {
    let header = header(hash)?;
    Ok(header.lx as f64 / header.ly as f64)
}

/// Decode `hash` to a placeholder image: width, height (the longer side 32)
/// and RGBA8 pixels, not premultiplied.
pub(crate) fn decode(hash: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let header = header(hash)?;
    let lx = header.lx.max(3);
    let ly = header.ly.max(3);
    let has_alpha = header.has_alpha;
    let start = if has_alpha { 6 } else { 5 };
    let terms = ac_count(lx, ly) + 2 * ac_count(3, 3) + if has_alpha { ac_count(5, 5) } else { 0 };
    let needed = start + terms.div_ceil(2);
    if hash.len() < needed {
        return Err(malformed(format!(
            "{} bytes is shorter than the {needed} its header implies",
            hash.len()
        )));
    }
    let (a_dc, a_scale) = if has_alpha {
        ((hash[5] & 15) as f64 / 15.0, (hash[5] >> 4) as f64 / 15.0)
    } else {
        (1.0, 0.0)
    };

    // The AC terms; colour is boosted 1.25x against quantization, as in the
    // reference.
    let mut index = 0;
    let mut channel = |nx: usize, ny: usize, scale: f64| {
        let mut ac = Vec::with_capacity(ac_count(nx, ny));
        for cy in 0..ny {
            let mut cx = usize::from(cy == 0);
            while cx * ny < nx * (ny - cy) {
                let nibble = (hash[start + index / 2] >> ((index & 1) * 4)) & 15;
                ac.push((nibble as f64 / 7.5 - 1.0) * scale);
                index += 1;
                cx += 1;
            }
        }
        ac
    };
    let l_ac = channel(lx, ly, header.l_scale);
    let p_ac = channel(3, 3, header.p_scale * 1.25);
    let q_ac = channel(3, 3, header.q_scale * 1.25);
    let a_ac = if has_alpha {
        channel(5, 5, a_scale)
    } else {
        Vec::new()
    };

    let ratio = header.lx as f64 / header.ly as f64;
    let (w, h) = if ratio > 1.0 {
        (DECODED_SIDE, round(DECODED_SIDE / ratio))
    } else {
        (round(DECODED_SIDE * ratio), DECODED_SIDE)
    };
    let (width, height) = (w as usize, h as usize);
    let mut rgba = Vec::with_capacity(width * height * 4);
    let (mut fx, mut fy) = ([0.0; 7], [0.0; 7]);
    let nx = lx.max(if has_alpha { 5 } else { 3 });
    let ny = ly.max(if has_alpha { 5 } else { 3 });
    for y in 0..height {
        for (cy, f) in fy.iter_mut().enumerate().take(ny) {
            *f = (PI / h * (y as f64 + 0.5) * cy as f64).cos();
        }
        for x in 0..width {
            for (cx, f) in fx.iter_mut().enumerate().take(nx) {
                *f = (PI / w * (x as f64 + 0.5) * cx as f64).cos();
            }
            let (mut l, mut p, mut q, mut a) = (header.l_dc, header.p_dc, header.q_dc, a_dc);

            let mut j = 0;
            for cy in 0..ly {
                let fy2 = fy[cy] * 2.0;
                let mut cx = usize::from(cy == 0);
                while cx * ly < lx * (ly - cy) {
                    l += l_ac[j] * fx[cx] * fy2;
                    j += 1;
                    cx += 1;
                }
            }
            let mut j = 0;
            for cy in 0..3 {
                let fy2 = fy[cy] * 2.0;
                for cx in usize::from(cy == 0)..3 - cy {
                    let f = fx[cx] * fy2;
                    p += p_ac[j] * f;
                    q += q_ac[j] * f;
                    j += 1;
                }
            }
            if has_alpha {
                let mut j = 0;
                for cy in 0..5 {
                    let fy2 = fy[cy] * 2.0;
                    for cx in usize::from(cy == 0)..5 - cy {
                        a += a_ac[j] * fx[cx] * fy2;
                        j += 1;
                    }
                }
            }

            let b = l - 2.0 / 3.0 * p;
            let r = (3.0 * l - b + q) / 2.0;
            let g = r - q;
            // `as u8` truncates, as a `Uint8Array` store does.
            for value in [r, g, b, a] {
                rgba.push((255.0 * value.min(1.0)).max(0.0) as u8);
            }
        }
    }
    Ok((width as u32, height as u32, rgba))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn ac_counts_match_the_reference_triangles() {
        assert_eq!(ac_count(3, 3), 5);
        assert_eq!(ac_count(5, 5), 14);
        assert_eq!(ac_count(7, 7), 27);
    }

    #[test]
    fn encode_rejects_bad_sizes() {
        assert!(encode(0, 1, &[]).is_err());
        assert!(encode(101, 1, &[0; 404]).is_err());
        assert!(encode(2, 2, &[0; 15]).is_err());
    }

    #[test]
    fn decode_rejects_short_and_invalid_hashes() {
        assert!(decode(&[]).is_err());
        assert!(decode(&[0; 4]).is_err());
        let hash = encode(2, 2, &[200; 16]).unwrap();
        assert!(decode(&hash[..hash.len() - 1]).is_err());
        // A stored luminance size of 0 is never written.
        let mut zero = hash.clone();
        zero[3] &= !7;
        assert!(decode(&zero).is_err());
    }

    #[test]
    fn opaque_and_transparent_hashes_have_their_lengths() {
        // 5 header + (27 + 5 + 5) / 2 rounded up.
        assert_eq!(encode(4, 4, &[255; 64]).unwrap().len(), 24);
        // 6 header + (14 + 5 + 5 + 14) / 2.
        assert_eq!(encode(4, 4, &[0; 64]).unwrap().len(), 25);
    }
}
