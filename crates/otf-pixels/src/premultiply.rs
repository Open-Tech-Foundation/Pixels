//! Premultiplied alpha in linear light, as renderers that blend in linear
//! light (otf-2d-engine among them) take and give 8-bit pixels.
//!
//! Each colour byte is the sRGB encoding of (linear colour × alpha); alpha
//! is linear. This is not the usual "sRGB byte × alpha": the two agree on
//! opaque pixels and differ on translucent ones (white at 50% is 188 here,
//! 128 there). The arithmetic is the engine's, in `f32`: its exact
//! 256-entry sRGB decode, alpha as `a / 255`, and an encode rounded to
//! nearest. Both directions are 256 × 256 tables built once.

#![allow(
    clippy::indexing_slicing,
    reason = "table indices are bytes, rows are bounded by the checked stride"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "quantizing unit floats to bytes, as the engine does"
)]

use std::sync::OnceLock;

use otf_pixels_core::{PixelsError, Result};

/// Where the colour channels sit in a 4-byte pixel; alpha is always last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChannelOrder {
    /// Red, green, blue, alpha.
    #[default]
    Rgba,
    /// Blue, green, red, alpha.
    Bgra,
}

/// 8-bit pixels with linear-light premultiplied alpha, ready to lend to a
/// renderer as `(pixels, width, height, stride, order)` without a copy.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PremultipliedPixels {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes from one row's start to the next's: `width * 4`.
    pub stride: usize,
    /// Channel order.
    pub order: ChannelOrder,
    /// The pixels, `stride * height` bytes.
    pub pixels: Vec<u8>,
}

/// sRGB transfer, decode, as the engine's exact table holds it.
fn decode(c: u8) -> f32 {
    let e = f64::from(c) / 255.0;
    (if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }) as f32
}

/// sRGB transfer, encode to a byte: the engine's `linear_to_srgb8`.
fn encode(linear: f32) -> u8 {
    if linear.is_nan() || linear <= 0.0 {
        return 0;
    }
    if linear >= 1.0 {
        return 255;
    }
    let encoded = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0 + 0.5) as u8
}

/// `[alpha][byte]` tables, 64 KiB each.
struct Tables {
    premultiply: Vec<u8>,
    unpremultiply: Vec<u8>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let linear: Vec<f32> = (0..=255).map(decode).collect();
        let mut premultiply = vec![0; 256 * 256];
        let mut unpremultiply = vec![0; 256 * 256];
        for a in 1..256 {
            let alpha = a as f32 * (1.0 / 255.0);
            for c in 0..256 {
                premultiply[a * 256 + c] = encode(linear[c] * alpha);
                unpremultiply[a * 256 + c] = encode(linear[c] / alpha);
            }
        }
        Tables {
            premultiply,
            unpremultiply,
        }
    })
}

/// Straight-alpha RGBA8 to linear-premultiplied pixels in `order`.
pub(crate) fn premultiply(
    width: u32,
    height: u32,
    mut rgba: Vec<u8>,
    order: ChannelOrder,
) -> PremultipliedPixels {
    let table = &tables().premultiply;
    for pixel in rgba.chunks_exact_mut(4) {
        let row = usize::from(pixel[3]) * 256;
        let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(|c| table[row + usize::from(c)]);
        let [first, third] = match order {
            ChannelOrder::Rgba => [r, b],
            ChannelOrder::Bgra => [b, r],
        };
        pixel[0] = first;
        pixel[1] = g;
        pixel[2] = third;
    }
    PremultipliedPixels {
        width,
        height,
        stride: width as usize * 4,
        order,
        pixels: rgba,
    }
}

/// Linear-premultiplied pixels (rows `stride` apart, in `order`) to packed
/// straight-alpha RGBA8. Alpha 0 becomes transparent black; a colour above
/// its alpha, which premultiplied data cannot hold, clamps to 255.
pub(crate) fn unpremultiply(
    width: u32,
    height: u32,
    stride: usize,
    order: ChannelOrder,
    pixels: &[u8],
) -> Result<Vec<u8>> {
    let row_bytes = width as usize * 4;
    let needed = match height as usize {
        0 => Some(0),
        rows => stride
            .checked_mul(rows - 1)
            .and_then(|n| n.checked_add(row_bytes)),
    };
    if stride < row_bytes {
        return Err(PixelsError::invalid_argument(
            "stride",
            format!("{stride} is less than a row of {row_bytes} bytes"),
        ));
    }
    let Some(needed) = needed.filter(|&n| n <= pixels.len()) else {
        return Err(PixelsError::invalid_argument(
            "pixels",
            format!(
                "{} bytes is too few for {width}x{height} at stride {stride}",
                pixels.len()
            ),
        ));
    };
    let table = &tables().unpremultiply;
    let mut out = Vec::with_capacity(row_bytes * height as usize);
    for row in pixels[..needed].chunks(stride).take(height as usize) {
        for pixel in row[..row_bytes].chunks_exact(4) {
            let a = pixel[3];
            let base = usize::from(a) * 256;
            let [first, g, third] =
                [pixel[0], pixel[1], pixel[2]].map(|c| table[base + usize::from(c)]);
            let (r, b) = match order {
                ChannelOrder::Rgba => (first, third),
                ChannelOrder::Bgra => (third, first),
            };
            out.extend([r, g, b, a]);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn white_at_half_alpha_is_188() {
        let out = premultiply(1, 1, vec![255, 255, 255, 128], ChannelOrder::Rgba);
        // 128/255 is a touch over half: linear 0.502 encodes to 188.
        assert_eq!(out.pixels, [188, 188, 188, 128]);
        let opaque = premultiply(1, 1, vec![10, 120, 250, 255], ChannelOrder::Rgba);
        assert_eq!(opaque.pixels, [10, 120, 250, 255]);
        let clear = premultiply(1, 1, vec![10, 120, 250, 0], ChannelOrder::Rgba);
        assert_eq!(clear.pixels, [0, 0, 0, 0]);
    }

    #[test]
    fn bgra_swaps_red_and_blue_both_ways() {
        let out = premultiply(1, 1, vec![255, 0, 0, 255], ChannelOrder::Bgra);
        assert_eq!(out.pixels, [0, 0, 255, 255]);
        let back = unpremultiply(1, 1, 4, ChannelOrder::Bgra, &out.pixels).unwrap();
        assert_eq!(back, [255, 0, 0, 255]);
    }

    #[test]
    fn opaque_round_trips_exactly_and_translucent_closely() {
        for c in 0..=255_u8 {
            let opaque = premultiply(1, 1, vec![c, c, c, 255], ChannelOrder::Rgba);
            assert_eq!(
                unpremultiply(1, 1, 4, ChannelOrder::Rgba, &opaque.pixels).unwrap()[0],
                c
            );
            // At alpha 128 an encoded step spans at most a few straight ones.
            let half = premultiply(1, 1, vec![c, c, c, 128], ChannelOrder::Rgba);
            let back = unpremultiply(1, 1, 4, ChannelOrder::Rgba, &half.pixels).unwrap()[0];
            assert!(back.abs_diff(c) <= 6, "{c} came back {back}");
        }
    }

    #[test]
    fn strides_are_honoured_and_checked() {
        // Two rows of one pixel, 8 bytes apart, padding ignored.
        let pixels = [188, 188, 188, 128, 9, 9, 9, 9, 255, 0, 0, 255];
        let out = unpremultiply(1, 2, 8, ChannelOrder::Rgba, &pixels).unwrap();
        assert_eq!(out, [255, 255, 255, 128, 255, 0, 0, 255]);
        assert!(unpremultiply(2, 1, 4, ChannelOrder::Rgba, &[0; 8]).is_err());
        assert!(unpremultiply(1, 2, 8, ChannelOrder::Rgba, &[0; 11]).is_err());
    }
}
