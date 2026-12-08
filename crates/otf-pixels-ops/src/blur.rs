//! [`GaussianBlur`] — a separable Gaussian, in two one-dimensional passes.
//!
//! A Gaussian is the product of a horizontal and a vertical Gaussian, so
//! blurring rows and then columns is the same blur as the full 2D kernel at
//! `2(2r+1)` taps a pixel instead of `(2r+1)²`: at sigma 10 that is 122
//! multiplies instead of 3,721. It is also what lets sigma go past the 63-tap
//! limit [`Kernel`](crate::Kernel) keeps for arbitrary kernels.
//!
//! Edges clamp to the nearest pixel, as [`Convolve`](crate::Convolve) does.
//! The 8-bit path is fixed point (ADR-0011): taps in Q14, the row pass kept at
//! seven extra bits so the column pass does not round twice. Wider formats
//! accumulate in `f32`.
//!
//! Every row of both passes checks [`Cancel::checkpoint`], so a cancelled run
//! stops inside a tile rather than at its end (ADR-0021).

use otf_pixels_core::{
    AccessPattern, Cancel, ImageDescriptor, Op, PixelsError, Region, Result, SampleKind, Tile,
    TileMut,
};

use crate::convolve::clamp_coordinate;

/// Fixed-point scale of the quantized taps (Q14), as in `convolve`.
const ONE_BITS: u32 = 14;
/// Extra precision the 8-bit row pass keeps for the column pass.
const MID_BITS: u32 = 7;

/// Blur with a Gaussian of a given sigma.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianBlur {
    sigma: f32,
    radius: u32,
    /// The 1D taps, normalized to sum to 1.
    taps: Vec<f32>,
    /// The same taps in Q14 for the 8-bit path.
    quantized: Vec<i32>,
}

impl GaussianBlur {
    /// The largest sigma accepted, as in sharp.
    pub const MAX_SIGMA: f32 = 1000.0;

    /// A Gaussian blur at `sigma`, reaching 3 sigma each way.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::InvalidArgument`] if `sigma` is not finite, not
    /// positive, or above [`GaussianBlur::MAX_SIGMA`].
    pub fn new(sigma: f32) -> Result<Self> {
        if !sigma.is_finite() || sigma <= 0.0 || sigma > Self::MAX_SIGMA {
            return Err(PixelsError::invalid_argument(
                "sigma",
                format!(
                    "must be finite, positive and at most {}, got {sigma}",
                    Self::MAX_SIGMA
                ),
            ));
        }
        // 3 sigma captures ~99.7% of the distribution, as Kernel::gaussian.
        let radius = (sigma * 3.0).ceil().max(1.0) as u32;
        let denominator = 2.0 * sigma * sigma;
        let raw: Vec<f32> = (0..=2 * radius)
            .map(|i| {
                let d = i as f32 - radius as f32;
                (-(d * d) / denominator).exp()
            })
            .collect();
        let sum: f32 = raw.iter().sum();
        let taps: Vec<f32> = raw.iter().map(|t| t / sum).collect();
        let quantized = taps
            .iter()
            .map(|&t| (t * (1 << ONE_BITS) as f32 + 0.5) as i32)
            .collect();
        Ok(Self {
            sigma,
            radius,
            taps,
            quantized,
        })
    }

    /// The sigma this blur was built with.
    #[must_use]
    pub const fn sigma(&self) -> f32 {
        self.sigma
    }

    /// How far the blur reaches from each pixel, in pixels.
    #[must_use]
    pub const fn radius(&self) -> u32 {
        self.radius
    }

    /// For each of `count` positions starting at `start`, the clamped index
    /// into a window of `len` positions beginning at `window`.
    fn clamped(&self, start: u32, count: u32, window: u32, len: u32) -> Vec<usize> {
        (0..count + 2 * self.radius)
            // Padded position `i` is pixel `start - radius + i`.
            .map(|i| (clamp_coordinate(start, i, self.radius, window, len) - window) as usize)
            .collect()
    }
}

impl Op for GaussianBlur {
    /// Never rescaled: sigma is in pixels, as with `Convolve`.
    fn rescaled(&self) -> Option<std::sync::Arc<dyn Op>> {
        None
    }

    fn name(&self) -> &'static str {
        "blur"
    }

    fn output_descriptor(&self, inputs: &[ImageDescriptor]) -> Result<ImageDescriptor> {
        inputs
            .first()
            .copied()
            .ok_or_else(|| PixelsError::graph("`blur` takes one input, got none"))
    }

    fn input_regions(&self, output: Region, inputs: &[ImageDescriptor]) -> Result<Vec<Region>> {
        let input = inputs
            .first()
            .ok_or_else(|| PixelsError::graph("`blur` takes one input, got none"))?;
        let x = output.x.saturating_sub(self.radius);
        let y = output.y.saturating_sub(self.radius);
        let right = output
            .x
            .saturating_add(output.width)
            .saturating_add(self.radius)
            .min(input.width);
        let bottom = output
            .y
            .saturating_add(output.height)
            .saturating_add(self.radius)
            .min(input.height);
        Ok(vec![Region::new(
            x,
            y,
            right.saturating_sub(x),
            bottom.saturating_sub(y),
        )])
    }

    fn access_pattern(&self) -> AccessPattern {
        AccessPattern::Spatial
    }

    fn compute(&self, inputs: &[Tile<'_>], output: &mut TileMut<'_>) -> Result<()> {
        let input = inputs
            .first()
            .ok_or_else(|| PixelsError::graph("`blur` takes one input tile, got none"))?;
        if input.pixel() != output.pixel() {
            return Err(PixelsError::graph(format!(
                "`blur` input is {} but output is {}",
                input.pixel(),
                output.pixel()
            )));
        }
        let format = output.pixel();
        let region = output.region();
        let source = input.region();
        if region.width == 0 || region.height == 0 {
            return Ok(());
        }
        if source.width == 0 || source.height == 0 {
            return Err(PixelsError::graph("`blur` was given an empty input tile"));
        }
        let geometry = Geometry {
            channels: format.channels(),
            columns: self.clamped(region.x, region.width, source.x, source.width),
            rows: self.clamped(region.y, region.height, source.y, source.height),
            width: region.width as usize,
        };
        match format.sample_kind() {
            SampleKind::U8 => self.blur_u8(input, output, &geometry),
            SampleKind::U16 => self.blur_wide(input, output, &geometry, 2),
            SampleKind::F32 => self.blur_wide(input, output, &geometry, 4),
        }
    }
}

/// Where each tap of a pass reads from, worked out once per tile.
struct Geometry {
    channels: usize,
    /// Clamped source column for each padded output column.
    columns: Vec<usize>,
    /// Clamped source row for each padded output row.
    rows: Vec<usize>,
    /// Output width in pixels.
    width: usize,
}

impl GaussianBlur {
    /// The 8-bit path: Q14 taps, rows kept at `MID_BITS` extra bits.
    fn blur_u8(&self, input: &Tile<'_>, output: &mut TileMut<'_>, g: &Geometry) -> Result<()> {
        let source = input.region();
        let span = g.width * g.channels;
        let taps = self.quantized.len();

        // Row pass: every source row the column pass will read.
        let mut mid: Vec<Vec<i32>> = Vec::with_capacity(source.height as usize);
        let mut padded: Vec<i32> = Vec::with_capacity(g.columns.len() * g.channels);
        for sy in source.y..source.y + source.height {
            Cancel::checkpoint()?;
            let row = input
                .row(sy)
                .ok_or_else(|| PixelsError::graph("`blur` input row out of range"))?;
            padded.clear();
            for &column in &g.columns {
                let at = column * g.channels;
                let pixel = row
                    .get(at..at + g.channels)
                    .ok_or_else(|| PixelsError::graph("`blur` input column out of range"))?;
                padded.extend(pixel.iter().map(|&v| i32::from(v)));
            }
            let mut sums = vec![0_i32; span];
            for (k, &tap) in self.quantized.iter().enumerate() {
                let Some(window) = padded.get(k * g.channels..k * g.channels + span) else {
                    continue;
                };
                for (sum, &value) in sums.iter_mut().zip(window) {
                    *sum += value * tap;
                }
            }
            let round = 1 << (ONE_BITS - MID_BITS - 1);
            for sum in &mut sums {
                *sum = (*sum + round) >> (ONE_BITS - MID_BITS);
            }
            mid.push(sums);
        }

        // Column pass.
        let region = output.region();
        let shift = ONE_BITS + MID_BITS;
        let round = 1 << (shift - 1);
        let mut sums = vec![0_i32; span];
        for (out_row, y) in (region.y..region.y + region.height).enumerate() {
            Cancel::checkpoint()?;
            sums.iter_mut().for_each(|s| *s = 0);
            for (k, &tap) in self.quantized.iter().enumerate().take(taps) {
                let Some(row) = g.rows.get(out_row + k).and_then(|&r| mid.get(r)) else {
                    continue;
                };
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum += value * tap;
                }
            }
            let target = output
                .row_mut(y)
                .ok_or_else(|| PixelsError::graph("`blur` output row out of range"))?;
            for (byte, &sum) in target.iter_mut().zip(&sums) {
                *byte = ((sum + round) >> shift).clamp(0, 255) as u8;
            }
        }
        Ok(())
    }

    /// The 16-bit and float path, in `f32`.
    fn blur_wide(
        &self,
        input: &Tile<'_>,
        output: &mut TileMut<'_>,
        g: &Geometry,
        sample_bytes: usize,
    ) -> Result<()> {
        let source = input.region();
        let span = g.width * g.channels;
        let read = |row: &[u8], at: usize| -> f32 {
            if sample_bytes == 2 {
                let bytes = [
                    row.get(at).copied().unwrap_or(0),
                    row.get(at + 1).copied().unwrap_or(0),
                ];
                f32::from(u16::from_ne_bytes(bytes))
            } else {
                let mut bytes = [0_u8; 4];
                for (slot, offset) in bytes.iter_mut().zip(0..4) {
                    *slot = row.get(at + offset).copied().unwrap_or(0);
                }
                f32::from_ne_bytes(bytes)
            }
        };

        let mut mid: Vec<Vec<f32>> = Vec::with_capacity(source.height as usize);
        let mut padded: Vec<f32> = Vec::with_capacity(g.columns.len() * g.channels);
        for sy in source.y..source.y + source.height {
            Cancel::checkpoint()?;
            let row = input
                .row(sy)
                .ok_or_else(|| PixelsError::graph("`blur` input row out of range"))?;
            padded.clear();
            for &column in &g.columns {
                for channel in 0..g.channels {
                    padded.push(read(row, (column * g.channels + channel) * sample_bytes));
                }
            }
            let mut sums = vec![0.0_f32; span];
            for (k, &tap) in self.taps.iter().enumerate() {
                let Some(window) = padded.get(k * g.channels..k * g.channels + span) else {
                    continue;
                };
                for (sum, &value) in sums.iter_mut().zip(window) {
                    *sum += value * tap;
                }
            }
            mid.push(sums);
        }

        let region = output.region();
        let mut sums = vec![0.0_f32; span];
        for (out_row, y) in (region.y..region.y + region.height).enumerate() {
            Cancel::checkpoint()?;
            sums.iter_mut().for_each(|s| *s = 0.0);
            for (k, &tap) in self.taps.iter().enumerate() {
                let Some(row) = g.rows.get(out_row + k).and_then(|&r| mid.get(r)) else {
                    continue;
                };
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum += value * tap;
                }
            }
            let target = output
                .row_mut(y)
                .ok_or_else(|| PixelsError::graph("`blur` output row out of range"))?;
            for (chunk, &sum) in target.chunks_exact_mut(sample_bytes).zip(&sums) {
                if sample_bytes == 2 {
                    let value = (sum.clamp(0.0, 65535.0) + 0.5) as u16;
                    chunk.copy_from_slice(&value.to_ne_bytes());
                } else {
                    chunk.copy_from_slice(&sum.to_ne_bytes());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests operate on known-good values and assert shapes directly"
)]
mod tests {
    use super::*;
    use crate::{Convolve, Kernel};
    use otf_pixels_core::{ErrorCode, PixelFormat, TileBuf};

    fn apply(op: &dyn Op, input: &ImageDescriptor, bytes: &[u8]) -> Result<Vec<u8>> {
        let source = TileBuf::from_vec(input.region(), input.pixel, bytes.to_vec())?;
        let mut target = TileBuf::for_image(input)?;
        op.compute(&[source.as_tile()?], &mut target.as_tile_mut()?)?;
        Ok(target.into_bytes())
    }

    fn varied(width: u32, height: u32, format: PixelFormat) -> (ImageDescriptor, Vec<u8>) {
        let descriptor = ImageDescriptor::new(width, height, format).unwrap();
        let bytes = (0..descriptor.byte_len().unwrap())
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        (descriptor, bytes)
    }

    /// The exact blur in `f64`: a Gaussian truncated at 3 sigma, normalized,
    /// edges clamped. Separable is exact in real arithmetic, so this is the
    /// ground truth for both the 1D and the 2D implementations.
    fn reference(descriptor: &ImageDescriptor, bytes: &[u8], sigma: f64) -> Vec<f64> {
        let radius = (sigma * 3.0).ceil().max(1.0) as i64;
        let raw: Vec<f64> = (-radius..=radius)
            .map(|d| (-((d * d) as f64) / (2.0 * sigma * sigma)).exp())
            .collect();
        let sum: f64 = raw.iter().sum();
        let taps: Vec<f64> = raw.iter().map(|t| t / sum).collect();
        let (w, h) = (i64::from(descriptor.width), i64::from(descriptor.height));
        let c = descriptor.pixel.channels() as i64;
        let at = |x: i64, y: i64, ch: i64| ((y * w + x) * c + ch) as usize;
        let mut rows = vec![0.0; bytes.len()];
        for y in 0..h {
            for x in 0..w {
                for ch in 0..c {
                    rows[at(x, y, ch)] = (-radius..=radius)
                        .map(|d| {
                            let sx = (x + d).clamp(0, w - 1);
                            taps[(d + radius) as usize] * f64::from(bytes[at(sx, y, ch)])
                        })
                        .sum();
                }
            }
        }
        let mut out = vec![0.0; bytes.len()];
        for y in 0..h {
            for x in 0..w {
                for ch in 0..c {
                    out[at(x, y, ch)] = (-radius..=radius)
                        .map(|d| {
                            let sy = (y + d).clamp(0, h - 1);
                            taps[(d + radius) as usize] * rows[at(x, sy, ch)]
                        })
                        .sum();
                }
            }
        }
        out
    }

    #[test]
    fn it_matches_the_exact_blur_within_rounding() {
        for sigma in [0.5_f32, 1.5, 4.0, 9.0, 20.0] {
            for format in [PixelFormat::Gray8, PixelFormat::Rgba8] {
                let (descriptor, bytes) = varied(37, 29, format);
                let ours = apply(&GaussianBlur::new(sigma).unwrap(), &descriptor, &bytes).unwrap();
                let exact = reference(&descriptor, &bytes, f64::from(sigma));
                for (i, (&a, &b)) in ours.iter().zip(&exact).enumerate() {
                    assert!(
                        (f64::from(a) - b).abs() <= 1.0,
                        "sigma {sigma} {format} byte {i}: {a} vs {b:.2}"
                    );
                }
            }
        }
    }

    #[test]
    fn it_is_closer_to_the_exact_blur_than_the_2d_kernel() {
        // Thousands of tiny Q14 taps lose more than two passes of 55.
        let (descriptor, bytes) = varied(37, 29, PixelFormat::Gray8);
        let exact = reference(&descriptor, &bytes, 9.0);
        let error = |out: &[u8]| -> f64 {
            out.iter()
                .zip(&exact)
                .map(|(&a, &b)| (f64::from(a) - b).abs())
                .sum()
        };
        let ours = apply(&GaussianBlur::new(9.0).unwrap(), &descriptor, &bytes).unwrap();
        let full = apply(
            &Convolve::new(Kernel::gaussian(9.0).unwrap()),
            &descriptor,
            &bytes,
        )
        .unwrap();
        assert!(
            error(&ours) < error(&full),
            "{} vs {}",
            error(&ours),
            error(&full)
        );
    }

    #[test]
    fn wide_formats_match_the_full_2d_kernel() {
        let (descriptor, bytes) = varied(19, 17, PixelFormat::Rgb16);
        let separable = apply(&GaussianBlur::new(2.0).unwrap(), &descriptor, &bytes).unwrap();
        let full = apply(
            &Convolve::new(Kernel::gaussian(2.0).unwrap()),
            &descriptor,
            &bytes,
        )
        .unwrap();
        for (a, b) in separable.chunks(2).zip(full.chunks(2)) {
            let (a, b) = (
                u16::from_ne_bytes([a[0], a[1]]),
                u16::from_ne_bytes([b[0], b[1]]),
            );
            assert!(a.abs_diff(b) <= 1, "{a} vs {b}");
        }
        let (descriptor, bytes) = (
            ImageDescriptor::new(9, 9, PixelFormat::RgbF32).unwrap(),
            [0.25_f32; 243]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        let out = apply(&GaussianBlur::new(1.0).unwrap(), &descriptor, &bytes).unwrap();
        for value in out.chunks(4) {
            let value = f32::from_ne_bytes([value[0], value[1], value[2], value[3]]);
            assert!((value - 0.25).abs() < 1e-5, "{value}");
        }
    }

    #[test]
    fn a_flat_image_stays_flat_to_the_edges() {
        let descriptor = ImageDescriptor::new(23, 11, PixelFormat::Rgb8).unwrap();
        let bytes = vec![173_u8; descriptor.byte_len().unwrap()];
        let out = apply(&GaussianBlur::new(6.0).unwrap(), &descriptor, &bytes).unwrap();
        assert!(out.iter().all(|&v| v == 173));
    }

    #[test]
    fn sigma_can_exceed_the_kernel_size_limit() {
        // Kernel::gaussian refuses this; the separable blur does not (and the
        // exact comparison above covers its pixels at sigma 20).
        assert!(Kernel::gaussian(20.0).is_err());
        assert_eq!(GaussianBlur::new(20.0).unwrap().radius(), 60);
    }

    #[test]
    fn invalid_sigmas_are_rejected() {
        for sigma in [0.0, -1.0, f32::NAN, f32::INFINITY, 1000.5] {
            assert!(GaussianBlur::new(sigma).is_err(), "{sigma}");
        }
        assert!(GaussianBlur::new(GaussianBlur::MAX_SIGMA).is_ok());
    }

    #[test]
    fn the_output_is_independent_of_how_the_image_is_tiled() {
        let op = GaussianBlur::new(2.5).unwrap();
        let (descriptor, bytes) = varied(31, 23, PixelFormat::Rgb8);
        let whole = apply(&op, &descriptor, &bytes).unwrap();
        let source = TileBuf::from_vec(descriptor.region(), descriptor.pixel, bytes).unwrap();
        for (tw, th) in [(4_u32, 4_u32), (1, 23), (31, 1), (7, 5)] {
            let mut target = TileBuf::for_image(&descriptor).unwrap();
            let mut y = 0;
            while y < descriptor.height {
                let h = th.min(descriptor.height - y);
                let mut x = 0;
                while x < descriptor.width {
                    let w = tw.min(descriptor.width - x);
                    let region = Region::new(x, y, w, h);
                    let demand = op
                        .input_regions(region, std::slice::from_ref(&descriptor))
                        .unwrap()[0];
                    let mut cut = TileBuf::zeroed(demand, descriptor.pixel).unwrap();
                    otf_pixels_core::copy_region(
                        &source.as_tile().unwrap(),
                        &mut cut.as_tile_mut().unwrap(),
                        demand,
                    )
                    .unwrap();
                    let mut sub = TileBuf::zeroed(region, descriptor.pixel).unwrap();
                    op.compute(&[cut.as_tile().unwrap()], &mut sub.as_tile_mut().unwrap())
                        .unwrap();
                    otf_pixels_core::copy_region(
                        &sub.as_tile().unwrap(),
                        &mut target.as_tile_mut().unwrap(),
                        region,
                    )
                    .unwrap();
                    x += w;
                }
                y += h;
            }
            assert_eq!(target.bytes(), whole.as_slice(), "tiling at {tw}x{th}");
        }
    }

    #[test]
    fn demand_is_grown_by_the_radius_and_clamped() {
        let input = ImageDescriptor::new(100, 100, PixelFormat::Gray8).unwrap();
        let op = GaussianBlur::new(2.0).unwrap(); // radius 6
        let inside = op
            .input_regions(Region::new(40, 40, 10, 10), &[input])
            .unwrap();
        assert_eq!(inside[0], Region::new(34, 34, 22, 22));
        let corner = op.input_regions(Region::new(0, 0, 4, 4), &[input]).unwrap();
        assert_eq!(corner[0], Region::new(0, 0, 10, 10));
    }

    #[test]
    fn a_cancelled_run_stops_inside_the_tile() {
        let (descriptor, bytes) = varied(64, 64, PixelFormat::Rgb8);
        let cancel = Cancel::new();
        cancel.cancel();
        let error = cancel
            .scope(|| apply(&GaussianBlur::new(3.0).unwrap(), &descriptor, &bytes))
            .unwrap_err();
        assert_eq!(error.code(), ErrorCode::Cancelled);
    }
}
