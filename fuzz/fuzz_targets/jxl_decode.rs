//! Decode arbitrary bytes as JPEG XL. The property is that nothing panics.
//!
//! No assertion is made about the pixels: an arbitrary input has no correct
//! decoding. Correctness lives in the crate's `tests/decode.rs`, against
//! libjxl.
//!
//! JPEG XL's attack surface is mostly sizes it states for itself: frames
//! cropped beyond the image, tables of contents pointing past the frame,
//! entropy codes whose histograms must sum exactly, MA trees that must end,
//! transforms that rearrange channels by indices the stream chooses, and
//! frames that blend from reference frames earlier ones saved.
//!
//! An input that does not decode as it is also stands for a picture, which is
//! encoded, must decode, and is decoded again with a few bytes changed.
//!
//! An input reaches the target if something's first row decodes.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_jxl::{JxlDecoder, JxlEncoder};
use otf_pixels_core::{EncodeOptions, Encoder, ImageDescriptor, Limits, PixelFormat};
use otf_pixels_fuzz::{edited, raster, read_all, record};

/// A picture the input describes, as our encoder writes it, up to 40 × 40.
fn encoded(data: &[u8]) -> Option<Vec<u8>> {
    let [width, height, kind, quality, pixels @ ..] = data else {
        return None;
    };
    const FORMATS: [PixelFormat; 6] = [
        PixelFormat::Gray8,
        PixelFormat::GrayA8,
        PixelFormat::Rgb8,
        PixelFormat::Rgba8,
        PixelFormat::Gray16,
        PixelFormat::Rgba16,
    ];
    let format = FORMATS[usize::from(*kind) % FORMATS.len()];
    let size = (u32::from(width % 40) + 1, u32::from(height % 40) + 1);
    let descriptor = ImageDescriptor::new(size.0, size.1, format).ok()?;
    let pixels = raster(pixels, descriptor.byte_len()?)?;
    let mut options = EncodeOptions::default().with_lossless(quality % 2 == 0);
    options.quality = quality % 100 + 1;
    let mut encoder = JxlEncoder::from_options(&options);
    let mut file = Vec::new();
    encoder.write_header(&descriptor, &mut file).ok()?;
    for row in pixels.chunks_exact(descriptor.row_bytes()) {
        encoder.write_row(row, &mut file).ok()?;
    }
    encoder.finish(&mut file).ok()?;
    Some(file)
}

fuzz_target!(|data: &[u8]| {
    let limits = Limits::default().with_max_pixels(4_000_000);
    // Every displayed frame of an animation, as the pipeline walks them
    // (ADR-0020), up to a cap that keeps a run quick.
    let decode = |data: &[u8]| {
        JxlDecoder::new(data, limits).is_ok_and(|mut decoder| read_all(&mut decoder, 16))
    };
    let mut reached = decode(data);
    if let (false, Some(file)) = (reached, encoded(data)) {
        assert!(decode(&file), "our own JPEG XL must decode");
        // Nearly any damage ends in an error, since the entropy coder's last
        // state must come out right, but most of it after the pixels.
        if let Some(damaged) = edited(data, &[&file]) {
            decode(&damaged);
        }
        reached = true;
    }
    record(reached);
});
