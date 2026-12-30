//! Decode arbitrary bytes as JPEG, baseline or progressive. The property is that
//! nothing panics.
//!
//! No assertion is made about the pixels: an arbitrary input has no correct
//! decoding, so the only thing to check is that the decoder returns a value.
//! Correctness lives in the crate's `tests/reference.rs`, against libjpeg-turbo.
//!
//! JPEG earns its own target rather than riding along with PNG's because its
//! attack surface is a different shape: Huffman tables that index a symbol
//! list, sampling factors that multiply into MCU geometry, quantization steps
//! that multiply into coefficients, and an entropy stream with no length.
//!
//! An input that does not decode as it is stands for a few edits to one of
//! `FILES` too.
//!
//! An input reaches the target if either way its first row decodes.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_jpeg::JpegDecoder;
use otf_pixels_core::Limits;
use otf_pixels_fuzz::{edited, read_all, record};

/// Files the input may stand for edits of: small, and each another path
/// through the decoder.
const FILES: &[&[u8]] = &[
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/tiny420.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/progressive420.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/gradient422-progressive.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/cmyk-adobe.jpg"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/cmyk/ycck_progressive.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/restart420.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/restart420-progressive.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/blocks420.jpg"),
    include_bytes!("../../crates/otf-pixels-codec-jpeg/tests/fixtures/graynoise.jpg"),
];

fuzz_target!(|data: &[u8]| {
    // Bounded so a frame header claiming enormous dimensions is rejected
    // rather than turning every run into an out-of-memory report.
    let limits = Limits::default().with_max_pixels(4_000_000);
    let decode = |data: &[u8]| {
        JpegDecoder::new(data, limits).is_ok_and(|mut decoder| read_all(&mut decoder, 1))
    };
    record(decode(data) || edited(data, FILES).is_some_and(|data| decode(&data)));
});
