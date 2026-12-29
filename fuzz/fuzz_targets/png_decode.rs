//! Decode arbitrary bytes as PNG. The property is that nothing panics.
//!
//! No assertion is made about the pixels: an arbitrary input has no correct
//! decoding, so the only thing to check is that the decoder returns a value.
//! Correctness lives in `tests/pngsuite.rs`, against libpng.
//!
//! Each input is decoded as it is, and again with its chunks' checksums made
//! right, which is how a mutation gets past them. Third, it is
//! read as a description of a whole PNG: `built_png` says how.
//!
//! An input reaches the target if any way its first row decodes.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_png::PngDecoder;
use otf_pixels_core::Limits;
use otf_pixels_fuzz::{built_png, read_all, record, with_png_checksums};

fuzz_target!(|data: &[u8]| {
    // Bounded so a header claiming enormous dimensions is rejected rather
    // than turning every run into an out-of-memory report.
    let limits = Limits::default().with_max_pixels(4_000_000);
    let decode = |data: &[u8]| {
        PngDecoder::new(data, limits).is_ok_and(|mut decoder| read_all(&mut decoder, 1))
    };
    let as_it_is = decode(data);
    let repaired = with_png_checksums(data).is_some_and(|data| decode(&data));
    let built = built_png(data).is_some_and(|data| decode(&data));
    record(as_it_is || repaired || built);
});
