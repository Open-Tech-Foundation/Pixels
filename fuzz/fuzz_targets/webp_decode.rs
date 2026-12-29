//! Decode arbitrary bytes as WebP, every frame of an animation
//! included. The property is that nothing panics.
//!
//! No assertion is made about the pixels: an arbitrary input has no correct
//! decoding. Correctness lives in the crate's reference tests.
//!
//! Animation is most of the surface: frame rectangles placed by the stream,
//! disposal and blending between frames, and frame counts the header does
//! not bound. Frames are walked through `Decoder::advance_frame`, as the
//! pipeline walks them (ADR-0020), up to a cap that keeps a run quick.
//!
//! An input that does not decode as it is stands for a few edits to one of
//! `FILES` too.
//!
//! An input reaches the target if either way its first row decodes.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_webp::WebPDecoder;
use otf_pixels_core::Limits;
use otf_pixels_fuzz::{edited, read_all, record};

/// Frames walked per input.
const MAX_FRAMES: u32 = 64;

/// Files the input may stand for edits of: small, and each another path
/// through the decoder.
const FILES: &[&[u8]] = &[
    include_bytes!("../../crates/otf-pixels-codec-webp/tests/fixtures/blocks_lossless.webp"),
    include_bytes!("../../crates/otf-pixels-codec-webp/tests/fixtures/lossless/palette16.webp"),
    include_bytes!("../../crates/otf-pixels-codec-webp/tests/fixtures/alpha_lossy.webp"),
    include_bytes!("../../crates/otf-pixels-codec-webp/tests/fixtures/lossy/alpha_blocks_q70.webp"),
    include_bytes!("../../crates/otf-pixels-codec-webp/tests/fixtures/lossy/smooth_q75_m0.webp"),
    include_bytes!(
        "../../crates/otf-pixels-codec-webp/tests/fixtures/animated/anim_offset_lossy_alpha.webp"
    ),
    include_bytes!(
        "../../crates/otf-pixels-codec-webp/tests/fixtures/animated/anim_moving_mixed.webp"
    ),
];

fuzz_target!(|data: &[u8]| {
    let limits = Limits::default().with_max_pixels(4_000_000);
    let decode = |data: &[u8]| {
        WebPDecoder::new(data, limits).is_ok_and(|mut decoder| read_all(&mut decoder, MAX_FRAMES))
    };
    record(decode(data) || edited(data, FILES).is_some_and(|data| decode(&data)));
});
