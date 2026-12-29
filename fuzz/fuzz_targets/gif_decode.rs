//! Decode arbitrary bytes as Gif, every frame of an animation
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
use otf_pixels_codec_gif::GifDecoder;
use otf_pixels_core::Limits;
use otf_pixels_fuzz::{edited, read_all, record};

/// Frames walked per input.
const MAX_FRAMES: u32 = 64;

/// Files the input may stand for edits of: small, and each another path
/// through the decoder.
const FILES: &[&[u8]] = &[
    include_bytes!("../../crates/otf-pixels-codec-gif/tests/fixtures/checker.gif"),
    include_bytes!("../../crates/otf-pixels-codec-gif/tests/fixtures/interlaced.gif"),
    include_bytes!("../../crates/otf-pixels-codec-gif/tests/fixtures/oversized_previous.gif"),
    include_bytes!("../../crates/otf-pixels-codec-gif/tests/fixtures/animation.gif"),
    include_bytes!("../../crates/otf-pixels-codec-gif/tests/fixtures/photo.gif"),
];

fuzz_target!(|data: &[u8]| {
    let limits = Limits::default().with_max_pixels(4_000_000);
    let decode = |data: &[u8]| {
        GifDecoder::new(data, limits).is_ok_and(|mut decoder| read_all(&mut decoder, MAX_FRAMES))
    };
    record(decode(data) || edited(data, FILES).is_some_and(|data| decode(&data)));
});
