//! Decode arbitrary bytes as AVIF. The property is that nothing panics.
//!
//! No assertion is made about the pixels: an arbitrary input has no correct
//! decoding, so the only thing to check is that the decoder returns a value.
//! Correctness lives in the crate's `tests/reference.rs`, against libavif.
//!
//! AVIF earns its own target because its attack surface is a container before
//! it is ever a bitstream: box sizes that can point past their parent, item
//! extents that can address outside the file, an `iloc` table whose offsets are
//! attacker-chosen, and property associations indexing a store — every one a
//! place a length can lie. `AvifDecoder::new` walks all of it before a single
//! pixel exists, so most of this target's value is in that parse.
//!
//! An input that does not decode as it is stands for a few edits to one of
//! `FILES` too.
//!
//! An input reaches the target if either way its first row decodes.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_avif::AvifDecoder;
use otf_pixels_core::Limits;
use otf_pixels_fuzz::{edited, read_all, record};

/// Files the input may stand for edits of: small, and each another path
/// through the decoder.
const FILES: &[&[u8]] = &[
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/tiny_lossless.avif"),
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/gradient_cdef.avif"),
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/blocks_deblock.avif"),
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/photo_odd_420.avif"),
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/grey.avif"),
    include_bytes!(
        "../../crates/otf-pixels-codec-avif/tests/fixtures/photo_premultiplied_420.avif"
    ),
    include_bytes!(
        "../../crates/otf-pixels-codec-avif/tests/fixtures/planes/blocks_420_palette.avif"
    ),
    include_bytes!(
        "../../crates/otf-pixels-codec-avif/tests/fixtures/planes/textured_odd_420_10bit.avif"
    ),
    include_bytes!(
        "../../crates/otf-pixels-codec-avif/tests/fixtures/planes/soft_420_sb128_tiles.avif"
    ),
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/gradient_superres.avif"),
    include_bytes!("../../crates/otf-pixels-codec-avif/tests/fixtures/textured_odd_restore.avif"),
];

fuzz_target!(|data: &[u8]| {
    // Bounded so a container claiming enormous dimensions is rejected rather
    // than turning every run into an out-of-memory report.
    let limits = Limits::default().with_max_pixels(4_000_000);
    let decode = |data: &[u8]| {
        AvifDecoder::new(data, limits).is_ok_and(|mut decoder| read_all(&mut decoder, 1))
    };
    record(decode(data) || edited(data, FILES).is_some_and(|data| decode(&data)));
});
