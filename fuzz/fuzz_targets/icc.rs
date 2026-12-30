//! Read arbitrary bytes as an ICC profile and convert pixels by it. The
//! property is that nothing panics, and that no table is allocated before
//! its size is checked.
//!
//! No assertion is made about the colours: correctness lives in the facade's
//! `tests/icc.rs`, against lcms2.
//!
//! An input that is not a profile that converts stands for a few edits to
//! one of `FILES` too.
//!
//! An input reaches the target if either way pixels were converted.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_core::{ImageDescriptor, Op, PixelFormat, TileBuf};
use otf_pixels_fuzz::{edited, raster, record};
use otf_pixels_ops::{Conversion, ToSrgb, profile_colour_space};

/// Every table type, 3 and 4 channels, XYZ and Lab, and the matrix and grey
/// profiles.
const FILES: &[&[u8]] = &[
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/cmyk_v2_lut8.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/cmyk_v2.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/cmyk_v4.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/rgb_v2_lut8.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/rgb_v2_xyz.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/rgb_v4.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc_lut/rgb_v4_xyz.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc/display_p3.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc/rec2020.icc"),
    include_bytes!("../../crates/otf-pixels/tests/fixtures/icc/grey_gamma22.icc"),
];

/// Convert pixels made of `data` by the profile `profile`, in every format
/// it applies to. Whether there was one.
fn convert(profile: &[u8], data: &[u8]) -> bool {
    let _ = profile_colour_space(profile);
    let Conversion::Convert(op) = ToSrgb::from_profile(profile) else {
        return false;
    };
    let mut any = false;
    let cmyk = [PixelFormat::Cmyk8, PixelFormat::Cmyk16];
    for &format in PixelFormat::ALL.iter().chain(&cmyk) {
        if !op.applies_to(format) {
            continue;
        }
        let input = ImageDescriptor::new(8, 2, format).unwrap();
        let Some(bytes) = raster(data, input.row_bytes() * 2) else {
            return false;
        };
        let output = op.output_descriptor(&[input]).unwrap();
        let source = TileBuf::from_vec(input.region(), format, bytes).unwrap();
        let mut target = TileBuf::for_image(&output).unwrap();
        let tile = source.as_tile().unwrap();
        op.compute(&[tile], &mut target.as_tile_mut().unwrap())
            .unwrap();
        any = true;
    }
    any
}

fuzz_target!(|data: &[u8]| {
    record(convert(data, data) || edited(data, FILES).is_some_and(|icc| convert(&icc, data)));
});
