//! Images whose colour space is stated without an ICC profile (AVIF's CICP
//! code points, JPEG XL's header) convert to sRGB on open.
//!
//! Fixtures in `fixtures/colour/`, from one 32x16 RGB gradient:
//! - `p3.avif`: `avifenc -l --cicp 12/13/0` (Display P3, lossless);
//! - `p3.jxl`: `cjxl -d 0 -x color_space=RGB_D65_DCI_Rel_SRG` (the same);
//! - `p3_to_srgb.raw`: the gradient as Display P3 converted to sRGB by lcms2
//!   (Pillow's ImageCms, relative colorimetric), the reference.

#![allow(clippy::unwrap_used, reason = "tests")]

use std::io::Cursor;

use otf_pixels::{EncodeOptions, Format, Image, OpenOptions};

const AVIF: &[u8] = include_bytes!("fixtures/colour/p3.avif");
const JXL: &[u8] = include_bytes!("fixtures/colour/p3.jxl");
const REFERENCE: &[u8] = include_bytes!("fixtures/colour/p3_to_srgb.raw");

fn raw(image: Image) -> Vec<u8> {
    image
        .to_pixel_format(otf_pixels::PixelFormat::Rgb8)
        .output(Format::Raw, EncodeOptions::default())
        .bytes()
        .unwrap()
}

fn open(bytes: &[u8], to_srgb: bool) -> Image {
    Image::from_stream_with(
        Cursor::new(bytes.to_vec()),
        OpenOptions::default().with_to_srgb(to_srgb),
    )
    .unwrap()
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

#[test]
fn display_p3_files_open_as_srgb_like_lcms2() {
    for (name, bytes) in [("avif", AVIF), ("jxl", JXL)] {
        let converted = raw(open(bytes, true));
        let off = worst(&converted, REFERENCE);
        assert!(off <= 1, "{name}: {off} levels from lcms2");
        // Not converting keeps the stored values, which differ.
        let stored = raw(open(bytes, false));
        assert!(worst(&stored, REFERENCE) > 5, "{name} was already sRGB?");
    }
}

#[test]
fn an_unconverted_image_converts_later() {
    let later = raw(open(AVIF, false).to_srgb());
    assert!(worst(&later, REFERENCE) <= 1);
}

#[test]
fn dropping_the_profile_label_drops_the_encoding_too() {
    // `with_icc_profile(None)` calls the pixels sRGB: nothing converts.
    let stored = raw(open(JXL, false));
    let relabelled = raw(open(JXL, false).with_icc_profile(None).to_srgb());
    assert_eq!(stored, relabelled);
}
