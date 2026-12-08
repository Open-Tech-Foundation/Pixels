//! Images whose colour space is stated without an ICC profile (AVIF's CICP
//! code points, JPEG XL's header) convert to sRGB on open.
//!
//! Fixtures in `fixtures/colour/`, from one 32x16 RGB gradient:
//! - `p3.avif`: `avifenc -l --cicp 12/13/0` (Display P3, lossless);
//! - `p3.jxl`: `cjxl -d 0 -x color_space=RGB_D65_DCI_Rel_SRG` (the same);
//! - `p3_to_srgb.raw`: the gradient as Display P3 converted to sRGB by lcms2
//!   (Pillow's ImageCms, relative colorimetric), the reference;
//! - `p3_cicp.png`: the gradient's PNG with a `cICP` chunk 12/13/0/1
//!   inserted after `IHDR`; `p3_cicp_iccp.png` also has an sRGB `iCCP`,
//!   which `cICP` overrides (PNG third edition §11.3.2.6).

#![allow(clippy::unwrap_used, reason = "tests")]

use std::io::Cursor;

use otf_pixels::{EncodeOptions, Format, Image, OpenOptions};

const AVIF: &[u8] = include_bytes!("fixtures/colour/p3.avif");
const JXL: &[u8] = include_bytes!("fixtures/colour/p3.jxl");
const PNG: &[u8] = include_bytes!("fixtures/colour/p3_cicp.png");
const PNG_BOTH: &[u8] = include_bytes!("fixtures/colour/p3_cicp_iccp.png");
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
    for (name, bytes) in [
        ("avif", AVIF),
        ("jxl", JXL),
        ("png", PNG),
        ("png with iCCP", PNG_BOTH),
    ] {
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

#[test]
fn colour_space_reports_stored_and_current_pixels() {
    use otf_pixels::ColourSpace;
    for bytes in [AVIF, JXL] {
        // Converted on open: the pixels are sRGB, the file was P3.
        let opened = open(bytes, true);
        assert_eq!(opened.colour_space(), ColourSpace::Srgb);
        assert_eq!(
            opened.source_metadata().unwrap().colour_space,
            ColourSpace::DisplayP3
        );
        // Kept as stored: the pixels are P3.
        let kept = open(bytes, false);
        assert_eq!(kept.colour_space(), ColourSpace::DisplayP3);
        assert!(kept.colour_encoding().is_some());
        assert_eq!(kept.to_srgb().colour_space(), ColourSpace::Srgb);
    }
}

#[test]
fn icc_tagged_files_report_their_space() {
    use otf_pixels::ColourSpace;
    for (file, space) in [
        ("display_p3.png", ColourSpace::DisplayP3),
        ("adobe_rgb.png", ColourSpace::AdobeRgb),
        ("rec2020.png", ColourSpace::Rec2020),
        ("prophoto.png", ColourSpace::Other),
    ] {
        let path = format!("{}/tests/fixtures/icc/{file}", env!("CARGO_MANIFEST_DIR"));
        let kept = Image::open_with(&path, OpenOptions::default().with_to_srgb(false)).unwrap();
        assert_eq!(kept.colour_space(), space, "{file}");
        assert_eq!(
            kept.source_metadata().unwrap().colour_space,
            space,
            "{file}"
        );
        let converted = Image::open(&path).unwrap();
        assert_eq!(converted.colour_space(), ColourSpace::Srgb, "{file}");
    }
    // A plain image is sRGB.
    let plain = Image::from_raw(
        otf_pixels::ImageDescriptor::new(1, 1, otf_pixels::PixelFormat::Rgb8).unwrap(),
        vec![0; 3],
    )
    .unwrap();
    assert_eq!(plain.colour_space(), ColourSpace::Srgb);
}

#[test]
fn a_png_cicp_chunk_overrides_its_iccp() {
    let opened = open(PNG_BOTH, false);
    assert!(opened.icc_profile().is_none());
    assert_eq!(opened.colour_space(), otf_pixels::ColourSpace::DisplayP3);
}
