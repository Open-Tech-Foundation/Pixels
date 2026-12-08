//! A CMYK JPEG's header is readable for embedding unchanged, though its
//! pixels are not decoded.
//!
//! `cmyk-adobe.jpg` was written by Pillow 11 (libjpeg): 48x32, four
//! components, an Adobe APP14 marker with transform 0, samples inverted as
//! Adobe applications store them. Embedded in a PDF as `DCTDecode` +
//! `DeviceCMYK` with `/Decode [1 0 1 0 1 0 1 0]`, poppler renders it as
//! Pillow converts it (mean difference 15 levels against 113 without the
//! `/Decode`, checked when the fixture was made).

#![allow(clippy::unwrap_used, reason = "tests")]

use std::io::Cursor;

use otf_pixels::{AdobeTransform, ErrorCode, Image, JpegColour, read_jpeg_header};

const CMYK: &[u8] = include_bytes!("../../otf-pixels-codec-jpeg/tests/fixtures/cmyk-adobe.jpg");

#[test]
fn a_cmyk_jpeg_header_describes_it_for_embedding() {
    let header = read_jpeg_header(CMYK).unwrap();
    assert_eq!((header.width, header.height), (48, 32));
    assert_eq!(header.components, 4);
    assert_eq!(header.bits_per_sample, 8);
    assert_eq!(header.colour, JpegColour::Cmyk);
    assert_eq!(header.adobe_transform, Some(AdobeTransform::None));
    assert!(header.inverted());
    assert!(!header.progressive);
}

#[test]
fn an_rgb_jpeg_header_matches_its_decode() {
    let jpeg = include_bytes!("../../otf-pixels-codec-jpeg/tests/fixtures/blocks420.jpg");
    let header = read_jpeg_header(jpeg).unwrap();
    let descriptor = Image::from_stream(Cursor::new(jpeg.to_vec()))
        .unwrap()
        .descriptor()
        .unwrap();
    assert_eq!(
        (header.width, header.height),
        (descriptor.width, descriptor.height)
    );
    assert_eq!(header.colour, JpegColour::YCbCr);
    assert!(!header.inverted());
}

#[test]
fn cmyk_pixels_are_still_refused() {
    let error = Image::from_stream(Cursor::new(CMYK.to_vec()))
        .err()
        .unwrap();
    assert_eq!(error.code(), ErrorCode::Unsupported);
}
