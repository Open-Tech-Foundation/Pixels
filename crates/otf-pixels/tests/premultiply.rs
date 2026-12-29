//! Premultiplied pixels for a renderer and from one, and on to a PNG.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]

use otf_pixels::{
    ChannelOrder, EncodeOptions, ErrorCode, Format, Image, ImageDescriptor, PixelFormat,
};

#[test]
fn a_translucent_png_lends_engine_pixels_and_a_render_saves_straight() {
    // A 2x1 PNG: white at alpha 128, opaque red.
    let straight = vec![255, 255, 255, 128, 255, 0, 0, 255];
    let png = Image::from_raw(
        ImageDescriptor::new(2, 1, PixelFormat::Rgba8).unwrap(),
        straight.clone(),
    )
    .unwrap()
    .output(Format::Png, EncodeOptions::default())
    .bytes()
    .unwrap();
    let opened = Image::from_stream(std::io::Cursor::new(png)).unwrap();

    let lent = opened.to_linear_premultiplied(ChannelOrder::Bgra).unwrap();
    assert_eq!((lent.width, lent.height, lent.stride), (2, 1, 8));
    assert_eq!(lent.pixels, [188, 188, 188, 128, 0, 0, 255, 255]);

    // What the renderer wrote comes back as ordinary straight pixels.
    let saved = Image::from_linear_premultiplied(2, 1, lent.stride, lent.order, &lent.pixels)
        .unwrap()
        .output(Format::Raw, EncodeOptions::default())
        .bytes()
        .unwrap();
    assert_eq!(saved, straight);
}

#[test]
fn grey_and_rgb_sources_premultiply_as_opaque() {
    let grey = Image::from_raw(
        ImageDescriptor::new(1, 1, PixelFormat::Gray8).unwrap(),
        vec![77],
    )
    .unwrap();
    let lent = grey.to_linear_premultiplied(ChannelOrder::Rgba).unwrap();
    assert_eq!(lent.pixels, [77, 77, 77, 255]);
}

/// Straight pixels, and the same premultiplied in encoded sRGB: opaque,
/// translucent, and fully transparent over a colour.
const STRAIGHT: [u8; 16] = [
    200, 100, 50, 255, 200, 100, 50, 128, 255, 255, 255, 51, 200, 100, 50, 0,
];
const PREMULTIPLIED: [u8; 16] = [
    200, 100, 50, 255, 100, 50, 25, 128, 51, 51, 51, 51, 0, 0, 0, 0,
];

fn encoded(image: Image, format: Format) -> Vec<u8> {
    image
        .output(format, EncodeOptions::default())
        .bytes()
        .unwrap()
}

#[test]
fn srgb_premultiplied_input_is_the_straight_input() {
    let straight = |pixels: &[u8]| {
        let descriptor = ImageDescriptor::new(2, 2, PixelFormat::Rgba8).unwrap();
        Image::from_raw(descriptor, pixels.to_vec()).unwrap()
    };
    let frame =
        Image::from_srgb_premultiplied(2, 2, 8, ChannelOrder::Rgba, &PREMULTIPLIED).unwrap();
    // The colour under alpha 0 is not in premultiplied pixels.
    let mut expected = STRAIGHT;
    expected[12..].fill(0);
    let pixels = encoded(frame.clone(), Format::Raw);
    assert_eq!(pixels[..4], expected[..4], "opaque is exact");
    assert_eq!(pixels[12..], expected[12..], "transparent is black");
    for (got, want) in pixels.iter().zip(expected) {
        assert!(got.abs_diff(want) <= 1, "{pixels:?} for {expected:?}");
    }
    assert_eq!(
        encoded(frame, Format::Png),
        encoded(straight(&pixels), Format::Png),
        "it encodes like any other image"
    );
}

#[test]
fn srgb_and_linear_premultiplied_input_differ_only_where_translucent() {
    let srgb = Image::from_srgb_premultiplied(2, 2, 8, ChannelOrder::Rgba, &PREMULTIPLIED);
    let linear = Image::from_linear_premultiplied(2, 2, 8, ChannelOrder::Rgba, &PREMULTIPLIED);
    let (srgb, linear) = (
        encoded(srgb.unwrap(), Format::Raw),
        encoded(linear.unwrap(), Format::Raw),
    );
    assert_eq!(srgb[..4], linear[..4]);
    assert_ne!(srgb[4..12], linear[4..12]);
    assert_eq!(srgb[12..], linear[12..]);
}

#[test]
fn srgb_premultiplied_input_takes_strides_and_bgra() {
    // Rows of one pixel, 6 bytes apart: the padding is not read.
    let pixels = [25, 50, 100, 128, 9, 9, 50, 100, 200, 255];
    let frame = Image::from_srgb_premultiplied(1, 2, 6, ChannelOrder::Bgra, &pixels).unwrap();
    assert_eq!(
        encoded(frame, Format::Raw),
        [199, 100, 50, 128, 200, 100, 50, 255]
    );
}

#[test]
fn srgb_premultiplied_input_of_the_wrong_size_is_an_error() {
    for (width, stride, len) in [(2, 4, 16), (2, 8, 15), (0, 0, 0)] {
        let result =
            Image::from_srgb_premultiplied(width, 2, stride, ChannelOrder::Rgba, &vec![0; len]);
        assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidArgument);
    }
}
