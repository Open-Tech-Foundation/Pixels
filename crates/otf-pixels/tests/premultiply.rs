//! Linear-light premultiplied pixels for a renderer, and back to a PNG.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]

use otf_pixels::{ChannelOrder, EncodeOptions, Format, Image, ImageDescriptor, PixelFormat};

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
