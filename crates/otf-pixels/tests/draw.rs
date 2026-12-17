//! Drawing 2D-Engine scenes over images (the `draw` feature, 2D-Engine Doc
//! 05 §5): shapes, text, images and shadows over JPEG and PNG, checked
//! against goldens; tiles byte-identical to a whole render in both blend
//! spaces; cancellation mid-draw; and a page-like scene in points placed at
//! a DPI.
//!
//! Goldens live in `tests/fixtures/draw`. Run with `OTF_BLESS=1` to write
//! them again after an intended change, and look at every one that moved.

#![cfg(all(feature = "draw", feature = "jpeg", feature = "png", feature = "raw"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests operate on known-good values and assert shapes directly"
)]

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use otf_2d_engine_draw::{
    self as draw, Drawing, Fit, FontSpec, Radius, Resources, Step, Stroke, Style, TextBox,
};
use otf_pixels::draw::engine::geom::{PathBuilder, Point, Rect, RectRadii, Vec2};
use otf_pixels::draw::engine::scene::{BoxShadow, FillRule, Paint, Sampling};
use otf_pixels::draw::otf_fonts_core::{Collection, Font};
use otf_pixels::draw::{
    Affine, BlendSpace, Color, ImageRef, ImageSource, ImageView, Scene, SceneBuilder, SceneUnit,
};
use otf_pixels::{
    Cancel, DrawImages, DrawPlacement, DrawScene, EncodeOptions, ErrorCode, Format, Image,
    ImageDescriptor, OpenOptions, PixelFormat,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 200;

/// The bundled Noto Sans and its symbol subsets, built once.
fn fonts() -> &'static Collection {
    static FONTS: OnceLock<Collection> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut fonts = Collection::new();
        otf_fonts_bundled::add_to(&mut fonts);
        fonts
    })
}

/// A photo-like picture: smooth gradients with some detail, every pixel
/// different, with alpha when `alpha`.
fn picture(alpha: bool) -> Image {
    let pixel = if alpha {
        PixelFormat::Rgba8
    } else {
        PixelFormat::Rgb8
    };
    let mut bytes = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let wave = ((x as f32 / 9.0).sin() * (y as f32 / 7.0).cos() * 24.0) as i32;
            bytes.push((40 + x * 180 / WIDTH) as u8);
            bytes.push((60 + y * 150 / HEIGHT) as u8);
            bytes.push((120 + wave) as u8);
            if alpha {
                bytes.push((255 - x * 200 / WIDTH) as u8);
            }
        }
    }
    let descriptor = ImageDescriptor::new(WIDTH, HEIGHT, pixel).unwrap();
    Image::from_raw(descriptor, bytes).unwrap()
}

fn encode(image: Image, format: Format) -> Vec<u8> {
    image
        .output(format, EncodeOptions::default())
        .bytes()
        .unwrap()
}

fn open(bytes: Vec<u8>) -> Image {
    Image::from_stream(Cursor::new(bytes)).unwrap()
}

/// The picture as a decoded JPEG, opaque.
fn jpeg() -> Image {
    open(encode(picture(false), Format::Jpeg))
}

/// The picture as a decoded PNG, with alpha.
fn png() -> Image {
    open(encode(picture(true), Format::Png))
}

fn raw(image: Image) -> Vec<u8> {
    encode(image, Format::Raw)
}

/// A small RGBA sticker for `Image` steps: a translucent checkerboard.
fn sticker() -> Image {
    let mut bytes = Vec::new();
    for y in 0..24u32 {
        for x in 0..32u32 {
            let on = (x / 8 + y / 8) % 2 == 0;
            bytes.extend_from_slice(if on {
                &[250, 210, 40, 255]
            } else {
                &[30, 90, 220, 140]
            });
        }
    }
    Image::from_raw(
        ImageDescriptor::new(32, 24, PixelFormat::Rgba8).unwrap(),
        bytes,
    )
    .unwrap()
}

/// A card with shapes, text, an image and a shadow: what a social card or
/// watermark draws. sRGB, as the drawing API builds every scene.
fn card(image: ImageRef) -> Scene {
    let mut scene = Scene::new();
    let mut builder = SceneBuilder::new(&mut scene);
    builder.set_blend_space(BlendSpace::Srgb).unwrap();
    let mut shadow = BoxShadow::new(
        Rect::new(24.0, 24.0, 296.0, 128.0),
        RectRadii::new(14.0, 14.0, 14.0, 14.0),
    );
    shadow.offset = Vec2::new(0.0, 6.0);
    shadow.blur = 18.0;
    builder
        .box_shadow(
            &shadow,
            Affine::IDENTITY,
            Color::from_srgb8(0, 0, 0, 140).into(),
        )
        .unwrap();
    builder.finish().unwrap();

    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = vec![
        Step::Rect {
            x: 24.0,
            y: 24.0,
            width: 272.0,
            height: 104.0,
            radius: Radius::All(14.0),
            style: Style::fill(Color::from_srgb8(15, 23, 42, 204)),
        },
        Step::Ellipse {
            cx: 262.0,
            cy: 160.0,
            rx: 40.0,
            ry: 22.0,
            style: Style {
                opacity: 0.7,
                ..Style::stroke(Stroke::new(Color::from_srgb8(255, 255, 255, 255), 3.0))
            },
        },
        Step::Image {
            image,
            x: 240.0,
            y: 40.0,
            width: 40.0,
            height: 40.0,
            fit: Fit::Cover,
            radius: Radius::All(8.0),
            opacity: 1.0,
            sampling: Sampling::Bilinear,
            tag: None,
        },
        Step::Text(TextBox {
            width: Some(200.0),
            max_lines: Some(2),
            ellipsis: true,
            ..TextBox::new(
                "Hello from Pixels — drawn tile by tile ✓",
                40.0,
                40.0,
                FontSpec::new("Noto Sans", 22.0),
                Color::from_srgb8(255, 255, 255, 255),
            )
        }),
        Step::Path {
            data: "M40 112 L120 96 L200 112 Z".into(),
            style: Style::fill(Color::from_srgb8(239, 68, 68, 230)),
        },
    ];
    let sizes = vec![(32u32, 24u32)];
    let resources = Resources::fonts(fonts()).with_images(&sizes);
    draw::build(&drawing, &mut scene, &resources, &draw::Limits::default()).unwrap();
    scene
}

/// The card with the sticker and fonts it names, ready to draw.
fn card_scene() -> DrawScene {
    let mut images = DrawImages::new();
    let sticker = images.add(&sticker()).unwrap();
    DrawScene::new(card(sticker))
        .with_fonts(fonts().clone())
        .with_images(images)
}

/// Shapes in linear light, drawn by hand: a gradient-free scene whose
/// translucent edges blend as the engine's model does.
fn linear_shapes() -> Scene {
    let mut scene = Scene::new();
    let mut builder = SceneBuilder::new(&mut scene);
    builder
        .fill(
            FillRule::NonZero,
            Affine::rotate(0.2),
            &Paint::Solid(Color::from_srgb8(20, 160, 44, 150).into()),
            &PathBuilder::new()
                .ellipse(Point::new(170.3, 60.1), Vec2::new(90.7, 40.3))
                .build(),
        )
        .unwrap();
    let mut shadow = BoxShadow::new(
        Rect::new(40.5, 90.5, 200.5, 170.5),
        RectRadii::new(10.0, 10.0, 10.0, 10.0),
    );
    shadow.blur = 12.0;
    builder
        .box_shadow(
            &shadow,
            Affine::IDENTITY,
            Color::from_srgb8(120, 0, 160, 200).into(),
        )
        .unwrap();
    builder.finish().unwrap();
    scene
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/draw")
        .join(name)
}

/// `image`'s pixels must be those of the golden PNG `name`; with
/// `OTF_BLESS=1`, `image` becomes the golden. Runs `image` once: a decoded
/// stream cannot be read twice.
fn golden(name: &str, image: Image) {
    let descriptor = image.descriptor().unwrap();
    let pixels = raw(image);
    let path = fixture(name);
    if std::env::var_os("OTF_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let again = Image::from_raw(descriptor, pixels).unwrap();
        std::fs::write(&path, encode(again, Format::Png)).unwrap();
        return;
    }
    let expected = Image::open(&path)
        .unwrap_or_else(|error| panic!("{name}: no golden ({error}); run with OTF_BLESS=1"));
    assert_eq!(
        expected.descriptor().unwrap(),
        descriptor,
        "{name}: the golden's shape"
    );
    let expected = raw(expected);
    let differing = pixels.iter().zip(&expected).filter(|(a, b)| a != b).count();
    assert!(
        differing == 0,
        "{name}: {differing} bytes differ from the golden"
    );
}

/// The scheduler's tiled output, and the reference evaluator's render of
/// the whole image in one piece.
fn tiled_and_whole(image: &Image) -> (Vec<u8>, Vec<u8>) {
    let output = || image.clone().output(Format::Raw, EncodeOptions::default());
    (
        output().threads(4).bytes().unwrap(),
        output().bytes_via_reference().unwrap(),
    )
}

#[test]
fn shapes_text_images_and_shadows_over_a_jpeg() {
    let drawn = jpeg().draw(card_scene(), DrawPlacement::default());
    assert_eq!(drawn.descriptor().unwrap().pixel, PixelFormat::Rgb8);
    golden("card-over-jpeg.png", drawn);
}

#[test]
fn shapes_text_images_and_shadows_over_a_png_with_alpha() {
    let drawn = png().draw(card_scene(), DrawPlacement::at(-12.0, 30.0));
    assert_eq!(drawn.descriptor().unwrap().pixel, PixelFormat::Rgba8);
    golden("card-over-png.png", drawn);
}

#[test]
fn linear_light_shapes_and_shadow_over_a_png() {
    let drawn = png().draw(linear_shapes(), DrawPlacement::default());
    golden("linear-over-png.png", drawn);
}

#[test]
fn drawing_changes_only_what_the_scene_covers() {
    let before = raw(jpeg());
    let after = raw(jpeg().draw(card_scene(), DrawPlacement::default()));
    let at = |pixels: &[u8], x: u32, y: u32| {
        let i = ((y * WIDTH + x) * 3) as usize;
        pixels[i..i + 3].to_vec()
    };
    // Far from the card and its shadow.
    assert_eq!(at(&after, 2, 2), at(&before, 2, 2));
    assert_eq!(at(&after, 4, 196), at(&before, 4, 196));
    // Inside the dark card.
    assert_ne!(at(&after, 30, 120), at(&before, 30, 120));
}

#[test]
fn tiles_are_byte_identical_to_a_whole_render_in_both_blend_spaces() {
    // Tall, so the scheduler works through many strips on four threads.
    let tall = |alpha: bool| {
        picture(alpha).resize(WIDTH, 900).draw(
            card_scene(),
            DrawPlacement::transform(Affine::scale(1.7).then_translate(Vec2::new(-3.3, 211.6))),
        )
    };
    for alpha in [false, true] {
        let (tiled, whole) = tiled_and_whole(&tall(alpha));
        assert!(tiled == whole, "sRGB scene, alpha {alpha}: tiles differ");
    }
    let linear = picture(true).resize(WIDTH, 900).draw(
        linear_shapes(),
        DrawPlacement::transform(Affine::rotate(0.4).then_translate(Vec2::new(50.25, 300.5))),
    );
    let (tiled, whole) = tiled_and_whole(&linear);
    assert!(tiled == whole, "linear-light scene: tiles differ");
}

/// Lends the sticker, counting renders, and cancels `cancel` on the
/// `after`th call.
struct Counting {
    pixels: Vec<u8>,
    calls: Arc<AtomicUsize>,
    cancel: Cancel,
    after: Option<usize>,
}

impl ImageSource for Counting {
    fn image(&self, _: ImageRef) -> Option<ImageView<'_>> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.after == Some(call) {
            self.cancel.cancel();
        }
        Some(ImageView::new(
            &self.pixels,
            32,
            24,
            otf_pixels::draw::engine::cpu::PixelFormat::Rgba8Premul,
        ))
    }
}

#[test]
fn a_cancel_stops_the_draw_between_tiles() {
    let run = |after: Option<usize>| {
        let cancel = Cancel::new();
        let calls = Arc::new(AtomicUsize::new(0));
        let source = Counting {
            pixels: [200u8, 40, 40, 255].repeat(32 * 24),
            calls: Arc::clone(&calls),
            cancel: cancel.clone(),
            after,
        };
        let scene = DrawScene::new(card(ImageRef::new(0)))
            .with_fonts(fonts().clone())
            .with_image_source(source);
        let result = picture(false)
            .resize(WIDTH, 2000)
            .with_cancel(&cancel)
            .draw(scene, DrawPlacement::default())
            .output(Format::Raw, EncodeOptions::default())
            .threads(1)
            .bytes();
        (result, calls.load(Ordering::SeqCst))
    };
    let (whole, all_calls) = run(None);
    assert!(whole.is_ok());
    assert!(
        all_calls > 8,
        "the draw spans many tiles: {all_calls} calls"
    );

    let (cancelled, calls) = run(Some(2));
    assert_eq!(cancelled.unwrap_err().code(), ErrorCode::Cancelled);
    assert!(
        calls < all_calls / 2,
        "stopped after {calls} of {all_calls} image reads"
    );
}

/// A Typeset-style page in points: a 4 × 2 inch card, set in sRGB.
fn page_in_points() -> Scene {
    let mut scene = Scene::with_unit(SceneUnit::Point);
    let mut builder = SceneBuilder::new(&mut scene);
    builder.set_blend_space(BlendSpace::Srgb).unwrap();
    let mut shadow = BoxShadow::new(
        Rect::new(72.0, 36.0, 216.0, 108.0),
        RectRadii::new(6.0, 6.0, 6.0, 6.0),
    );
    shadow.offset = Vec2::new(0.0, 2.0);
    shadow.blur = 8.0;
    builder
        .box_shadow(
            &shadow,
            Affine::IDENTITY,
            Color::from_srgb8(0, 0, 0, 64).into(),
        )
        .unwrap();
    builder.finish().unwrap();
    let mut drawing = Drawing::new(288.0, 144.0);
    drawing.steps = vec![
        // One inch square, an inch from the left and half an inch down.
        Step::Rect {
            x: 72.0,
            y: 36.0,
            width: 72.0,
            height: 72.0,
            radius: Radius::All(0.0),
            style: Style::fill(Color::from_srgb8(37, 99, 235, 255)),
        },
        Step::Rect {
            x: 144.0,
            y: 36.0,
            width: 72.0,
            height: 72.0,
            radius: Radius::All(6.0),
            style: Style::fill(Color::from_srgb8(255, 255, 255, 255)),
        },
        Step::Text(TextBox {
            width: Some(64.0),
            ..TextBox::new(
                "Invoice 2026-12",
                148.0,
                44.0,
                FontSpec::new("Noto Sans", 10.0),
                Color::from_srgb8(15, 23, 42, 255),
            )
        }),
    ];
    draw::build(
        &drawing,
        &mut scene,
        &Resources::fonts(fonts()),
        &draw::Limits::default(),
    )
    .unwrap();
    scene
}

#[test]
fn a_page_in_points_lands_where_its_dpi_puts_it() {
    // 4 × 2 inches at 150 dpi.
    let blank = Image::create(600, 300, Color::from_srgb8(248, 250, 252, 255)).unwrap();
    let drawn = blank.draw(
        DrawScene::new(page_in_points()).with_fonts(fonts().clone()),
        DrawPlacement::scaled(150.0, SceneUnit::Point),
    );
    let pixels = raw(drawn.clone());
    let at = |x: u32, y: u32| {
        let i = ((y * 600 + x) * 3) as usize;
        pixels[i..i + 3].to_vec()
    };
    // The blue square is pixels 150..300 across and 75..225 down.
    assert_eq!(at(151, 76), [37, 99, 235]);
    assert_eq!(at(298, 223), [37, 99, 235]);
    assert_ne!(at(148, 150), [37, 99, 235]);
    assert_ne!(at(225, 228), [37, 99, 235]);
    // Far from everything, the background.
    assert_eq!(at(10, 10), [248, 250, 252]);
    golden("page-in-points.png", drawn);
}

#[test]
fn a_placement_scaled_for_another_unit_is_refused() {
    let blank = Image::create(100, 50, Color::from_srgb8(255, 255, 255, 255)).unwrap();
    let result = blank
        .draw(
            DrawScene::new(page_in_points()).with_fonts(fonts().clone()),
            DrawPlacement::scaled(150.0, SceneUnit::Millimeter),
        )
        .descriptor();
    assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidArgument);
}

#[test]
fn placements_that_cannot_be_inverted_or_are_not_finite_are_errors() {
    for placement in [
        DrawPlacement::transform(Affine::scale(0.0)),
        DrawPlacement::at(f64::NAN, 0.0),
        DrawPlacement::scaled(f64::INFINITY, SceneUnit::Point),
    ] {
        let result = jpeg().draw(linear_shapes(), placement).descriptor();
        assert_eq!(
            result.unwrap_err().code(),
            ErrorCode::InvalidArgument,
            "{placement:?}"
        );
    }
}

#[test]
fn text_without_its_fonts_fails_the_run() {
    let result = jpeg()
        .draw(DrawScene::new(page_in_points()), DrawPlacement::default())
        .output(Format::Raw, EncodeOptions::default())
        .bytes();
    let error = result.unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidArgument);
    assert!(error.to_string().contains("font"), "{error}");
}

#[test]
fn fonts_lent_in_another_order_are_refused() {
    // The same faces, reversed: every handle now names another face, which
    // the font-identity check (D-97) refuses instead of drawing wrong glyphs.
    let mut faces: Vec<Font> = (0..fonts().len())
        .filter_map(|i| fonts().font(otf_pixels::draw::otf_fonts_core::FaceId(i)))
        .collect();
    faces.reverse();
    let result = jpeg()
        .draw(
            DrawScene::new(page_in_points()).with_fonts(faces),
            DrawPlacement::default(),
        )
        .output(Format::Raw, EncodeOptions::default())
        .bytes();
    let error = result.unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidArgument);
    assert!(error.to_string().contains("not the face"), "{error}");

    // In the right order, a list draws exactly what the collection does.
    let list: Vec<Font> = (0..fonts().len())
        .filter_map(|i| fonts().font(otf_pixels::draw::otf_fonts_core::FaceId(i)))
        .collect();
    let by_list = raw(jpeg().draw(
        DrawScene::new(page_in_points()).with_fonts(list),
        DrawPlacement::default(),
    ));
    let by_collection = raw(jpeg().draw(
        DrawScene::new(page_in_points()).with_fonts(fonts().clone()),
        DrawPlacement::default(),
    ));
    assert!(by_list == by_collection);
}

#[test]
fn an_image_step_without_its_image_fails_the_run() {
    let result = jpeg()
        .draw(
            DrawScene::new(card(ImageRef::new(0))).with_fonts(fonts().clone()),
            DrawPlacement::default(),
        )
        .output(Format::Raw, EncodeOptions::default())
        .bytes();
    assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidArgument);
}

#[test]
fn drawing_keeps_the_metadata() {
    let exif = b"Exif\0\0MM\0*\0\0\0\x08\0\0".to_vec();
    let xmp = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>".to_vec();
    let image = open(encode(picture(false), Format::Png))
        .with_exif(Some(exif.clone()))
        .with_xmp(Some(xmp.clone()))
        .with_icc_profile(Some(vec![1, 2, 3]));
    let drawn = image.draw(linear_shapes(), DrawPlacement::default());
    assert_eq!(drawn.exif(), Some(&exif[..]));
    assert_eq!(drawn.xmp(), Some(&xmp[..]));
    assert_eq!(drawn.icc_profile(), Some(&[1u8, 2, 3][..]));
    assert_eq!(drawn.descriptor().unwrap().width, WIDTH);
}

#[test]
fn drawing_over_a_shrunk_jpeg_draws_at_the_reduced_size() {
    // A draw is in pixels, so shrink-on-load must not move it, and the
    // shrunk pipeline still tiles exactly as it renders whole.
    let path = std::env::temp_dir().join(format!("otf-draw-{}.jpg", std::process::id()));
    std::fs::write(&path, encode(picture(false), Format::Jpeg)).unwrap();
    let shrunk = || {
        Image::open_with(&path, OpenOptions::default())
            .unwrap()
            .resize(160, 100)
            .draw(linear_shapes(), DrawPlacement::default())
    };
    assert_eq!(shrunk().descriptor().unwrap().width, 160);
    let tiled = shrunk()
        .output(Format::Raw, EncodeOptions::default())
        .threads(4)
        .bytes()
        .unwrap();
    let whole = shrunk()
        .output(Format::Raw, EncodeOptions::default())
        .bytes_via_reference()
        .unwrap();
    std::fs::remove_file(&path).ok();
    assert!(tiled == whole);
}

#[test]
fn create_makes_a_blank_image_of_one_colour() {
    let opaque = Image::create(5, 3, Color::from_srgb8(10, 20, 30, 255)).unwrap();
    assert_eq!(opaque.descriptor().unwrap().pixel, PixelFormat::Rgb8);
    assert_eq!(raw(opaque), [10, 20, 30].repeat(15));

    let clear = Image::create(2, 2, Color::from_srgb8(0, 0, 0, 0)).unwrap();
    assert_eq!(clear.descriptor().unwrap().pixel, PixelFormat::Rgba8);
    assert_eq!(raw(clear), vec![0; 16]);

    let translucent = Image::create(1, 1, Color::from_srgb8(200, 100, 50, 128)).unwrap();
    assert_eq!(raw(translucent), [200, 100, 50, 128]);

    assert_eq!(
        Image::create(0, 4, Color::from_srgb8(0, 0, 0, 255))
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
}

#[test]
fn a_huge_blank_canvas_is_never_held_whole() {
    // 16 000 × 16 000 RGB is 768 MB; drawing on it and cropping a corner
    // must touch only the tiles the crop asks for.
    let canvas = Image::create(16_000, 16_000, Color::from_srgb8(255, 255, 255, 255)).unwrap();
    let corner = canvas
        .draw(linear_shapes(), DrawPlacement::default())
        .crop(0, 0, 300, 200);
    let pixels = raw(corner);
    assert_eq!(pixels.len(), 300 * 200 * 3);
    assert_eq!(&pixels[..3], [255, 255, 255]);
}
