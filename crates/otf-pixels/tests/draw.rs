//! Drawing 2D-Engine scenes over images (the `draw` feature, 2D-Engine Doc
//! 05 §5): shapes, text, images, shadows and blend modes over JPEG and PNG,
//! checked against goldens; tiles byte-identical to a whole render in both
//! blend spaces and every blend mode; cancellation mid-draw; and a page-like scene in points placed at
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
    self as draw, BlendMode, Drawing, DropShadow, Fill, Fit, FontSpec, Pattern, Radius, Resources,
    Step, Stroke, Style, TextBox,
};
use otf_pixels::draw::engine::geom::{PathBuilder, Point, Rect, RectRadii, Vec2};
use otf_pixels::draw::engine::scene::{BoxShadow, FillRule, Paint, Sampling};
use otf_pixels::draw::otf_fonts_core::{Collection, Font};
use otf_pixels::draw::{
    Affine, BlendSpace, Color, ImageRef, ImageSource, ImageView, Scene, SceneBuilder, SceneUnit,
    build_error,
};
use otf_pixels::{
    Cancel, ChannelOrder, DrawImages, DrawPlacement, DrawScene, EncodeOptions, ErrorCode, Format,
    Image, ImageDescriptor, Limit, OpenOptions, PixelFormat, PixelsError,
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
fn a_text_watermark_lands_bottom_right_and_leaves_the_rest_untouched() {
    let base = picture(false);
    let before = raw(base.clone());
    let fonts = fonts().clone();
    let resources = Resources::fonts(&fonts);
    let limits = draw::Limits::default();
    let mut label = TextBox::new(
        "© Pixels",
        0.0,
        0.0,
        FontSpec {
            weight: 700.0,
            ..FontSpec::new("Noto Sans", 20.0)
        },
        Color::from_srgb8(255, 255, 255, 220),
    );
    let metrics = draw::measure_text(&label, &resources, &limits).unwrap();
    let margin = 12.0;
    label.x = WIDTH as f32 - margin - metrics.width;
    label.y = HEIGHT as f32 - margin - metrics.height;

    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = vec![Step::Text(label.clone())];
    let mut scene = Scene::new();
    draw::build(&drawing, &mut scene, &resources, &limits).unwrap();
    let drawn = base.draw(
        DrawScene::new(scene).with_fonts(fonts),
        DrawPlacement::default(),
    );
    assert_eq!(
        drawn.descriptor().unwrap(),
        ImageDescriptor::new(WIDTH, HEIGHT, PixelFormat::Rgb8).unwrap()
    );
    let after = raw(drawn);
    let at = |pixels: &[u8], x: u32, y: u32| {
        let i = ((y * WIDTH + x) * 3) as usize;
        pixels[i..i + 3].to_vec()
    };
    let mut changed_inside = 0;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let inside = x as f32 >= label.x
                && x as f32 <= label.x + metrics.width
                && y as f32 >= label.y
                && y as f32 <= label.y + metrics.height;
            if at(&after, x, y) == at(&before, x, y) {
                continue;
            }
            assert!(
                inside,
                "({x}, {y}) changed outside the watermark box at ({}, {})",
                label.x, label.y
            );
            changed_inside += 1;
        }
    }
    assert!(
        changed_inside > 50,
        "the watermark changed only {changed_inside} pixels"
    );
    assert_eq!(at(&after, 4, 4), at(&before, 4, 4));
}

#[test]
fn an_image_watermark_lands_bottom_right_and_respects_opacity() {
    let base = picture(false);
    let before = raw(base.clone());
    let mut images = DrawImages::new();
    let logo = images.add(&sticker()).unwrap();
    let sizes = vec![(32u32, 24u32)];
    let (x, y, width, height) = (200.0, 132.0, 104.0, 56.0);
    let render = |opacity: f32| {
        let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
        drawing.steps = vec![Step::Image {
            image: logo,
            x,
            y,
            width,
            height,
            fit: Fit::Contain,
            radius: Radius::All(12.0),
            opacity,
            sampling: Sampling::Bilinear,
            tag: None,
        }];
        let mut scene = Scene::new();
        draw::build(
            &drawing,
            &mut scene,
            &Resources::images(&sizes),
            &draw::Limits::default(),
        )
        .unwrap();
        raw(base.clone().draw(
            DrawScene::new(scene).with_images(images.clone()),
            DrawPlacement::default(),
        ))
    };

    let after = render(0.85);
    let at = |pixels: &[u8], x: u32, y: u32| {
        let i = ((y * WIDTH + x) * 3) as usize;
        pixels[i..i + 3].to_vec()
    };
    let mut changed = 0;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if at(&after, x, y) == at(&before, x, y) {
                continue;
            }
            assert!(
                (200..=304).contains(&x) && (132..=188).contains(&y),
                "({x}, {y}) changed outside the logo box"
            );
            changed += 1;
        }
    }
    assert!(changed > 500, "the logo changed only {changed} pixels");
    assert!(
        render(0.0) == before,
        "opacity 0 must leave the image as it was"
    );
}

#[test]
fn a_rotated_tiled_watermark_covers_the_image_and_tiles_identically() {
    let base = picture(false);
    let before = raw(base.clone());
    let fonts = fonts().clone();
    let resources = Resources::fonts(&fonts);
    let limits = draw::Limits::default();
    let template = TextBox {
        style: Style {
            stroke: Some(Stroke::new(Color::from_srgb8(15, 23, 42, 80), 1.0)),
            ..Style::fill(Color::from_srgb8(255, 255, 255, 86))
        },
        ..TextBox::new(
            "SAMPLE",
            0.0,
            0.0,
            FontSpec {
                weight: 700.0,
                ..FontSpec::new("Noto Sans", 20.0)
            },
            Color::from_srgb8(255, 255, 255, 86),
        )
    };
    let metrics = draw::measure_text(&template, &resources, &limits).unwrap();
    let local_center = Point::new(
        f64::from(metrics.width) / 2.0,
        f64::from(metrics.height) / 2.0,
    );
    let angle = (-25.0_f64).to_radians();
    let (sin, cos) = angle.sin_cos();
    let step_x = metrics.width + 48.0;
    let step_y = metrics.height + 40.0;
    let mut steps = Vec::new();
    for row in -6..=6 {
        let v = f64::from(row) * f64::from(step_y);
        for column in -4..=4 {
            let u = f64::from(column) * f64::from(step_x);
            let target = Point::new(
                f64::from(WIDTH) / 2.0 + (u * cos - v * sin),
                f64::from(HEIGHT) / 2.0 + (u * sin + v * cos),
            );
            let mut tile = template.clone();
            tile.style.transform = Affine::rotate_about(angle, local_center).then_translate(
                Vec2::new(target.x - local_center.x, target.y - local_center.y),
            );
            steps.push(Step::Text(tile));
        }
    }
    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = steps;
    let mut scene = Scene::new();
    draw::build(&drawing, &mut scene, &resources, &limits).unwrap();
    let drawn = base.draw(
        DrawScene::new(scene).with_fonts(fonts),
        DrawPlacement::default(),
    );
    let after = raw(drawn.clone());
    let at = |pixels: &[u8], x: u32, y: u32| {
        let i = ((y * WIDTH + x) * 3) as usize;
        pixels[i..i + 3].to_vec()
    };
    let mut quadrants = [0usize; 4];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if at(&after, x, y) != at(&before, x, y) {
                let index = usize::from(x >= WIDTH / 2) + 2 * usize::from(y >= HEIGHT / 2);
                quadrants[index] += 1;
            }
        }
    }
    assert!(
        quadrants.iter().all(|&count| count > 100),
        "every quadrant needs watermark pixels: {quadrants:?}"
    );
    let (tiled, whole) = tiled_and_whole(&drawn);
    assert!(
        tiled == whole,
        "tiled watermark differs from the whole render"
    );
}

#[test]
fn a_social_card_composes_gradient_shadow_image_and_wrapped_text() {
    let width = 600u32;
    let height = 315u32;
    let fonts = fonts().clone();
    let mut images = DrawImages::new();
    let logo = images.add(&sticker()).unwrap();
    let sizes = vec![(32u32, 24u32)];
    let resources = Resources::images(&sizes).with_fonts(&fonts);
    let limits = draw::Limits::default();

    let mut background = Drawing::new(width as f32, height as f32);
    background.steps = vec![Step::Rect {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        radius: Radius::None,
        style: Style::fill(draw::Fill::Linear {
            from: Point::new(0.0, 0.0),
            to: Point::new(f64::from(width), f64::from(height)),
            stops: vec![
                draw::Stop::new(0.0, Color::from_srgb8(15, 23, 42, 255)),
                draw::Stop::new(1.0, Color::from_srgb8(37, 99, 235, 255)),
            ],
            extend: draw::Extend::Pad,
        }),
    }];
    let mut scene = Scene::new();
    draw::build(&background, &mut scene, &resources, &limits).unwrap();

    let mut builder = SceneBuilder::new(&mut scene);
    builder.set_blend_space(BlendSpace::Srgb).unwrap();
    let mut shadow = BoxShadow::new(
        Rect::new(
            36.0,
            36.0,
            f64::from(width) - 36.0,
            f64::from(height) - 36.0,
        ),
        RectRadii::new(16.0, 16.0, 16.0, 16.0),
    );
    shadow.offset = Vec2::new(0.0, 9.0);
    shadow.blur = 18.0;
    builder
        .box_shadow(
            &shadow,
            Affine::IDENTITY,
            Color::from_srgb8(0, 0, 0, 96).into(),
        )
        .unwrap();
    builder.finish().unwrap();

    let mut foreground = Drawing::new(width as f32, height as f32);
    foreground.steps = vec![
        Step::Rect {
            x: 36.0,
            y: 36.0,
            width: width as f32 - 72.0,
            height: height as f32 - 72.0,
            radius: Radius::All(16.0),
            style: Style::fill(Color::from_srgb8(248, 250, 252, 255)),
        },
        Step::Image {
            image: logo,
            x: 58.0,
            y: 58.0,
            width: 48.0,
            height: 48.0,
            fit: Fit::Contain,
            radius: Radius::All(12.0),
            opacity: 1.0,
            sampling: Sampling::Bilinear,
            tag: None,
        },
        Step::Text(TextBox {
            width: Some(300.0),
            max_lines: Some(2),
            ellipsis: true,
            line_height: Some(1.15),
            ..TextBox::new(
                "Ship images that stream — tile by tile in Rust",
                58.0,
                132.0,
                FontSpec {
                    weight: 700.0,
                    ..FontSpec::new("Noto Sans", 27.0)
                },
                Color::from_srgb8(15, 23, 42, 255),
            )
        }),
    ];
    draw::build(&foreground, &mut scene, &resources, &limits).unwrap();

    let canvas = Image::create(width, height, Color::from_srgb8(15, 23, 42, 255)).unwrap();
    let card = canvas.draw(
        DrawScene::new(scene).with_fonts(fonts).with_images(images),
        DrawPlacement::default(),
    );
    assert_eq!(
        card.descriptor().unwrap(),
        ImageDescriptor::new(width, height, PixelFormat::Rgb8).unwrap()
    );
    let pixels = raw(card);
    let at = |x: u32, y: u32| {
        let i = ((y * width + x) * 3) as usize;
        pixels[i..i + 3].to_vec()
    };
    // The diagonal gradient changes across the exposed canvas edge.
    assert_ne!(at(2, 2), at(width - 3, 2));
    // The card face is flat near-white away from content.
    assert_eq!(at(500, 80), [248, 250, 252]);
    // The logo box contains its sticker colours.
    assert_ne!(at(70, 70), [248, 250, 252]);
    // Wrapped dark title text paints a clear number of dark pixels.
    let mut dark = 0;
    for y in 132..220 {
        for x in 58..358 {
            let pixel = at(x, y);
            if pixel[0] < 80 && pixel[1] < 80 && pixel[2] < 100 {
                dark += 1;
            }
        }
    }
    assert!(dark > 100, "wrapped title painted only {dark} dark pixels");
}

/// Overlapping inks and a hatched panel. `blend` is how each disc mixes with
/// the image and the discs before it.
fn inks(blend: BlendMode) -> Scene {
    let disc = |cx: f32, cy: f32, color: Color| Step::Ellipse {
        cx,
        cy,
        rx: 52.0,
        ry: 52.0,
        style: Style {
            blend,
            ..Style::fill(color)
        },
    };
    let hatch = Pattern::new(
        12.0,
        12.0,
        vec![Step::Line {
            points: vec![Point::new(0.0, 12.0), Point::new(12.0, 0.0)],
            style: Style::stroke(Stroke::new(Color::from_srgb8(120, 60, 160, 255), 3.0)),
        }],
    );
    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = vec![
        disc(90.0, 76.0, Color::from_srgb8(0, 174, 239, 255)),
        disc(150.0, 76.0, Color::from_srgb8(236, 0, 140, 255)),
        disc(120.0, 126.0, Color::from_srgb8(255, 242, 0, 255)),
        Step::Rect {
            x: 210.0,
            y: 40.0,
            width: 90.0,
            height: 120.0,
            radius: Radius::All(10.0),
            style: Style::fill(Fill::Pattern {
                pattern: hatch.into(),
                transform: Affine::IDENTITY,
                color: None,
            }),
        },
    ];
    let mut scene = Scene::new();
    draw::build(
        &drawing,
        &mut scene,
        &Resources::NONE,
        &draw::Limits::default(),
    )
    .unwrap();
    scene
}

fn rgb_at(pixels: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * WIDTH + x) * 3) as usize;
    [pixels[i], pixels[i + 1], pixels[i + 2]]
}

/// The pixel at (60, 70) lies in the cyan disc alone; `mix` is the formula
/// for one channel of the photo and the ink, both `0..=1`.
fn check_ink(photo: &[u8], drawn: &[u8], mix: fn(f32, f32) -> f32) {
    let ink = [0.0, 174.0, 239.0];
    let (under, got) = (rgb_at(photo, 60, 70), rgb_at(drawn, 60, 70));
    for channel in 0..3 {
        let want = mix(f32::from(under[channel]) / 255.0, ink[channel] / 255.0) * 255.0;
        let got = f32::from(got[channel]);
        assert!(
            (got - want).abs() <= 1.0,
            "channel {channel}: {got}, {want}"
        );
    }
    assert_eq!(rgb_at(drawn, 5, 5), rgb_at(photo, 5, 5));
}

#[test]
fn a_drawing_multiplies_over_a_jpeg() {
    let drawn = || jpeg().draw(inks(BlendMode::Multiply), DrawPlacement::default());
    check_ink(&raw(jpeg()), &raw(drawn()), |photo, ink| photo * ink);
    golden("multiply-over-jpeg.png", drawn());
}

#[test]
fn a_drawing_screens_over_a_jpeg() {
    let drawn = || jpeg().draw(inks(BlendMode::Screen), DrawPlacement::default());
    check_ink(&raw(jpeg()), &raw(drawn()), |photo, ink| {
        photo + ink - photo * ink
    });
    golden("screen-over-jpeg.png", drawn());
}

/// `steps` in one group, isolated or casting `shadows`.
fn grouped(steps: Vec<Step>, isolated: bool, shadows: Vec<DropShadow>) -> DrawScene {
    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = vec![Step::Group {
        steps,
        transform: Affine::IDENTITY,
        opacity: 1.0,
        blend: BlendMode::SrcOver,
        isolated,
        knockout: false,
        shadows,
        clip: None,
        tag: None,
    }];
    let mut scene = Scene::new();
    draw::build(
        &drawing,
        &mut scene,
        &Resources::fonts(fonts()),
        &draw::Limits::default(),
    )
    .unwrap();
    DrawScene::new(scene).with_fonts(fonts().clone())
}

/// Text and a star, casting one drop shadow together.
fn lettering() -> DrawScene {
    grouped(
        vec![
            Step::Text(TextBox::new(
                "Drop shadow",
                24.0,
                24.0,
                FontSpec::new("Noto Sans", 40.0),
                Color::from_srgb8(255, 255, 255, 255),
            )),
            Step::Path {
                data: "M160 90 L182 182 L104 124 L216 124 L138 182 Z".into(),
                style: Style::fill(Color::from_srgb8(250, 204, 21, 255)),
            },
        ],
        false,
        vec![DropShadow {
            offset_x: 5.0,
            offset_y: 6.0,
            blur: 8.0,
            color: Color::from_srgb8(0, 0, 0, 180).into(),
        }],
    )
}

#[test]
fn a_drop_shadow_falls_on_a_jpeg() {
    let drawn = || jpeg().draw(lettering(), DrawPlacement::default());
    let (photo, shadowed) = (raw(jpeg()), raw(drawn()));
    // Just right of the star's right point: only the shadow, darker.
    let (before, after) = (rgb_at(&photo, 210, 132), rgb_at(&shadowed, 210, 132));
    assert!(
        before.iter().zip(after).all(|(b, a)| a < *b),
        "{before:?} to {after:?}"
    );
    assert_eq!(rgb_at(&shadowed, 5, 195), rgb_at(&photo, 5, 195));
    golden("drop-shadow-over-jpeg.png", drawn());
}

#[test]
fn an_isolated_group_does_not_blend_with_the_image() {
    let disc = || {
        vec![Step::Ellipse {
            cx: 90.0,
            cy: 76.0,
            rx: 52.0,
            ry: 52.0,
            style: Style {
                blend: BlendMode::Multiply,
                ..Style::fill(Color::from_srgb8(0, 174, 239, 255))
            },
        }]
    };
    let draw = |isolated| {
        raw(picture(false).draw(
            grouped(disc(), isolated, Vec::new()),
            DrawPlacement::default(),
        ))
    };
    assert_eq!(rgb_at(&draw(true), 60, 70), [0, 174, 239]);
    check_ink(&raw(picture(false)), &draw(false), |photo, ink| photo * ink);
}

/// Shapes in `space`, each its own `blend` layer: overlapping, translucent,
/// and one inside a translucent group.
fn layered(space: BlendSpace, blend: BlendMode) -> Scene {
    let mut scene = Scene::new();
    let mut builder = SceneBuilder::new(&mut scene);
    builder.set_blend_space(space).unwrap();
    let mut shape = |alpha: f32, color: Color, cx: f64, cy: f64| {
        builder
            .push_layer(blend, alpha, Affine::IDENTITY, None)
            .unwrap();
        builder
            .fill(
                FillRule::NonZero,
                Affine::IDENTITY,
                &Paint::Solid(color.into()),
                &PathBuilder::new()
                    .ellipse(Point::new(cx, cy), Vec2::new(70.3, 44.7))
                    .build(),
            )
            .unwrap();
        builder.pop_layer().unwrap();
    };
    shape(1.0, Color::from_srgb8(230, 180, 40, 255), 90.2, 70.4);
    shape(0.6, Color::from_srgb8(24, 42, 196, 255), 150.7, 92.1);
    shape(1.0, Color::from_srgb8(200, 40, 120, 140), 214.5, 120.9);
    builder
        .push_layer(BlendMode::SrcOver, 0.7, Affine::IDENTITY, None)
        .unwrap();
    builder
        .push_layer(blend, 1.0, Affine::IDENTITY, None)
        .unwrap();
    builder
        .fill(
            FillRule::NonZero,
            Affine::rotate(0.2),
            &Paint::Solid(Color::from_srgb8(90, 220, 130, 255).into()),
            &PathBuilder::new()
                .rect(Rect::new(60.0, 60.0, 260.0, 110.0))
                .build(),
        )
        .unwrap();
    builder.pop_layer().unwrap();
    builder.pop_layer().unwrap();
    builder.finish().unwrap();
    scene
}

/// Every mode in `space`, over an image `alpha` or not: tiles are the whole
/// render, and every mode but one draws something else than source-over.
fn every_mode_tiles(space: BlendSpace, alpha: bool) {
    // Tall enough for the scheduler to cut into several strips.
    let base = picture(alpha).resize(WIDTH, 480);
    let place = DrawPlacement::transform(Affine::scale(1.6).then_translate(Vec2::new(-40.4, 63.7)));
    let mut plain = None;
    for blend in BlendMode::ALL {
        let image = base.clone().draw(layered(space, blend), place);
        let (tiled, whole) = tiled_and_whole(&image);
        assert!(tiled == whole, "{space:?} {blend:?} {alpha}: tiles differ");
        if blend == BlendMode::SrcOver {
            plain = Some(whole);
        } else {
            assert!(Some(whole) != plain, "{space:?} {blend:?} had no effect");
        }
    }
    assert!(plain.is_some());
}

#[test]
fn every_blend_mode_tiles_identically_in_srgb() {
    every_mode_tiles(BlendSpace::Srgb, false);
}

#[test]
fn every_blend_mode_tiles_identically_in_srgb_with_alpha() {
    every_mode_tiles(BlendSpace::Srgb, true);
}

#[test]
fn every_blend_mode_tiles_identically_in_linear_light() {
    every_mode_tiles(BlendSpace::LinearLight, false);
}

#[test]
fn every_blend_mode_tiles_identically_in_linear_light_with_alpha() {
    every_mode_tiles(BlendSpace::LinearLight, true);
}

#[test]
fn patterns_and_drop_shadows_tile_identically() {
    let place = DrawPlacement::transform(Affine::scale(2.3).then_translate(Vec2::new(-40.4, 33.7)));
    for alpha in [false, true] {
        let base = picture(alpha).resize(WIDTH, 700);
        let patterns = base.clone().draw(inks(BlendMode::Multiply), place);
        let shadows = base.draw(lettering(), place);
        for (name, image) in [("patterns", patterns), ("shadows", shadows)] {
            let (tiled, whole) = tiled_and_whole(&image);
            assert!(tiled == whole, "{name}, alpha {alpha}: tiles differ");
        }
    }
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

/// The error of building a drawing of `text` within `limits`.
fn build_text(text: &str, size: f32, limits: &draw::Limits) -> Result<(), PixelsError> {
    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = vec![Step::Text(TextBox {
        width: Some(100.0),
        ..TextBox::new(
            text,
            0.0,
            0.0,
            FontSpec::new("Noto Sans", size),
            Color::BLACK,
        )
    })];
    let mut scene = Scene::new();
    draw::build(&drawing, &mut scene, &Resources::fonts(fonts()), limits)
        .map_err(|error| build_error(&error))
}

#[test]
fn text_that_takes_too_much_work_is_a_limit_error() {
    let limits = draw::Limits {
        text_work: 10,
        ..draw::Limits::default()
    };
    let text = "more words than ten steps can lay out";
    let error = build_text(text, 20.0, &limits).unwrap_err();
    assert_eq!(error.code(), ErrorCode::LimitExceeded);
    assert!(
        matches!(
            error,
            PixelsError::LimitExceeded {
                limit: Limit::TextWork,
                requested: 11,
                allowed: 10,
            }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("text_work"), "{error}");
    build_text(text, 20.0, &draw::Limits::default()).unwrap();
}

#[test]
fn any_other_mistake_in_a_drawing_names_its_field() {
    let error = build_text("text", f32::NAN, &draw::Limits::default()).unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidArgument);
    assert!(error.to_string().contains("steps[0]"), "{error}");
}

#[test]
fn a_frame_the_engine_rendered_goes_in_as_it_is() {
    use otf_pixels::draw::engine::cpu::{CpuRenderer, PixelFormat as Target, Pixmap, RenderParams};
    let scene = layered(BlendSpace::Srgb, BlendMode::Multiply);
    let mut frame = Pixmap::new(WIDTH, HEIGHT, Target::Rgba8Premul);
    CpuRenderer::new()
        .render(
            &scene,
            &mut frame.as_target(),
            &RenderParams::new(WIDTH, HEIGHT),
        )
        .unwrap();
    let stride = WIDTH as usize * 4;
    let image =
        Image::from_srgb_premultiplied(WIDTH, HEIGHT, stride, ChannelOrder::Rgba, frame.data());
    let pixels = raw(image.unwrap());
    // Premultiplied again it is the frame, bit for bit.
    let mut alphas = [0; 3];
    for (straight, stored) in pixels.chunks_exact(4).zip(frame.data().chunks_exact(4)) {
        let alpha = u32::from(straight[3]);
        let again = |c: u8| ((u32::from(c) * alpha + 127) / 255) as u8;
        let [r, g, b] = [0, 1, 2].map(|i| again(straight[i]));
        assert_eq!([r, g, b, straight[3]], stored);
        alphas[usize::from(alpha > 0) + usize::from(alpha == 255)] += 1;
    }
    assert!(
        alphas.iter().all(|&n| n > 100),
        "clear, translucent and opaque pixels: {alphas:?}"
    );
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
