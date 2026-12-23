//! Compose a 1200×630 social card over a blank canvas.
//!
//! Run with the `draw` feature:
//!
//! ```text
//! cargo run --example social_card --features draw -- \
//!     card.png "Ship images that stream" "Lazy, tiled, pure Rust image processing" logo.png
//! ```
//!
//! Every argument but the output is optional: the title and subtitle have
//! defaults, and without a logo the card draws a rounded "P" monogram. The
//! output format follows the output extension.

mod support;

use std::error::Error;
use std::path::Path;

use otf_2d_engine_draw::{
    Align, Color, Drawing, Extend, Fill, Fit, FontSpec, Limits, Radius, Resources, Step, Stop,
    Style, Tag, TextBox, VAlign, build,
};
use otf_pixels::draw::engine::geom::{Point, Rect, RectRadii, Vec2};
use otf_pixels::draw::engine::scene::{BoxShadow, Sampling};
use otf_pixels::draw::{BlendSpace, Scene, SceneBuilder};
use otf_pixels::{DrawImages, DrawPlacement, DrawScene, Image};

const WIDTH: u32 = 1200;
const HEIGHT: u32 = 630;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let output = args.next().ok_or_else(usage)?;
    let title = args
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Ship images that stream".to_owned());
    let subtitle = args
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Lazy, tiled, pure Rust image processing".to_owned());
    let logo_path = args.next();
    if args.next().is_some() {
        return Err(usage().into());
    }

    let format = support::format_for(Path::new(&output))?;
    let fonts = support::fonts();
    let limits = Limits::default();

    let mut images = DrawImages::new();
    let mut sizes = Vec::new();
    let logo = match &logo_path {
        Some(path) => {
            let logo_image = Image::open(path)?;
            let descriptor = logo_image.descriptor()?;
            sizes.push((descriptor.width, descriptor.height));
            Some(images.add(&logo_image)?)
        }
        None => None,
    };

    let (canvas_width, canvas_height) = (f64::from(WIDTH), f64::from(HEIGHT));
    let (width, height) = (WIDTH as f32, HEIGHT as f32);

    // Background: a diagonal navy-to-blue gradient with two soft blobs,
    // drawn first so the card and its shadow sit on top.
    let mut background = Drawing::new(width, height);
    background.steps = vec![
        Step::Rect {
            x: 0.0,
            y: 0.0,
            width,
            height,
            radius: Radius::None,
            style: Style::fill(Fill::Linear {
                from: Point::new(0.0, 0.0),
                to: Point::new(canvas_width, canvas_height),
                stops: vec![
                    Stop::new(0.0, Color::from_srgb8(15, 23, 42, 255)),
                    Stop::new(1.0, Color::from_srgb8(37, 99, 235, 255)),
                ],
                extend: Extend::Pad,
            }),
        },
        Step::Ellipse {
            cx: 1088.0,
            cy: 86.0,
            rx: 190.0,
            ry: 190.0,
            style: Style::fill(Color::from_srgb8(147, 197, 253, 48)),
        },
        Step::Ellipse {
            cx: 96.0,
            cy: 590.0,
            rx: 150.0,
            ry: 150.0,
            style: Style::fill(Color::from_srgb8(56, 189, 248, 42)),
        },
    ];
    let resources = if sizes.is_empty() {
        Resources::fonts(&fonts)
    } else {
        Resources::images(&sizes).with_fonts(&fonts)
    };
    let mut scene = Scene::new();
    build(&background, &mut scene, &resources, &limits)?;

    // Card shadow between the background and the card itself.
    let mut builder = SceneBuilder::new(&mut scene);
    builder.set_blend_space(BlendSpace::Srgb)?;
    let mut shadow = BoxShadow::new(
        Rect::new(72.0, 72.0, canvas_width - 72.0, canvas_height - 72.0),
        RectRadii::new(32.0, 32.0, 32.0, 32.0),
    );
    shadow.offset = Vec2::new(0.0, 18.0);
    shadow.blur = 36.0;
    builder.box_shadow(
        &shadow,
        otf_2d_engine_draw::Affine::IDENTITY,
        Color::from_srgb8(0, 0, 0, 96).into(),
    )?;
    builder.finish()?;

    // Foreground: the card, logo, wrapped text and a footer.
    let mut foreground = Drawing::new(width, height);
    let mut steps = vec![
        Step::Rect {
            x: 72.0,
            y: 72.0,
            width: width - 144.0,
            height: height - 144.0,
            radius: Radius::All(32.0),
            style: Style::fill(Color::from_srgb8(248, 250, 252, 255)),
        },
        // A soft accent disc on the right keeps the layout from feeling bare.
        Step::Ellipse {
            cx: 956.0,
            cy: 352.0,
            rx: 112.0,
            ry: 112.0,
            style: Style::fill(Color::from_srgb8(37, 99, 235, 24)),
        },
        Step::Ellipse {
            cx: 988.0,
            cy: 312.0,
            rx: 64.0,
            ry: 64.0,
            style: Style::fill(Color::from_srgb8(14, 165, 233, 32)),
        },
    ];

    match logo {
        Some(logo) => steps.push(Step::Image {
            image: logo,
            x: 116.0,
            y: 116.0,
            width: 96.0,
            height: 96.0,
            fit: Fit::Contain,
            radius: Radius::All(24.0),
            opacity: 1.0,
            sampling: Sampling::Bilinear,
            tag: Some(Tag {
                role: Some("Figure".to_owned()),
                alt: Some("Logo".to_owned()),
                ..Tag::default()
            }),
        }),
        None => {
            steps.push(Step::Rect {
                x: 116.0,
                y: 116.0,
                width: 96.0,
                height: 96.0,
                radius: Radius::All(24.0),
                style: Style::fill(Fill::Linear {
                    from: Point::new(116.0, 116.0),
                    to: Point::new(212.0, 212.0),
                    stops: vec![
                        Stop::new(0.0, Color::from_srgb8(37, 99, 235, 255)),
                        Stop::new(1.0, Color::from_srgb8(56, 189, 248, 255)),
                    ],
                    extend: Extend::Pad,
                }),
            });
            steps.push(Step::Text(TextBox {
                width: Some(96.0),
                height: Some(96.0),
                align: Align::Center,
                valign: VAlign::Middle,
                ..TextBox::new(
                    "P",
                    116.0,
                    116.0,
                    FontSpec {
                        weight: 700.0,
                        ..FontSpec::new("Noto Sans", 52.0)
                    },
                    Color::from_srgb8(255, 255, 255, 255),
                )
            }));
        }
    }

    steps.push(Step::Text(TextBox::new(
        "OPEN TECH FOUNDATION",
        236.0,
        132.0,
        FontSpec {
            weight: 700.0,
            ..FontSpec::new("Noto Sans", 16.0)
        },
        Color::from_srgb8(37, 99, 235, 255),
    )));
    steps.push(Step::Text(TextBox::new(
        "PIXELS · DRAW",
        236.0,
        158.0,
        FontSpec::new("Noto Sans", 15.0),
        Color::from_srgb8(100, 116, 139, 255),
    )));
    steps.push(Step::Text(TextBox {
        width: Some(680.0),
        max_lines: Some(2),
        ellipsis: true,
        line_height: Some(1.15),
        ..TextBox::new(
            title,
            116.0,
            246.0,
            FontSpec {
                weight: 700.0,
                ..FontSpec::new("Noto Sans", 54.0)
            },
            Color::from_srgb8(15, 23, 42, 255),
        )
    }));
    steps.push(Step::Text(TextBox {
        width: Some(680.0),
        max_lines: Some(2),
        ellipsis: true,
        line_height: Some(1.3),
        ..TextBox::new(
            subtitle,
            116.0,
            392.0,
            FontSpec::new("Noto Sans", 23.0),
            Color::from_srgb8(71, 85, 105, 255),
        )
    }));
    steps.push(Step::Text(TextBox::new(
        "otf-pixels · lazy, tiled image graphs",
        116.0,
        500.0,
        FontSpec::new("Noto Sans", 15.0),
        Color::from_srgb8(100, 116, 139, 255),
    )));
    steps.push(Step::Text(TextBox {
        width: Some(220.0),
        align: Align::End,
        ..TextBox::new(
            "1200 × 630",
            820.0,
            500.0,
            FontSpec::new("Noto Sans", 15.0),
            Color::from_srgb8(100, 116, 139, 255),
        )
    }));
    foreground.steps = steps;
    build(&foreground, &mut scene, &resources, &limits)?;

    let canvas = Image::create(WIDTH, HEIGHT, Color::from_srgb8(15, 23, 42, 255))?;
    let mut draw_scene = DrawScene::new(scene).with_fonts(fonts);
    if !images.is_empty() {
        draw_scene = draw_scene.with_images(images);
    }
    let card = canvas.draw(draw_scene, DrawPlacement::default());
    support::save(card, Path::new(&output), format)?;
    eprintln!(
        "wrote {} ({WIDTH}×{HEIGHT} social card)",
        Path::new(&output).display()
    );
    Ok(())
}

fn usage() -> String {
    "usage: social_card <output> [title] [subtitle] [logo]".to_owned()
}
