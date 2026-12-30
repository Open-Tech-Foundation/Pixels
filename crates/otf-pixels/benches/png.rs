//! PNG encoding: time and file size at each kind of level.
//!
//! ```text
//! tsr bench:png
//! cargo bench -p otf-pixels --features draw --bench png -- [file...]
//! cargo bench -p otf-pixels --features draw --bench png -- --save=<dir>
//! ```
//!
//! With `--save` nothing is timed: the overlay is written at levels 1 and 7,
//! as the test input for otf-compress in `testdata/overlay`.
//!
//! Three pictures of 1200 × 630, the size of a social card: a card (flat
//! areas, a gradient, antialiased text), opaque RGBA as a renderer gives it;
//! a photo-like RGB picture (smooth shapes and sensor noise); and a
//! translucent RGBA overlay. Files named on the command line are measured
//! too, as decoded.
//!
//! Level 0 stores what the filters give, so its time is everything but the
//! DEFLATE search; TreeFrame's `bench:stages` calls it "filter and write".
//! Each time is the median of the runs in a fixed budget, single-threaded.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "a benchmark binary reports to stdout and operates on known-good values"
)]

use std::time::{Duration, Instant};

use otf_2d_engine_draw::{
    self as draw, Drawing, Extend, Fill, FontSpec, Radius, Resources, Step, Stop, Style, TextBox,
};
use otf_pixels::draw::engine::geom::Point;
use otf_pixels::draw::otf_fonts_core::Collection;
use otf_pixels::draw::{Color, Scene};
use otf_pixels::{
    DrawPlacement, DrawScene, EncodeOptions, Format, Image, ImageDescriptor, PixelFormat,
};

const WIDTH: u32 = 1200;
const HEIGHT: u32 = 630;
/// Stored, the fast levels' ends, zlib's default, ours, and the best.
const LEVELS: [u8; 6] = [0, 1, 3, 6, 7, 9];
const BUDGET: Duration = Duration::from_millis(700);

fn main() {
    let save = std::env::args().find_map(|a| a.strip_prefix("--save=").map(str::to_owned));
    if let Some(dir) = save {
        let image = overlay();
        for level in [1, 7] {
            let options = EncodeOptions::default()
                .with_compression_level(level)
                .unwrap();
            let png = image.clone().output(Format::Png, options).bytes().unwrap();
            std::fs::write(format!("{dir}/overlay-level{level}.png"), png).unwrap();
        }
        return;
    }
    println!(
        "{:<12} {:>5} {:>9} {:>11}",
        "picture", "level", "ms", "bytes"
    );
    report("card", &card());
    report("photo", &photo());
    report("overlay", &overlay());
    // Cargo passes `--bench` itself.
    for path in std::env::args().skip(1).filter(|a| !a.starts_with("--")) {
        let name = path.rsplit('/').next().unwrap_or_default().to_owned();
        report(&name, &decoded(Image::open(&path).unwrap()));
    }
}

/// `image` as pixels in memory, so that only encoding is timed.
fn decoded(image: Image) -> Image {
    let descriptor = image.descriptor().unwrap();
    let pixels = image
        .output(Format::Raw, EncodeOptions::default())
        .bytes()
        .unwrap();
    Image::from_raw(descriptor, pixels).unwrap()
}

fn report(name: &str, image: &Image) {
    for level in LEVELS {
        let encode = || {
            let options = EncodeOptions::default()
                .with_compression_level(level)
                .unwrap();
            let output = image.clone().output(Format::Png, options).threads(1);
            let start = Instant::now();
            let png = output.bytes().unwrap();
            (start.elapsed(), png.len())
        };
        let (_, bytes) = encode();
        let start = Instant::now();
        let mut times = Vec::new();
        while times.len() < 5 || start.elapsed() < BUDGET {
            times.push(encode().0);
        }
        times.sort_unstable();
        let ms = times[times.len() / 2].as_secs_f64() * 1000.0;
        println!("{name:<12} {level:>5} {ms:>9.1} {bytes:>11}");
    }
}

/// A social card, drawn as TreeFrame's is and kept as opaque RGBA.
fn card() -> Image {
    let mut fonts = Collection::new();
    otf_fonts_bundled::add_to(&mut fonts);
    let text = |text: &str, x: f32, y: f32, size: f32, color: Color| {
        Step::Text(TextBox {
            width: Some(900.0),
            ..TextBox::new(text, x, y, FontSpec::new("Noto Sans", size), color)
        })
    };
    let slate = Color::from_srgb8(15, 23, 42, 255);
    let grey = Color::from_srgb8(100, 116, 139, 255);
    let mut drawing = Drawing::new(WIDTH as f32, HEIGHT as f32);
    drawing.steps = vec![
        Step::Rect {
            x: 0.0,
            y: 0.0,
            width: WIDTH as f32,
            height: 180.0,
            radius: Radius::None,
            style: Style::fill(Fill::Linear {
                from: Point::new(0.0, 0.0),
                to: Point::new(f64::from(WIDTH), 180.0),
                stops: vec![
                    Stop::new(0.0, Color::from_srgb8(37, 99, 235, 255)),
                    Stop::new(1.0, Color::from_srgb8(147, 51, 234, 255)),
                ],
                extend: Extend::Pad,
            }),
        },
        Step::Rect {
            x: 60.0,
            y: 110.0,
            width: 140.0,
            height: 140.0,
            radius: Radius::All(28.0),
            style: Style::fill(Color::from_srgb8(250, 204, 21, 255)),
        },
        text(
            "Ship images that stream, tile by tile",
            60.0,
            290.0,
            64.0,
            slate,
        ),
        text(
            "Lazy, tiled, pure Rust image processing for servers",
            60.0,
            480.0,
            28.0,
            grey,
        ),
        text("opentechf.org · 5 min read", 60.0, 550.0, 22.0, grey),
    ];
    let mut scene = Scene::new();
    draw::build(
        &drawing,
        &mut scene,
        &Resources::fonts(&fonts),
        &draw::Limits::default(),
    )
    .unwrap();
    let page = Image::create(WIDTH, HEIGHT, Color::WHITE).unwrap();
    decoded(
        page.draw(
            DrawScene::new(scene).with_fonts(fonts),
            DrawPlacement::default(),
        )
        .to_pixel_format(PixelFormat::Rgba8),
    )
}

/// Deterministic noise, 0..=255.
fn noise(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state & 0xff) as f32
}

fn photo() -> Image {
    let mut state = 0x9e37_79b9;
    let mut pixels = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (fx, fy) = (x as f32, y as f32);
            let shape = (fx / 61.0).sin() * (fy / 47.0).cos() * 50.0
                + ((fx + 2.0 * fy) / 23.0).sin() * 14.0;
            let light = 60.0 + fy / HEIGHT as f32 * 90.0;
            for channel in [1.0, 0.85, 0.6] {
                let grain = noise(&mut state) / 64.0;
                pixels.push(((light + shape) * channel + grain).clamp(0.0, 255.0) as u8);
            }
        }
    }
    let descriptor = ImageDescriptor::new(WIDTH, HEIGHT, PixelFormat::Rgb8).unwrap();
    Image::from_raw(descriptor, pixels).unwrap()
}

/// A soft spot of colour that fades out: every alpha there is.
fn overlay() -> Image {
    let mut pixels = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (dx, dy) = (x as f32 - 600.0, y as f32 - 315.0);
            let alpha = 255.0 - dx.hypot(dy) * 0.6;
            pixels.extend([
                (x * 255 / WIDTH) as u8,
                90,
                (y * 255 / HEIGHT) as u8,
                alpha.clamp(0.0, 255.0) as u8,
            ]);
        }
    }
    let descriptor = ImageDescriptor::new(WIDTH, HEIGHT, PixelFormat::Rgba8).unwrap();
    Image::from_raw(descriptor, pixels).unwrap()
}
