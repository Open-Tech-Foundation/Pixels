//! Stamp a text watermark in the bottom-right corner of an image.
//!
//! Run with the `draw` feature:
//!
//! ```text
//! cargo run --example text_watermark --features draw -- \
//!     input.png watermarked.png "© Pixels"
//! ```
//!
//! The output format follows the output extension (png, jpg/jpeg, webp,
//! avif, jxl, tiff or gif). Without a third argument the watermark reads
//! "© Pixels".

mod support;

use std::error::Error;
use std::path::Path;

use otf_2d_engine_draw::{
    Color, Drawing, FontSpec, Limits, Resources, Step, Style, TextBox, build, measure_text,
};
use otf_pixels::{DrawPlacement, DrawScene, Image};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or_else(usage)?;
    let output = args.next().ok_or_else(usage)?;
    let text = args
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "© Pixels".to_owned());
    if args.next().is_some() {
        return Err(usage().into());
    }

    let image = Image::open(&input)?;
    let size = image.descriptor()?;
    let format = support::format_for(Path::new(&output))?;

    let fonts = support::fonts();
    let resources = Resources::fonts(&fonts);
    let limits = Limits::default();

    // Scale the watermark with the image, and shrink a long label to fit.
    let margin = ((size.width.min(size.height) as f32) * 0.04).clamp(8.0, 48.0);
    let mut font_size = (size.width as f32 * 0.05).clamp(12.0, 96.0);
    let font = |size| FontSpec {
        weight: 700.0,
        ..FontSpec::new("Noto Sans", size)
    };
    let mut label = TextBox::new(
        text,
        0.0,
        0.0,
        font(font_size),
        Color::from_srgb8(255, 255, 255, 230),
    );
    let mut metrics = measure_text(&label, &resources, &limits)?;
    let available = (size.width as f32 - margin * 2.0).max(1.0);
    if metrics.width > available {
        font_size = (font_size * available / metrics.width).max(1.0);
        label.font.size = font_size;
        metrics = measure_text(&label, &resources, &limits)?;
    }

    let x = (size.width as f32 - margin - metrics.width).max(0.0);
    let y = (size.height as f32 - margin - metrics.height).max(0.0);
    label.x = x;
    label.y = y;

    // A soft dark shadow keeps light text readable over light photos.
    let mut shadow = label.clone();
    let offset = (font_size * 0.04).max(1.0);
    shadow.x += offset;
    shadow.y += offset;
    shadow.style = Style::fill(Color::from_srgb8(0, 0, 0, 170));

    let mut drawing = Drawing::new(size.width as f32, size.height as f32);
    drawing.steps = vec![Step::Text(shadow), Step::Text(label)];

    let mut scene = otf_pixels::draw::Scene::new();
    build(&drawing, &mut scene, &resources, &limits)?;

    let watermarked = image.draw(
        DrawScene::new(scene).with_fonts(fonts),
        DrawPlacement::default(),
    );
    support::save(watermarked, Path::new(&output), format)?;
    eprintln!(
        "wrote {} ({}×{}, watermark at {:.0},{:.0})",
        Path::new(&output).display(),
        size.width,
        size.height,
        x,
        y
    );
    Ok(())
}

fn usage() -> String {
    "usage: text_watermark <input> <output> [text]".to_owned()
}
