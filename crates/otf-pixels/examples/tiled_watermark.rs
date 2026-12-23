//! Tile a rotated, semi-transparent text watermark across a whole image.
//!
//! Run with the `draw` feature:
//!
//! ```text
//! cargo run --example tiled_watermark --features draw -- \
//!     photo.png proof.png "SAMPLE"
//! ```
//!
//! The label repeats on a grid rotated counter-clockwise across the image,
//! with enough margin around each copy to read over busy photos. Without a
//! third argument the label reads "SAMPLE". The output format follows the
//! output extension.

mod support;

use std::error::Error;
use std::path::Path;

use otf_2d_engine_draw::{
    Affine, Color, Drawing, FontSpec, Limits, Point, Resources, Step, Stroke, Style, TextBox, Vec2,
    build, measure_text,
};
use otf_pixels::{DrawPlacement, DrawScene, Image};

const ANGLE_DEGREES: f64 = -25.0;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or_else(usage)?;
    let output = args.next().ok_or_else(usage)?;
    let text = args
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "SAMPLE".to_owned());
    if args.next().is_some() {
        return Err(usage().into());
    }

    let image = Image::open(&input)?;
    let size = image.descriptor()?;
    let format = support::format_for(Path::new(&output))?;
    let (width, height) = (size.width as f32, size.height as f32);

    let fonts = support::fonts();
    let resources = Resources::fonts(&fonts);
    let limits = Limits::default();

    let font_size = (width.min(height) * 0.045).clamp(18.0, 64.0);
    let style = Style {
        // A thin dark outline keeps the white label visible on nearly white
        // photos as well as dark ones.
        stroke: Some(Stroke::new(Color::from_srgb8(15, 23, 42, 80), 1.0)),
        ..Style::fill(Color::from_srgb8(255, 255, 255, 86))
    };
    let template = TextBox {
        style,
        ..TextBox::new(
            text,
            0.0,
            0.0,
            FontSpec {
                weight: 700.0,
                ..FontSpec::new("Noto Sans", font_size)
            },
            Color::from_srgb8(255, 255, 255, 86),
        )
    };
    let metrics = measure_text(&template, &resources, &limits)?;
    let local_center = Point::new(
        f64::from(metrics.width) / 2.0,
        f64::from(metrics.height) / 2.0,
    );
    let (canvas_width, canvas_height) = (f64::from(width), f64::from(height));

    // Cover the image by walking a grid over the square that contains it
    // when rotated, then rotating each cell centre into place.
    let angle = ANGLE_DEGREES.to_radians();
    let (sin, cos) = angle.sin_cos();
    let step_x = metrics.width + font_size * 2.4;
    let step_y = metrics.height + font_size * 2.0;
    let diagonal = (canvas_width * canvas_width + canvas_height * canvas_height).sqrt();
    let cells_x = ((diagonal / f64::from(step_x)).ceil() as i32).max(1);
    let cells_y = ((diagonal / f64::from(step_y)).ceil() as i32).max(1);
    let center_x = canvas_width / 2.0;
    let center_y = canvas_height / 2.0;

    let mut steps = Vec::new();
    for row in -cells_y..=cells_y {
        let v = f64::from(row) * f64::from(step_y);
        for column in -cells_x..=cells_x {
            let u = f64::from(column) * f64::from(step_x);
            let target = Point::new(
                center_x + (u * cos - v * sin),
                center_y + (u * sin + v * cos),
            );
            let mut label = template.clone();
            label.style.transform = Affine::rotate_about(angle, local_center).then_translate(
                Vec2::new(target.x - local_center.x, target.y - local_center.y),
            );
            steps.push(Step::Text(label));
        }
    }

    let mut drawing = Drawing::new(width, height);
    drawing.steps = steps;
    let mut scene = otf_pixels::draw::Scene::new();
    build(&drawing, &mut scene, &resources, &limits)?;

    let watermarked = image.draw(
        DrawScene::new(scene).with_fonts(fonts),
        DrawPlacement::default(),
    );
    support::save(watermarked, Path::new(&output), format)?;
    eprintln!(
        "wrote {} ({}×{}, {} watermark tiles at {:.0}°)",
        Path::new(&output).display(),
        size.width,
        size.height,
        drawing.steps.len(),
        ANGLE_DEGREES
    );
    Ok(())
}

fn usage() -> String {
    "usage: tiled_watermark <input> <output> [text]".to_owned()
}
