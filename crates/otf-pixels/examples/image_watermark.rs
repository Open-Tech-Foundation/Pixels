//! Overlay a logo or image watermark in the bottom-right corner of an image.
//!
//! Run with the `draw` feature:
//!
//! ```text
//! cargo run --example image_watermark --features draw -- \
//!     photo.jpg logo.png watermarked.png 0.85
//! ```
//!
//! The logo keeps its aspect ratio, lands inside a rounded box with a soft
//! shadow, and is faded by the optional opacity (`0..=1`, default `0.85`).
//! The output format follows the output extension.

mod support;

use std::error::Error;
use std::path::Path;

use otf_2d_engine_draw::{Affine, Color, Drawing, Fit, Radius, Resources, Step, Tag, build};
use otf_pixels::draw::engine::geom::{Rect, RectRadii, Vec2};
use otf_pixels::draw::engine::scene::{BoxShadow, Sampling};
use otf_pixels::draw::{BlendSpace, Scene, SceneBuilder};
use otf_pixels::{DrawImages, DrawPlacement, DrawScene, Image};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or_else(usage)?;
    let logo_path = args.next().ok_or_else(usage)?;
    let output = args.next().ok_or_else(usage)?;
    let opacity = match args.next() {
        Some(value) => value.to_string_lossy().parse::<f32>()?,
        None => 0.85,
    };
    if args.next().is_some() || !(0.0..=1.0).contains(&opacity) {
        return Err(format!("opacity must be between 0 and 1\n{}", usage()).into());
    }

    let image = Image::open(&input)?;
    let size = image.descriptor()?;
    let logo_image = Image::open(&logo_path)?;
    let logo_size = logo_image.descriptor()?;
    let format = support::format_for(Path::new(&output))?;

    // Keep the logo's aspect ratio inside a box tied to the image's size.
    let max_width = size.width as f32 * 0.20;
    let max_height = size.height as f32 * 0.18;
    let scale = (max_width / logo_size.width as f32).min(max_height / logo_size.height as f32);
    let width = (logo_size.width as f32 * scale).max(1.0);
    let height = (logo_size.height as f32 * scale).max(1.0);
    let margin = ((size.width.min(size.height) as f32) * 0.045).clamp(10.0, 56.0);
    let x = (size.width as f32 - margin - width).max(0.0);
    let y = (size.height as f32 - margin - height).max(0.0);
    let radius = (height * 0.18).clamp(0.0, 28.0);

    let mut images = DrawImages::new();
    let logo = images.add(&logo_image)?;
    let sizes = vec![(logo_size.width, logo_size.height)];

    // A soft shadow lifts the watermark off light and dark photos alike.
    let mut scene = Scene::new();
    let mut builder = SceneBuilder::new(&mut scene);
    builder.set_blend_space(BlendSpace::Srgb)?;
    let mut shadow = BoxShadow::new(
        Rect::new(
            f64::from(x),
            f64::from(y),
            f64::from(x + width),
            f64::from(y + height),
        ),
        RectRadii::new(
            f64::from(radius),
            f64::from(radius),
            f64::from(radius),
            f64::from(radius),
        ),
    );
    shadow.offset = Vec2::new(0.0, f64::from((height * 0.06).max(2.0)));
    shadow.blur = f64::from((height * 0.12).max(4.0));
    builder.box_shadow(
        &shadow,
        Affine::IDENTITY,
        Color::from_srgb8(0, 0, 0, 90).into(),
    )?;
    builder.finish()?;

    let mut drawing = Drawing::new(size.width as f32, size.height as f32);
    drawing.steps = vec![Step::Image {
        image: logo,
        x,
        y,
        width,
        height,
        fit: Fit::Contain,
        radius: Radius::All(radius),
        opacity,
        sampling: Sampling::Bilinear,
        tag: Some(Tag {
            role: Some("Figure".to_owned()),
            alt: Some("Logo watermark".to_owned()),
            ..Tag::default()
        }),
    }];
    build(
        &drawing,
        &mut scene,
        &Resources::images(&sizes),
        &Default::default(),
    )?;

    let watermarked = image.draw(
        DrawScene::new(scene)
            .with_fonts(support::fonts())
            .with_images(images),
        DrawPlacement::default(),
    );
    support::save(watermarked, Path::new(&output), format)?;
    eprintln!(
        "wrote {} ({}×{}, logo {:.0}×{:.0} at {:.0},{:.0}, opacity {opacity})",
        Path::new(&output).display(),
        size.width,
        size.height,
        width,
        height,
        x,
        y
    );
    Ok(())
}

fn usage() -> String {
    "usage: image_watermark <input> <logo> <output> [opacity]".to_owned()
}
