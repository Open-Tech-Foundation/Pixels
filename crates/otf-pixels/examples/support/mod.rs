//! Helpers shared by the runnable examples.

#![allow(dead_code, reason = "each example uses a subset of these helpers")]

use std::error::Error;
use std::path::Path;

use otf_2d_engine_draw::Collection;
use otf_fonts_bundled as bundled_fonts;
use otf_pixels::{EncodeOptions, Format, Image};

/// The bundled Noto Sans faces, including its symbol subsets.
pub fn fonts() -> Collection {
    let mut fonts = Collection::new();
    bundled_fonts::add_to(&mut fonts);
    fonts
}

/// The output format named by a path's extension.
pub fn format_for(path: &Path) -> Result<Format, Box<dyn Error>> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    Ok(match extension.as_str() {
        "png" => Format::Png,
        "jpg" | "jpeg" => Format::Jpeg,
        "webp" => Format::WebP,
        "avif" => Format::Avif,
        "jxl" => Format::Jxl,
        "tif" | "tiff" => Format::Tiff,
        "gif" => Format::Gif,
        _ => {
            return Err(format!(
                "unsupported output extension for {}: use png, jpg, webp, avif, jxl, tiff or gif",
                path.display()
            )
            .into());
        }
    })
}

/// Encode `image` as `format` and write it to `output`.
pub fn save(image: Image, output: &Path, format: Format) -> Result<(), Box<dyn Error>> {
    let bytes = image.output(format, EncodeOptions::default()).bytes()?;
    std::fs::write(output, bytes)?;
    Ok(())
}
