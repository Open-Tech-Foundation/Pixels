//! Drawing over images with 2D-Engine (Doc 05 §5), behind the `draw`
//! feature.
//!
//! Pixels does not draw. A caller builds a [`Scene`] — with
//! `otf-2d-engine-draw`, Typeset, or `SceneBuilder` by hand — and
//! [`Image::draw`] renders it over the image **tile by tile**: for each tile
//! the scheduler pulls, the scene is rendered straight onto the image's
//! pixels in that tile (D-107), a window onto the whole image (D-98). Memory
//! is bounded by the tiles in flight, never by the image, and a tile is byte
//! for byte the matching region of a render of the whole image at once.
//!
//! # Compositing
//!
//! The scene draws in its own blend space (D-100): an sRGB scene — what
//! `otf-2d-engine-draw` and Typeset build, as CSS and Canvas 2D specify —
//! blends in gamma-encoded values, as browsers do; a linear-light scene
//! blends in linear light. The image's samples are taken as sRGB, whatever
//! profile the image carries: the profile is kept on the output, the scene's
//! colours are not converted into it.
//!
//! The image is what the scene is drawn on, as the pixels already on a
//! Canvas are: blend modes (multiply, screen, ...) mix with the photo, and
//! an isolated group in the scene keeps its own from doing so. A pixel the
//! scene does not change keeps its exact bytes.
//!
//! An 8-bit image without alpha is drawn on in 8 bits. Any other — with
//! alpha, 16-bit or float — is drawn on in `f32`, which keeps the precision
//! that premultiplying or 8 bits would lose.
//!
//! # Fonts and images
//!
//! A scene names fonts and images by handle. [`DrawScene::with_fonts`] lends
//! the fonts — a `Vec<Font>` or a font `Collection`, the same one the scene
//! was built from — and the renderer checks every face against the one the
//! scene recorded (D-97), so fonts lent in another order fail the run
//! instead of drawing the wrong glyphs. [`DrawImages`] holds decoded Pixels
//! images for the scene's `ImageRef`s.

use std::sync::{Arc, Mutex, OnceLock};

use otf_2d_engine_color::{linear_to_srgb, srgb_to_linear, srgb8_to_linear};
use otf_2d_engine_cpu::{
    Backdrop, CpuRenderer, PixelFormat as TargetFormat, RenderError, RenderParams, TargetMut,
};
use otf_2d_engine_draw::{BuildError, Problem};
use otf_pixels_core::{
    ChannelLayout, ImageDescriptor, Limit, Op, PixelFormat, PixelsError, Producer, Region, Result,
    SampleKind, Tile, TileMut,
};

use crate::{Cancel, EncodeOptions, Format, Image};

pub use otf_2d_engine_color::{BlendSpace, Color};
pub use otf_2d_engine_cpu::{FontRegistry, ImageSource, ImageView, otf_fonts_core};
pub use otf_2d_engine_geom::Affine;
pub use otf_2d_engine_scene::{ImageRef, Scene, SceneBuilder, SceneUnit};

/// The 2D-Engine crates the `draw` feature is built on, for everything this
/// module does not re-export by name.
pub mod engine {
    pub use otf_2d_engine_color as color;
    pub use otf_2d_engine_cpu as cpu;
    pub use otf_2d_engine_draw as draw;
    pub use otf_2d_engine_geom as geom;
    pub use otf_2d_engine_scene as scene;
}

/// Why `otf-2d-engine-draw` could not build a drawing, as a [`PixelsError`],
/// for a caller that reports both as one kind of error:
/// `build(..).map_err(|error| build_error(&error))?`.
///
/// A text box that takes more work to lay out than the drawing's limits allow
/// is [`PixelsError::LimitExceeded`] with [`Limit::TextWork`], so that it can
/// be told from a mistake in the drawing. The engine stops at the limit, so
/// `requested` is one more than `allowed`: at least what was needed. Any
/// other problem is [`PixelsError::InvalidArgument`], naming the field.
#[must_use]
pub fn build_error(error: &BuildError) -> PixelsError {
    match error.problem {
        Problem::TooMuchWork { limit } => {
            PixelsError::limit_exceeded(Limit::TextWork, limit.saturating_add(1), limit)
        }
        _ => PixelsError::invalid_argument("drawing", error.to_string()),
    }
}

/// Where a scene lands on the image: a transform from scene units to image
/// pixels, wrapping `otf_2d_engine_geom`'s [`Affine`].
///
/// The default is the identity: scene units are image pixels and the scene's
/// origin is the image's top-left corner. A transform that is not finite or
/// cannot be inverted makes [`Image::draw`] fail with
/// [`PixelsError::InvalidArgument`], at the terminal like every chaining
/// error.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DrawPlacement {
    transform: Affine,
    /// The unit [`DrawPlacement::scaled`] was given, checked against the
    /// scene's own.
    unit: Option<SceneUnit>,
}

impl DrawPlacement {
    /// The scene's origin at `(x, y)` image pixels, one scene unit to a
    /// pixel.
    #[must_use]
    pub fn at(x: f64, y: f64) -> Self {
        Self::transform(Affine::translate(otf_2d_engine_geom::Vec2::new(x, y)))
    }

    /// A scene in `unit` printed at `dpi` pixels per inch, its origin at the
    /// image's top-left: a point is 1/72 inch, a millimetre 1/25.4, and a
    /// pixel the CSS pixel, 1/96 inch, so 96 dpi draws it one to one.
    ///
    /// [`SceneUnit::Logical`] has no physical size and is an error, as is a
    /// scene whose own unit is another physical one than `unit`.
    #[must_use]
    pub fn scaled(dpi: f64, unit: SceneUnit) -> Self {
        let per_inch = match unit {
            SceneUnit::Point => 72.0,
            SceneUnit::Millimeter => 25.4,
            SceneUnit::Pixel => 96.0,
            // Not invertible, so refused with the rest; `check` names it.
            _ => f64::INFINITY,
        };
        Self {
            transform: Affine::scale(dpi / per_inch),
            unit: Some(unit),
        }
    }

    /// Any scene-to-pixel transform.
    #[must_use]
    pub fn transform(transform: Affine) -> Self {
        Self {
            transform,
            unit: None,
        }
    }

    /// The scene-to-pixel transform.
    #[must_use]
    pub fn affine(&self) -> Affine {
        self.transform
    }

    /// Whether this placement can draw `scene`.
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] for a transform that is not finite or
    /// not invertible, a logical unit given to [`DrawPlacement::scaled`], or
    /// a scene in another physical unit than the one given there.
    pub fn check(&self, scene: &Scene) -> Result<()> {
        if let Some(unit) = self.unit {
            if !matches!(
                unit,
                SceneUnit::Point | SceneUnit::Millimeter | SceneUnit::Pixel
            ) {
                return Err(PixelsError::invalid_argument(
                    "placement",
                    "a logical scene unit has no physical size to scale by a DPI",
                ));
            }
            let own = scene.unit();
            if own != SceneUnit::Logical && own != unit {
                return Err(PixelsError::invalid_argument(
                    "placement",
                    format!("the placement is scaled for {unit:?} but the scene is in {own:?}"),
                ));
            }
        }
        let transform = self.transform;
        let determinant = transform.determinant();
        if !transform.is_finite() || !determinant.is_finite() {
            return Err(PixelsError::invalid_argument(
                "placement",
                "the transform is not finite",
            ));
        }
        if determinant == 0.0
            || transform
                .inverse()
                .is_none_or(|inverse| !inverse.is_finite())
        {
            return Err(PixelsError::invalid_argument(
                "placement",
                "the transform is not invertible",
            ));
        }
        Ok(())
    }
}

/// Decoded images for a scene's [`ImageRef`]s: the first added is
/// `ImageRef::new(0)`, the next `ImageRef::new(1)`, and so on.
///
/// Each is held as straight-alpha sRGB RGBA8 and premultiplied for the
/// scene's blend space when it is drawn.
#[derive(Debug, Clone, Default)]
pub struct DrawImages {
    images: Vec<Straight>,
}

/// One image as straight sRGB RGBA8.
#[derive(Debug, Clone)]
struct Straight {
    width: u32,
    height: u32,
    rgba: Arc<[u8]>,
}

impl DrawImages {
    /// No images.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode `image` — its first frame, in sRGB — and give its handle.
    ///
    /// # Errors
    ///
    /// Whatever running the image's pipeline fails with.
    pub fn add(&mut self, image: &Image) -> Result<ImageRef> {
        let image = image
            .clone()
            .first_frame()
            .to_srgb()
            .to_pixel_format(PixelFormat::Rgba8);
        let descriptor = image.descriptor()?;
        let rgba = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()?;
        self.push(descriptor.width, descriptor.height, rgba)
    }

    /// Add straight-alpha sRGB RGBA8 pixels, rows packed, and give their
    /// handle.
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] if `rgba` is not `width × height × 4`
    /// bytes, or there are already `u32::MAX` images.
    pub fn add_rgba8(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> Result<ImageRef> {
        self.push(width, height, rgba)
    }

    fn push(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> Result<ImageRef> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4));
        if expected != Some(rgba.len()) {
            return Err(PixelsError::invalid_argument(
                "images",
                format!(
                    "{} bytes are not a {width}x{height} RGBA8 image",
                    rgba.len()
                ),
            ));
        }
        let index = u32::try_from(self.images.len())
            .ok()
            .filter(|&index| index < u32::MAX)
            .ok_or_else(|| PixelsError::invalid_argument("images", "too many images"))?;
        self.images.push(Straight {
            width,
            height,
            rgba: rgba.into(),
        });
        Ok(ImageRef::new(index))
    }

    /// How many images there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.images.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// The images premultiplied as the target of a scene in `space` stores
    /// pixels (D-32, D-100), which is how the renderer reads them.
    fn premultiplied(&self, space: BlendSpace) -> Premultiplied {
        let images = self
            .images
            .iter()
            .map(|image| {
                let pixels = image
                    .rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|pixel| premultiply(pixel, space))
                    .collect();
                (image.width, image.height, pixels)
            })
            .collect();
        Premultiplied { images }
    }
}

/// One straight sRGB RGBA8 pixel as a target of `space` stores it.
fn premultiply(pixel: &[u8], space: BlendSpace) -> [u8; 4] {
    let &[r, g, b, a] = pixel else {
        return [0; 4];
    };
    if a == 255 {
        return [r, g, b, a];
    }
    let alpha = f32::from(a) / 255.0;
    let channel = |value: u8| match space {
        // The encoding of the premultiplied linear value (D-32).
        BlendSpace::LinearLight => {
            otf_2d_engine_color::linear_to_srgb8(srgb8_to_linear(value) * alpha)
        }
        // The premultiplied encoded value (D-100), as CSS stores it.
        _ => quantize(f32::from(value) / 255.0 * alpha, 255.0) as u8,
    };
    [channel(r), channel(g), channel(b), a]
}

/// Images premultiplied for one blend space.
#[derive(Debug)]
struct Premultiplied {
    images: Vec<(u32, u32, Vec<u8>)>,
}

impl ImageSource for Premultiplied {
    fn image(&self, image: ImageRef) -> Option<ImageView<'_>> {
        let (width, height, pixels) = self.images.get(image.get()?)?;
        Some(ImageView::new(
            pixels,
            *width,
            *height,
            TargetFormat::Rgba8Premul,
        ))
    }
}

/// Fonts lent to every tile's render.
type Fonts = Arc<dyn FontRegistry + Send + Sync>;
/// Images lent to every tile's render.
type Images = Arc<dyn ImageSource + Send + Sync>;

/// Where a scene's images come from.
#[derive(Clone)]
enum ImageSupply {
    /// None: a scene that draws an image fails.
    None,
    /// Pixels images, premultiplied for the scene's space when drawn.
    Decoded(DrawImages),
    /// The caller's own source, used as it is.
    Lent(Images),
}

/// A scene with the fonts and images it names: what [`Image::draw`] renders.
///
/// A bare [`Scene`] converts into one with neither, enough for shapes,
/// gradients and shadows.
#[derive(Clone)]
pub struct DrawScene {
    scene: Arc<Scene>,
    fonts: Option<Fonts>,
    images: ImageSupply,
}

impl std::fmt::Debug for DrawScene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DrawScene")
            .field("draws", &self.scene.tags().len())
            .field("fonts", &self.fonts.is_some())
            .field(
                "images",
                &match &self.images {
                    ImageSupply::None => "none",
                    ImageSupply::Decoded(_) => "decoded",
                    ImageSupply::Lent(_) => "lent",
                },
            )
            .finish()
    }
}

impl From<Scene> for DrawScene {
    fn from(scene: Scene) -> Self {
        Self::new(scene)
    }
}

impl From<Arc<Scene>> for DrawScene {
    fn from(scene: Arc<Scene>) -> Self {
        Self {
            scene,
            fonts: None,
            images: ImageSupply::None,
        }
    }
}

impl DrawScene {
    /// `scene`, with no fonts or images.
    #[must_use]
    pub fn new(scene: Scene) -> Self {
        Arc::new(scene).into()
    }

    /// Lend the fonts behind the scene's font handles: a `Vec<Font>`
    /// indexed by handle, or the font `Collection` the scene was built from.
    /// Each face is checked against the one the scene recorded (D-97).
    #[must_use]
    pub fn with_fonts(self, fonts: impl FontRegistry + Send + Sync + 'static) -> Self {
        Self {
            fonts: Some(Arc::new(fonts)),
            ..self
        }
    }

    /// Supply the scene's images from Pixels images.
    #[must_use]
    pub fn with_images(self, images: DrawImages) -> Self {
        Self {
            images: ImageSupply::Decoded(images),
            ..self
        }
    }

    /// Lend the scene's images from the caller's own source, whose pixels
    /// follow the renderer's convention for the scene's blend space.
    #[must_use]
    pub fn with_image_source(self, images: impl ImageSource + Send + Sync + 'static) -> Self {
        Self {
            images: ImageSupply::Lent(Arc::new(images)),
            ..self
        }
    }

    /// The scene.
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }
}

/// The op that renders a scene over its input, tile by tile.
struct Draw {
    scene: Arc<Scene>,
    fonts: Option<Fonts>,
    images: Option<Images>,
    placement: DrawPlacement,
    /// The size of the image it was chained onto, the render's surface.
    surface: OnceLock<(u32, u32)>,
    /// Idle renderers, kept for their caches: one is taken per tile and put
    /// back, so there are never more than tiles in flight.
    renderers: Mutex<Vec<CpuRenderer>>,
}

impl std::fmt::Debug for Draw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Draw")
            .field("draws", &self.scene.tags().len())
            .field("placement", &self.placement)
            .finish_non_exhaustive()
    }
}

impl Draw {
    fn new(scene: DrawScene, placement: DrawPlacement) -> Self {
        let space = scene.scene.blend_space();
        let images: Option<Images> = match scene.images {
            ImageSupply::None => None,
            ImageSupply::Decoded(images) => Some(Arc::new(images.premultiplied(space))),
            ImageSupply::Lent(images) => Some(images),
        };
        Self {
            scene: scene.scene,
            fonts: scene.fonts,
            images,
            placement,
            surface: OnceLock::new(),
            renderers: Mutex::new(Vec::new()),
        }
    }

    /// The output format for `input`: the same samples, colour, and alpha
    /// only if the input has it — drawing keeps an opaque image opaque.
    fn output_format(input: PixelFormat) -> Result<PixelFormat> {
        let layout = match input.layout() {
            ChannelLayout::Gray | ChannelLayout::Rgb => ChannelLayout::Rgb,
            ChannelLayout::GrayAlpha | ChannelLayout::Rgba => ChannelLayout::Rgba,
            ChannelLayout::Cmyk => {
                return Err(PixelsError::unsupported("`draw` cannot draw over CMYK"));
            }
        };
        PixelFormat::from_parts(layout, input.sample_kind()).ok_or_else(|| {
            PixelsError::unsupported(format!("`draw` cannot draw over {input} pixels"))
        })
    }

    /// Render the scene onto `pixels`, the image in `region` of the surface
    /// as a target of `format`.
    fn render(
        &self,
        pixels: &mut [u8],
        format: TargetFormat,
        region: Region,
        surface: (u32, u32),
    ) -> Result<()> {
        let origin = (i32::try_from(region.x), i32::try_from(region.y));
        let (Ok(x), Ok(y)) = origin else {
            return Err(PixelsError::unsupported(
                "`draw`: the image is too large for the renderer",
            ));
        };
        let target = TargetMut::new(pixels, region.width, region.height, format)
            .map_err(|error| PixelsError::graph(format!("`draw` target: {error:?}")))?;
        let mut target = target.with_origin(x, y);
        let mut params = RenderParams::new(surface.0, surface.1);
        params.backdrop = Backdrop::Target;
        params.transform = self.placement.transform;
        params.images = self
            .images
            .as_deref()
            .map(|images| images as &dyn ImageSource);
        params.fonts = self
            .fonts
            .as_deref()
            .map(|fonts| fonts as &dyn FontRegistry);

        let mut renderer = self
            .renderers
            .lock()
            .ok()
            .and_then(|mut idle| idle.pop())
            .unwrap_or_default();
        let result = renderer.render(&self.scene, &mut target, &params);
        if let Ok(mut idle) = self.renderers.lock() {
            idle.push(renderer);
        }
        result.map(|_| ()).map_err(render_error)
    }
}

/// A render failure as the run's error: the scene and what was lent for it
/// do not fit, which is the caller's to fix.
fn render_error(error: RenderError) -> PixelsError {
    PixelsError::invalid_argument("scene", error.to_string())
}

impl Op for Draw {
    fn name(&self) -> &'static str {
        "draw"
    }

    fn output_descriptor(&self, inputs: &[ImageDescriptor]) -> Result<ImageDescriptor> {
        let input = inputs
            .first()
            .ok_or_else(|| PixelsError::graph("`draw` needs an input"))?;
        self.placement.check(&self.scene)?;
        if i32::try_from(input.width).is_err() || i32::try_from(input.height).is_err() {
            return Err(PixelsError::unsupported(
                "`draw`: the image is too large for the renderer",
            ));
        }
        let size = (input.width, input.height);
        if *self.surface.get_or_init(|| size) != size {
            return Err(PixelsError::graph(
                "`draw` was chained onto images of different sizes",
            ));
        }
        let mut output = *input;
        output.pixel = Self::output_format(input.pixel)?;
        Ok(output)
    }

    fn input_regions(&self, output: Region, _: &[ImageDescriptor]) -> Result<Vec<Region>> {
        Ok(vec![output])
    }

    fn compute(&self, inputs: &[Tile<'_>], output: &mut TileMut<'_>) -> Result<()> {
        let base = inputs
            .first()
            .ok_or_else(|| PixelsError::graph("`draw` needs an input tile"))?;
        let surface = *self
            .surface
            .get()
            .ok_or_else(|| PixelsError::graph("`draw` computed before it was chained"))?;
        let region = output.region();
        let format = target_format(base.pixel());
        let before = to_target(base, region, format)?;
        let mut drawn = before.clone();
        self.render(&mut drawn, format, region, surface)?;
        // Rendering is the long part of a tile; a cancel during it stops the
        // run here rather than after the pixels are written.
        Cancel::checkpoint()?;
        from_target(base, &before, &drawn, format, output)
    }
}

/// The renderer's pixels an image of `pixel`s is drawn on in. It depends on
/// the image alone, never on a tile's content, so that tiles match.
const fn target_format(pixel: PixelFormat) -> TargetFormat {
    match (pixel.sample_kind(), pixel.has_alpha()) {
        // Opaque pixels are the same bytes in either blend space.
        (SampleKind::U8, false) => TargetFormat::Rgba8Premul,
        // Premultiplied linear light, unclamped, for scenes of either space.
        _ => TargetFormat::Rgba32FPremul,
    }
}

/// `region` of `base` as the renderer's pixels.
fn to_target(base: &Tile<'_>, region: Region, format: TargetFormat) -> Result<Vec<u8>> {
    let from = base.pixel();
    let size = format.bytes_per_pixel();
    let len = (region.width as usize)
        .checked_mul(region.height as usize)
        .and_then(|pixels| pixels.checked_mul(size))
        .ok_or_else(|| PixelsError::invalid_argument("draw", "the tile is too large"))?;
    let mut pixels = vec![0u8; len];
    let rows = pixels.chunks_exact_mut(region.width as usize * size);
    for (y, row) in (region.y..).zip(rows) {
        let source = base
            .row(y)
            .ok_or_else(|| PixelsError::graph("`draw`: input tile is short"))?;
        let pairs = source
            .chunks_exact(from.bytes_per_pixel())
            .zip(row.chunks_exact_mut(size));
        for (source, target) in pairs {
            if format.is_float() {
                let values = to_linear_premul(source, from);
                for (slot, value) in target.chunks_exact_mut(4).zip(values) {
                    slot.copy_from_slice(&value.to_ne_bytes());
                }
            } else {
                match *source {
                    [r, g, b] => target.copy_from_slice(&[r, g, b, 255]),
                    [v] => target.copy_from_slice(&[v, v, v, 255]),
                    _ => return Err(PixelsError::graph("`draw`: not an opaque 8-bit pixel")),
                }
            }
        }
    }
    Ok(pixels)
}

/// Write the renderer's pixels to `output`. A pixel the render left as it
/// was `before` is taken from `base`, so conversions never touch it.
fn from_target(
    base: &Tile<'_>,
    before: &[u8],
    drawn: &[u8],
    format: TargetFormat,
    output: &mut TileMut<'_>,
) -> Result<()> {
    let region = output.region();
    let (from, to) = (base.pixel(), output.pixel());
    let size = format.bytes_per_pixel();
    let stride = region.width as usize * size;
    let rows = before.chunks_exact(stride).zip(drawn.chunks_exact(stride));
    for (y, (before, drawn)) in (region.y..region.y + region.height).zip(rows) {
        let source = base
            .row(y)
            .ok_or_else(|| PixelsError::graph("`draw`: input tile is short"))?;
        let target = output
            .row_mut(y)
            .ok_or_else(|| PixelsError::graph("`draw`: output tile is short"))?;
        if from == to && before == drawn {
            target.copy_from_slice(source);
            continue;
        }
        let pixels = source
            .chunks_exact(from.bytes_per_pixel())
            .zip(target.chunks_exact_mut(to.bytes_per_pixel()))
            .zip(before.chunks_exact(size).zip(drawn.chunks_exact(size)));
        for ((source, target), (before, drawn)) in pixels {
            if before == drawn {
                if from == to {
                    target.copy_from_slice(source);
                } else {
                    write(read(source, from), target, to);
                }
            } else if format.is_float() {
                write(from_linear_premul(drawn), target, to);
            } else if let Some(colour) = drawn.get(..3) {
                target.copy_from_slice(colour);
            }
        }
    }
    Ok(())
}

/// One pixel as premultiplied linear light.
fn to_linear_premul(bytes: &[u8], format: PixelFormat) -> [f32; 4] {
    let [r, g, b, a] = match *bytes {
        // By table, which is exact and much faster.
        [r, g, b, a] if format.sample_kind() == SampleKind::U8 => {
            let [r, g, b] = [r, g, b].map(srgb8_to_linear);
            [r, g, b, f32::from(a) / 255.0]
        }
        _ => {
            let [r, g, b, a] = read(bytes, format);
            let [r, g, b] = [r, g, b].map(srgb_to_linear);
            [r, g, b, a]
        }
    };
    [r * a, g * a, b * a, a]
}

/// A float target's pixel as straight encoded RGBA.
fn from_linear_premul(bytes: &[u8]) -> [f32; 4] {
    let mut values = [0.0f32; 4];
    for (value, bytes) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *value = f32::from_ne_bytes(*bytes);
    }
    let [r, g, b, a] = values;
    if a <= 0.0 {
        return [0.0; 4];
    }
    let [r, g, b] = [r, g, b].map(|value| linear_to_srgb(value / a));
    [r, g, b, a]
}

/// One pixel as straight encoded RGBA, `0..=1` for integer samples.
fn read(bytes: &[u8], format: PixelFormat) -> [f32; 4] {
    let sample = |index: usize| -> f32 {
        match format.sample_kind() {
            SampleKind::U8 => bytes.get(index).map_or(0.0, |&v| f32::from(v) / 255.0),
            SampleKind::U16 => bytes
                .get(index * 2..index * 2 + 2)
                .and_then(|v| <[u8; 2]>::try_from(v).ok())
                .map_or(0.0, |v| f32::from(u16::from_ne_bytes(v)) / 65535.0),
            SampleKind::F32 => bytes
                .get(index * 4..index * 4 + 4)
                .and_then(|v| <[u8; 4]>::try_from(v).ok())
                .map_or(0.0, f32::from_ne_bytes),
        }
    };
    match format.layout() {
        ChannelLayout::Gray => {
            let v = sample(0);
            [v, v, v, 1.0]
        }
        ChannelLayout::GrayAlpha => {
            let v = sample(0);
            [v, v, v, sample(1)]
        }
        ChannelLayout::Rgb => [sample(0), sample(1), sample(2), 1.0],
        // `output_format` refuses CMYK before any pixel is read.
        ChannelLayout::Rgba | ChannelLayout::Cmyk => [sample(0), sample(1), sample(2), sample(3)],
    }
}

/// Round `value` in `0..=1` to an integer sample of `max`.
fn quantize(value: f32, max: f32) -> u32 {
    (value.clamp(0.0, 1.0) * max + 0.5) as u32
}

/// Write straight encoded RGBA as one pixel of `format`, which is RGB or
/// RGBA.
fn write(pixel: [f32; 4], bytes: &mut [u8], format: PixelFormat) {
    let channels = format.channels();
    for (index, &value) in pixel.iter().take(channels).enumerate() {
        match format.sample_kind() {
            SampleKind::U8 => {
                if let Some(byte) = bytes.get_mut(index) {
                    *byte = quantize(value, 255.0) as u8;
                }
            }
            SampleKind::U16 => {
                if let Some(slot) = bytes.get_mut(index * 2..index * 2 + 2) {
                    slot.copy_from_slice(&(quantize(value, 65535.0) as u16).to_ne_bytes());
                }
            }
            SampleKind::F32 => {
                if let Some(slot) = bytes.get_mut(index * 4..index * 4 + 4) {
                    slot.copy_from_slice(&value.to_ne_bytes());
                }
            }
        }
    }
}

/// A blank image: every pixel one colour.
#[derive(Debug)]
struct Blank {
    descriptor: ImageDescriptor,
    pixel: Vec<u8>,
}

impl Producer for Blank {
    fn name(&self) -> &'static str {
        "blank"
    }

    fn descriptor(&self) -> ImageDescriptor {
        self.descriptor
    }

    fn capability(&self) -> otf_pixels_core::DecodeCapability {
        otf_pixels_core::DecodeCapability::Regions
    }

    fn produce(&self, region: Region, output: &mut TileMut<'_>) -> Result<()> {
        if output.region() != region {
            return Err(PixelsError::invalid_argument(
                "region",
                "the output does not cover the region",
            ));
        }
        for row in output.rows_mut() {
            for pixel in row.chunks_exact_mut(self.pixel.len()) {
                pixel.copy_from_slice(&self.pixel);
            }
        }
        Ok(())
    }
}

impl Image {
    /// A blank `width` × `height` image of `background`, to draw on: RGB8
    /// when the background is opaque, RGBA8 otherwise. Its pixels are made
    /// as tiles are pulled, never held whole.
    ///
    /// The colour is written as 8-bit sRGB, clamped if it lies outside sRGB.
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] for a zero or unrepresentable size.
    pub fn create(width: u32, height: u32, background: Color) -> Result<Self> {
        let [r, g, b, a] = background.to_srgb8();
        let (format, pixel) = if a == 255 {
            (PixelFormat::Rgb8, vec![r, g, b])
        } else {
            (PixelFormat::Rgba8, vec![r, g, b, a])
        };
        let descriptor = ImageDescriptor::new(width, height, format)?;
        descriptor.byte_len().ok_or_else(|| {
            PixelsError::invalid_argument("size", "the image is too large for this platform")
        })?;
        Ok(Self::from_producer(
            Arc::new(Blank { descriptor, pixel }),
            Format::Raw,
        ))
    }

    /// Draw `scene` onto this image at `placement`, tile by tile (Doc 05
    /// §5).
    ///
    /// Each tile renders only its own window of the scene (D-98), so memory
    /// is bounded by the tiles in flight and the result is byte for byte a
    /// render of the whole image at once. The scene draws straight onto the
    /// image's pixels in its own blend space (D-100, D-107), so its blend
    /// modes mix with the photo, and pixels it does not change keep their
    /// exact bytes. The image keeps its metadata, profile and animation
    /// (every frame is drawn on); grey becomes colour, and an image without
    /// alpha stays without it. Cancellation (ADR-0021) is
    /// checked for every tile.
    ///
    /// Errors arrive at the terminal, as for every chained op: a placement
    /// [`DrawPlacement::check`] refuses, and a render the scene's fonts or
    /// images do not fit — a missing font or image, or a font that is not
    /// the face the scene recorded (D-97) — are
    /// [`PixelsError::InvalidArgument`].
    #[must_use]
    pub fn draw(self, scene: impl Into<DrawScene>, placement: DrawPlacement) -> Self {
        self.apply(Arc::new(Draw::new(scene.into(), placement)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests operate on known-good values"
    )]

    use super::*;
    use otf_2d_engine_color::BlendMode;
    use otf_2d_engine_geom::{PathBuilder, Point, Rect, Vec2};
    use otf_2d_engine_scene::{FillRule, Paint, StrokeStyle};
    use otf_pixels_core::TileBuf;

    fn scene(space: BlendSpace) -> Scene {
        let mut scene = Scene::new();
        let mut builder = SceneBuilder::new(&mut scene);
        builder.set_blend_space(space).unwrap();
        builder
            .fill(
                FillRule::NonZero,
                Affine::IDENTITY,
                &Paint::Solid(Color::from_srgb8(206, 68, 44, 200).into()),
                &PathBuilder::new()
                    .rounded_rect(Rect::new(16.3, 16.7, 240.1, 144.9), 12.0)
                    .build(),
            )
            .unwrap();
        builder
            .fill(
                FillRule::NonZero,
                Affine::rotate(0.3),
                &Paint::Solid(Color::from_srgb8(20, 160, 44, 128).into()),
                &PathBuilder::new()
                    .ellipse(Point::new(150.1, 80.3), Vec2::new(70.7, 33.3))
                    .build(),
            )
            .unwrap();
        builder
            .stroke(
                &StrokeStyle::new(4.3),
                Affine::IDENTITY,
                &Paint::Solid(Color::from_srgb8(24, 42, 96, 255).into()),
                &PathBuilder::new()
                    .move_to(Point::new(32.1, 128.2))
                    .curve_to(
                        Point::new(96.0, 16.0),
                        Point::new(160.0, 176.0),
                        Point::new(224.0, 48.0),
                    )
                    .build(),
            )
            .unwrap();
        builder.finish().unwrap();
        scene
    }

    fn base(width: u32, height: u32, pixel: PixelFormat) -> TileBuf {
        let descriptor = ImageDescriptor::new(width, height, pixel).unwrap();
        let bytes = (0..descriptor.byte_len().unwrap())
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        TileBuf::from_vec(descriptor.region(), pixel, bytes).unwrap()
    }

    /// The op's output over `input` computed in `tile`-sized pieces.
    fn tiled(op: &Draw, input: &TileBuf, tile: (u32, u32)) -> Vec<u8> {
        let region = input.as_tile().unwrap().region();
        let descriptor = op
            .output_descriptor(&[ImageDescriptor::new(
                region.width,
                region.height,
                input.as_tile().unwrap().pixel(),
            )
            .unwrap()])
            .unwrap();
        let mut out = TileBuf::for_image(&descriptor).unwrap();
        let mut y = 0;
        while y < region.height {
            let h = tile.1.min(region.height - y);
            let mut x = 0;
            while x < region.width {
                let w = tile.0.min(region.width - x);
                let piece = Region::new(x, y, w, h);
                let mut part = TileBuf::zeroed(piece, descriptor.pixel).unwrap();
                let mut source = TileBuf::zeroed(piece, input.as_tile().unwrap().pixel()).unwrap();
                otf_pixels_core::copy_region(
                    &input.as_tile().unwrap(),
                    &mut source.as_tile_mut().unwrap(),
                    piece,
                )
                .unwrap();
                op.compute(
                    &[source.as_tile().unwrap()],
                    &mut part.as_tile_mut().unwrap(),
                )
                .unwrap();
                otf_pixels_core::copy_region(
                    &part.as_tile().unwrap(),
                    &mut out.as_tile_mut().unwrap(),
                    piece,
                )
                .unwrap();
                x += w;
            }
            y += h;
        }
        out.into_bytes()
    }

    #[test]
    fn tiles_match_the_whole_render_in_both_blend_spaces() {
        let placement =
            DrawPlacement::transform(Affine::scale(1.37).then_translate(Vec2::new(-11.6, 3.2)));
        for space in [BlendSpace::LinearLight, BlendSpace::Srgb] {
            for pixel in [
                PixelFormat::Rgb8,
                PixelFormat::Rgba8,
                PixelFormat::Gray8,
                PixelFormat::Gray16,
            ] {
                let input = base(257, 163, pixel);
                let op = Draw::new(DrawScene::new(scene(space)), placement);
                let whole = tiled(&op, &input, (257, 163));
                for tile in [(257, 16), (64, 64), (37, 23), (257, 1), (1, 163)] {
                    assert!(
                        tiled(&op, &input, tile) == whole,
                        "{space:?} over {pixel}, {tile:?} tiles differ from the whole render"
                    );
                }
            }
        }
    }

    #[test]
    fn srgb_and_linear_light_blend_as_their_spaces_say() {
        // 60% white over black: 153 in sRGB, as browsers draw it; 203 in
        // linear light (D-100's own example).
        let white = Color::from_srgb8(255, 255, 255, 153);
        for (space, expected) in [(BlendSpace::Srgb, 153), (BlendSpace::LinearLight, 203)] {
            let mut scene = Scene::new();
            let mut builder = SceneBuilder::new(&mut scene);
            builder.set_blend_space(space).unwrap();
            builder
                .fill(
                    FillRule::NonZero,
                    Affine::IDENTITY,
                    &Paint::Solid(white.into()),
                    &PathBuilder::new()
                        .rect(Rect::new(0.0, 0.0, 4.0, 4.0))
                        .build(),
                )
                .unwrap();
            builder.finish().unwrap();
            let input =
                TileBuf::from_vec(Region::new(0, 0, 4, 4), PixelFormat::Rgb8, vec![0; 48]).unwrap();
            let op = Draw::new(DrawScene::new(scene), DrawPlacement::default());
            let out = tiled(&op, &input, (4, 4));
            assert!(
                out[0].abs_diff(expected) <= 1,
                "{space:?}: {} for {expected}",
                out[0]
            );
        }
    }

    /// A scene of `space` that fills `rect` with `color`, mixed by `blend`.
    fn filled(space: BlendSpace, blend: BlendMode, color: Color, rect: Rect) -> Scene {
        let mut scene = Scene::new();
        let mut builder = SceneBuilder::new(&mut scene);
        builder.set_blend_space(space).unwrap();
        builder
            .push_layer(blend, 1.0, Affine::IDENTITY, None)
            .unwrap();
        builder
            .fill(
                FillRule::NonZero,
                Affine::IDENTITY,
                &Paint::Solid(color.into()),
                &PathBuilder::new().rect(rect).build(),
            )
            .unwrap();
        builder.pop_layer().unwrap();
        builder.finish().unwrap();
        scene
    }

    /// `pixel`, straight 8-bit RGBA, as one pixel of `format`.
    fn sample(pixel: [u8; 4], format: PixelFormat) -> Vec<u8> {
        let mut bytes = vec![0; format.bytes_per_pixel()];
        write(pixel.map(|v| f32::from(v) / 255.0), &mut bytes, format);
        bytes
    }

    /// `scene` drawn on 2 × 2 pixels of `under`, as straight 8-bit RGBA.
    fn drawn_on(scene: Scene, under: [u8; 4], format: PixelFormat) -> [u8; 4] {
        let bytes = sample(under, format).repeat(4);
        let input = TileBuf::from_vec(Region::new(0, 0, 2, 2), format, bytes).unwrap();
        let op = Draw::new(DrawScene::new(scene), DrawPlacement::default());
        let out = tiled(&op, &input, (2, 2));
        read(&out[..format.bytes_per_pixel()], format).map(|v| quantize(v, 255.0) as u8)
    }

    const FORMATS: [PixelFormat; 6] = [
        PixelFormat::Rgb8,
        PixelFormat::Rgba8,
        PixelFormat::Rgb16,
        PixelFormat::Rgba16,
        PixelFormat::RgbF32,
        PixelFormat::RgbaF32,
    ];

    #[test]
    fn blend_modes_mix_with_the_image_in_the_scenes_space() {
        let all = Rect::new(0.0, 0.0, 2.0, 2.0);
        let grey = Color::from_srgb8(128, 128, 128, 255);
        // 128 on 128, multiplied and screened: by the encoded values, and
        // by the linear light they stand for (0.2159).
        for (space, mode, expected) in [
            (BlendSpace::Srgb, BlendMode::Multiply, 64),
            (BlendSpace::Srgb, BlendMode::Screen, 192),
            (BlendSpace::LinearLight, BlendMode::Multiply, 61),
            (BlendSpace::LinearLight, BlendMode::Screen, 167),
        ] {
            for format in FORMATS {
                let scene = filled(space, mode, grey, all);
                let [r, g, b, a] = drawn_on(scene, [128, 128, 128, 255], format);
                assert!(
                    r.abs_diff(expected) <= 1 && r == g && g == b && a == 255,
                    "{space:?} {mode:?} on {format}: {r} {g} {b} {a} for {expected}"
                );
            }
        }
    }

    #[test]
    fn drawing_on_transparency_keeps_the_right_colour_and_alpha() {
        let all = Rect::new(0.0, 0.0, 2.0, 2.0);
        let half = Color::from_srgb8(200, 100, 50, 128);
        for space in [BlendSpace::Srgb, BlendSpace::LinearLight] {
            for format in FORMATS.into_iter().filter(|format| format.has_alpha()) {
                // On nothing, whatever colour hides under it, multiply is
                // the paint itself; on the paint's own colour, only alpha
                // grows: 128 over 128 is 192.
                for (mode, under, expected) in [
                    (BlendMode::SrcOver, [9, 200, 30, 0], [200, 100, 50, 128]),
                    (BlendMode::Multiply, [9, 200, 30, 0], [200, 100, 50, 128]),
                    (BlendMode::SrcOver, [200, 100, 50, 128], [200, 100, 50, 192]),
                    (BlendMode::SrcOver, [200, 100, 50, 255], [200, 100, 50, 255]),
                ] {
                    let out = drawn_on(filled(space, mode, half, all), under, format);
                    assert!(
                        out.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                        "{space:?} {mode:?} {format} on {under:?}: {out:?} for {expected:?}"
                    );
                }
            }
        }
    }

    /// Every byte of a `width` × `height` image, float samples in range.
    fn noise(width: u32, height: u32, pixel: PixelFormat) -> Vec<u8> {
        let len = ImageDescriptor::new(width, height, pixel)
            .unwrap()
            .byte_len()
            .unwrap();
        match pixel.sample_kind() {
            SampleKind::F32 => (0..len / 4)
                .flat_map(|i| ((i % 311) as f32 / 300.0).to_ne_bytes())
                .collect(),
            _ => (0..len).map(|i| (i * 31 % 251) as u8).collect(),
        }
    }

    #[test]
    fn untouched_pixels_keep_their_exact_bytes() {
        let (width, height) = (23, 17);
        let blue = Color::from_srgb8(20, 40, 220, 90);
        for space in [BlendSpace::Srgb, BlendSpace::LinearLight] {
            for pixel in FORMATS {
                let bytes = noise(width, height, pixel);
                let region = Region::new(0, 0, width, height);
                let input = TileBuf::from_vec(region, pixel, bytes.clone()).unwrap();
                let size = pixel.bytes_per_pixel();
                // Off the image altogether, then on part of it.
                let away = filled(
                    space,
                    BlendMode::SrcOver,
                    blue,
                    Rect::new(-9.0, -9.0, -2.0, -2.0),
                );
                let op = Draw::new(DrawScene::new(away), DrawPlacement::default());
                assert!(tiled(&op, &input, (7, 5)) == bytes, "{space:?} {pixel}");

                let part = filled(
                    space,
                    BlendMode::Multiply,
                    blue,
                    Rect::new(6.0, 4.0, 15.0, 11.0),
                );
                let op = Draw::new(DrawScene::new(part), DrawPlacement::default());
                let out = tiled(&op, &input, (7, 5));
                let mut changed = 0;
                for (i, (a, b)) in out
                    .chunks_exact(size)
                    .zip(bytes.chunks_exact(size))
                    .enumerate()
                {
                    let (x, y) = (i as u32 % width, i as u32 / width);
                    if (6..15).contains(&x) && (4..11).contains(&y) {
                        changed += usize::from(a != b);
                    } else {
                        assert_eq!(a, b, "{space:?} {pixel} at {x}, {y}");
                    }
                }
                assert!(changed > 50, "{space:?} {pixel}: {changed} changed");
            }
        }
    }

    #[test]
    fn float_samples_outside_the_unit_range_survive_untouched() {
        let values = [1.75f32, -0.25, f32::INFINITY, 0.5, f32::NAN, 0.1, 0.2, 0.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let region = Region::new(0, 0, 2, 1);
        let input = TileBuf::from_vec(region, PixelFormat::RgbaF32, bytes.clone()).unwrap();
        for space in [BlendSpace::Srgb, BlendSpace::LinearLight] {
            let away = filled(
                space,
                BlendMode::SrcOver,
                Color::BLACK,
                Rect::new(5.0, 5.0, 6.0, 6.0),
            );
            let op = Draw::new(DrawScene::new(away), DrawPlacement::default());
            assert_eq!(tiled(&op, &input, (2, 1)), bytes, "{space:?}");
        }
    }

    #[test]
    fn grey_becomes_colour_and_alpha_is_neither_added_nor_dropped() {
        for (from, to) in [
            (PixelFormat::Gray8, PixelFormat::Rgb8),
            (PixelFormat::GrayA8, PixelFormat::Rgba8),
            (PixelFormat::Gray16, PixelFormat::Rgb16),
            (PixelFormat::Rgb8, PixelFormat::Rgb8),
            (PixelFormat::RgbaF32, PixelFormat::RgbaF32),
        ] {
            assert_eq!(Draw::output_format(from).unwrap(), to);
        }
    }

    #[test]
    fn placements_refuse_what_cannot_be_drawn() {
        let mut points = Scene::with_unit(SceneUnit::Point);
        SceneBuilder::new(&mut points).finish().unwrap();
        let logical = Scene::new();
        assert!(DrawPlacement::default().check(&logical).is_ok());
        assert!(DrawPlacement::at(3.5, -2.0).check(&logical).is_ok());
        assert!(
            DrawPlacement::scaled(300.0, SceneUnit::Point)
                .check(&points)
                .is_ok()
        );
        assert!(
            DrawPlacement::scaled(300.0, SceneUnit::Point)
                .check(&logical)
                .is_ok()
        );
        for (placement, scene) in [
            (DrawPlacement::at(f64::NAN, 0.0), &logical),
            (DrawPlacement::at(0.0, f64::INFINITY), &logical),
            (DrawPlacement::transform(Affine::scale(0.0)), &logical),
            (
                DrawPlacement::transform(Affine::scale_non_uniform(1.0, 0.0)),
                &logical,
            ),
            (DrawPlacement::transform(Affine::scale(1e-320)), &logical),
            (DrawPlacement::scaled(0.0, SceneUnit::Point), &points),
            (DrawPlacement::scaled(f64::NAN, SceneUnit::Point), &points),
            (DrawPlacement::scaled(300.0, SceneUnit::Logical), &logical),
            (DrawPlacement::scaled(300.0, SceneUnit::Millimeter), &points),
        ] {
            let error = placement.check(scene).unwrap_err();
            assert_eq!(
                error.code(),
                crate::ErrorCode::InvalidArgument,
                "{placement:?}"
            );
        }
    }

    #[test]
    fn scaled_converts_physical_units_to_pixels() {
        let x = |unit| {
            DrawPlacement::scaled(300.0, unit)
                .affine()
                .transform_point(Point::new(1.0, 0.0))
                .x
        };
        assert!((x(SceneUnit::Point) - 300.0 / 72.0).abs() < 1e-12);
        assert!((x(SceneUnit::Millimeter) - 300.0 / 25.4).abs() < 1e-12);
        assert!((x(SceneUnit::Pixel) - 300.0 / 96.0).abs() < 1e-12);
        assert!(
            (DrawPlacement::scaled(96.0, SceneUnit::Pixel)
                .affine()
                .determinant()
                - 1.0)
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn images_premultiply_for_the_scene_space() {
        assert_eq!(
            premultiply(&[200, 100, 0, 255], BlendSpace::Srgb),
            [200, 100, 0, 255]
        );
        assert_eq!(
            premultiply(&[255, 0, 0, 0], BlendSpace::LinearLight),
            [0, 0, 0, 0]
        );
        // Half-transparent white: 128 encoded, premultiplied; linear 0.5
        // encodes as 188.
        assert_eq!(premultiply(&[255, 255, 255, 128], BlendSpace::Srgb)[0], 128);
        assert_eq!(
            premultiply(&[255, 255, 255, 128], BlendSpace::LinearLight)[0],
            188
        );
    }

    #[test]
    fn image_sizes_must_match_their_bytes() {
        let mut images = DrawImages::new();
        assert!(images.add_rgba8(2, 2, vec![0; 15]).is_err());
        assert_eq!(
            images.add_rgba8(2, 2, vec![0; 16]).unwrap(),
            ImageRef::new(0)
        );
        assert_eq!(
            images.add_rgba8(1, 1, vec![0; 4]).unwrap(),
            ImageRef::new(1)
        );
        assert_eq!(images.len(), 2);
    }
}
