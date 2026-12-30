//! A streaming, demand-driven image processing engine.
//!
//! Pixels is a libvips-class pipeline engine: images are lazy operation
//! graphs, pixels are pulled through the graph on demand, and memory stays
//! bounded regardless of image size. This crate is the facade — the chainable
//! [`Image`] API and the [`Image::output`] terminal — over
//! [`otf_pixels_core`]'s engine, [`otf_pixels_ops`]' kernels and the codec
//! crates.
//!
// The example writes raw bytes, so it only runs when that codec is compiled
// in. `raw` is a default feature, so docs.rs and an ordinary build both run it.
#![cfg_attr(feature = "raw", doc = "```")]
#![cfg_attr(not(feature = "raw"), doc = "```ignore")]
//! use otf_pixels::{Format, Image, ImageDescriptor, PixelFormat};
//!
//! # fn main() -> Result<(), otf_pixels::PixelsError> {
//! let descriptor = ImageDescriptor::new(4, 4, PixelFormat::Gray8)?;
//! let pixels: Vec<u8> = (0..16).collect();
//!
//! // Construction and chaining do no pixel work.
//! let bytes = Image::from_raw(descriptor, pixels)?
//!     .crop(1, 1, 2, 2)
//!     .flip()
//!     .output(Format::Raw, Default::default())
//!     .bytes()?;
//!
//! assert_eq!(bytes, [9, 10, 5, 6]);
//! # Ok(())
//! # }
//! ```
//!
//! # Errors are deferred, not swallowed
//!
//! Chaining methods take and return `Self` rather than [`Result`], so a
//! pipeline reads as one expression. An error raised mid-chain — a crop window
//! outside the image, say — is *captured* and carried to the terminal, where
//! it surfaces from [`Output::write`] or [`Output::bytes`]. Nothing is
//! silently ignored, and no operation runs after a failed one.
//!
//! # Evaluation
//!
//! Terminals run the pipeline on the demand-driven tile scheduler: output
//! tiles are evaluated in parallel and delivered to the sink in order, with
//! peak memory bounded by tiles in flight rather than image size.
//!
//! Every output runs on [`Scheduler::global`] unless told otherwise: one pool
//! of worker threads, one per core, and one tile cache, shared by every
//! pipeline in the process. That is the right setup for a server or a
//! runtime handling many images at once, and it needs no code: call
//! `output(...).bytes()` from as many threads as you like and the runs share
//! the workers. Do not build a [`Scheduler`] per request, and do not set
//! [`Output::threads`] or [`Output::scheduler_options`] to tune a busy host —
//! both give that run a private pool, spawned and joined each time, which
//! under concurrency means a pool per request competing for the same cores.
//! [`Output::with_scheduler`] runs on a scheduler you built, for a host that
//! wants image work confined to a fixed number of threads.
//!
//! [`Output::bytes_via_reference`] runs the same pipeline through the M1
//! whole-image evaluator instead. That path is slow and holds every
//! intermediate in full, but it is obviously correct, so it is the oracle the
//! scheduler is verified against.
//!
//! # Serving images
//!
//! What an image endpoint or a runtime's image API does: bytes in, a
//! thumbnail out. Opening identifies the format from its bytes, turns the
//! image upright, converts its colours to sRGB and enforces input limits;
//! nothing is decoded until the output is pulled, and a JPEG source decodes
//! at a reduced scale when the thumbnail allows it.
//!
#![cfg_attr(all(feature = "png", feature = "webp"), doc = "```")]
#![cfg_attr(not(all(feature = "png", feature = "webp")), doc = "```ignore")]
//! use otf_pixels::{
//!     EncodeOptions, Fit, Format, Image, Limits, OpenOptions, ResizeOptions,
//! };
//!
//! # fn main() -> Result<(), otf_pixels::PixelsError> {
//! # let upload = Image::from_raw(
//! #     otf_pixels::ImageDescriptor::new(64, 48, otf_pixels::PixelFormat::Rgb8)?,
//! #     vec![90; 64 * 48 * 3],
//! # )?
//! # .output(Format::Png, EncodeOptions::default())
//! # .bytes()?;
//! // Per request: bound what an untrusted upload may allocate.
//! let options = OpenOptions::default()
//!     .with_limits(Limits::default().with_max_pixels(50_000_000));
//! let image = Image::from_stream_with(std::io::Cursor::new(upload), options)?;
//!
//! let meta = image.metadata()?; // free: no pixels decoded
//! assert_eq!((meta.width, meta.height), (64, 48));
//! if let Some(animation) = image.animation() {
//!     // v1 processes the first frame; the caller decides whether that is
//!     // acceptable for this animation.
//!     let _ = animation.frame_count;
//! }
//!
//! let webp = image
//!     .resize_with(32, 32, ResizeOptions::default().with_fit(Fit::Cover))
//!     .output(Format::WebP, EncodeOptions::with_quality(80)?)
//!     .bytes()?;
//! assert_eq!(&webp[8..12], b"WEBP");
//! # Ok(())
//! # }
//! ```
//!
//! # Scope (v1)
//!
//! - **Formats**, all implemented in this workspace and checked against
//!   their reference implementations: PNG, GIF, JPEG (baseline, and
//!   progressive decode), TIFF, WebP (lossy and lossless) and AVIF, read and
//!   written, plus raw pixels.
//! - **Ops**: crop, flip/flop, quarter-turn rotation and orientation,
//!   resize with sharp's five fit modes, modulate, convolve/blur/sharpen,
//!   composite, flatten, channel extraction, pixel-format and sRGB
//!   conversion.
//! - **Metadata**: everything sharp's `metadata()` reports, from the
//!   headers alone ([`Image::source_metadata`]), and its `stats()`
//!   ([`Image::stats`]); EXIF/HEIF orientation applied on open; ICC profiles
//!   converted to sRGB or carried to the output; animation reported, with
//!   the first frame processed. EXIF and XMP are written only when an output
//!   keeps them ([`EncodeOptions::keep_exif`], [`EncodeOptions::keep_xmp`]),
//!   so location data is stripped from uploads by default.
//!
//! Animations: with [`OpenOptions::animated`], GIF, WebP and JPEG XL are
//! processed frame by frame (ADR-0020), and written to a format of one
//! image only once [`Image::first_frame`], [`Image::frame`] or
//! [`Image::into_strip`] says which still. GIF, WebP and JPEG XL output
//! write the animation.

use otf_pixels_core::{BufferSource, Op, Prefixed, Producer, TileBuf};
use std::sync::Arc;

mod diff;
#[cfg(feature = "draw")]
pub mod draw;
mod image_hash;
mod metadata;
mod premultiply;
mod thumbhash;
pub use diff::{DiffOptions, ImageDiff};
#[cfg(feature = "draw")]
pub use draw::{DrawImages, DrawPlacement, DrawScene};
pub use image_hash::{HashAlgorithm, ImageHash};
pub use metadata::{ChannelStats, SourceMetadata, Stats};
pub use premultiply::{ChannelOrder, PremultipliedPixels};

pub use otf_pixels_core::{
    AccessPattern, Animation, Background, Cancel, ChannelLayout, ChromaSubsampling, Codec,
    ColorModel, ColourEncoding, ColourSpace, Comment, Decoder, Density, EncodeOptions, Encoder,
    ErrorCode, Format, FrameInfo, ImageDescriptor, Limit, Limits, Metadata, Orientation,
    PixelFormat, PixelsError, PlanOptions, Primaries, Region, ResolutionUnit, Result, RunStats,
    SampleKind, Scheduler, SchedulerOptions, Sink, Source, SourceInfo, TileShape, Transfer,
    evaluate as evaluate_reference,
};
pub use otf_pixels_ops::{
    Affine, AffineOptions, Blend, CmykConversion, Composite, Conversion, ConvertFormat, Convolve,
    Crop, EnsureAlpha, Extend, ExtendWith, ExtractChannel, Filter, Fit, Flatten, Flip, Flop, Gamma,
    GaussianBlur, Greyscale, Interpolator, Kernel, Linear, Modulate, Negate, Placement, Position,
    Quarter, Recomb, Resize, ResizeOptions, Rotate, RotateArbitrary, RotateOptions, Threshold,
    Tint, ToSrgb, Trim, Unconvertible,
};

#[cfg(feature = "raw")]
pub use otf_pixels_codec_raw::{RawCodec, RawDecoder, RawEncoder, RawFormat};

#[cfg(feature = "png")]
pub use otf_pixels_codec_png::{PngCodec, PngDecoder, PngEncoder};

#[cfg(feature = "gif")]
pub use otf_pixels_codec_gif::{GifCodec, GifDecoder, GifEncoder};

#[cfg(feature = "jpeg")]
pub use otf_pixels_codec_jpeg::{
    AdobeTransform, JpegCodec, JpegColour, JpegDecoder, JpegEncoder, JpegHeader, Scale,
    Subsampling, read_header as read_jpeg_header,
};

#[cfg(feature = "tiff")]
pub use otf_pixels_codec_tiff::{TiffCodec, TiffDecoder, TiffEncoder, TiffLayout};

#[cfg(feature = "webp")]
pub use otf_pixels_codec_webp::{WebPCodec, WebPDecoder, WebPEncoder};

#[cfg(feature = "avif")]
pub use otf_pixels_codec_avif::{AvifCodec, AvifDecoder, AvifEncoder};

#[cfg(feature = "jxl")]
pub use otf_pixels_codec_jxl::{JxlCodec, JxlDecoder, JxlEncoder};

/// How [`Image::open_with`] and [`Image::from_stream_with`] read an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpenOptions {
    /// Turn the image upright as its metadata declares — EXIF `Orientation`
    /// in JPEG, TIFF and WebP, `irot`/`imir` in AVIF — before any op.
    ///
    /// On by default (SPEC §Safety and limits): a phone photograph is stored
    /// sideways far more often than anyone wants it processed that way. Off,
    /// pixels arrive as stored, and [`Image::orient`] applies an orientation
    /// read some other way.
    pub auto_orient: bool,
    /// Convert pixels in an embedded ICC profile's colour space to sRGB,
    /// the space every op and most consumers assume (SPEC §Pixel formats).
    ///
    /// On by default, so a Display P3 phone photo or an Adobe RGB export
    /// does not come out dull or garish. Off, pixels arrive as stored with
    /// the profile attached ([`Image::icc_profile`]) and written into the
    /// output, and [`Image::to_srgb`] converts later. A profile this cannot
    /// convert is kept either way.
    ///
    /// CMYK files (JPEG, TIFF) are converted on or off, as no op works on
    /// inks: through their profile, or without one by a formula that assumes
    /// what the inks look like. [`SourceMetadata::cmyk_conversion`] says
    /// which. A damaged CMYK profile counts as none for that, stays with the
    /// image, and is reported in [`SourceMetadata::cmyk_profile_error`]; one
    /// whose table is too large fails the open.
    pub to_srgb: bool,
    /// Process every frame of an animated GIF, WebP or JPEG XL rather than
    /// the first (sharp's `animated`, ADR-0020).
    ///
    /// Each op chained onto the image is applied to every frame. The result
    /// can be written to a format that holds an animation; writing it to one
    /// that holds a single image is [`PixelsError::Unsupported`] until
    /// [`Image::first_frame`], [`Image::frame`] or [`Image::into_strip`] says
    /// which still is wanted — nothing is flattened silently. A still opens
    /// either way. Off by default, as in sharp: the first frame is the
    /// image, and [`Image::animation`] says what was left out.
    ///
    /// The file is held in memory, compressed, so that every pass over the
    /// frames — the output, and [`Image::trim`] and [`Image::stats`] before
    /// it — decodes it afresh.
    pub animated: bool,
    /// The first frame of an animation to read, 0 being the first (sharp's
    /// `page` for an animated image).
    ///
    /// Without `animated`, that frame is the still the image is. A frame past
    /// the end, or a frame number for a format without frames, is
    /// [`PixelsError::InvalidArgument`].
    pub first_frame: u32,
    /// How many frames to read from `first_frame` on, `None` for the rest
    /// (sharp's `pages`, where -1 is all). Needs `animated` for more than
    /// one.
    pub frame_count: Option<u32>,
    /// Which page of a multi-page document to open, 0 being the first.
    ///
    /// Only TIFF has pages; [`Image::pages`] says how many a file holds.
    /// Any other format has exactly one, so asking it for page 1 or later
    /// fails with [`PixelsError::InvalidArgument`], as does a page past the
    /// end of a TIFF.
    pub page: u32,
    /// Bounds on what a file may make the decoder allocate. A runtime facing
    /// untrusted uploads sets these per request; the default refuses images
    /// over 268 megapixels, as sharp does.
    pub limits: Limits,
}

impl OpenOptions {
    /// The defaults with `auto_orient` replaced.
    ///
    /// [`OpenOptions`] is `#[non_exhaustive]`, so outside this crate a setter
    /// is the only way to change a field.
    #[must_use]
    pub const fn with_auto_orient(mut self, auto_orient: bool) -> Self {
        self.auto_orient = auto_orient;
        self
    }

    /// The defaults with `animated` replaced.
    #[must_use]
    pub const fn with_animated(mut self, animated: bool) -> Self {
        self.animated = animated;
        self
    }

    /// The defaults with the frame range replaced: `count` frames from
    /// `first` on, `None` for the rest (sharp's `page` and `pages`).
    #[must_use]
    pub const fn with_frames(mut self, first: u32, count: Option<u32>) -> Self {
        self.first_frame = first;
        self.frame_count = count;
        self
    }

    /// The defaults with `page` replaced: open that page of a multi-page
    /// TIFF, 0 being the first.
    #[must_use]
    pub const fn with_page(mut self, page: u32) -> Self {
        self.page = page;
        self
    }

    /// The defaults with `limits` replaced.
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// The defaults with `to_srgb` replaced.
    #[must_use]
    pub const fn with_to_srgb(mut self, to_srgb: bool) -> Self {
        self.to_srgb = to_srgb;
        self
    }
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            auto_orient: true,
            to_srgb: true,
            animated: false,
            first_frame: 0,
            frame_count: None,
            page: 0,
            limits: Limits::default(),
        }
    }
}

/// A channel named the way sharp's `extractChannel` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Channel {
    /// The first channel: red, or the grey of a greyscale image.
    Red,
    /// The second channel of a colour image.
    Green,
    /// The third channel of a colour image.
    Blue,
    /// The last channel of an image with alpha.
    Alpha,
}

/// A lazily evaluated image pipeline.
///
/// Cheap to clone: clones share graph nodes rather than pixels. Chaining
/// builds graph structure and executes nothing (SPEC §Guarantees 3).
#[derive(Debug, Clone)]
pub struct Image {
    /// The graph so far, or the first error that occurred while building it.
    inner: std::result::Result<otf_pixels_core::Image, Arc<PixelsError>>,
    /// The ICC profile the pixels are in, carried to the output; `None` is
    /// sRGB, as SPEC §Pixel formats assumes.
    icc: Option<Arc<[u8]>>,
    /// The colour encoding the pixels are in when the source stated one
    /// without a profile (AVIF's CICP, JPEG XL's header); `icc` wins when
    /// both are set, and `None` with no profile is sRGB.
    encoding: Option<ColourEncoding>,
    /// The source's animation, when it has more than one frame.
    animation: Option<Arc<Animation>>,
    /// Pages in the source document, at least 1.
    pages: u32,
    /// Where the last [`Image::trim`] cut, in the image it trimmed.
    trim_offset: Option<(u32, u32)>,
    /// The source's EXIF block, written only when an output asks for it.
    exif: Option<Arc<[u8]>>,
    /// The source's XMP packet, written only when an output asks for it.
    xmp: Option<Arc<[u8]>>,
    /// The resolution [`Image::with_density`] set, written by every output
    /// whose format has a place for one.
    density: Option<Density>,
    /// What the source file said about itself, for a decoded image.
    source: Option<Arc<SourceMetadata>>,
    /// The animated source, when the image was opened with
    /// [`OpenOptions::animated`] and has frames left to process.
    frames: Option<Arc<Frames>>,
    /// What stops this pipeline's runs (ADR-0021); never, by default.
    cancel: Cancel,
}

/// The frames of an animated pipeline (ADR-0020): how to decode the file
/// again, which node of the graph its source is, and which frames to
/// replay.
#[derive(Clone)]
struct Frames {
    /// A fresh decoder over the in-memory file, at frame 0.
    open: Arc<dyn Fn() -> Result<Box<dyn Decoder>> + Send + Sync>,
    /// The template graph's node for the animated source.
    source: otf_pixels_core::NodeId,
    /// The first frame replayed, in the file's numbering.
    first: u32,
    /// How long each replayed frame shows.
    durations: Vec<u32>,
    /// How many times the animation plays, 0 for forever.
    loop_count: u32,
}

impl std::fmt::Debug for Frames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frames")
            .field("first", &self.first)
            .field("durations", &self.durations)
            .field("loop_count", &self.loop_count)
            .finish_non_exhaustive()
    }
}

impl Frames {
    /// How many frames are replayed.
    fn count(&self) -> u32 {
        self.durations.len() as u32
    }

    /// A fresh decoder, on frame `first + index` once it is read, stopped
    /// by `cancel`.
    fn decoder_at(&self, index: u32, cancel: &Cancel) -> Result<Box<dyn Decoder>> {
        let mut decoder: Box<dyn Decoder> =
            Box::new(SkipFrames::new((self.open)()?, self.first + index));
        decoder.set_cancel(cancel.clone());
        Ok(decoder)
    }

    /// Run `template` once per frame, over a fresh decode of the file:
    /// `each` gets the frame's position in the replay and its graph.
    fn replay(
        &self,
        template: &otf_pixels_core::Image,
        cancel: &Cancel,
        mut each: impl FnMut(usize, &otf_pixels_core::Image) -> Result<()>,
    ) -> Result<()> {
        let source = Arc::new(otf_pixels_core::DecodedSource::new(
            self.decoder_at(0, cancel)?,
        ));
        source.set_cancel(cancel);
        let replay = otf_pixels_core::FrameReplay::new(
            template,
            self.source,
            Arc::clone(&source) as Arc<dyn Producer>,
            cancel,
        )?;
        for k in 0..self.count() {
            cancel.check()?;
            if k > 0 && source.advance_frame()?.is_none() {
                return Err(PixelsError::malformed(
                    "animation",
                    format!("the file ended after {k} of {} frames", self.count()),
                ));
            }
            each(k as usize, &replay.graph()?)?;
        }
        Ok(())
    }
}

/// A decoder that starts `skip` frames in: the frames before are composited
/// on the way (a later frame may build on them) and never shown.
#[derive(Debug)]
struct SkipFrames {
    inner: Box<dyn Decoder>,
    skip: u32,
}

impl SkipFrames {
    fn new(inner: Box<dyn Decoder>, skip: u32) -> Self {
        Self { inner, skip }
    }

    /// Reach the first frame shown, once.
    fn arrive(&mut self) -> Result<()> {
        while self.skip > 0 {
            if self.inner.advance_frame()?.is_none() {
                return Err(PixelsError::malformed(
                    "animation",
                    "the file has fewer frames than its header counted",
                ));
            }
            self.skip -= 1;
        }
        Ok(())
    }
}

impl Decoder for SkipFrames {
    fn descriptor(&self) -> ImageDescriptor {
        self.inner.descriptor()
    }
    fn capability(&self) -> otf_pixels_core::DecodeCapability {
        self.inner.capability()
    }
    fn orientation(&self) -> Orientation {
        self.inner.orientation()
    }
    fn animation(&self) -> Option<Animation> {
        self.inner.animation()
    }
    fn icc_profile(&self) -> Option<&[u8]> {
        self.inner.icc_profile()
    }
    fn colour_encoding(&self) -> Option<otf_pixels_core::ColourEncoding> {
        self.inner.colour_encoding()
    }
    fn exif(&self) -> Option<&[u8]> {
        self.inner.exif()
    }
    fn xmp(&self) -> Option<&[u8]> {
        self.inner.xmp()
    }
    fn source_info(&self) -> SourceInfo {
        self.inner.source_info()
    }
    fn advance_frame(&mut self) -> Result<Option<FrameInfo>> {
        self.arrive()?;
        self.inner.advance_frame()
    }
    fn read_row(&mut self, out: &mut [u8]) -> Result<()> {
        self.arrive()?;
        self.inner.read_row(out)
    }
    fn read_region(
        &mut self,
        region: Region,
        out: &mut otf_pixels_core::TileMut<'_>,
    ) -> Result<()> {
        self.arrive()?;
        self.inner.read_region(region, out)
    }
    fn set_cancel(&mut self, cancel: Cancel) {
        self.inner.set_cancel(cancel);
    }
}

impl Image {
    /// Build an image from raw pixels already in memory.
    ///
    /// `bytes` must be exactly the packed byte length of `descriptor`.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::InvalidArgument`] if `bytes` is not exactly the
    /// packed length `descriptor` implies.
    pub fn from_raw(descriptor: ImageDescriptor, bytes: Vec<u8>) -> Result<Self> {
        let buffer = TileBuf::from_vec(descriptor.region(), descriptor.pixel, bytes)?;
        let source = BufferSource::new(descriptor, Arc::new(buffer))?;
        Ok(Self::from_producer(Arc::new(source), Format::Raw))
    }

    /// Build an image by decoding a raw pixel stream.
    ///
    /// The header parse is trivial for raw — the layout *is* the header — so
    /// this reads no bytes from `source`. Pixels are pulled at the terminal.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::InvalidArgument`] if the layout is not
    /// representable on this platform.
    #[cfg(feature = "raw")]
    pub fn from_raw_stream(
        layout: RawFormat,
        source: impl Source + std::fmt::Debug + 'static,
    ) -> Result<Self> {
        let decoder = RawDecoder::new(layout, source)?;
        Ok(Self::from_decoder(Box::new(decoder), Format::Raw))
    }

    /// Open an image file, identifying its format from its contents, with
    /// default [`OpenOptions`] — so it is turned upright.
    ///
    /// The path's extension is **ignored**. Detection is by magic bytes only
    /// (SPEC §Formats), because a name is an attacker-controlled hint while
    /// the bytes are a fact.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::Io`] if the file cannot be opened,
    /// [`PixelsError::Unsupported`] if no built-in codec recognises it, and
    /// [`PixelsError::Malformed`] if the header is invalid for the format its
    /// magic bytes claim.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::open_with(path, OpenOptions::default())
    }

    /// Open an image file with explicit [`OpenOptions`].
    ///
    /// # Errors
    ///
    /// As [`Image::open`].
    pub fn open_with(path: impl AsRef<std::path::Path>, options: OpenOptions) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| {
            // `PixelsError::io` takes a static context, so the path goes into
            // the wrapped error instead. Losing which file failed would make
            // the error useless in exactly the case it fires.
            let kind = e.kind();
            let detail = std::io::Error::new(kind, format!("{}: {e}", path.display()));
            PixelsError::io("opening image file", detail)
        })?;
        let size = file.metadata().ok().map(|m| m.len());
        let mut image = Self::from_stream_with(std::io::BufReader::new(file), options)?;
        if let Some(source) = image.source.as_mut() {
            Arc::make_mut(source).size = size;
        }
        Ok(image)
    }

    /// Build an image from a byte stream, identifying its format from the
    /// leading bytes.
    ///
    /// Sniffing reads only the longest magic prefix any known codec needs, and
    /// replays it to the decoder rather than seeking — a [`Source`] is
    /// forward-only (ADR-0005), so a pipe or socket works here exactly as a
    /// file does. A stream shorter than that prefix is not an error at this
    /// stage: it simply matches nothing.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::Unsupported`] if no built-in codec recognises
    /// the stream, [`PixelsError::Io`] on read failure, or
    /// [`PixelsError::Malformed`] if the header is invalid for the format its
    /// magic bytes claim.
    pub fn from_stream(source: impl Source + std::fmt::Debug + 'static) -> Result<Self> {
        Self::from_stream_with(source, OpenOptions::default())
    }

    /// Build an image from a byte stream with explicit [`OpenOptions`].
    ///
    /// # Errors
    ///
    /// As [`Image::from_stream`].
    pub fn from_stream_with(
        mut source: impl Source + std::fmt::Debug + 'static,
        options: OpenOptions,
    ) -> Result<Self> {
        let codecs = sniffing_codecs();
        let longest = codecs.iter().map(|c| c.magic_len()).max().unwrap_or(0);

        // Short reads are normal, and a stream shorter than `longest` is a
        // legitimate no-match rather than a failure, so this loop stops at end
        // of input instead of demanding a full prefix.
        let mut prefix = Vec::with_capacity(longest);
        let mut buffer = vec![0_u8; longest];
        while prefix.len() < longest {
            let Some(rest) = buffer.get_mut(prefix.len()..) else {
                break;
            };
            match source.read(rest)? {
                0 => break,
                n => {
                    let Some(read) = rest.get(..n) else { break };
                    prefix.extend_from_slice(read);
                }
            }
        }

        let Some(codec) = codecs.iter().find(|codec| codec.probe(&prefix)) else {
            return Err(PixelsError::unsupported(format!(
                "no codec recognises this stream; its first {} bytes are {:02x?}",
                prefix.len().min(8),
                prefix.get(..prefix.len().min(8)).unwrap_or(&[])
            )));
        };
        let stream = Prefixed::new(prefix, source);
        // Only TIFF has pages; everything else is a document of one.
        if options.page > 0 && codec.format() != Format::Tiff {
            return Err(PixelsError::invalid_argument(
                "page",
                format!(
                    "page {} was asked for, but a {} has only page 0",
                    options.page,
                    codec.format()
                ),
            ));
        }
        // Frames asked for: an animated format is read into memory, so every
        // pass over its frames can decode it afresh (ADR-0020).
        #[cfg(any(feature = "gif", feature = "webp", feature = "jxl"))]
        if (options.animated || options.first_frame > 0 || options.frame_count.is_some())
            && matches!(codec.format(), Format::Gif | Format::WebP | Format::Jxl)
        {
            let bytes = read_all(stream)?;
            let decoder = open_bytes(codec.format(), Arc::clone(&bytes), options.limits)?;
            return Self::decoded(decoder, codec.format(), options, Some(bytes));
        }
        // Unused when no decoding codec is compiled in, which is a legitimate
        // if degenerate build rather than a mistake.
        let _ = (&stream, options);

        match codec.format() {
            #[cfg(feature = "png")]
            Format::Png => {
                let decoder = PngDecoder::new(stream, options.limits)?;
                Self::decoded(Box::new(decoder), Format::Png, options, None)
            }
            #[cfg(feature = "gif")]
            Format::Gif => {
                let decoder = GifDecoder::new(stream, options.limits)?;
                Self::decoded(Box::new(decoder), Format::Gif, options, None)
            }
            #[cfg(feature = "jpeg")]
            Format::Jpeg => {
                let decoder = JpegDecoder::new(stream, options.limits)?;
                Self::decoded(Box::new(decoder), Format::Jpeg, options, None)
            }
            #[cfg(feature = "tiff")]
            Format::Tiff => {
                let decoder = TiffDecoder::with_page(stream, options.limits, options.page)?;
                Self::decoded(Box::new(decoder), Format::Tiff, options, None)
            }
            #[cfg(feature = "webp")]
            Format::WebP => {
                let decoder = WebPDecoder::new(stream, options.limits)?;
                Self::decoded(Box::new(decoder), Format::WebP, options, None)
            }
            #[cfg(feature = "avif")]
            Format::Avif => {
                let decoder = AvifDecoder::new(stream, options.limits)?;
                Self::decoded(Box::new(decoder), Format::Avif, options, None)
            }
            #[cfg(feature = "jxl")]
            Format::Jxl => {
                let decoder = JxlDecoder::new(stream, options.limits)?;
                Self::decoded(Box::new(decoder), Format::Jxl, options, None)
            }
            other => Err(PixelsError::unsupported(format!(
                "{other} was detected but no decoder for it is compiled in"
            ))),
        }
    }

    /// Wrap a sniffed decoder, turning it upright if `options` say so.
    ///
    /// The orientation is read before the decoder disappears into a source,
    /// which is the last point it is reachable.
    #[cfg(any(
        feature = "png",
        feature = "gif",
        feature = "jpeg",
        feature = "tiff",
        feature = "webp",
        feature = "avif",
        feature = "jxl"
    ))]
    fn decoded(
        decoder: Box<dyn Decoder>,
        format: Format,
        options: OpenOptions,
        bytes: Option<Arc<[u8]>>,
    ) -> Result<Self> {
        let orientation = decoder.orientation();
        let icc = decoder.icc_profile().map(Vec::from);
        let animation = decoder.animation().map(Arc::new);
        let pages = decoder.pages();
        let xmp = decoder.xmp().map(Arc::<[u8]>::from);
        let info = decoder.source_info();
        let stored = decoder.descriptor();
        let mut exif = decoder.exif().map(<[u8]>::to_vec);
        // Pixels turned upright are described by an upright tag, as sharp
        // resets it; a block without the tag is copied as it is.
        if let Some(block) = exif.as_mut().filter(|_| options.auto_orient) {
            Orientation::Normal.write_to_exif_block(block);
        }
        // Which frames: `first_frame` on, `frame_count` of them.
        let total = animation.as_ref().map_or(1, |a| a.frame_count);
        let first = options.first_frame;
        if first >= total {
            return Err(PixelsError::invalid_argument(
                "first_frame",
                format!("frame {first} was asked for, but the {format} has {total}"),
            ));
        }
        let available = total - first;
        let count = options
            .frame_count
            .unwrap_or(if options.animated { available } else { 1 });
        if count == 0 || count > available {
            return Err(PixelsError::invalid_argument(
                "frame_count",
                format!("{count} frames from frame {first} were asked for, but {available} remain"),
            ));
        }
        if count > 1 && !options.animated {
            return Err(PixelsError::invalid_argument(
                "frame_count",
                "more than one frame needs `animated`",
            ));
        }
        if count > 1 {
            options
                .limits
                .check_animation(count, stored.width, stored.height)?;
        }
        let decoder: Box<dyn Decoder> = if first > 0 {
            Box::new(SkipFrames::new(decoder, first))
        } else {
            decoder
        };
        let encoding = decoder.colour_encoding();
        // Ink amounts are converted whatever the options say, as no op
        // takes them.
        let cmyk = if stored.pixel.layout() == ChannelLayout::Cmyk {
            Some(ToSrgb::for_cmyk(icc.as_deref())?)
        } else {
            None
        };
        let mut source = SourceMetadata::new(
            format,
            stored,
            orientation,
            pages,
            animation.as_deref().cloned(),
            icc.as_deref(),
            decoder.exif(),
            xmp.clone(),
            info,
        );
        source.colour_encoding = encoding;
        source.colour_space = if cmyk.is_some() {
            ColourSpace::Cmyk
        } else {
            colour_space_of(icc.as_deref(), encoding.as_ref())
        };
        source.cmyk_conversion = cmyk.as_ref().map(|&(_, how, _)| how);
        source.cmyk_profile_error = cmyk.as_ref().and_then(|(_, _, why)| why.clone());
        let mut image = Self::from_decoder(decoder, format).with_icc_profile(icc);
        image.encoding = encoding;
        if count > 1 {
            let (Some(bytes), Some(timing)) = (bytes, animation.as_deref()) else {
                return Err(PixelsError::graph(
                    "an animation was opened without its bytes",
                ));
            };
            let limits = options.limits;
            let open = move || open_bytes(format, Arc::clone(&bytes), limits);
            let span = first as usize..(first + count) as usize;
            image.frames = Some(Arc::new(Frames {
                open: Arc::new(open),
                source: image.graph()?.node().id(),
                first,
                durations: timing
                    .frame_durations_ms
                    .get(span)
                    .unwrap_or_default()
                    .to_vec(),
                loop_count: timing.loop_count,
            }));
        }
        image.animation = animation;
        image.pages = pages;
        image.exif = exif.map(Arc::from);
        image.xmp = xmp;
        image.source = Some(Arc::new(source));
        if let Some((op, _, why)) = cmyk {
            image = image.apply(Arc::new(op));
            // As for RGB, a profile that could not be used stays.
            if why.is_none() {
                image = image.with_icc_profile(None);
            }
        } else if options.to_srgb {
            image = image.to_srgb();
        }
        Ok(if options.auto_orient {
            image.orient(orientation)
        } else {
            image
        })
    }

    /// Build an image from any decoder whose header has already been parsed.
    ///
    /// This is the extension point for codecs living outside this crate.
    /// Pixels arrive as stored: [`Decoder::orientation`] is not applied here,
    /// so pass it to [`Image::orient`] to turn the result upright.
    #[must_use]
    pub fn from_decoder(decoder: Box<dyn Decoder>, format: Format) -> Self {
        let source = otf_pixels_core::DecodedSource::new(decoder);
        Self::from_producer(Arc::new(source), format)
    }

    /// Build an image from any pixel producer.
    #[must_use]
    pub fn from_producer(producer: Arc<dyn Producer>, format: Format) -> Self {
        Self {
            icc: None,
            encoding: None,
            animation: None,
            pages: 1,
            trim_offset: None,
            exif: None,
            xmp: None,
            density: None,
            source: None,
            frames: None,
            cancel: Cancel::never(),
            inner: Ok(otf_pixels_core::Image::from_producer(producer, format)),
        }
    }

    /// Header-only facts about this image: dimensions, format, pixel format.
    ///
    /// Free — descriptors are resolved as the graph is built, so this decodes
    /// nothing (SPEC §Guarantees 3).
    ///
    /// # Errors
    ///
    /// Returns the first error captured while building the pipeline, if any.
    pub fn metadata(&self) -> Result<Metadata> {
        self.graph()?.metadata()
    }

    /// The shape of this image at this point in the pipeline.
    ///
    /// # Errors
    ///
    /// Returns the first error captured while building the pipeline, if any.
    pub fn descriptor(&self) -> Result<ImageDescriptor> {
        Ok(self.graph()?.descriptor())
    }

    /// Extract the rectangular window at `(x, y)` of size `width` × `height`.
    ///
    /// A window outside the image is an error, surfaced at the terminal.
    #[must_use]
    pub fn crop(self, x: u32, y: u32, width: u32, height: u32) -> Self {
        match Crop::at(x, y, width, height) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// Mirror vertically: the top row becomes the bottom row.
    #[must_use]
    pub fn flip(self) -> Self {
        self.apply(Arc::new(Flip))
    }

    /// Mirror horizontally: the left column becomes the right column.
    #[must_use]
    pub fn flop(self) -> Self {
        self.apply(Arc::new(Flop))
    }

    /// Resample to `width` by `height` with the default filter (Lanczos3).
    #[must_use]
    pub fn resize(self, width: u32, height: u32) -> Self {
        self.resize_with(width, height, ResizeOptions::default())
    }

    /// Resample to `width` by `height` with explicit options.
    #[must_use]
    pub fn resize_with(self, width: u32, height: u32, options: ResizeOptions) -> Self {
        match Resize::new(width, height, options) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// Scale to fit inside `width` by `height`, preserving aspect ratio.
    #[must_use]
    pub fn thumbnail(self, width: u32, height: u32) -> Self {
        let options = ResizeOptions::default()
            .with_fit(Fit::Inside)
            .without_enlargement(true);
        self.resize_with(width, height, options)
    }

    /// Apply `orientation`: the stored image becomes the upright one.
    ///
    /// [`Image::open`] and [`Image::from_stream`] already do this with the
    /// orientation the file declares; this is for pixels opened with
    /// `auto_orient` off or through [`Image::from_decoder`]. It is a quarter
    /// turn and a mirror at most, and both rescale, so an oriented JPEG
    /// keeps its shrink-on-load fast path.
    #[must_use]
    pub fn orient(self, orientation: Orientation) -> Self {
        let turns = orientation.clockwise_turns();
        let image = if turns == 0 {
            self
        } else {
            self.rotate(90 * i32::from(turns))
        };
        if orientation.mirrored() {
            image.flop()
        } else {
            image
        }
    }

    /// Rotate clockwise by `degrees` (sharp's `rotate(angle)`).
    ///
    /// A multiple of 90 is an exact quarter turn. Any other angle resamples
    /// bilinearly onto a canvas that holds the whole rotated image, with the
    /// uncovered corners opaque black, as sharp does; see
    /// [`Image::rotate_with`] to choose the background and filter.
    #[must_use]
    pub fn rotate(self, degrees: i32) -> Self {
        self.rotate_with(f64::from(degrees), RotateOptions::default())
    }

    /// Rotate clockwise by any angle, with explicit background and filter
    /// (sharp's `rotate(angle, { background })`).
    ///
    /// A multiple of 90 is still an exact quarter turn, so `options` do not
    /// matter for it. As for [`Image::extend`], a translucent background on
    /// an image without alpha adds an opaque alpha channel first. An angle
    /// that is not finite is an error, surfaced at the terminal.
    #[must_use]
    pub fn rotate_with(self, degrees: f64, options: RotateOptions) -> Self {
        if degrees.is_finite() && degrees % 90.0 == 0.0 {
            // In range for i32 once reduced to one turn.
            let quarter = (degrees % 360.0) as i32;
            return match Rotate::degrees(quarter) {
                Ok(op) => self.apply(Arc::new(op)),
                Err(error) => Self::failed(error),
            };
        }
        let op = match RotateArbitrary::new(degrees, options) {
            Ok(op) => op,
            Err(error) => return Self::failed(error),
        };
        if options.background()[3] < 255 {
            self.ensure_alpha(1.0).apply(Arc::new(op))
        } else {
            self.apply(Arc::new(op))
        }
    }

    /// Transform by the matrix `[[a, b], [c, d]]`, given as `[a, b, c, d]`
    /// (sharp's `affine(matrix, options)`): an input point `(x, y)` goes to
    /// `(a·x + b·y, c·x + d·y)`, onto a canvas that holds all of it.
    ///
    /// Scaling, shear, mirroring and rotation, alone or combined, resampled
    /// once; see [`Affine`]. As for [`Image::extend`], a translucent
    /// background on an image without alpha adds an opaque alpha channel
    /// first. A singular or non-finite matrix is an error, surfaced at the
    /// terminal.
    #[must_use]
    pub fn affine(self, matrix: [f64; 4], options: AffineOptions) -> Self {
        let op = match Affine::new(matrix, options) {
            Ok(op) => op,
            Err(error) => return Self::failed(error),
        };
        if options.background()[3] < 255 {
            self.ensure_alpha(1.0).apply(Arc::new(op))
        } else {
            self.apply(Arc::new(op))
        }
    }

    /// Adjust brightness, saturation and hue.
    #[must_use]
    pub fn modulate(self, options: Modulate) -> Self {
        self.apply(Arc::new(options))
    }

    /// Convolve with `kernel`.
    #[must_use]
    pub fn convolve(self, kernel: Kernel) -> Self {
        self.apply(Arc::new(Convolve::new(kernel)))
    }

    /// Blur with a Gaussian of the given sigma, up to
    /// [`GaussianBlur::MAX_SIGMA`] (as sharp). Separable, so the cost grows
    /// with sigma, not with its square.
    #[must_use]
    pub fn blur(self, sigma: f32) -> Self {
        match GaussianBlur::new(sigma) {
            Ok(blur) => self.apply(Arc::new(blur)),
            Err(error) => Self::failed(error),
        }
    }

    /// Sharpen by `amount`, a 3x3 unsharp-style kernel.
    #[must_use]
    pub fn sharpen(self, amount: f32) -> Self {
        match Kernel::sharpen(amount) {
            Ok(kernel) => self.convolve(kernel),
            Err(error) => Self::failed(error),
        }
    }

    /// Extract one channel as a greyscale image.
    #[must_use]
    pub fn extract_channel(self, index: usize) -> Self {
        self.apply(Arc::new(ExtractChannel::new(index)))
    }

    /// Extract a channel by name (sharp's `extractChannel('red')` and so on).
    ///
    /// Alpha is the last channel of an image that has one. A greyscale image
    /// has no green or blue, and asking for them is an error, surfaced at the
    /// terminal like any other.
    #[must_use]
    pub fn extract_channel_named(self, channel: Channel) -> Self {
        let layout = match self.descriptor() {
            Ok(descriptor) => descriptor.pixel.layout(),
            Err(error) => return Self::failed(error),
        };
        let index = match (channel, layout) {
            (Channel::Red, _) => Some(0),
            (Channel::Green, ChannelLayout::Rgb | ChannelLayout::Rgba) => Some(1),
            (Channel::Blue, ChannelLayout::Rgb | ChannelLayout::Rgba) => Some(2),
            (Channel::Alpha, ChannelLayout::GrayAlpha) => Some(1),
            (Channel::Alpha, ChannelLayout::Rgba) => Some(3),
            _ => None,
        };
        match index {
            Some(index) => self.extract_channel(index),
            None => Self::failed(PixelsError::invalid_argument(
                "channel",
                format!("a {layout:?} image has no {channel:?} channel"),
            )),
        }
    }

    /// Invert colours, and alpha too when `alpha` is set (sharp's `negate`,
    /// whose default is to invert alpha).
    #[must_use]
    pub fn negate(self, alpha: bool) -> Self {
        self.apply(Arc::new(Negate::new(alpha)))
    }

    /// Gamma: each colour channel becomes `value^(1 / exponent)` (libvips'
    /// definition); above 1 brightens.
    ///
    /// sharp's `gamma(g, gOut)` is `gamma(1.0 / g)` before a resize and
    /// `gamma(gOut)` after it.
    #[must_use]
    pub fn gamma(self, exponent: f32) -> Self {
        match Gamma::new(exponent) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// `value * a + b` on every colour channel (sharp's `linear`), with `b`
    /// in 8-bit units at any depth. Alpha is untouched.
    #[must_use]
    pub fn linear(self, a: f32, b: f32) -> Self {
        self.linear_per_channel([a; 3], [b; 3])
    }

    /// [`Image::linear`] with a separate `a` and `b` for red, green and blue.
    #[must_use]
    pub fn linear_per_channel(self, a: [f32; 3], b: [f32; 3]) -> Self {
        match Linear::per_channel(a, b) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// Two levels (sharp's `threshold`): at or above `level` (8-bit units;
    /// sharp's default is 128) becomes full, below becomes zero. With
    /// `greyscale`, sharp's default, luma is thresholded into every colour
    /// channel; without, each channel on its own.
    #[must_use]
    pub fn threshold(self, level: u8, greyscale: bool) -> Self {
        self.apply(Arc::new(Threshold::new(level, greyscale)))
    }

    /// Tint towards a colour, keeping each pixel's luma (sharp's `tint`).
    /// A greyscale image becomes colour.
    #[must_use]
    pub fn tint(self, red: u8, green: u8, blue: u8) -> Self {
        self.apply(Arc::new(Tint::new(red, green, blue)))
    }

    /// Greyscale by BT.601 luma (sharp's `greyscale`). As in sharp, the
    /// channel count is kept: RGB becomes three equal channels, and alpha is
    /// untouched. Use [`Image::to_pixel_format`] for a one-channel image.
    #[must_use]
    pub fn greyscale(self) -> Self {
        self.apply(Arc::new(Greyscale))
    }

    /// Mix red, green and blue through a 3x3 matrix (sharp's `recomb`):
    /// `out[i] = sum(matrix[i][j] * in[j])`. Alpha is untouched.
    #[must_use]
    pub fn recomb(self, matrix: [[f32; 3]; 3]) -> Self {
        match Recomb::rgb(matrix) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// [`Image::recomb`] with a 4x4 matrix that mixes alpha too; an image
    /// without alpha gains an opaque one first.
    #[must_use]
    pub fn recomb_rgba(self, matrix: [[f32; 4]; 4]) -> Self {
        match Recomb::rgba(matrix) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// Add an alpha channel at `level`, 0 transparent to 1 opaque, if there
    /// is none (sharp's `ensureAlpha`, default 1). An image with alpha is
    /// unchanged.
    #[must_use]
    pub fn ensure_alpha(self, level: f32) -> Self {
        match EnsureAlpha::new(level) {
            Ok(op) => self.apply(Arc::new(op)),
            Err(error) => Self::failed(error),
        }
    }

    /// Drop the alpha channel without compositing (sharp's `removeAlpha`).
    /// Use [`Image::flatten`] to composite onto a colour instead. An image
    /// without alpha is unchanged.
    #[must_use]
    pub fn remove_alpha(self) -> Self {
        let pixel = match self.descriptor() {
            Ok(descriptor) => descriptor.pixel,
            Err(error) => return Self::failed(error),
        };
        let opaque = match pixel {
            PixelFormat::GrayA8 => PixelFormat::Gray8,
            PixelFormat::Rgba8 => PixelFormat::Rgb8,
            PixelFormat::Rgba16 => PixelFormat::Rgb16,
            PixelFormat::RgbaF32 => PixelFormat::RgbF32,
            other => other,
        };
        self.to_pixel_format(opaque)
    }

    /// Composite this image against an opaque background, discarding alpha.
    #[must_use]
    pub fn flatten(self, red: u8, green: u8, blue: u8) -> Self {
        self.apply(Arc::new(Flatten::onto(red, green, blue)))
    }

    /// Grow the canvas by a margin on each side (sharp's `extend`).
    ///
    /// As in sharp, a translucent background on an image without alpha adds
    /// an opaque alpha channel first, so the margin can be translucent.
    #[must_use]
    pub fn extend(self, options: Extend) -> Self {
        if options.method() == ExtendWith::Background && options.background()[3] < 255 {
            self.ensure_alpha(1.0).apply(Arc::new(options))
        } else {
            self.apply(Arc::new(options))
        }
    }

    /// Cut away a border of near-background pixels (sharp's `trim`).
    ///
    /// The background is the top-left pixel's colour unless `options` give
    /// one; see [`Trim`] for what counts as near. An image that is all
    /// background is left as it is, as sharp leaves it, and
    /// [`Image::trim_offset`] says where the cut was.
    ///
    /// This is the one chaining method that does work when it is called:
    /// the size of the result depends on its pixels, which are not known
    /// until the pipeline so far has run. It runs on [`Scheduler::global`],
    /// and the result is held in memory, so place `trim` after any resize
    /// that makes the image smaller. Errors are still deferred to the
    /// terminal, like every other chaining method's.
    #[must_use]
    pub fn trim(self, options: Trim) -> Self {
        self.trimmed(options).unwrap_or_else(Self::failed)
    }

    /// [`Image::trim`], with its error surfaced.
    fn trimmed(self, options: Trim) -> Result<Self> {
        if let Some(frames) = self.frames.clone() {
            return self.trimmed_frames(&frames, options);
        }
        let format = self.metadata()?.format;
        // Rewritten as a terminal would, so a resize before the trim still
        // decodes a JPEG at a reduced size.
        let (graph, _) = otf_pixels_core::shrink_on_load(self.graph()?)?;
        let descriptor = graph.descriptor();
        let pixels = render(&graph, &self.cancel)?;

        let (pixels, cut) = match options.find(&pixels.as_tile()?)? {
            Some(kept) if kept != descriptor.region() => {
                let mut part = TileBuf::zeroed(kept, descriptor.pixel)?;
                otf_pixels_core::copy_region(&pixels.as_tile()?, &mut part.as_tile_mut()?, kept)?;
                let size = Region::from_size(kept.width, kept.height);
                (
                    TileBuf::from_vec(size, descriptor.pixel, part.into_bytes())?,
                    kept,
                )
            }
            _ => (pixels, descriptor.region()),
        };
        let trimmed = descriptor.resized(cut.width, cut.height)?;
        let buffer = BufferSource::new(trimmed, Arc::new(pixels))?;
        Ok(Self {
            inner: Ok(otf_pixels_core::Image::from_producer(
                Arc::new(buffer),
                format,
            )),
            icc: self.icc,
            encoding: self.encoding,
            animation: self.animation,
            pages: self.pages,
            trim_offset: Some((cut.x, cut.y)),
            exif: self.exif,
            xmp: self.xmp,
            density: self.density,
            source: self.source,
            frames: None,
            cancel: self.cancel,
        })
    }

    /// [`Image::trim`] of an animation: the box that holds every frame's
    /// content, cut from each frame. A frame that is all background adds
    /// nothing; an animation that is all background is left as it is.
    fn trimmed_frames(self, frames: &Frames, options: Trim) -> Result<Self> {
        let template = self.graph()?.clone();
        let descriptor = template.descriptor();
        let mut union: Option<(u32, u32, u32, u32)> = None;
        frames.replay(&template, &self.cancel, |_, graph| {
            let pixels = render(graph, &self.cancel)?;
            if let Some(kept) = options.find(&pixels.as_tile()?)? {
                let (right, bottom) = (kept.x + kept.width, kept.y + kept.height);
                union = Some(
                    union.map_or((kept.x, kept.y, right, bottom), |(l, t, r, b)| {
                        (l.min(kept.x), t.min(kept.y), r.max(right), b.max(bottom))
                    }),
                );
            }
            Ok(())
        })?;
        let Some((left, top, right, bottom)) = union else {
            return Ok(Self {
                trim_offset: Some((0, 0)),
                ..self
            });
        };
        let cut = Region::new(left, top, right - left, bottom - top);
        if cut == descriptor.region() {
            return Ok(Self {
                trim_offset: Some((0, 0)),
                ..self
            });
        }
        let mut cropped = self.crop(cut.x, cut.y, cut.width, cut.height);
        cropped.trim_offset = Some((cut.x, cut.y));
        Ok(cropped)
    }

    /// Stop this pipeline when `cancel` is cancelled or its deadline passes
    /// (ADR-0021): every run it makes — the output, and [`Image::trim`],
    /// [`Image::stats`] and [`Image::into_strip`] on the way — fails with
    /// [`ErrorCode::Cancelled`] at its next check, which is never more than a
    /// tile's, a row's or a codec block's work away.
    ///
    /// Attach it once, to the image a request starts from: what is chained
    /// on carries it, overlays composited later included.
    #[must_use]
    pub fn with_cancel(self, cancel: &Cancel) -> Self {
        if let Ok(graph) = &self.inner {
            let mut seen = std::collections::HashSet::new();
            let mut stack = vec![Arc::clone(graph.node())];
            while let Some(node) = stack.pop() {
                if !seen.insert(node.id()) {
                    continue;
                }
                if let Some(producer) = node.producer() {
                    producer.set_cancel(cancel);
                }
                stack.extend(node.inputs().iter().cloned());
            }
        }
        Self {
            cancel: cancel.clone(),
            ..self
        }
    }

    /// Whether this pipeline processes an animation frame by frame: opened
    /// with [`OpenOptions::animated`], with more than one frame selected,
    /// and not yet turned into a still.
    #[must_use]
    pub fn is_animated(&self) -> bool {
        self.frames.is_some()
    }

    /// How many frames this pipeline produces: 1 for a still.
    #[must_use]
    pub fn frame_count(&self) -> u32 {
        self.frames.as_ref().map_or(1, |f| f.count())
    }

    /// Play an animated pipeline's output `loop_count` times, 0 for
    /// forever, instead of as the source did (sharp's `loop`).
    ///
    /// A still has no animation to loop: that is
    /// [`PixelsError::InvalidArgument`], surfaced at the terminal.
    #[must_use]
    pub fn with_loop_count(self, loop_count: u32) -> Self {
        self.retimed("loop_count", |frames| {
            frames.loop_count = loop_count;
            Ok(())
        })
    }

    /// Show every frame of an animated pipeline's output for `ms`
    /// milliseconds (sharp's `delay` as one number). A still is
    /// [`PixelsError::InvalidArgument`].
    #[must_use]
    pub fn with_frame_duration(self, ms: u32) -> Self {
        self.retimed("duration", |frames| {
            frames.durations.fill(ms);
            Ok(())
        })
    }

    /// Show each frame of an animated pipeline's output for its own number
    /// of milliseconds, one per frame in order (sharp's `delay` as an
    /// array). A list whose length is not [`Image::frame_count`], or a still,
    /// is [`PixelsError::InvalidArgument`].
    #[must_use]
    pub fn with_frame_durations(self, ms: Vec<u32>) -> Self {
        self.retimed("durations", move |frames| {
            if ms.len() != frames.durations.len() {
                return Err(PixelsError::invalid_argument(
                    "durations",
                    format!(
                        "{} durations were given for {} frames",
                        ms.len(),
                        frames.durations.len()
                    ),
                ));
            }
            frames.durations = ms;
            Ok(())
        })
    }

    /// This image with its frames' timing changed by `change`.
    fn retimed(self, what: &'static str, change: impl FnOnce(&mut Frames) -> Result<()>) -> Self {
        if self.inner.is_err() {
            return self;
        }
        let Some(frames) = self.frames.as_deref() else {
            return Self::failed(PixelsError::invalid_argument(
                what,
                "a still has no frames to time; open it with `animated`",
            ));
        };
        let mut frames = frames.clone();
        match change(&mut frames) {
            Ok(()) => Self {
                frames: Some(Arc::new(frames)),
                ..self
            },
            Err(error) => Self::failed(error),
        }
    }

    /// The loop count and per-frame durations an animated pipeline writes:
    /// the source's, or what [`Image::with_loop_count`] and
    /// [`Image::with_frame_durations`] made them. `None` for a still.
    #[must_use]
    pub fn output_timing(&self) -> Option<(u32, &[u32])> {
        self.frames
            .as_deref()
            .map(|f| (f.loop_count, f.durations.as_slice()))
    }

    /// The first frame of an animated pipeline, as a still; a still as it
    /// is. Shorthand for [`Image::frame`]`(0)`.
    #[must_use]
    pub fn first_frame(self) -> Self {
        self.frame(0)
    }

    /// Frame `index` of an animated pipeline (counted from the first frame
    /// selected), with every op so far applied, as a still: what a format
    /// that holds one image can be given. A still has only frame 0.
    ///
    /// The ops chained after this see one image, so they run once.
    #[must_use]
    pub fn frame(self, index: u32) -> Self {
        self.framed(index).unwrap_or_else(Self::failed)
    }

    fn framed(self, index: u32) -> Result<Self> {
        let Some(frames) = self.frames.clone() else {
            if index == 0 {
                return Ok(self);
            }
            self.graph()?;
            return Err(PixelsError::invalid_argument(
                "index",
                format!("frame {index} of a still was asked for; it has only frame 0"),
            ));
        };
        if index >= frames.count() {
            return Err(PixelsError::invalid_argument(
                "index",
                format!(
                    "frame {index} was asked for, but {} are selected",
                    frames.count()
                ),
            ));
        }
        let source = otf_pixels_core::DecodedSource::new(frames.decoder_at(index, &self.cancel)?);
        source.set_cancel(&self.cancel);
        let graph = otf_pixels_core::rebind_source(self.graph()?, frames.source, Arc::new(source))?;
        Ok(Self {
            inner: Ok(graph),
            frames: None,
            ..self
        })
    }

    /// Every frame of an animated pipeline, with every op so far applied,
    /// stacked top to bottom into one still: the first frame's rows, then
    /// the second's, and so on — a sprite sheet, and what sharp hands a
    /// format that holds one image. A still is returned as it is.
    ///
    /// The ops chained after this see the strip, so a resize scales the
    /// whole sheet. Like [`Image::trim`], building it runs the frames before
    /// it, and the strip is held in memory.
    #[must_use]
    pub fn into_strip(self) -> Self {
        self.stripped().unwrap_or_else(Self::failed)
    }

    fn stripped(self) -> Result<Self> {
        let Some(frames) = self.frames.clone() else {
            return Ok(self);
        };
        let template = self.graph()?.clone();
        let frame = template.descriptor();
        let height = frame
            .height
            .checked_mul(frames.count())
            .ok_or_else(|| PixelsError::invalid_argument("frames", "the strip is too tall"))?;
        let descriptor = frame.resized(frame.width, height)?;
        let strip = StripSource {
            descriptor,
            frames,
            template,
            pixels: std::sync::OnceLock::new(),
            cancel: std::sync::Mutex::new(self.cancel.clone()),
        };
        let format = self.metadata()?.format;
        Ok(Self {
            inner: Ok(otf_pixels_core::Image::from_producer(
                Arc::new(strip),
                format,
            )),
            frames: None,
            ..self
        })
    }

    /// Where the last [`Image::trim`] cut: the left and top of the kept box
    /// in the image it trimmed, or `None` if this pipeline was not trimmed.
    /// sharp reports these negated, as `trimOffsetLeft` and `trimOffsetTop`.
    #[must_use]
    pub const fn trim_offset(&self) -> Option<(u32, u32)> {
        self.trim_offset
    }

    /// Draw `overlay` over this image at `(x, y)`.
    ///
    /// This is the join point for two branches of a graph: both pipelines stay
    /// lazy, and neither is evaluated until a terminal pulls on the result.
    #[must_use]
    pub fn composite(self, overlay: Self, x: i64, y: i64) -> Self {
        self.composite_with(overlay, x, y, Blend::Over)
    }

    /// Draw `overlay` over this image with an explicit blend mode.
    #[must_use]
    pub fn composite_with(self, overlay: Self, x: i64, y: i64, blend: Blend) -> Self {
        self.composite_by(overlay, Composite::at(x, y, blend))
    }

    /// Draw each of `overlays` in turn, the first lowest (sharp's
    /// `composite([...])`). Each has its own placement and blend; see
    /// [`Overlay`]. With none, the image is unchanged.
    ///
    /// The overlays may differ from this image in format: an RGBA watermark
    /// over an RGB photo stays RGB under [`Blend::Over`], a grey image under
    /// a colour overlay becomes colour, and a blend that can make the image
    /// translucent ([`Blend::Clear`], [`Blend::DestOut`], ...) adds alpha.
    #[must_use]
    pub fn composite_overlays(self, overlays: impl IntoIterator<Item = Overlay>) -> Self {
        overlays.into_iter().fold(self, |image, overlay| {
            let op = Composite::new(overlay.placement(), overlay.blend);
            image.composite_by(overlay.image, op)
        })
    }

    /// Join `overlay` onto this image through `op`.
    fn composite_by(self, overlay: Self, op: Composite) -> Self {
        // The base's profile describes the result; the overlay's pixels are
        // composited as they are.
        let encoding = self.encoding;
        let (icc, animation, pages, trim_offset, exif) = (
            self.icc,
            self.animation,
            self.pages,
            self.trim_offset,
            self.exif,
        );
        let (xmp, density, source, frames) = (self.xmp, self.density, self.source, self.frames);
        // The base's flag stops the overlay's sources too.
        let cancel = self.cancel;
        let overlay = if cancel.is_never() {
            overlay
        } else {
            overlay.with_cancel(&cancel)
        };
        if overlay.frames.is_some() {
            return Self::failed(PixelsError::unsupported(
                "an animated overlay is not composited frame by frame; \
                 pass `overlay.first_frame()` (or `frame(i)`) for a still one",
            ));
        }
        let (base, over) = match (self.inner, overlay.inner) {
            (Ok(base), Ok(over)) => (base, over),
            // The first error wins, matching how a single chain behaves.
            (Err(error), _) | (Ok(_), Err(error)) => return Self::failed_shared(error),
        };
        let op: Arc<dyn Op> = Arc::new(op);
        Self {
            inner: otf_pixels_core::Image::combine(&[base, over], op).map_err(Arc::new),
            icc,
            encoding,
            animation,
            pages,
            trim_offset,
            exif,
            xmp,
            density,
            source,
            frames,
            cancel,
        }
    }

    /// A pipeline carrying an error, surfaced at the terminal.
    fn failed(error: PixelsError) -> Self {
        Self::failed_shared(Arc::new(error))
    }

    /// [`Image::failed`] with an error already shared.
    const fn failed_shared(error: Arc<PixelsError>) -> Self {
        Self {
            inner: Err(error),
            icc: None,
            encoding: None,
            animation: None,
            pages: 1,
            trim_offset: None,
            exif: None,
            xmp: None,
            density: None,
            source: None,
            frames: None,
            cancel: Cancel::never(),
        }
    }

    /// The source file's animation, if it has more than one frame.
    ///
    /// This describes what the file holds — frame count, loop count and
    /// per-frame durations — whatever the pipeline does with it: opened
    /// plainly, the pipeline processes the first frame; with
    /// [`OpenOptions::animated`], [`Image::frame_count`] says how many it
    /// processes.
    #[must_use]
    pub fn animation(&self) -> Option<&Animation> {
        self.animation.as_deref()
    }

    /// How many pages the source document holds, at least 1.
    ///
    /// More than one only for a multi-page TIFF. The pipeline processes the
    /// page it was opened on, the first unless [`OpenOptions::page`] chose
    /// another, so this says what else the file holds. Counting reads no
    /// pixels.
    #[must_use]
    pub const fn pages(&self) -> u32 {
        self.pages
    }

    /// The ICC profile this image's pixels are in, if it is not sRGB.
    ///
    /// A file's embedded profile, unless the pixels were converted to sRGB
    /// on open (see [`OpenOptions`]). It is written into the output where
    /// the format has a place for one, so colours survive the round trip.
    #[must_use]
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc.as_deref()
    }

    /// Convert the pixels from their ICC profile's colour space to sRGB, and
    /// drop the profile.
    ///
    /// [`Image::open`] already does this unless told not to
    /// ([`OpenOptions::to_srgb`]). Matrix/TRC RGB and grey profiles convert
    /// relative colorimetric, and ones with a perceptual lookup table
    /// (`A2B0`) through that, as lcms2 does, with out-of-gamut colours
    /// clipped; a profile that is sRGB in all but name is just dropped. Any
    /// other profile (damaged, with a table over 4 194 304 values, or one
    /// that does not match the pixels) is kept, unconverted, so the output
    /// still carries it.
    ///
    /// CMYK pixels, which only a raw image or a decoder of your own can
    /// still have here, always convert, as in [`ToSrgb::for_cmyk`]: by formula
    /// if there is no profile, or a damaged one, which is kept.
    ///
    /// [`ToSrgb::for_cmyk`]: otf_pixels_ops::ToSrgb::for_cmyk
    #[must_use]
    pub fn to_srgb(self) -> Self {
        if self
            .descriptor()
            .is_ok_and(|d| d.pixel.layout() == ChannelLayout::Cmyk)
        {
            return match ToSrgb::for_cmyk(self.icc.as_deref()) {
                Ok((op, _, None)) => self.apply(Arc::new(op)).with_icc_profile(None),
                Ok((op, _, Some(_))) => self.apply(Arc::new(op)),
                Err(error) => Self::failed(error),
            };
        }
        let Some(profile) = self.icc.clone() else {
            return self.encoding_to_srgb();
        };
        let Ok(descriptor) = self.descriptor() else {
            return self;
        };
        match ToSrgb::from_profile(&profile) {
            Conversion::Convert(op) if op.applies_to(descriptor.pixel) => {
                self.apply(Arc::new(op)).with_icc_profile(None)
            }
            Conversion::AlreadySrgb => self.with_icc_profile(None),
            _ => self,
        }
    }

    /// [`Image::to_srgb`] for pixels in a colour encoding stated without a
    /// profile.
    fn encoding_to_srgb(mut self) -> Self {
        let Some(encoding) = self.encoding else {
            return self;
        };
        let Ok(descriptor) = self.descriptor() else {
            return self;
        };
        let grey = matches!(
            descriptor.pixel.layout(),
            ChannelLayout::Gray | ChannelLayout::GrayAlpha
        );
        match ToSrgb::from_encoding(&encoding, grey) {
            Conversion::Convert(op) => {
                self.encoding = None;
                self.apply(Arc::new(op))
            }
            Conversion::AlreadySrgb => {
                self.encoding = None;
                self
            }
            _ => self,
        }
    }

    /// Convert to `pixel`: depth (8-bit, 16-bit, float) and layout (grey,
    /// grey with alpha, RGB, RGBA). Grey widens to RGB by repetition and RGB
    /// narrows to grey by BT.601 luma; alpha is added opaque or dropped
    /// (use [`Image::flatten`] to composite against a colour instead).
    ///
    /// Outputs need not ask for this: [`Image::output`] narrows to what the
    /// format holds by itself.
    #[must_use]
    pub fn to_pixel_format(self, pixel: PixelFormat) -> Self {
        match self.descriptor() {
            Ok(descriptor) if descriptor.pixel == pixel => self,
            _ => self.apply(Arc::new(ConvertFormat::to(pixel))),
        }
    }

    /// This image in a pixel format `format`'s encoder accepts: 8 bits for
    /// JPEG, WebP, AVIF and GIF, and integers for PNG, TIFF and JPEG XL. A 16-bit PNG
    /// written as WebP is thereby narrowed rather than refused.
    fn encodable_as(self, format: Format) -> Self {
        let Ok(descriptor) = self.descriptor() else {
            return self;
        };
        let pixel = descriptor.pixel;
        let kind = match (format, pixel.sample_kind()) {
            (
                Format::Jpeg | Format::WebP | Format::Avif | Format::Gif,
                SampleKind::U16 | SampleKind::F32,
            ) => SampleKind::U8,
            (Format::Png | Format::Tiff | Format::Jxl, SampleKind::F32) => SampleKind::U16,
            _ => return self,
        };
        match PixelFormat::from_parts(pixel.layout(), kind) {
            Some(target) => self.to_pixel_format(target),
            None => self,
        }
    }

    /// The source's EXIF block, TIFF-structured, if it had one.
    ///
    /// Outputs drop it unless [`EncodeOptions::keep_exif`] is set. When
    /// [`OpenOptions::auto_orient`] turned the pixels upright, its
    /// Orientation tag already says so.
    #[must_use]
    pub fn exif(&self) -> Option<&[u8]> {
        self.exif.as_deref()
    }

    /// Replace the EXIF block an output with [`EncodeOptions::keep_exif`]
    /// writes, or with `None` remove it (sharp's `withExif`, given whole).
    /// `exif` is TIFF-structured, from its `II` or `MM` byte-order mark.
    #[must_use]
    pub fn with_exif(mut self, exif: Option<Vec<u8>>) -> Self {
        self.exif = exif.map(Arc::from);
        self
    }

    /// The source's XMP packet, if it had one.
    ///
    /// Outputs drop it unless [`EncodeOptions::keep_xmp`] is set, as for
    /// EXIF.
    #[must_use]
    pub fn xmp(&self) -> Option<&[u8]> {
        self.xmp.as_deref()
    }

    /// Replace the XMP packet an output with [`EncodeOptions::keep_xmp`]
    /// writes, or with `None` remove it (sharp's `withXmp`).
    #[must_use]
    pub fn with_xmp(mut self, xmp: Option<Vec<u8>>) -> Self {
        self.xmp = xmp.map(Arc::from);
        self
    }

    /// The resolution outputs will write, if one was set with
    /// [`Image::with_density`].
    #[must_use]
    pub const fn density(&self) -> Option<Density> {
        self.density
    }

    /// Write `density` as the output's resolution (sharp's
    /// `withMetadata({ density })`): JPEG's JFIF header, PNG's `pHYs`, TIFF's
    /// resolution tags. Without it an output writes the source's density only
    /// when it keeps the metadata ([`EncodeOptions::with_keep_metadata`]).
    #[must_use]
    pub const fn with_density(mut self, density: Option<Density>) -> Self {
        self.density = density;
        self
    }

    /// What the source file says about itself (sharp's `metadata()`): its
    /// format and stored size, depth, alpha, orientation, density, pages and
    /// animation, palette, interlace and subsampling, background, comments,
    /// and its EXIF, ICC and XMP. Read from the headers; decodes nothing.
    /// `None` for an image that did not come from a file.
    #[must_use]
    pub fn source_metadata(&self) -> Option<&SourceMetadata> {
        self.source.as_deref()
    }

    /// Pixel statistics of this pipeline's result (sharp's `stats()`): per
    /// channel extremes, sums, mean and deviation, whether it is opaque, its
    /// entropy and sharpness, and its dominant colour. A terminal: it runs
    /// the pipeline. For an animation, the statistics cover every frame, as
    /// of [`Image::into_strip`].
    ///
    /// # Errors
    ///
    /// As [`Output::bytes`].
    pub fn stats(&self) -> Result<Stats> {
        if self.frames.is_some() {
            // Every frame, as sharp's statistics cover its stacked frames:
            // positions are in the strip.
            return self.clone().into_strip().stats();
        }
        let descriptor = self.descriptor()?;
        let pixels = self
            .clone()
            .output(Format::Raw, EncodeOptions::default())
            .bytes()?;
        Ok(Stats::of(&descriptor, &pixels))
    }

    /// This pipeline's result as 8-bit pixels with alpha premultiplied in
    /// linear light, in `order`: each colour byte is the sRGB encoding of
    /// (linear colour × alpha), the form otf-2d-engine's `Rgba8Premul` and
    /// `Bgra8Premul` images take. Lend [`PremultipliedPixels`]' fields to
    /// the renderer; there is no further copy. A terminal: it runs the
    /// pipeline as sRGB RGBA8, first frame of an animation.
    ///
    /// Not the usual "sRGB byte × alpha": translucent pixels differ (white
    /// at 50% is 188 here, 128 there).
    ///
    /// # Errors
    ///
    /// As [`Output::bytes`].
    pub fn to_linear_premultiplied(&self, order: ChannelOrder) -> Result<PremultipliedPixels> {
        let image = self
            .clone()
            .first_frame()
            .to_srgb()
            .to_pixel_format(PixelFormat::Rgba8);
        let descriptor = image.descriptor()?;
        let pixels = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()?;
        Ok(premultiply::premultiply(
            descriptor.width,
            descriptor.height,
            pixels,
            order,
        ))
    }

    /// An image from 8-bit pixels with alpha premultiplied in linear light
    /// (as a renderer such as otf-2d-engine writes them), rows `stride`
    /// bytes apart: the reverse of [`Image::to_linear_premultiplied`],
    /// giving straight-alpha sRGB RGBA8 that encodes like any other image.
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] if `stride` is shorter than a row
    /// or `pixels` too short for `height` rows.
    pub fn from_linear_premultiplied(
        width: u32,
        height: u32,
        stride: usize,
        order: ChannelOrder,
        pixels: &[u8],
    ) -> Result<Self> {
        let descriptor = ImageDescriptor::new(width, height, PixelFormat::Rgba8)?;
        let straight = premultiply::unpremultiply(
            width,
            height,
            stride,
            order,
            premultiply::Space::Linear,
            pixels,
        )?;
        Self::from_raw(descriptor, straight)
    }

    /// An image from 8-bit pixels with alpha premultiplied in encoded sRGB,
    /// the usual "sRGB byte × alpha", rows `stride` bytes apart: what
    /// Canvas 2D, most windowing systems and an sRGB scene of otf-2d-engine
    /// give, so that a rendered frame goes in as it is.
    ///
    /// The image is straight-alpha sRGB RGBA8, like any other. Opaque pixels
    /// are exact; a translucent colour is as near as its premultiplied byte
    /// holds it; a fully transparent pixel is transparent black.
    ///
    /// For pixels multiplied in linear light, use
    /// [`Image::from_linear_premultiplied`]; for straight ones,
    /// [`Image::from_raw`].
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] if `stride` is shorter than a row
    /// or `pixels` too short for `height` rows.
    pub fn from_srgb_premultiplied(
        width: u32,
        height: u32,
        stride: usize,
        order: ChannelOrder,
        pixels: &[u8],
    ) -> Result<Self> {
        let descriptor = ImageDescriptor::new(width, height, PixelFormat::Rgba8)?;
        let straight = premultiply::unpremultiply(
            width,
            height,
            stride,
            order,
            premultiply::Space::Srgb,
            pixels,
        )?;
        Self::from_raw(descriptor, straight)
    }

    /// Compare this pipeline's result with `other`'s, pixel by pixel, for
    /// visual regression tests: pixelmatch's algorithm and defaults (OKLab
    /// distance, anti-aliasing detected and not counted). Both run as RGBA8
    /// sRGB, first frame of an animation, and must be the same size.
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] if the sizes differ, the threshold
    /// or alpha is outside 0 to 1, or the ignore mask's length is not the
    /// pixel count; otherwise as [`Output::bytes`].
    pub fn diff(&self, other: &Self, options: &DiffOptions) -> Result<ImageDiff> {
        if !(0.0..=1.0).contains(&options.threshold) {
            return Err(PixelsError::invalid_argument(
                "threshold",
                format!("{} is outside 0..=1", options.threshold),
            ));
        }
        if !(0.0..=1.0).contains(&options.alpha) {
            return Err(PixelsError::invalid_argument(
                "alpha",
                format!("{} is outside 0..=1", options.alpha),
            ));
        }
        let rgba = |image: &Self| -> Result<(ImageDescriptor, Vec<u8>)> {
            let image = image
                .clone()
                .first_frame()
                .to_srgb()
                .to_pixel_format(PixelFormat::Rgba8);
            let descriptor = image.descriptor()?;
            let pixels = image
                .output(Format::Raw, EncodeOptions::default())
                .bytes()?;
            Ok((descriptor, pixels))
        };
        let (first, one) = rgba(self)?;
        let (second, two) = rgba(other)?;
        if (first.width, first.height) != (second.width, second.height) {
            return Err(PixelsError::invalid_argument(
                "other",
                format!(
                    "{}x{} does not match {}x{}",
                    second.width, second.height, first.width, first.height
                ),
            ));
        }
        let (width, height) = (first.width as usize, first.height as usize);
        if let Some(mask) = &options.ignore_mask
            && mask.len() != width * height
        {
            return Err(PixelsError::invalid_argument(
                "ignore_mask",
                format!("{} bytes for {} pixels", mask.len(), width * height),
            ));
        }
        let mut output = vec![0; one.len()];
        let counts = diff::compare(&one, &two, &mut output, width, height, options);
        Ok(ImageDiff {
            mismatched: counts.mismatched,
            total: (width * height) as u64,
            window_max: counts.window_max,
            image: Self::from_raw(
                ImageDescriptor::new(first.width, first.height, PixelFormat::Rgba8)?,
                output,
            )?,
        })
    }

    /// A 64-bit perceptual hash of this pipeline's result, for finding
    /// duplicate and near-duplicate images: compare two with
    /// [`ImageHash::distance`] (0 same, under about 10 near-duplicates,
    /// around 32 unrelated). `algorithm` picks aHash, dHash or pHash as
    /// Python's `imagehash` defines them, in its bit order and hex form. A
    /// terminal: it runs the pipeline, first frame of an animation.
    ///
    /// # Errors
    ///
    /// As [`Output::bytes`].
    pub fn image_hash(&self, algorithm: HashAlgorithm) -> Result<ImageHash> {
        let (width, height) = algorithm.size();
        let grey = self
            .clone()
            .first_frame()
            .to_srgb()
            .to_pixel_format(PixelFormat::Gray8)
            .resize(width, height)
            .output(Format::Raw, EncodeOptions::default())
            .bytes()?;
        Ok(image_hash::hash(algorithm, &grey))
    }

    /// A [ThumbHash](https://evanw.github.io/thumbhash/) of this pipeline's
    /// result: about 25 bytes holding its colours, alpha and approximate
    /// aspect ratio, to show as a blurred placeholder while the real image
    /// loads. A terminal: it runs the pipeline, scaled to fit 100×100 first
    /// (the reference encoder's limit). An animation hashes its first frame.
    /// Matches the reference implementation's hash for the same pixels,
    /// except that a term which is zero in exact arithmetic may differ by
    /// one level where `cos` rounds its last bit differently.
    ///
    /// # Errors
    ///
    /// As [`Output::bytes`].
    pub fn thumbhash(&self) -> Result<Vec<u8>> {
        let mut image = self.clone().first_frame().to_srgb();
        let descriptor = image.descriptor()?;
        if descriptor.width > thumbhash::MAX_SIDE || descriptor.height > thumbhash::MAX_SIDE {
            image = image.thumbnail(thumbhash::MAX_SIDE, thumbhash::MAX_SIDE);
        }
        let image = image.to_pixel_format(PixelFormat::Rgba8);
        let descriptor = image.descriptor()?;
        let pixels = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()?;
        thumbhash::encode(descriptor.width, descriptor.height, &pixels)
    }

    /// The placeholder a [ThumbHash](Image::thumbhash) describes: an RGBA8
    /// image whose longer side is 32 pixels, in the hash's approximate
    /// aspect ratio. Resize it to the real image's size to display it.
    ///
    /// # Errors
    ///
    /// [`PixelsError::Malformed`] if `hash` is shorter than its header
    /// says, or its header is invalid.
    pub fn from_thumbhash(hash: &[u8]) -> Result<Self> {
        let (width, height, pixels) = thumbhash::decode(hash)?;
        Self::from_raw(
            ImageDescriptor::new(width, height, PixelFormat::Rgba8)?,
            pixels,
        )
    }

    /// The approximate aspect ratio (width over height) a
    /// [ThumbHash](Image::thumbhash) records, without decoding it: enough to
    /// reserve the placeholder's space in a layout.
    ///
    /// # Errors
    ///
    /// [`PixelsError::Malformed`] if `hash` is shorter than its header.
    pub fn thumbhash_aspect_ratio(hash: &[u8]) -> Result<f64> {
        thumbhash::aspect_ratio(hash)
    }

    /// The well-known colour space this pipeline's pixels are in: from the
    /// ICC profile they carry, else the encoding the source stated, else
    /// sRGB. Opening converts to sRGB by default
    /// ([`OpenOptions::to_srgb`]), so this is [`ColourSpace::Srgb`] unless
    /// that was turned off or the source could not be converted (an HDR
    /// curve, a damaged profile), when it names what the pixels hold, or
    /// [`ColourSpace::Other`]. [`SourceMetadata::colour_space`] gives the
    /// file's, before conversion.
    #[must_use]
    pub fn colour_space(&self) -> ColourSpace {
        if self
            .descriptor()
            .is_ok_and(|d| d.pixel.layout() == ChannelLayout::Cmyk)
        {
            return ColourSpace::Cmyk;
        }
        colour_space_of(self.icc.as_deref(), self.encoding.as_ref())
    }

    /// The colour encoding the pixels are in when stated without a profile
    /// and not yet converted (see [`Image::colour_space`]).
    #[must_use]
    pub const fn colour_encoding(&self) -> Option<&ColourEncoding> {
        self.encoding.as_ref()
    }

    /// Declare the ICC profile the pixels are in, or with `None` drop it and
    /// call them sRGB. Only the label changes, never a pixel.
    #[must_use]
    pub fn with_icc_profile(mut self, profile: Option<Vec<u8>>) -> Self {
        if profile.is_none() {
            self.encoding = None;
        }
        self.icc = profile.map(Arc::from);
        self
    }

    /// Chain an arbitrary op onto this pipeline.
    ///
    /// The escape hatch for ops defined outside this crate. Errors are
    /// deferred to the terminal, like every other chaining method.
    #[must_use]
    pub fn apply(self, op: Arc<dyn Op>) -> Self {
        Self {
            icc: self.icc,
            encoding: self.encoding,
            animation: self.animation,
            pages: self.pages,
            trim_offset: self.trim_offset,
            exif: self.exif,
            xmp: self.xmp,
            density: self.density,
            source: self.source,
            frames: self.frames,
            cancel: self.cancel,
            inner: match self.inner {
                Ok(image) => image.apply(op).map_err(Arc::new),
                // An earlier failure short-circuits: later ops never run.
                Err(error) => Err(error),
            },
        }
    }

    /// Choose the encoder and options for this pipeline's output.
    ///
    /// This is the single encode terminal, with format as data (ADR-0006):
    /// requesting a format that is not yet implemented is a catchable
    /// [`PixelsError::Unsupported`], not a compile error.
    #[must_use]
    pub fn output(self, format: Format, options: EncodeOptions) -> Output {
        Output {
            image: self,
            format,
            options,
            scheduler: None,
            shared: None,
        }
    }

    /// The underlying graph, or the first captured error.
    fn graph(&self) -> Result<&otf_pixels_core::Image> {
        match &self.inner {
            Ok(image) => Ok(image),
            // The error is shared, so it is rebuilt rather than moved out.
            Err(error) => Err(rebuild(error)),
        }
    }
}

/// Reconstruct an owned error from a shared one.
///
/// [`PixelsError`] is not [`Clone`] — [`std::io::Error`] is not — so a captured
/// error is rebuilt preserving its code and message. The [`ErrorCode`], which
/// is the part under semver (SPEC §Guarantees 4), is exact.
fn rebuild(error: &Arc<PixelsError>) -> PixelsError {
    let detail = error.to_string();
    match error.code() {
        ErrorCode::Io => PixelsError::io("running the pipeline", std::io::Error::other(detail)),
        ErrorCode::Malformed => PixelsError::malformed("pipeline", detail),
        ErrorCode::Unsupported => PixelsError::unsupported(detail),
        ErrorCode::InvalidArgument => PixelsError::invalid_argument("pipeline", detail),
        ErrorCode::Graph => PixelsError::graph(detail),
        ErrorCode::Cancelled => match **error {
            PixelsError::Cancelled { deadline } => PixelsError::cancelled(deadline),
            _ => PixelsError::cancelled(false),
        },
        ErrorCode::LimitExceeded => match **error {
            PixelsError::LimitExceeded {
                limit,
                requested,
                allowed,
            } => PixelsError::limit_exceeded(limit, requested, allowed),
            _ => PixelsError::graph(detail),
        },
        // A code added in a later version still round-trips as an error.
        _ => PixelsError::graph(detail),
    }
}

/// One image for [`Image::composite_overlays`], with sharp's per-image
/// options: `blend`, `gravity`, `left`/`top` and `tile`.
#[derive(Debug, Clone)]
pub struct Overlay {
    image: Image,
    blend: Blend,
    gravity: Position,
    offset: Option<(i64, i64)>,
    tile: bool,
}

impl Overlay {
    /// Draw `image` centred, with source-over: sharp's defaults.
    #[must_use]
    pub const fn new(image: Image) -> Self {
        Self {
            image,
            blend: Blend::Over,
            gravity: Position::Centre,
            offset: None,
            tile: false,
        }
    }

    /// Combine it with the image below by `blend`.
    #[must_use]
    pub const fn with_blend(mut self, blend: Blend) -> Self {
        self.blend = blend;
        self
    }

    /// Place it against an edge, a corner or the middle (sharp's `gravity`).
    /// An offset given with [`Overlay::at`] takes precedence, as in sharp.
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Position) -> Self {
        self.gravity = gravity;
        self
    }

    /// Place its top-left corner at `(x, y)` (sharp's `left` and `top`).
    /// Negative offsets and overhangs are clipped.
    #[must_use]
    pub const fn at(mut self, x: i64, y: i64) -> Self {
        self.offset = Some((x, y));
        self
    }

    /// Repeat it across the whole image (sharp's `tile`), aligned by the
    /// gravity, or starting from the offset if one is given.
    #[must_use]
    pub const fn tiled(mut self, tile: bool) -> Self {
        self.tile = tile;
        self
    }

    /// The op-level placement these options describe.
    const fn placement(&self) -> Placement {
        match (self.tile, self.offset) {
            (false, Some((x, y))) => Placement::At(x, y),
            (false, None) => Placement::Gravity(self.gravity),
            (true, Some((x, y))) => Placement::TiledFrom(x, y),
            (true, None) => Placement::Tiled(self.gravity),
        }
    }
}

/// A pipeline with its output format chosen, ready to be pulled.
///
/// Nothing has executed yet: the terminals on this type are what pull pixels
/// through the graph.
#[derive(Debug, Clone)]
pub struct Output {
    image: Image,
    format: Format,
    options: EncodeOptions,
    /// Options for a private pool for this run, if the caller asked for one.
    scheduler: Option<SchedulerOptions>,
    /// A scheduler shared with other pipelines, if the caller supplied one.
    shared: Option<Arc<Scheduler>>,
}

impl Output {
    /// Hand the encoder the metadata this output writes: the profile always;
    /// EXIF and XMP if the options keep them; the density set on the image,
    /// or the source's when the options keep all metadata.
    fn describe(&self, encoder: &mut dyn Encoder) -> Result<()> {
        let options = self.options;
        encoder.set_icc_profile(self.image.icc.as_deref())?;
        encoder.set_exif(self.image.exif.as_deref().filter(|_| options.keep_exif))?;
        encoder.set_xmp(self.image.xmp.as_deref().filter(|_| options.keep_xmp))?;
        let kept = (options.keep_exif && options.keep_xmp)
            .then(|| self.image.source.as_ref().and_then(|s| s.density))
            .flatten();
        encoder.set_density(self.image.density.or(kept))
    }

    /// The format this output will be encoded as.
    #[must_use]
    pub const fn format(&self) -> Format {
        self.format
    }

    /// The encoder options in effect.
    #[must_use]
    pub const fn options(&self) -> EncodeOptions {
        self.options
    }

    /// Run this pipeline on a private pool of `threads` worker threads.
    ///
    /// Zero means one per available core. One gives a fully deterministic
    /// serial run, which is what the differential tests against the
    /// reference evaluator use.
    ///
    /// This is for tests, benchmarks and one-off tools. The pool is spawned
    /// for this run and joined when it ends, so a host running many outputs
    /// at once should leave this unset and let them share
    /// [`Scheduler::global`] — or pass its own with
    /// [`Output::with_scheduler`].
    #[must_use]
    pub fn threads(mut self, threads: usize) -> Self {
        self.scheduler = Some(self.scheduler.unwrap_or_default().with_threads(threads));
        self
    }

    /// Run on `scheduler` instead of [`Scheduler::global`].
    ///
    /// For a host that wants image work on a pool it sized itself — say,
    /// four threads on a sixteen-core machine — build one [`Scheduler`] at
    /// startup and pass the same one to every output. Building one per
    /// request defeats the point: each brings its own threads. Many
    /// pipelines may run on one scheduler at once, from any threads.
    /// [`Output::threads`] and [`Output::scheduler_options`] are ignored when
    /// one is set: the scheduler was configured when it was built.
    #[must_use]
    pub fn with_scheduler(mut self, scheduler: Arc<Scheduler>) -> Self {
        self.shared = Some(scheduler);
        self
    }

    /// Run this pipeline on a private pool tuned by `options`.
    ///
    /// As with [`Output::threads`], the pool exists for this run only. To
    /// tune the pool every output shares, build a [`Scheduler`] with these
    /// options once and pass it to [`Output::with_scheduler`].
    #[must_use]
    pub const fn scheduler_options(mut self, options: SchedulerOptions) -> Self {
        self.scheduler = Some(options);
        self
    }

    /// Run the pipeline, streaming encoded bytes into `sink`.
    ///
    /// Rows are encoded and written in order as they are produced. A failure
    /// anywhere fails the whole call; partial output is never reported as
    /// success (ARCHITECTURE §Failure model), though bytes already handed to
    /// `sink` are of course already gone — a caller needing all-or-nothing
    /// should write to a buffer or a temporary and commit on success.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::Unsupported`] if the format has no encoder in
    /// this build, and otherwise any error from the pipeline or the sink.
    pub fn write(self, sink: impl Sink) -> Result<()> {
        self.write_with_stats(sink).map(|_| ())
    }

    /// Stream to `sink`, reporting what the run did.
    ///
    /// The same work as [`Output::write`], with [`RunStats`] returned instead
    /// of discarded. Use it to confirm a pipeline streamed rather than
    /// materialized, or that a JPEG thumbnail took the shrink-on-load path:
    /// `stats.reduction` is `None` when the source decoded at full size, which
    /// is the difference between a fast thumbnail and a slow one.
    ///
    /// # Errors
    ///
    /// As [`Output::write`].
    pub fn write_with_stats(self, sink: impl Sink) -> Result<RunStats> {
        let mut encoder = encoder_for(self.format, self.options)?;
        self.write_with_encoder(encoder.as_mut(), sink)
    }

    /// Stream to `sink` through `encoder` instead of the one the format
    /// names: the extension point for an encoder living outside this crate,
    /// as [`Image::from_decoder`] is for decoders. The format still decides
    /// the pixel format the pipeline is converted to.
    ///
    /// An animated pipeline ([`Image::is_animated`]) is written frame by
    /// frame when `encoder` [supports animation](Encoder::supports_animation).
    ///
    /// # Errors
    ///
    /// As [`Output::write`], and [`PixelsError::Unsupported`] for an
    /// animated pipeline and an encoder of one image.
    pub fn write_with_encoder(
        self,
        encoder: &mut dyn Encoder,
        mut sink: impl Sink,
    ) -> Result<RunStats> {
        if let Some(frames) = self.image.frames.clone() {
            return self.write_frames(&frames, encoder, &mut sink, false);
        }
        // Rewritten before an evaluator is chosen, so the scheduler and the
        // reference evaluator are handed the same graph and keep agreeing.
        let encodable = self.image.clone().encodable_as(self.format);
        let (image, reduction) = otf_pixels_core::shrink_on_load(encodable.graph()?)?;
        let descriptor = image.descriptor();
        let cancel = &self.image.cancel;
        encoder.set_cancel(cancel.clone());
        self.describe(encoder)?;
        encoder.write_header(&descriptor, &mut sink)?;

        // The scheduler delivers tiles; an encoder wants whole rows in order.
        // A run blocks its caller, so one started from inside a worker of the
        // global pool would hold a thread that pool needs: it gets a private
        // pool instead, as does a run whose caller asked for one.
        // A private pool is dropped, and its workers joined, when this ends.
        let scheduler = match (&self.shared, self.scheduler) {
            (Some(shared), _) => Arc::clone(shared),
            (None, Some(options)) => Arc::new(Scheduler::new(options)?),
            (None, None) => default_scheduler()?,
        };
        let mut rows = RowAssembler::new(descriptor);
        let mut stats = scheduler.run_cancellable(&image, cancel, |region, tile| {
            rows.accept(region, tile, &mut |row| encoder.write_row(row, &mut sink))
        })?;
        rows.finish(&mut |row| encoder.write_row(row, &mut sink))?;
        encoder.finish(&mut sink)?;
        stats.reduction = reduction;
        Ok(stats)
    }

    /// Run the pipeline through the **reference** evaluator instead of the
    /// tile scheduler, collecting encoded bytes.
    ///
    /// The reference evaluator is single-threaded and whole-image: it holds
    /// every intermediate in full, so it is slow and its memory scales with
    /// the image. It exists because it is *obviously* correct, which makes it
    /// the oracle the scheduler is verified against — the two must produce
    /// byte-identical output for every pipeline (ROADMAP M2).
    ///
    /// Use it to verify, to debug a suspected scheduler bug, or where an image
    /// is small and determinism matters more than throughput. Prefer
    /// [`Output::bytes`] otherwise.
    ///
    /// # Errors
    ///
    /// As [`Output::bytes`].
    pub fn bytes_via_reference(self) -> Result<Vec<u8>> {
        let mut encoder = encoder_for(self.format, self.options)?;
        self.bytes_via_reference_with(encoder.as_mut())
    }

    /// [`Output::bytes_via_reference`] through `encoder`, as
    /// [`Output::write_with_encoder`] is to [`Output::write`].
    ///
    /// # Errors
    ///
    /// As [`Output::write_with_encoder`].
    pub fn bytes_via_reference_with(self, encoder: &mut dyn Encoder) -> Result<Vec<u8>> {
        if let Some(frames) = self.image.frames.clone() {
            let mut sink = Vec::new();
            self.write_frames(&frames, encoder, &mut sink, true)?;
            return Ok(sink);
        }
        // The same rewrite the scheduled path applies. Without it the oracle
        // would evaluate a different graph and the two would disagree wherever
        // shrink-on-load fired — which would look like a scheduler bug.
        let encodable = self.image.clone().encodable_as(self.format);
        let (image, _) = otf_pixels_core::shrink_on_load(encodable.graph()?)?;
        let descriptor = image.descriptor();
        encoder.set_cancel(self.image.cancel.clone());
        self.describe(encoder)?;
        let mut sink = Vec::with_capacity(descriptor.byte_len().unwrap_or_default());
        encoder.write_header(&descriptor, &mut sink)?;
        otf_pixels_core::evaluate_rows_cancellable(&image, &self.image.cancel, |_, row| {
            encoder.write_row(row, &mut sink)
        })?;
        encoder.finish(&mut sink)?;
        Ok(sink)
    }

    /// Write every frame of an animated pipeline through `encoder`, on the
    /// scheduler or, with `reference`, the reference evaluator.
    fn write_frames(
        &self,
        frames: &Frames,
        encoder: &mut dyn Encoder,
        sink: &mut dyn Sink,
        reference: bool,
    ) -> Result<RunStats> {
        if !encoder.supports_animation() {
            return Err(PixelsError::unsupported(format!(
                "{} holds one image, and this pipeline has {} frames: call \
                 `first_frame()` or `frame(i)` for one of them, or `into_strip()` \
                 for all of them stacked; or write an animated format",
                self.format,
                frames.count()
            )));
        }
        let template = self
            .image
            .clone()
            .encodable_as(self.format)
            .graph()?
            .clone();
        let descriptor = template.descriptor();
        encoder.set_cancel(self.image.cancel.clone());
        encoder.set_animation(frames.loop_count)?;
        self.describe(encoder)?;
        encoder.write_header(&descriptor, sink)?;
        let scheduler = if reference {
            None
        } else {
            Some(match (&self.shared, self.scheduler) {
                (Some(shared), _) => Arc::clone(shared),
                (None, Some(options)) => Arc::new(Scheduler::new(options)?),
                (None, None) => default_scheduler()?,
            })
        };
        let mut total = RunStats::default();
        let cancel = &self.image.cancel;
        frames.replay(&template, cancel, |k, graph| {
            let duration = frames.durations.get(k).copied().unwrap_or(0);
            encoder.begin_frame(duration, sink)?;
            match &scheduler {
                Some(scheduler) => {
                    let mut rows = RowAssembler::new(descriptor);
                    let stats = scheduler.run_cancellable(graph, cancel, |region, tile| {
                        rows.accept(region, tile, &mut |row| encoder.write_row(row, sink))
                    })?;
                    // This frame's graph never runs again.
                    scheduler.forget(graph);
                    rows.finish(&mut |row| encoder.write_row(row, sink))?;
                    total.output_tiles += stats.output_tiles;
                    total.materialized_nodes += stats.materialized_nodes;
                    total.peak_bytes = total.peak_bytes.max(stats.peak_bytes);
                }
                None => {
                    otf_pixels_core::evaluate_rows_cancellable(graph, cancel, |_, row| {
                        encoder.write_row(row, sink)
                    })?;
                }
            }
            encoder.end_frame(sink)
        })?;
        encoder.finish(sink)?;
        Ok(total)
    }

    /// Run the pipeline, collecting encoded bytes into a [`Vec`].
    ///
    /// # Errors
    ///
    /// As [`Output::write`].
    pub fn bytes(self) -> Result<Vec<u8>> {
        // Sizing the buffer up front avoids repeated growth for raw output,
        // where the encoded length is exactly the packed pixel length.
        let hint = self
            .image
            .descriptor()
            .ok()
            .and_then(|d| d.byte_len())
            .unwrap_or_default();
        let mut buffer = Vec::with_capacity(hint);
        self.write(&mut buffer)?;
        Ok(buffer)
    }
}

/// Run `graph` on the default scheduler into one buffer.
fn render(graph: &otf_pixels_core::Image, cancel: &Cancel) -> Result<TileBuf> {
    let mut pixels = TileBuf::for_image(&graph.descriptor())?;
    let scheduler = default_scheduler()?;
    {
        let mut view = pixels.as_tile_mut()?;
        scheduler.run_cancellable(graph, cancel, |region, tile| {
            otf_pixels_core::copy_region(tile, &mut view, region)
        })?;
    }
    // Rendered whole, so nothing of it is asked for again.
    scheduler.forget(graph);
    Ok(pixels)
}

/// [`Image::into_strip`]'s source: every frame of a replay, stacked, built
/// the first time any of it is asked for.
#[derive(Debug)]
struct StripSource {
    descriptor: ImageDescriptor,
    frames: Arc<Frames>,
    template: otf_pixels_core::Image,
    /// The strip, or why it could not be built.
    pixels: std::sync::OnceLock<std::result::Result<Arc<TileBuf>, Arc<PixelsError>>>,
    /// What stops building it.
    cancel: std::sync::Mutex<Cancel>,
}

impl StripSource {
    fn build(&self) -> Result<TileBuf> {
        let mut strip = TileBuf::for_image(&self.descriptor)?;
        let height = self.template.descriptor().height;
        {
            let mut view = strip.as_tile_mut()?;
            let cancel = self.cancel.lock().map(|c| c.clone()).unwrap_or_default();
            self.frames.replay(&self.template, &cancel, |k, graph| {
                let frame = render(graph, &cancel)?;
                let frame = frame.as_tile()?;
                for y in 0..height {
                    let (Some(from), Some(to)) =
                        (frame.row(y), view.row_mut(y + height * k as u32))
                    else {
                        return Err(PixelsError::graph("a strip row is missing"));
                    };
                    to.copy_from_slice(from);
                }
                Ok(())
            })?;
        }
        Ok(strip)
    }
}

impl Producer for StripSource {
    fn name(&self) -> &'static str {
        "strip"
    }

    fn descriptor(&self) -> ImageDescriptor {
        self.descriptor
    }

    fn capability(&self) -> otf_pixels_core::DecodeCapability {
        // Held whole once built.
        otf_pixels_core::DecodeCapability::Regions
    }

    fn set_cancel(&self, cancel: &Cancel) {
        if let Ok(mut slot) = self.cancel.lock() {
            slot.clone_from(cancel);
        }
    }

    fn produce(&self, region: Region, output: &mut otf_pixels_core::TileMut<'_>) -> Result<()> {
        let pixels = self
            .pixels
            .get_or_init(|| self.build().map(Arc::new).map_err(Arc::new))
            .as_ref()
            .map_err(rebuild)?;
        otf_pixels_core::copy_region(&pixels.as_tile()?, output, region)
    }
}

/// The scheduler a run uses when its caller named none: the global pool,
/// unless the run starts on one of that pool's workers. A run blocks its
/// caller, so one started there would hold a thread the pool needs, and it
/// gets a private pool instead.
fn default_scheduler() -> Result<Arc<Scheduler>> {
    if otf_pixels_core::ThreadPool::on_worker_thread() {
        Ok(Arc::new(Scheduler::with_defaults()?))
    } else {
        Scheduler::global()
    }
}

/// Reassembles scheduler tiles into whole rows for an encoder.
///
/// Sequential pipelines deliver full-width strips, so rows pass straight
/// through untouched — the common case costs nothing. Where a spatial op puts
/// the output on square tiles (ADR-0003), tiles arrive left-to-right within a
/// band, and a row is only complete once its band is. Those are buffered one
/// band at a time, so the cost is a band rather than an image.
#[derive(Debug)]
struct RowAssembler {
    descriptor: ImageDescriptor,
    /// The band being assembled, when tiles are narrower than the image.
    band: Option<otf_pixels_core::TileBuf>,
    /// Next row not yet emitted.
    next_row: u32,
}

impl RowAssembler {
    const fn new(descriptor: ImageDescriptor) -> Self {
        Self {
            descriptor,
            band: None,
            next_row: 0,
        }
    }

    /// Take one tile, emitting whatever rows it completes.
    fn accept(
        &mut self,
        region: Region,
        tile: &otf_pixels_core::Tile<'_>,
        emit: &mut impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        // Fast path: a full-width tile completes its own rows.
        if region.width == self.descriptor.width && self.band.is_none() {
            for y in region.y..region.y.saturating_add(region.height) {
                let row = tile
                    .row(y)
                    .ok_or_else(|| PixelsError::graph(format!("output tile is missing row {y}")))?;
                emit(row)?;
                self.next_row = y.saturating_add(1);
            }
            return Ok(());
        }

        // Narrow tile: accumulate into a full-width band, flushing the
        // previous one when a new band starts.
        let band_region = Region::new(0, region.y, self.descriptor.width, region.height);
        let starts_new_band = self
            .band
            .as_ref()
            .is_none_or(|band| band.region().y != region.y);
        if starts_new_band {
            self.flush(emit)?;
            self.band = Some(otf_pixels_core::TileBuf::zeroed(
                band_region,
                self.descriptor.pixel,
            )?);
        }
        let Some(band) = self.band.as_mut() else {
            return Err(PixelsError::graph("row band vanished"));
        };
        otf_pixels_core::copy_region(tile, &mut band.as_tile_mut()?, region)?;

        // A band is complete once its rightmost column has arrived.
        if region.right() >= u64::from(self.descriptor.width) {
            self.flush(emit)?;
        }
        Ok(())
    }

    /// Emit any buffered band's rows and drop it.
    fn flush(&mut self, emit: &mut impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let Some(band) = self.band.take() else {
            return Ok(());
        };
        let region = band.region();
        let view = band.as_tile()?;
        for y in region.y..region.y.saturating_add(region.height) {
            let row = view
                .row(y)
                .ok_or_else(|| PixelsError::graph(format!("row band is missing row {y}")))?;
            emit(row)?;
            self.next_row = y.saturating_add(1);
        }
        Ok(())
    }

    /// Emit anything still buffered at the end of a run.
    fn finish(&mut self, emit: &mut impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        self.flush(emit)
    }
}

/// Every codec that can be sniffed, in probe order.
///
/// Raw is deliberately absent: it has no magic bytes, so it can only be
/// requested, never detected. Adding it here would make it match everything.
#[cfg(any(feature = "gif", feature = "webp", feature = "jxl"))]
/// The most compressed bytes of an animation held in memory.
const MAX_ANIMATION_BYTES: usize = 512 * 1024 * 1024;

#[cfg(any(feature = "gif", feature = "webp", feature = "jxl"))]
/// Read the rest of `stream`, for an animation decoded more than once.
fn read_all(mut stream: impl Source) -> Result<Arc<[u8]>> {
    let mut bytes = Vec::new();
    let mut chunk = vec![0_u8; 64 * 1024];
    loop {
        match stream.read(&mut chunk)? {
            0 => return Ok(Arc::from(bytes)),
            n => bytes.extend_from_slice(chunk.get(..n).unwrap_or_default()),
        }
        if bytes.len() > MAX_ANIMATION_BYTES {
            return Err(PixelsError::unsupported(format!(
                "animations over {} MiB are not read",
                MAX_ANIMATION_BYTES >> 20
            )));
        }
    }
}

#[cfg(any(
    feature = "png",
    feature = "gif",
    feature = "jpeg",
    feature = "tiff",
    feature = "webp",
    feature = "avif",
    feature = "jxl"
))]
/// A decoder for an in-memory file of an animated `format`.
fn open_bytes(format: Format, bytes: Arc<[u8]>, limits: Limits) -> Result<Box<dyn Decoder>> {
    let cursor = std::io::Cursor::new(bytes);
    let _ = (&cursor, limits);
    match format {
        #[cfg(feature = "gif")]
        Format::Gif => Ok(Box::new(GifDecoder::new(cursor, limits)?)),
        #[cfg(feature = "webp")]
        Format::WebP => Ok(Box::new(WebPDecoder::new(cursor, limits)?)),
        #[cfg(feature = "jxl")]
        Format::Jxl => Ok(Box::new(JxlDecoder::new(cursor, limits)?)),
        other => Err(PixelsError::unsupported(format!(
            "{other} was detected but no decoder for it is compiled in"
        ))),
    }
}

fn sniffing_codecs() -> Vec<Box<dyn Codec>> {
    let codecs: Vec<Box<dyn Codec>> = vec![
        #[cfg(feature = "png")]
        Box::new(PngCodec),
        #[cfg(feature = "gif")]
        Box::new(GifCodec),
        #[cfg(feature = "jpeg")]
        Box::new(JpegCodec),
        #[cfg(feature = "tiff")]
        Box::new(TiffCodec),
        #[cfg(feature = "webp")]
        Box::new(WebPCodec),
        #[cfg(feature = "avif")]
        Box::new(AvifCodec),
        #[cfg(feature = "jxl")]
        Box::new(JxlCodec),
    ];
    codecs
}

/// Build the encoder for `format`, or report that it is not available.
fn encoder_for(format: Format, options: EncodeOptions) -> Result<Box<dyn Encoder>> {
    // Only read by codecs that have something to tune; see the comment in
    // `from_stream` for why a build with none of them still has to compile.
    let _ = &options;
    match format {
        #[cfg(feature = "raw")]
        Format::Raw => Ok(Box::new(RawEncoder::new())),
        #[cfg(feature = "png")]
        Format::Png => Ok(Box::new(PngEncoder::from_options(&options))),
        #[cfg(feature = "gif")]
        Format::Gif => Ok(Box::new(GifEncoder::from_options(&options))),
        #[cfg(feature = "jpeg")]
        Format::Jpeg => Ok(Box::new(JpegEncoder::from_options(&options))),
        #[cfg(feature = "tiff")]
        Format::Tiff => Ok(Box::new(TiffEncoder::from_options(&options))),
        #[cfg(feature = "webp")]
        Format::WebP => Ok(Box::new(WebPEncoder::from_options(&options))),
        #[cfg(feature = "avif")]
        Format::Avif => Ok(Box::new(AvifEncoder::from_options(&options))),
        #[cfg(feature = "jxl")]
        Format::Jxl => Ok(Box::new(JxlEncoder::from_options(&options))),
        #[cfg(not(feature = "raw"))]
        Format::Raw => Err(PixelsError::unsupported(
            "raw encoding requires the `raw` feature of otf-pixels",
        )),
        other => Err(PixelsError::unsupported(format!(
            "encoding {other} is not implemented yet; \
             see the ROADMAP for which milestone lands it"
        ))),
    }
}

// Gated on `raw` because almost every test here reaches pixels through the
// raw encoder, which is the only format that can express "these exact bytes".
// A build without it has nothing to compare against, so the suite compiles out
// rather than asserting less.
#[cfg(all(test, feature = "raw"))]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests operate on known-good values and assert shapes directly"
)]
mod tests {
    use super::*;

    fn ramp(width: u32, height: u32) -> Image {
        let descriptor = ImageDescriptor::new(width, height, PixelFormat::Gray8).unwrap();
        let len = descriptor.byte_len().unwrap();
        Image::from_raw(descriptor, (0..len).map(|i| i as u8).collect()).unwrap()
    }

    #[test]
    fn from_raw_requires_an_exactly_sized_buffer() {
        let descriptor = ImageDescriptor::new(2, 2, PixelFormat::Gray8).unwrap();
        assert!(Image::from_raw(descriptor, vec![0; 4]).is_ok());
        assert_eq!(
            Image::from_raw(descriptor, vec![0; 3]).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
        assert_eq!(
            Image::from_raw(descriptor, vec![0; 5]).unwrap_err().code(),
            ErrorCode::InvalidArgument
        );
    }

    #[test]
    fn a_chain_error_surfaces_at_the_terminal() {
        // A crop window outside the image, with more ops chained after it.
        let result = ramp(4, 4)
            .crop(3, 3, 4, 4)
            .flip()
            .flop()
            .output(Format::Raw, EncodeOptions::default())
            .bytes();
        let err = result.unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArgument);
    }

    #[test]
    fn an_error_short_circuits_later_ops() {
        // `crop` fails; `metadata` on the resulting pipeline reports it rather
        // than describing a shape that was never built.
        let broken = ramp(4, 4).crop(0, 0, 0, 0);
        assert!(broken.metadata().is_err());
        assert!(broken.clone().flip().descriptor().is_err());
    }

    #[test]
    fn metadata_is_free_and_reports_the_pipeline_shape() {
        let meta = ramp(8, 6).metadata().unwrap();
        assert_eq!((meta.width, meta.height), (8, 6));
        assert_eq!(meta.format, Format::Raw);
        assert_eq!(meta.pixel, PixelFormat::Gray8);
        // After a crop the shape reflects the crop, still without decoding.
        let cropped = ramp(8, 6).crop(1, 1, 3, 2).metadata().unwrap();
        assert_eq!((cropped.width, cropped.height), (3, 2));
    }

    /// Every format encodes once its feature is on (each checked by its own
    /// round-trip tests); a build without a format's feature must fail
    /// cleanly rather than produce something.
    #[cfg(not(feature = "avif"))]
    #[test]
    fn a_format_built_out_is_a_catchable_error() {
        let format = Format::Avif;
        let err = ramp(2, 2)
            .output(format, EncodeOptions::default())
            .bytes()
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Unsupported, "{format}");
        assert!(err.to_string().contains(format.as_str()), "{err}");
    }

    /// TIFF shipped an encoder in M5 but was never added to `encoder_for`, so
    /// `output(Format::Tiff, ..)` reported the format unimplemented while the
    /// encoder sat in the crate unreachable. This is the test that would have
    /// caught it.
    #[cfg(feature = "tiff")]
    #[test]
    fn tiff_round_trips_through_the_facade() {
        let bytes = ramp(12, 9)
            .output(Format::Tiff, EncodeOptions::default())
            .bytes()
            .unwrap();
        let image = Image::from_stream(std::io::Cursor::new(bytes)).unwrap();
        let metadata = image.metadata().unwrap();
        assert_eq!(metadata.format, Format::Tiff);
        assert_eq!((metadata.width, metadata.height), (12, 9));

        // TIFF is lossless, so the pixels must come back exactly.
        let decoded = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        let expected: Vec<u8> = (0..12_u32 * 9).map(|i| i as u8).collect();
        assert_eq!(decoded, expected);
    }

    /// A JPEG written through the facade must be readable back through it,
    /// found by sniffing rather than by being told what it is.
    #[cfg(feature = "jpeg")]
    #[test]
    fn jpeg_round_trips_through_the_facade() {
        let (width, height) = (32_u32, 24_u32);
        let descriptor = ImageDescriptor::new(width, height, PixelFormat::Rgb8).unwrap();
        let pixels: Vec<u8> = (0..descriptor.byte_len().unwrap())
            .map(|i| {
                // A smooth gradient, which survives quantization well enough
                // for a tolerance this tight to mean something.
                let pixel = i / 3;
                let (x, y) = (pixel as u32 % width, pixel as u32 / width);
                match i % 3 {
                    0 => (x * 255 / width) as u8,
                    1 => (y * 255 / height) as u8,
                    _ => 128,
                }
            })
            .collect();

        let bytes = Image::from_raw(descriptor, pixels.clone())
            .unwrap()
            .output(Format::Jpeg, EncodeOptions::with_quality(95).unwrap())
            .bytes()
            .unwrap();

        let image = Image::from_stream(std::io::Cursor::new(bytes.clone())).unwrap();
        let metadata = image.metadata().unwrap();
        assert_eq!(metadata.format, Format::Jpeg, "sniffing missed the JPEG");
        assert_eq!((metadata.width, metadata.height), (width, height));
        assert_eq!(metadata.pixel, PixelFormat::Rgb8);

        let decoded = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        assert_eq!(decoded.len(), pixels.len());
        let worst = decoded
            .iter()
            .zip(&pixels)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(worst <= 12, "worst sample differs by {worst}");
    }

    /// Overlapping band demand, which a resize always produces, must give the
    /// same pixels through the scheduler as through the reference evaluator.
    ///
    /// This is the regression test for a bug that made every streaming decode
    /// resized to more than one tile column fail outright: consecutive
    /// requests to a forward-only source overlap by the resize filter's
    /// support, and those rows are already past the stream cursor. Getting an
    /// answer at all is half of it; the other half is that the rows carried
    /// over from the retained band are the right ones, which only a comparison
    /// against the oracle can show.
    #[cfg(feature = "jpeg")]
    #[test]
    fn a_streaming_resize_matches_the_reference_evaluator() {
        for &(width, height, target) in &[
            (512_u32, 512_u32, 300_u32),
            (512, 512, 256),
            (256, 256, 200),
            (320, 240, 129),
            (64, 64, 16),
        ] {
            let source = jpeg_source(width, height);
            let scheduled = Image::from_stream(std::io::Cursor::new(source.clone()))
                .unwrap()
                .resize(target, target)
                .output(Format::Raw, EncodeOptions::default())
                .bytes()
                .unwrap_or_else(|e| panic!("{width}x{height} -> {target}: {e}"));
            let reference = Image::from_stream(std::io::Cursor::new(source))
                .unwrap()
                .resize(target, target)
                .output(Format::Raw, EncodeOptions::default())
                .bytes_via_reference()
                .unwrap();

            assert_eq!(
                scheduled.len(),
                (target * target * 3) as usize,
                "{width}x{height} -> {target}: size"
            );
            assert_eq!(
                scheduled, reference,
                "{width}x{height} -> {target}: the scheduler and the oracle disagree"
            );
        }
    }

    /// WebP round-trips through the facade, found by sniffing rather than by
    /// being told the format.
    ///
    /// Exact, because our WebP encoder is lossless — the one place in the
    /// codec set where a wrapped encoder still permits an exact assertion.
    #[cfg(feature = "webp")]
    #[test]
    fn webp_round_trips_through_the_facade() {
        let bytes = ramp(20, 12)
            .output(Format::WebP, EncodeOptions::default().with_lossless(true))
            .bytes()
            .unwrap();
        let image = Image::from_stream(std::io::Cursor::new(bytes)).unwrap();
        let metadata = image.metadata().unwrap();
        assert_eq!(metadata.format, Format::WebP, "sniffing missed the WebP");
        assert_eq!((metadata.width, metadata.height), (20, 12));
        // WebP has no greyscale mode, so one channel in comes back as three.
        assert_eq!(metadata.pixel, PixelFormat::Rgb8);

        let decoded = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        let expected: Vec<u8> = (0..20_u32 * 12)
            .flat_map(|i| {
                let value = i as u8;
                [value, value, value]
            })
            .collect();
        assert_eq!(decoded, expected, "a lossless round trip lost pixels");
    }

    /// Alpha survives a WebP round trip, which is the reason to reach for the
    /// format over JPEG in the first place.
    #[cfg(feature = "webp")]
    #[test]
    fn webp_keeps_alpha_through_the_facade() {
        let descriptor = ImageDescriptor::new(9, 7, PixelFormat::Rgba8).unwrap();
        let pixels: Vec<u8> = (0..(9 * 7))
            .flat_map(|i| [(i * 3) as u8, 40, 200, (i * 7) as u8])
            .collect();
        let bytes = Image::from_raw(descriptor, pixels.clone())
            .unwrap()
            .output(Format::WebP, EncodeOptions::default().with_lossless(true))
            .bytes()
            .unwrap();

        let image = Image::from_stream(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(image.metadata().unwrap().pixel, PixelFormat::Rgba8);
        let decoded = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        assert_eq!(decoded, pixels);
    }

    /// WebP output is lossy by default, at the requested quality: close to
    /// the source, smaller as the quality drops, and with its alpha intact,
    /// since WebP codes alpha losslessly even in a lossy file.
    #[cfg(feature = "webp")]
    #[test]
    fn webp_is_lossy_by_default_and_keeps_alpha_exact() {
        let (w, h) = (48_u32, 32_u32);
        let descriptor = ImageDescriptor::new(w, h, PixelFormat::Rgba8).unwrap();
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [(x * 5) as u8, (y * 7) as u8, 120, (x * 3 + y) as u8]
            })
            .collect();
        let encode = |options: EncodeOptions| {
            Image::from_raw(descriptor, pixels.clone())
                .unwrap()
                .output(Format::WebP, options)
                .bytes()
                .unwrap()
        };
        let good = encode(EncodeOptions::default());
        let rough = encode(EncodeOptions::with_quality(10).unwrap());
        assert!(
            rough.len() < good.len(),
            "{} vs {}",
            rough.len(),
            good.len()
        );

        let decoded = Image::from_stream(std::io::Cursor::new(good))
            .unwrap()
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        for (ours, source) in decoded.chunks_exact(4).zip(pixels.chunks_exact(4)) {
            assert_eq!(ours[3], source[3], "alpha changed");
            for c in 0..3 {
                assert!(ours[c].abs_diff(source[c]) <= 12, "{ours:?} vs {source:?}");
            }
        }
    }

    /// Shrink-on-load, end to end: a thumbnail pipeline must decode the JPEG
    /// at a reduced scale rather than at full size and then throw it away.
    #[cfg(feature = "jpeg")]
    #[test]
    fn a_thumbnail_pipeline_shrinks_the_jpeg_on_load() {
        // 512x512 down to 32x32: 1/8 covers it exactly.
        let source = jpeg_source(512, 512);

        let image = Image::from_stream(std::io::Cursor::new(source)).unwrap();
        assert_eq!(
            image.metadata().unwrap().width,
            512,
            "metadata is full size"
        );

        // Evaluated once: a stream-backed graph cannot be run twice, because
        // the bytes are gone the first time.
        let mut bytes = Vec::new();
        let stats = image
            .resize(32, 32)
            .output(Format::Raw, EncodeOptions::default())
            .write_with_stats(&mut bytes)
            .unwrap();

        let reduction = stats
            .reduction
            .expect("a 512 to 32 resize should shrink the source on load");
        assert_eq!(reduction.from, (512, 512));
        assert_eq!(
            reduction.to,
            (64, 64),
            "1/8 is the coarsest scale that still covers 32"
        );
        assert!((reduction.factor() - 64.0).abs() < 0.01);
        // And the pixels are still there, at the size that was asked for.
        assert_eq!(bytes.len(), 32 * 32 * 3);
    }

    /// A crop names coordinates in source pixels, so shrinking underneath it
    /// would return a different part of the picture.
    #[cfg(feature = "jpeg")]
    #[test]
    fn a_crop_blocks_shrink_on_load() {
        let source = jpeg_source(512, 512);
        let stats = Image::from_stream(std::io::Cursor::new(source))
            .unwrap()
            .crop(256, 256, 128, 128)
            .resize(32, 32)
            .output(Format::Raw, EncodeOptions::default())
            .write_with_stats(&mut Vec::new())
            .unwrap();
        assert!(
            stats.reduction.is_none(),
            "a crop must block shrink-on-load: {:?}",
            stats.reduction
        );
    }

    /// Cropping *after* a resize is fine — the crop is then in the resized
    /// image's coordinates, which the reduction does not move.
    #[cfg(feature = "jpeg")]
    #[test]
    fn a_crop_after_the_resize_still_allows_shrinking() {
        let source = jpeg_source(512, 512);
        let stats = Image::from_stream(std::io::Cursor::new(source))
            .unwrap()
            .resize(64, 64)
            .crop(0, 0, 32, 32)
            .output(Format::Raw, EncodeOptions::default())
            .write_with_stats(&mut Vec::new())
            .unwrap();
        // The crop is still not scale-covariant, so this conservatively does
        // not fire. Recorded as the current behaviour rather than asserted as
        // desirable: a crop below a resize could be allowed, and is not.
        assert!(stats.reduction.is_none());
    }

    /// A JPEG whose pipeline only resizes a little must not be shrunk past
    /// what it needs.
    #[cfg(feature = "jpeg")]
    #[test]
    fn a_mild_resize_shrinks_by_less_or_not_at_all() {
        let source = jpeg_source(512, 512);
        // 300 needs more than half of 512, so no scale fits.
        let stats = Image::from_stream(std::io::Cursor::new(source.clone()))
            .unwrap()
            .resize(300, 300)
            .output(Format::Raw, EncodeOptions::default())
            .write_with_stats(&mut Vec::new())
            .unwrap();
        assert!(stats.reduction.is_none(), "{:?}", stats.reduction);

        // 200 fits inside 1/2 (256) but not 1/4 (128).
        let stats = Image::from_stream(std::io::Cursor::new(source))
            .unwrap()
            .resize(200, 200)
            .output(Format::Raw, EncodeOptions::default())
            .write_with_stats(&mut Vec::new())
            .unwrap();
        assert_eq!(stats.reduction.map(|r| r.to), Some((256, 256)));
    }

    /// A JPEG of `size` square, as bytes.
    #[cfg(feature = "jpeg")]
    fn jpeg_source(width: u32, height: u32) -> Vec<u8> {
        let descriptor = ImageDescriptor::new(width, height, PixelFormat::Rgb8).unwrap();
        let pixels: Vec<u8> = (0..descriptor.byte_len().unwrap())
            .map(|i| {
                let pixel = i / 3;
                let (x, y) = (pixel as u32 % width, pixel as u32 / width);
                match i % 3 {
                    0 => (x * 255 / width) as u8,
                    1 => (y * 255 / height) as u8,
                    _ => 96,
                }
            })
            .collect();
        Image::from_raw(descriptor, pixels)
            .unwrap()
            .output(Format::Jpeg, EncodeOptions::with_quality(85).unwrap())
            .bytes()
            .unwrap()
    }

    /// The pipeline a thumbnail actually is: decode, resize, encode.
    #[cfg(feature = "jpeg")]
    #[test]
    fn a_jpeg_pipeline_resizes_and_re_encodes() {
        let descriptor = ImageDescriptor::new(64, 64, PixelFormat::Rgb8).unwrap();
        let pixels: Vec<u8> = (0..descriptor.byte_len().unwrap())
            .map(|i| ((i / 3) % 251) as u8)
            .collect();
        let source = Image::from_raw(descriptor, pixels)
            .unwrap()
            .output(Format::Jpeg, EncodeOptions::default())
            .bytes()
            .unwrap();

        let thumbnail = Image::from_stream(std::io::Cursor::new(source.clone()))
            .unwrap()
            .resize(16, 16)
            .output(Format::Jpeg, EncodeOptions::with_quality(70).unwrap())
            .bytes()
            .unwrap();

        let metadata = Image::from_stream(std::io::Cursor::new(thumbnail.clone()))
            .unwrap()
            .metadata()
            .unwrap();
        assert_eq!((metadata.width, metadata.height), (16, 16));
        assert!(
            thumbnail.len() < source.len(),
            "a 16x16 thumbnail is {} bytes against a 64x64 source's {}",
            thumbnail.len(),
            source.len()
        );
    }

    /// Greyscale must stay greyscale through the facade rather than being
    /// widened to RGB on the way out.
    #[cfg(feature = "jpeg")]
    #[test]
    fn grayscale_jpeg_keeps_one_channel_through_the_facade() {
        let bytes = ramp(24, 16)
            .output(Format::Jpeg, EncodeOptions::with_quality(90).unwrap())
            .bytes()
            .unwrap();
        let metadata = Image::from_stream(std::io::Cursor::new(bytes))
            .unwrap()
            .metadata()
            .unwrap();
        assert_eq!(metadata.pixel, PixelFormat::Gray8);
        assert_eq!((metadata.width, metadata.height), (24, 16));
    }

    #[test]
    fn write_streams_into_any_sink() {
        let mut sink = Vec::new();
        ramp(2, 2)
            .output(Format::Raw, EncodeOptions::default())
            .write(&mut sink)
            .unwrap();
        assert_eq!(sink, [0, 1, 2, 3]);
    }

    #[test]
    fn output_reports_its_settings() {
        let options = EncodeOptions::with_quality(55).unwrap();
        let output = ramp(2, 2).output(Format::Raw, options);
        assert_eq!(output.format(), Format::Raw);
        assert_eq!(output.options().quality, 55);
    }

    #[cfg(feature = "raw")]
    #[test]
    fn from_raw_stream_defers_decoding_to_the_terminal() {
        let descriptor = ImageDescriptor::new(2, 2, PixelFormat::Gray8).unwrap();
        let layout = RawFormat::packed(descriptor);
        let cursor = std::io::Cursor::new(vec![1_u8, 2, 3, 4]);
        let image = Image::from_raw_stream(layout, cursor).unwrap();
        // Header facts are available without reading pixels.
        assert_eq!(image.metadata().unwrap().width, 2);
        let bytes = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        assert_eq!(bytes, [1, 2, 3, 4]);
    }

    #[cfg(feature = "raw")]
    #[test]
    fn a_truncated_stream_fails_the_terminal_without_panicking() {
        let descriptor = ImageDescriptor::new(4, 4, PixelFormat::Gray8).unwrap();
        let layout = RawFormat::packed(descriptor);
        let cursor = std::io::Cursor::new(vec![1_u8; 5]);
        let image = Image::from_raw_stream(layout, cursor).unwrap();
        let err = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Malformed);
    }

    #[test]
    fn images_are_send_sync_and_cheap_to_clone() {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Image>();
        assert_send_sync::<Output>();
        let image = ramp(4, 4);
        let clone = image.clone();
        assert_eq!(
            image.metadata().unwrap().width,
            clone.metadata().unwrap().width
        );
    }

    #[cfg(feature = "png")]
    #[test]
    fn a_png_round_trips_through_the_facade() {
        let png = ramp(37, 21)
            .output(Format::Png, EncodeOptions::default())
            .bytes()
            .unwrap();
        let image = Image::from_stream(std::io::Cursor::new(png)).unwrap();
        assert_eq!(image.descriptor().unwrap().width, 37);
        assert_eq!(image.metadata().unwrap().format, Format::Png);

        let back = image
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        let expected = ramp(37, 21)
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        assert_eq!(back, expected, "pixels changed across a PNG round trip");
    }

    #[cfg(feature = "png")]
    #[test]
    fn a_pipeline_survives_a_png_round_trip() {
        // The point of sniffing is that a decoded image is an ordinary graph
        // source, so ops compose over it exactly as over raw pixels.
        let png = ramp(16, 16)
            .output(Format::Png, EncodeOptions::default())
            .bytes()
            .unwrap();
        let cropped = Image::from_stream(std::io::Cursor::new(png))
            .unwrap()
            .crop(2, 3, 8, 5)
            .flip()
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        let direct = ramp(16, 16)
            .crop(2, 3, 8, 5)
            .flip()
            .output(Format::Raw, EncodeOptions::default())
            .bytes()
            .unwrap();
        assert_eq!(cropped, direct);
    }

    #[cfg(feature = "png")]
    #[test]
    fn open_ignores_the_extension_and_reads_the_bytes() {
        let dir = std::env::temp_dir().join(format!("otf-pixels-open-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("actually-a-png.jpg");
        let png = ramp(8, 8)
            .output(Format::Png, EncodeOptions::default())
            .bytes()
            .unwrap();
        std::fs::write(&path, &png).unwrap();

        let image = Image::open(&path).unwrap();
        assert_eq!(
            image.metadata().unwrap().format,
            Format::Png,
            "extension won over content"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn open_names_the_file_it_could_not_read() {
        let error = Image::open("/nonexistent/otf-pixels/missing.png").unwrap_err();
        assert_eq!(error.code(), ErrorCode::Io);
        assert!(error.to_string().contains("missing.png"), "{error}");
    }

    #[test]
    fn an_unrecognised_stream_is_unsupported_not_a_guess() {
        for bytes in [&b""[..], &b"not an image"[..], &[0_u8; 64][..]] {
            let error = Image::from_stream(std::io::Cursor::new(bytes.to_vec())).unwrap_err();
            assert_eq!(error.code(), ErrorCode::Unsupported, "{bytes:02x?}");
        }
    }

    #[cfg(feature = "png")]
    #[test]
    fn a_truncated_png_is_malformed_not_a_panic() {
        let png = ramp(8, 8)
            .output(Format::Png, EncodeOptions::default())
            .bytes()
            .unwrap();
        // Past the signature, so sniffing succeeds and the header parse is
        // what has to fail cleanly.
        for cut in [9, 16, 24, 32, png.len() - 1] {
            let truncated = png[..cut].to_vec();
            let result = Image::from_stream(std::io::Cursor::new(truncated))
                .and_then(|i| i.output(Format::Raw, EncodeOptions::default()).bytes());
            assert!(result.is_err(), "truncating to {cut} bytes should fail");
        }
    }

    #[cfg(feature = "png")]
    #[test]
    fn sniffing_reads_only_the_magic_bytes_before_deciding() {
        // A stream that is exactly the signature and nothing else must be
        // recognised as PNG and then fail on its missing header, proving the
        // sniff does not need — or read — more than the magic.
        let error = Image::from_stream(std::io::Cursor::new(
            otf_pixels_codec_png::SIGNATURE.to_vec(),
        ))
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::Malformed, "{error}");
    }
}

/// The handles an embedder shares across threads must stay shareable: a
/// runtime builds a pipeline on one thread and runs it on a worker.
const _: () = {
    const fn shareable<T: Send + Sync>() {}
    shareable::<Image>();
    shareable::<Output>();
    shareable::<OpenOptions>();
    shareable::<PixelsError>();
    shareable::<Scheduler>();
};

/// The well-known space of pixels carrying `icc` (which wins) or stated as
/// `encoding`; sRGB with neither.
fn colour_space_of(icc: Option<&[u8]>, encoding: Option<&ColourEncoding>) -> ColourSpace {
    match (icc, encoding) {
        (Some(profile), _) => otf_pixels_ops::profile_colour_space(profile),
        (None, Some(encoding)) => encoding.colour_space(),
        (None, None) => ColourSpace::Srgb,
    }
}
