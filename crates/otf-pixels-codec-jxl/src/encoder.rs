//! The JPEG XL encoder: lossy VarDCT by default, lossless Modular on
//! request (and, until VarDCT carries it, for images with alpha).
//!
//! Lossless:
//!
//! The image becomes integer channels (grey or YCoCg colour, then alpha),
//! each predicted by the clamped gradient and coded per channel with prefix
//! codes fitted to its residuals. An image of one 256x256 group is a single
//! section; a larger one is split into groups, each its own section, behind
//! a table of contents, all sharing the codes of the global section.

use otf_pixels_core::{
    ChannelLayout, EncodeOptions, Encoder, ImageDescriptor, PixelsError, Result, SampleKind, Sink,
};

use crate::bits::BitWriter;
use crate::entropy::{EntropyCode, HybridUint, Token, with_runs};
use crate::headers::{
    FrameSpec, ImageInfo, write_image_header, write_modular_frame_header, write_toc,
};
use crate::modular::{Channel, Tree, forward_ycocg, residuals, write_header};
use crate::predict::{Predictor, Region};

/// libjxl's cutoffs for the weighted predictor's error (`kWPFixedDC`).
const WP_CUTOFFS: [i32; 33] = [
    -500, -392, -255, -191, -127, -95, -63, -47, -31, -23, -15, -11, -7, -4, -3, -1, 0, 1, 3, 5, 7,
    11, 15, 23, 31, 47, 63, 95, 127, 191, 255, 392, 500,
];

/// The side of a group, the unit a large image is split into.
const GROUP: usize = 256;
/// The side of an LF group, which a Modular frame without squeeze leaves
/// empty.
const LF_GROUP: usize = GROUP * 8;
/// The largest dimension the size header can declare.
const MAX_DIMENSION: u32 = 1 << 30;

/// Encodes a JPEG XL codestream.
#[derive(Debug)]
pub struct JxlEncoder {
    /// What stops this codec's long work (ADR-0021).
    cancel: otf_pixels_core::Cancel,
    state: Option<State>,
    /// `None` for lossless; otherwise the Butteraugli-style distance.
    distance: Option<f32>,
    /// The EXIF block for an `Exif` box, if any.
    exif: Option<Vec<u8>>,
    /// The XMP packet for an `xml ` box, if any.
    xmp: Option<Vec<u8>>,
    /// The loop count, once [`Encoder::set_animation`] asked for frames.
    loop_count: Option<u32>,
    /// Write a repeated frame as its own (sharp's `keepDuplicateFrames`).
    keep_duplicates: bool,
    animator: Option<crate::animate::Animator>,
}

/// The refusal for a frame call on an encoder not told to animate.
fn not_animated(call: &str) -> PixelsError {
    PixelsError::invalid_argument(
        "frame",
        format!("`{call}` needs `set_animation` before the header"),
    )
}

impl Default for JxlEncoder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct State {
    descriptor: ImageDescriptor,
    pixels: Vec<u8>,
    rows_written: u32,
}

impl JxlEncoder {
    /// A lossy encoder at distance 1, visually lossless.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cancel: otf_pixels_core::Cancel::never(),
            state: None,
            distance: Some(1.0),
            exif: None,
            xmp: None,
            loop_count: None,
            keep_duplicates: false,
            animator: None,
        }
    }

    /// A lossless encoder.
    #[must_use]
    pub const fn lossless() -> Self {
        Self {
            cancel: otf_pixels_core::Cancel::never(),
            state: None,
            distance: None,
            exif: None,
            xmp: None,
            loop_count: None,
            keep_duplicates: false,
            animator: None,
        }
    }

    /// A lossy encoder at `distance`: 1 is visually lossless, 0.5 finer,
    /// up to 25 for the coarsest.
    #[must_use]
    pub const fn with_distance(distance: f32) -> Self {
        Self {
            cancel: otf_pixels_core::Cancel::never(),
            state: None,
            distance: Some(distance),
            exif: None,
            xmp: None,
            loop_count: None,
            keep_duplicates: false,
            animator: None,
        }
    }

    /// An encoder configured from generic encode options: lossless if
    /// `lossless`, otherwise lossy at the distance libjxl's `cjxl` gives
    /// `quality` (90 is distance 1).
    #[must_use]
    pub fn from_options(options: &EncodeOptions) -> Self {
        let encoder = if options.lossless {
            Self::lossless()
        } else {
            Self::with_distance(distance_for_quality(options.quality))
        };
        Self {
            keep_duplicates: options.keep_duplicate_frames,
            ..encoder
        }
    }
}

/// libjxl's quality-to-distance mapping.
fn distance_for_quality(quality: u8) -> f32 {
    let q = f32::from(quality.clamp(1, 100));
    if q >= 30.0 {
        0.1 + (100.0 - q) * 0.09
    } else {
        53.0 / 3000.0 * q * q - 23.0 / 20.0 * q + 25.0
    }
}

impl JxlEncoder {}

/// The header's view of `format`.
fn info_of(descriptor: &ImageDescriptor) -> Result<ImageInfo> {
    let format = descriptor.pixel;
    if format.layout() == ChannelLayout::Cmyk {
        return Err(PixelsError::unsupported("encoding CMYK as JPEG XL"));
    }
    let bit_depth = match format.sample_kind() {
        SampleKind::U8 => 8,
        SampleKind::U16 => 16,
        _ => {
            return Err(PixelsError::unsupported(format!(
                "JPEG XL encoding takes 8- or 16-bit samples; got {format}. Convert first."
            )));
        }
    };
    Ok(ImageInfo {
        width: descriptor.width,
        height: descriptor.height,
        bit_depth,
        grey: matches!(
            format.layout(),
            ChannelLayout::Gray | ChannelLayout::GrayAlpha
        ),
        alpha: format.layout().has_alpha(),
        xyb: false,
        animation: None,
    })
}

/// The image's channels: grey or R, G, B, then alpha.
fn channels_of(descriptor: &ImageDescriptor, pixels: &[u8]) -> Vec<Channel> {
    let format = descriptor.pixel;
    let (width, height) = (descriptor.width as usize, descriptor.height as usize);
    let count = format.channels();
    let wide = format.sample_kind() == SampleKind::U16;
    let mut channels = vec![Channel::new(width, height); count];
    let bytes = if wide { 2 } else { 1 };
    for (i, pixel) in pixels.chunks_exact(count * bytes).enumerate() {
        for (c, channel) in channels.iter_mut().enumerate() {
            let at = c * bytes;
            let value = if wide {
                i32::from(u16::from_ne_bytes([
                    pixel.get(at).copied().unwrap_or(0),
                    pixel.get(at + 1).copied().unwrap_or(0),
                ]))
            } else {
                i32::from(pixel.get(at).copied().unwrap_or(0))
            };
            if let Some(slot) = channel.samples.get_mut(i) {
                *slot = value;
            }
        }
    }
    channels
}

/// The whole lossy codestream for `pixels`, which have no alpha.
fn encode_lossy(descriptor: &ImageDescriptor, pixels: &[u8], distance: f32) -> Result<Vec<u8>> {
    let (rgb, info) = lossy_input(descriptor, pixels)?;
    crate::vardct::encode(&rgb, &info, distance)
}

/// The header a lossy image of `descriptor` declares: XYB colour, which
/// carries any depth, decoded to 8-bit sRGB.
pub(crate) fn lossy_info(descriptor: &ImageDescriptor) -> Result<ImageInfo> {
    let mut info = info_of(descriptor)?;
    info.grey = false;
    info.xyb = true;
    info.bit_depth = 8;
    Ok(info)
}

/// One lossy frame of `pixels`, of `image`'s kind, placed by `frame`.
pub(crate) fn lossy_frame(
    descriptor: &ImageDescriptor,
    pixels: &[u8],
    image: &ImageInfo,
    distance: f32,
    frame: &FrameSpec,
) -> Result<Vec<u8>> {
    let (rgb, info) = lossy_input(descriptor, pixels)?;
    let info = ImageInfo {
        animation: image.animation,
        ..info
    };
    crate::vardct::encode_frame(&rgb, &info, distance, frame)
}

/// The samples of a lossy image as non-linear sRGB in 0..=1, and its
/// header's view.
fn lossy_input(descriptor: &ImageDescriptor, pixels: &[u8]) -> Result<(Vec<[f32; 3]>, ImageInfo)> {
    let mut info = info_of(descriptor)?;
    let channels = channels_of(descriptor, pixels);
    let max = if info.bit_depth == 16 {
        65_535.0
    } else {
        255.0
    };
    let n = descriptor.width as usize * descriptor.height as usize;
    let rgb: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let at = |c: usize| {
                channels
                    .get(c)
                    .and_then(|ch| ch.samples.get(i))
                    .copied()
                    .unwrap_or(0) as f32
                    / max
            };
            if info.grey {
                [at(0); 3]
            } else {
                [at(0), at(1), at(2)]
            }
        })
        .collect();
    // XYB carries colour; the header's sRGB says what to decode it to, and
    // eight bits is what the samples were.
    info.grey = false;
    info.xyb = true;
    info.bit_depth = 8;
    Ok((rgb, info))
}

/// The whole lossless codestream for `pixels`.
fn encode(descriptor: &ImageDescriptor, pixels: &[u8]) -> Result<Vec<u8>> {
    let info = info_of(descriptor)?;
    let mut out = BitWriter::new();
    write_image_header(&mut out, &info);
    let mut bytes = out.finish();
    bytes.extend(lossless_frame(
        descriptor,
        pixels,
        &info,
        &FrameSpec::STILL,
    )?);
    Ok(bytes)
}

/// The header a lossless image of `descriptor` declares.
pub(crate) fn lossless_info(descriptor: &ImageDescriptor) -> Result<ImageInfo> {
    info_of(descriptor)
}

/// One lossless Modular frame of `pixels`, of `image`'s kind, placed by
/// `frame`.
pub(crate) fn lossless_frame(
    descriptor: &ImageDescriptor,
    pixels: &[u8],
    image: &ImageInfo,
    frame: &FrameSpec,
) -> Result<Vec<u8>> {
    let info = ImageInfo {
        animation: image.animation,
        ..info_of(descriptor)?
    };
    let mut channels = channels_of(descriptor, pixels);
    let rct = !info.grey;
    if rct {
        forward_ycocg(&mut channels);
    }
    let (width, height) = (info.width as usize, info.height as usize);
    // libjxl's `-e3` tree: the weighted predictor everywhere, contexts by
    // its error estimate (property 15).
    let pixels_total = width * height * channels.len();
    let tree = Tree::fixed(
        15,
        &WP_CUTOFFS,
        Predictor::Weighted,
        pixels_total,
        info.bit_depth,
    );
    let tree_tokens = tree.tokens();
    let tree_code = EntropyCode::build(6, &tree_tokens, HybridUint::BUCKETS);

    // Every group's residuals, in raster order of groups; a single group is
    // the whole image, coded in the global section.
    let groups_x = width.div_ceil(GROUP);
    let groups_y = height.div_ceil(GROUP);
    let single = groups_x * groups_y == 1;
    let mut group_tokens: Vec<Vec<Token>> = Vec::with_capacity(groups_x * groups_y);
    for gy in 0..groups_y {
        otf_pixels_core::Cancel::checkpoint()?;
        for gx in 0..groups_x {
            let (x0, y0) = (gx * GROUP, gy * GROUP);
            let region = (x0, y0, GROUP.min(width - x0), GROUP.min(height - y0));
            let mut tokens = Vec::with_capacity(region.2 * region.3 * channels.len());
            for (c, channel) in channels.iter().enumerate() {
                let region = Region {
                    channel,
                    x0: region.0,
                    y0: region.1,
                    width: region.2,
                    height: region.3,
                };
                residuals(&region, c as u32, &tree, &mut tokens);
            }
            // Runs of exact predictions (residual 0) become copies.
            group_tokens.push(with_runs(&tokens, 0));
        }
    }
    let all: Vec<Token> = group_tokens.iter().flatten().copied().collect();
    let code = EntropyCode::build(tree.leaves(), &all, HybridUint::DEFAULT);

    // The global section: dequantization defaults, the tree and codes, the
    // image's header and, for a single group, its residuals.
    let mut global = BitWriter::new();
    global.bool(true); // default LF dequantization
    global.bool(true); // a global tree follows
    tree_code.write_header(&mut global);
    for &token in &tree_tokens {
        tree_code.write(&mut global, token);
    }
    code.write_header(&mut global);
    write_header(&mut global, rct);
    let mut sections = Vec::new();
    if single {
        for &token in &all {
            code.write(&mut global, token);
        }
        sections.push(global.finish());
    } else {
        sections.push(global.finish());
        let lf_groups = width.div_ceil(LF_GROUP) * height.div_ceil(LF_GROUP);
        // LF groups and the HF global section hold nothing in a lossless
        // Modular frame.
        sections.extend(std::iter::repeat_n(Vec::new(), lf_groups + 1));
        for tokens in &group_tokens {
            let mut group = BitWriter::new();
            write_header(&mut group, false);
            for &token in tokens {
                code.write(&mut group, token);
            }
            sections.push(group.finish());
        }
    }

    let mut out = BitWriter::new();
    write_modular_frame_header(&mut out, &info, frame);
    let sizes: Vec<usize> = sections.iter().map(Vec::len).collect();
    write_toc(&mut out, &sizes);
    let mut bytes = out.finish();
    for section in &sections {
        bytes.extend_from_slice(section);
    }
    Ok(bytes)
}

/// An ISO-BMFF box.
fn bx(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(payload.len() + 8)
        .unwrap_or(u32::MAX)
        .to_be_bytes()
        .to_vec();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

/// The codestream in the container (ISO/IEC 18181-2), beside an `Exif`
/// box (a zero offset to the TIFF header, then the block) and an `xml ` box.
pub(crate) fn contained(codestream: &[u8], exif: Option<&[u8]>, xmp: Option<&[u8]>) -> Vec<u8> {
    let mut out = crate::decode::container::CONTAINER_SIGNATURE.to_vec();
    out.extend(bx(b"ftyp", b"jxl \0\0\0\0jxl "));
    if let Some(exif) = exif {
        out.extend(bx(b"Exif", &[&[0_u8; 4][..], exif].concat()));
    }
    if let Some(xmp) = xmp {
        out.extend(bx(b"xml ", xmp));
    }
    out.extend(bx(b"jxlc", codestream));
    out
}

impl Encoder for JxlEncoder {
    fn supports_animation(&self) -> bool {
        true
    }

    fn set_animation(&mut self, loop_count: u32) -> Result<()> {
        if self.state.is_some() || self.animator.is_some() {
            return Err(PixelsError::invalid_argument(
                "animation",
                "set_animation called after the header",
            ));
        }
        self.loop_count = Some(loop_count);
        Ok(())
    }

    fn begin_frame(&mut self, duration_ms: u32, _sink: &mut dyn Sink) -> Result<()> {
        self.animator
            .as_mut()
            .ok_or_else(|| not_animated("begin_frame"))?
            .begin_frame(duration_ms)
    }

    fn end_frame(&mut self, _sink: &mut dyn Sink) -> Result<()> {
        let cancel = self.cancel.clone();
        cancel.scope(|| {
            self.animator
                .as_mut()
                .ok_or_else(|| not_animated("end_frame"))?
                .end_frame()
        })
    }

    /// Written in an `Exif` box, which puts the file in the container.
    fn set_exif(&mut self, exif: Option<&[u8]>) -> Result<()> {
        if self.state.is_some() || self.animator.is_some() {
            return Err(PixelsError::invalid_argument(
                "exif",
                "the EXIF block must be set before write_header",
            ));
        }
        self.exif = exif.map(<[u8]>::to_vec);
        Ok(())
    }

    /// Written in an `xml ` box, which puts the file in the container.
    fn set_xmp(&mut self, xmp: Option<&[u8]>) -> Result<()> {
        if self.state.is_some() || self.animator.is_some() {
            return Err(PixelsError::invalid_argument(
                "xmp",
                "the XMP packet must be set before write_header",
            ));
        }
        self.xmp = xmp.map(<[u8]>::to_vec);
        Ok(())
    }

    fn write_header(&mut self, desc: &ImageDescriptor, _sink: &mut dyn Sink) -> Result<()> {
        if self.state.is_some() || self.animator.is_some() {
            return Err(PixelsError::invalid_argument(
                "descriptor",
                "write_header called more than once",
            ));
        }
        info_of(desc)?;
        if desc.width == 0
            || desc.height == 0
            || desc.width > MAX_DIMENSION
            || desc.height > MAX_DIMENSION
        {
            return Err(PixelsError::unsupported(format!(
                "JPEG XL dimensions must be 1 to {MAX_DIMENSION}; {}x{} is not",
                desc.width, desc.height
            )));
        }
        let capacity = desc
            .byte_len()
            .ok_or_else(|| PixelsError::malformed("jxl", "image size overflows"))?;
        if let Some(loop_count) = self.loop_count {
            self.animator = Some(crate::animate::Animator::new(
                desc,
                loop_count,
                self.distance,
                self.keep_duplicates,
            )?);
            return Ok(());
        }
        self.state = Some(State {
            descriptor: *desc,
            pixels: Vec::with_capacity(capacity),
            rows_written: 0,
        });
        Ok(())
    }

    fn write_row(&mut self, row: &[u8], _sink: &mut dyn Sink) -> Result<()> {
        if let Some(animator) = self.animator.as_mut() {
            return animator.write_row(row);
        }
        let Some(state) = self.state.as_mut() else {
            return Err(PixelsError::invalid_argument(
                "row",
                "write_row called before write_header",
            ));
        };
        let expected = state.descriptor.row_bytes();
        if row.len() != expected {
            return Err(PixelsError::invalid_argument(
                "row",
                format!("row is {} bytes, expected {expected}", row.len()),
            ));
        }
        if state.rows_written >= state.descriptor.height {
            return Err(PixelsError::invalid_argument(
                "row",
                format!("more than {} rows written", state.descriptor.height),
            ));
        }
        state.pixels.extend_from_slice(row);
        state.rows_written += 1;
        Ok(())
    }

    fn finish(&mut self, sink: &mut dyn Sink) -> Result<()> {
        let cancel = self.cancel.clone();
        cancel.scope(|| {
            if let Some(animator) = self.animator.as_mut() {
                let codestream = animator.finish()?;
                return crate::animate::deliver(
                    &codestream,
                    self.exif.as_deref(),
                    self.xmp.as_deref(),
                    sink,
                );
            }
            let Some(state) = self.state.as_ref() else {
                return Err(PixelsError::invalid_argument(
                    "sink",
                    "finish called before write_header",
                ));
            };
            if state.rows_written < state.descriptor.height {
                return Err(PixelsError::malformed(
                    "jxl",
                    format!(
                        "{} of {} rows were written",
                        state.rows_written, state.descriptor.height
                    ),
                ));
            }
            let bytes = match self.distance {
                Some(distance) if !state.descriptor.pixel.layout().has_alpha() => {
                    encode_lossy(&state.descriptor, &state.pixels, distance)?
                }
                _ => encode(&state.descriptor, &state.pixels)?,
            };
            let bytes = if self.exif.is_some() || self.xmp.is_some() {
                contained(&bytes, self.exif.as_deref(), self.xmp.as_deref())
            } else {
                bytes
            };
            sink.write_all(&bytes)?;
            sink.flush()
        })
    }

    fn set_cancel(&mut self, cancel: otf_pixels_core::Cancel) {
        self.cancel = cancel;
    }
}
