//! The PNG decoder.
//!
//! # Laziness
//!
//! Construction reads the chunks up to the first `IDAT` and stops at its
//! header, so the descriptor and orientation are known without touching pixel
//! data (SPEC §Guarantees 3). Everything that changes how a pixel is read or
//! shown — `PLTE`, `tRNS`, `eXIf` — precedes `IDAT` (§5.6), so nothing found
//! later can revise them. The image data is read on the first
//! [`Decoder::read_row`].
//!
//! # Memory
//!
//! A non-interlaced PNG **streams**: chunks are walked one piece at a time,
//! inflate decodes one scanline at a time into a buffer of exactly its size,
//! and each scanline is unfiltered and expanded as it arrives. Peak memory is
//! two scanlines plus the 32 KiB inflate window and a read buffer — none of
//! which grow with image height, or with how far the compressed data expands.
//! That is what makes SPEC §Guarantees 1 true for PNG rather than merely
//! claimed.
//!
//! Interlaced PNG is **internally buffered**, as SPEC §Formats says: Adam7
//! scatters each pass across the whole image, so no row is final until every
//! pass has been read. That is ADR-0005's stated allowance for formats that
//! leave no choice. The passes are inflated by the scanline too, so what is
//! held is the image, never the compressed data or the filtered passes.

use otf_pixels_core::{
    Background, Codec, Comment, DecodeCapability, Decoder, Density, Format, ImageDescriptor,
    Limits, Orientation, PixelFormat, PixelsError, ResolutionUnit, Result, Source, SourceInfo,
};

use crate::format::{
    ChunkReader, ChunkStream, ColorType, Filter, Header, SIGNATURE, adam7_pass_size,
    adam7_position, unfilter,
};
use otf_compress::{Status, ZlibStream, zlib_decompress};

/// The specification's cap on a `PLTE` chunk: 256 entries of three bytes.
const MAX_PLTE: usize = 256 * 3;
/// The largest `tRNS` chunk any colour type permits: 256 palette alphas.
const MAX_TRNS: usize = 256;
/// How much compressed data is pulled from the source per refill.
const READ_CHUNK: usize = 64 * 1024;
/// How much of an `eXIf` chunk is read looking for the orientation.
///
/// The tag lives in the first directory, which writers put at the front; the
/// rest is typically a thumbnail. A tag beyond this is not found, which is
/// metadata declined rather than an image refused.
const EXIF_PREFIX: usize = 64 * 1024;

/// The largest ICC profile accepted, compressed or not. Real profiles run
/// from a few hundred bytes (matrix/TRC) to a megabyte or two (LUT-based); a
/// larger `iCCP` is declined as metadata, not refused as an image.
const MAX_ICC: usize = 4 << 20;

/// Transparency from a `tRNS` chunk (§11.3.2.1).
#[derive(Debug, Clone)]
enum Transparency {
    /// One transparent grey level, in the image's bit depth.
    Gray(u16),
    /// One transparent RGB triple, in the image's bit depth.
    Rgb(u16, u16, u16),
    /// Per-palette-entry alpha; entries beyond the list are opaque.
    Palette(Vec<u8>),
}

/// The profile in an `iCCP` payload (§11.3.3.3): a 1-79 byte name, a NUL,
/// compression method 0, and the zlib-compressed profile.
fn parse_iccp(data: &[u8]) -> Option<Vec<u8>> {
    let nul = data
        .iter()
        .position(|&b| b == 0)
        .filter(|&n| (1..=79).contains(&n))?;
    let (&method, compressed) = data.get(nul + 1..)?.split_first()?;
    if method != 0 {
        return None;
    }
    zlib_decompress(compressed, MAX_ICC).ok()
}

/// The largest text chunk read, compressed or not; a larger one is skipped.
const MAX_TEXT: usize = 1 << 20;

/// The XMP keyword (XMP specification part 3, §1.1.5).
const XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp";

/// A `tEXt`, `zTXt` or `iTXt` payload (§11.3.4) as its keyword and text,
/// Latin-1 for the first two and UTF-8 for `iTXt`.
fn parse_text(kind: &[u8; 4], data: &[u8]) -> Option<(Vec<u8>, String)> {
    let nul = data
        .iter()
        .position(|&b| b == 0)
        .filter(|&n| (1..=79).contains(&n))?;
    let keyword = data.get(..nul)?.to_vec();
    let rest = data.get(nul + 1..)?;
    let latin1 = |b: &[u8]| b.iter().map(|&c| char::from(c)).collect::<String>();
    match kind {
        b"tEXt" => Some((keyword, latin1(rest))),
        b"zTXt" => {
            let (&method, compressed) = rest.split_first()?;
            (method == 0).then_some(())?;
            Some((
                keyword,
                latin1(&zlib_decompress(compressed, MAX_TEXT).ok()?),
            ))
        }
        _ => {
            let (&compressed, rest) = rest.split_first()?;
            let (&method, rest) = rest.split_first()?;
            let lang = rest.iter().position(|&b| b == 0)?;
            let rest = rest.get(lang + 1..)?;
            let translated = rest.iter().position(|&b| b == 0)?;
            let text = rest.get(translated + 1..)?;
            let text = if compressed == 1 {
                (method == 0).then_some(())?;
                zlib_decompress(text, MAX_TEXT).ok()?
            } else {
                text.to_vec()
            };
            Some((keyword, String::from_utf8(text).ok()?))
        }
    }
}

/// Up to `cap + 1` bytes of the open chunk's payload, the rest skipped and
/// the chunk closed; one byte past the cap tells an oversized chunk apart.
fn read_capped<S: Source>(chunks: &mut ChunkStream<S>, cap: usize) -> Result<Vec<u8>> {
    let mut data = vec![0_u8; cap + 1];
    let mut filled = 0;
    while let Some(rest) = data.get_mut(filled..).filter(|r| !r.is_empty()) {
        match chunks.read_payload(rest)? {
            0 => break,
            n => filled += n,
        }
    }
    data.truncate(filled);
    chunks.skip_payload()?;
    chunks.close()?;
    Ok(data)
}

/// Decodes a PNG stream.
#[derive(Debug)]
pub struct PngDecoder<S: Source> {
    header: Header,
    descriptor: ImageDescriptor,
    /// Everything read before the image data, until a decode path takes it.
    prelude: Option<Prelude<S>>,
    orientation: Orientation,
    /// The `eXIf` block, if it fit in [`EXIF_PREFIX`].
    exif: Option<Vec<u8>>,
    /// The `iCCP` profile, decompressed; dropped when `cICP` is present.
    icc: Option<Vec<u8>>,
    /// The `cICP` colour encoding (PNG third edition, §11.3.2.6).
    cicp: Option<otf_pixels_core::ColourEncoding>,
    /// The XMP packet from an `iTXt` chunk.
    xmp: Option<Vec<u8>>,
    /// Density, background, text and the rest of what the header says.
    info: SourceInfo,
    /// The decoded image in output format, produced on first row read.
    ///
    /// Only used by the interlaced path; a non-interlaced image never
    /// materializes here.
    raster: Option<Vec<u8>>,
    /// Per-row state for the non-interlaced streaming path.
    stream: Option<Box<Streaming<S>>>,
    row: u32,
}

/// The chunks before the image data, and the stream left at the first `IDAT`.
#[derive(Debug)]
struct Prelude<S: Source> {
    /// Positioned inside the first `IDAT`, its payload unread.
    chunks: ChunkStream<S>,
    palette: Option<Vec<[u8; 3]>>,
    transparency: Option<Transparency>,
}

/// Everything the streaming path carries between rows.
///
/// This is the whole memory cost of decoding a non-interlaced PNG: two
/// scanlines, the inflate window, and one read buffer — none of which grow
/// with image height.
#[derive(Debug)]
struct Streaming<S: Source> {
    chunks: ChunkStream<S>,
    zlib: ZlibStream,
    /// Compressed bytes read from the source, of which `waiting` are still
    /// to be inflated.
    input: Vec<u8>,
    waiting: std::ops::Range<usize>,
    /// What `zlib` said it needs next: only when that is input is all of
    /// `waiting` used.
    wants: Status,
    /// The scanline being inflated: its filter byte, then its samples.
    line: Vec<u8>,
    /// The previous reconstructed scanline, which filters predict from.
    previous: Vec<u8>,
    palette: Option<Vec<[u8; 3]>>,
    transparency: Option<Transparency>,
    /// Set once `IEND` is reached.
    input_done: bool,
}

impl<S: Source> PngDecoder<S> {
    /// Parse the signature, `IHDR` and every chunk before the image data.
    ///
    /// # Errors
    ///
    /// Returns [`PixelsError::Malformed`] for a bad signature, header or
    /// pre-`IDAT` chunk, or [`PixelsError::LimitExceeded`] if the dimensions
    /// exceed `limits`.
    pub fn new(mut source: S, limits: Limits) -> Result<Self> {
        // Signature plus a complete IHDR chunk: 8 + 4 + 4 + 13 + 4.
        let mut prefix = vec![0_u8; 33];
        source.read_exact(&mut prefix)?;

        let mut reader = ChunkReader::new(&prefix)?;
        let chunk = reader.next_chunk()?;
        if !chunk.is(b"IHDR") {
            return Err(PixelsError::malformed(
                "png",
                format!("first chunk must be IHDR, got `{}`", chunk.name()),
            ));
        }
        let header = Header::parse(&chunk.data, &limits)?;

        let mut chunks = ChunkStream::new(source);
        let mut palette: Option<Vec<[u8; 3]>> = None;
        let mut transparency: Option<Transparency> = None;
        let mut orientation = None;
        let mut exif: Option<Vec<u8>> = None;
        let mut icc = None;
        let mut cicp = None;
        let mut xmp = None;
        let mut info = SourceInfo::default();
        let mut background_index = None;
        loop {
            let kind = chunks.open_next()?;
            match &kind {
                b"IHDR" => {
                    return Err(PixelsError::malformed("png", "more than one IHDR"));
                }
                b"PLTE" => {
                    let data = chunks.read_payload_to_end(MAX_PLTE)?;
                    palette = Some(parse_plte(&data)?);
                    chunks.close()?;
                }
                b"tRNS" => {
                    let data = chunks.read_payload_to_end(MAX_TRNS)?;
                    transparency = Some(parse_trns(&data, header.color_type)?);
                    chunks.close()?;
                }
                b"eXIf" => {
                    // One byte past the cap tells a block too large to keep
                    // apart from one that fits.
                    let mut block = vec![0_u8; EXIF_PREFIX + 1];
                    let mut filled = 0;
                    while let Some(rest) = block.get_mut(filled..).filter(|r| !r.is_empty()) {
                        match chunks.read_payload(rest)? {
                            0 => break,
                            n => filled += n,
                        }
                    }
                    block.truncate(filled);
                    chunks.skip_payload()?;
                    chunks.close()?;
                    // The first one wins; §11.3.6.1 permits only one.
                    orientation = orientation.or_else(|| Orientation::from_exif_block(&block));
                    if exif.is_none() && filled <= EXIF_PREFIX {
                        let bare = block.strip_prefix(b"Exif\0\0").unwrap_or(&block);
                        exif = Some(bare.to_vec());
                    }
                }
                b"iCCP" => {
                    // One byte past the cap tells an oversized chunk apart.
                    let mut data = vec![0_u8; MAX_ICC + 1];
                    let mut filled = 0;
                    while let Some(rest) = data.get_mut(filled..).filter(|r| !r.is_empty()) {
                        match chunks.read_payload(rest)? {
                            0 => break,
                            n => filled += n,
                        }
                    }
                    data.truncate(filled);
                    chunks.skip_payload()?;
                    chunks.close()?;
                    // §11.3.3.3 permits one; a broken or oversized one is
                    // dropped.
                    if filled <= MAX_ICC {
                        icc = icc.or_else(|| parse_iccp(&data));
                    }
                }
                b"cICP" => {
                    let data = read_capped(&mut chunks, 4)?;
                    // Matrix 0 (RGB) is the only one PNG allows; a chunk
                    // that is malformed or names unknown primaries is
                    // ignored, as metadata is.
                    if let [primaries, transfer, 0, _] = data[..] {
                        cicp = cicp.or_else(|| {
                            otf_pixels_core::ColourEncoding::from_cicp(
                                u16::from(primaries),
                                u16::from(transfer),
                            )
                        });
                    }
                }
                kind @ (b"tEXt" | b"zTXt" | b"iTXt") => {
                    let kind = *kind;
                    let data = read_capped(&mut chunks, MAX_TEXT)?;
                    // Unreadable text is metadata lost, not an image refused.
                    if let Some((keyword, text)) = (data.len() <= MAX_TEXT)
                        .then(|| parse_text(&kind, &data))
                        .flatten()
                    {
                        if keyword == XMP_KEYWORD {
                            xmp = xmp.or(Some(text.into_bytes()));
                        } else {
                            info.comments.push(Comment {
                                keyword: keyword.iter().map(|&c| char::from(c)).collect(),
                                text,
                            });
                        }
                    }
                }
                b"pHYs" => {
                    let data = read_capped(&mut chunks, 9)?;
                    if let [x0, x1, x2, x3, y0, y1, y2, y3, 1] = data[..] {
                        // Pixels per metre, reported per centimetre.
                        let x = f64::from(u32::from_be_bytes([x0, x1, x2, x3])) / 100.0;
                        let y = f64::from(u32::from_be_bytes([y0, y1, y2, y3])) / 100.0;
                        info.density = Some(Density {
                            x,
                            y,
                            unit: ResolutionUnit::Centimetre,
                        });
                    }
                }
                b"bKGD" => {
                    let data = read_capped(&mut chunks, 6)?;
                    let word = |i: usize| {
                        data.get(i..i + 2)
                            .and_then(|b| <[u8; 2]>::try_from(b).ok())
                            .map(u16::from_be_bytes)
                    };
                    info.background = match data.len() {
                        1 => {
                            background_index = data.first().copied();
                            None
                        }
                        2 => word(0).map(Background::Grey),
                        6 => match (word(0), word(2), word(4)) {
                            (Some(r), Some(g), Some(b)) => Some(Background::Rgb(r, g, b)),
                            _ => None,
                        },
                        _ => None,
                    };
                }
                b"IDAT" => break,
                b"IEND" => {
                    return Err(PixelsError::malformed("png", "no IDAT data"));
                }
                _ => {
                    if !chunks.is_ancillary() {
                        return Err(PixelsError::malformed(
                            "png",
                            format!("unknown critical chunk `{}`", chunks.name()),
                        ));
                    }
                    chunks.skip_payload()?;
                    chunks.close()?;
                }
            }
        }

        if header.color_type == ColorType::Palette && palette.is_none() {
            return Err(PixelsError::malformed(
                "png",
                "palette image has no PLTE chunk",
            ));
        }
        let descriptor = header.descriptor(transparency.is_some(), &limits)?;
        if let (Some(i), Some(entries)) = (background_index, &palette) {
            info.background = entries
                .get(usize::from(i))
                .map(|&[r, g, b]| Background::Rgb(r.into(), g.into(), b.into()));
        }
        info.progressive = header.interlaced;
        info.palette = header.color_type == ColorType::Palette;
        info.bits_per_sample = Some(header.bit_depth);

        Ok(Self {
            header,
            descriptor,
            prelude: Some(Prelude {
                chunks,
                palette,
                transparency,
            }),
            orientation: orientation.unwrap_or_default(),
            // §11.3.2.6: with `cICP` present, `iCCP` is to be ignored.
            icc: if cicp.is_some() { None } else { icc },
            cicp,
            exif,
            xmp,
            info,
            raster: None,
            stream: None,
            row: 0,
        })
    }

    /// The parsed header.
    #[must_use]
    pub const fn header(&self) -> Header {
        self.header
    }

    /// Start the streaming path from where construction stopped.
    fn begin_streaming(&mut self) -> Result<Streaming<S>> {
        let Some(Prelude {
            chunks,
            palette,
            transparency,
        }) = self.prelude.take()
        else {
            return Err(PixelsError::graph("png source was already consumed"));
        };

        let row_bytes = self.header.row_bytes(self.header.width);
        Ok(Streaming {
            chunks,
            // The limit is the exact filtered size the header implies, which
            // is what makes a decompression bomb a malformed-input error.
            zlib: ZlibStream::new(self.header.filtered_size()),
            input: vec![0_u8; READ_CHUNK],
            waiting: 0..0,
            wants: Status::NeedsInput,
            line: Vec::new(),
            previous: vec![0_u8; row_bytes],
            palette,
            transparency,
            input_done: false,
        })
    }

    /// Read the rest of the stream and produce the output-format raster, for
    /// interlaced images.
    ///
    /// Each Adam7 pass is an independent filtered raster, whose pixels are
    /// scattered into their positions in the full image as each of its
    /// scanlines arrives.
    fn decode_image(&mut self) -> Result<Vec<u8>> {
        let mut stream = self.begin_streaming()?;
        let stride = self.header.filter_stride();
        let full_row = self.header.row_bytes(self.header.width);
        let mut samples = Vec::new();
        for pass in 0..7 {
            let (pass_width, pass_height) =
                adam7_pass_size(pass, self.header.width, self.header.height);
            if pass_width == 0 || pass_height == 0 {
                continue;
            }
            let pass_row = self.header.row_bytes(pass_width);
            stream.previous.clear();
            stream.previous.resize(pass_row, 0);
            for y in 0..pass_height {
                let current = stream.next_scanline(pass_row, stride)?;
                // Not before there is data to put in it.
                if samples.is_empty() {
                    samples = vec![0_u8; self.header.height as usize * full_row];
                }
                for x in 0..pass_width {
                    let (image_x, image_y) = adam7_position(pass, x, y);
                    copy_pixel_bits(
                        &current,
                        x as usize,
                        &mut samples,
                        image_y as usize * full_row,
                        image_x as usize,
                        self.header.bits_per_pixel(),
                    );
                }
            }
        }
        stream.finalize()?;
        self.expand(
            &samples,
            stream.palette.as_deref(),
            stream.transparency.as_ref(),
        )
    }

    /// Convert unfiltered PNG samples into the engine's output format.
    fn expand(
        &self,
        samples: &[u8],
        palette: Option<&[[u8; 3]]>,
        transparency: Option<&Transparency>,
    ) -> Result<Vec<u8>> {
        let height = self.header.height as usize;
        let row_bytes = self.header.row_bytes(self.header.width);
        let out_row = self.descriptor.row_bytes();
        let mut out = vec![0_u8; height * out_row];

        for y in 0..height {
            let row = samples
                .get(y * row_bytes..(y + 1) * row_bytes)
                .ok_or_else(|| PixelsError::malformed("png", "sample row missing"))?;
            let Some(slot) = out.get_mut(y * out_row..(y + 1) * out_row) else {
                return Err(PixelsError::graph("output row is missing"));
            };
            self.expand_row(row, palette, transparency, slot)?;
        }
        Ok(out)
    }

    /// Convert one unfiltered PNG scanline into the engine's output format.
    ///
    /// Shared by both paths: the streaming one calls it per scanline as it
    /// arrives, the interlaced one per row of the deinterlaced raster. Having
    /// one implementation is what makes "interlaced and non-interlaced decode
    /// identically" a structural fact rather than a coincidence.
    fn expand_row(
        &self,
        samples: &[u8],
        palette: Option<&[[u8; 3]]>,
        transparency: Option<&Transparency>,
        out: &mut [u8],
    ) -> Result<()> {
        let format = self.descriptor.pixel;
        let width = self.header.width as usize;
        let depth = self.header.bit_depth;
        let channels = self.header.color_type.channels();
        let max = ((1_u32 << depth) - 1) as u16;

        if depth == 8 {
            // 8-bit samples already in the output layout are the common
            // case, and the per-pixel conversion below is the identity for
            // them (`scale8` of an 8-bit value is that value).
            let same_layout = matches!(
                (self.header.color_type, format),
                (ColorType::Rgb, PixelFormat::Rgb8)
                    | (ColorType::Rgba, PixelFormat::Rgba8)
                    | (ColorType::Grayscale, PixelFormat::Gray8)
                    | (ColorType::GrayscaleAlpha, PixelFormat::GrayA8)
            );
            if same_layout && samples.len() == out.len() {
                out.copy_from_slice(samples);
                return Ok(());
            }
            if matches!(self.header.color_type, ColorType::Palette) {
                return expand_palette_row(samples, format, palette, transparency, out);
            }
        }

        let mut at = 0;
        for x in 0..width {
            let mut channel = [0_u16; 4];
            for (c, slot) in channel.iter_mut().take(channels).enumerate() {
                *slot = read_sample(samples, x * channels + c, depth);
            }
            write_pixel(
                out,
                &mut at,
                format,
                self.header.color_type,
                &channel,
                depth,
                max,
                palette,
                transparency,
            )?;
        }
        Ok(())
    }

    /// The buffered path, used for interlaced images.
    fn read_row_buffered(&mut self, out: &mut [u8]) -> Result<()> {
        if self.raster.is_none() {
            self.raster = Some(self.decode_image()?);
        }
        let Some(raster) = self.raster.as_ref() else {
            return Err(PixelsError::graph("raster vanished after decoding"));
        };
        if self.row >= self.descriptor.height {
            return Err(PixelsError::invalid_argument(
                "out",
                format!("all {} rows have already been read", self.descriptor.height),
            ));
        }
        let row_bytes = self.descriptor.row_bytes();
        if out.len() != row_bytes {
            return Err(PixelsError::invalid_argument(
                "out",
                format!("row buffer is {} bytes, expected {row_bytes}", out.len()),
            ));
        }
        let start = self.row as usize * row_bytes;
        let row = raster
            .get(start..start + row_bytes)
            .ok_or_else(|| PixelsError::malformed("png", "decoded raster is short"))?;
        out.copy_from_slice(row);
        self.row += 1;
        Ok(())
    }
}

impl<S: Source> Streaming<S> {
    /// Read more compressed bytes into `input`, once all before are used.
    ///
    /// Returns `false` once `IEND` is reached, so a caller asking for a
    /// scanline that never arrives gets a truncation error rather than a hang.
    fn refill(&mut self) -> Result<bool> {
        // An IDAT boundary or a run of ancillary chunks can legitimately
        // yield nothing, so one pass is not enough.
        while !self.input_done {
            let read = self.chunks.read_payload(&mut self.input)?;
            if read > 0 {
                self.waiting = 0..read;
                return Ok(true);
            }
            self.chunks.close()?;
            // Find the next IDAT, skipping whatever sits between them.
            loop {
                let kind = self.chunks.open_next()?;
                match &kind {
                    b"IDAT" => break,
                    b"IEND" => {
                        // Closed, not just recognised: IEND carries a CRC
                        // like any other chunk, and a stream truncated
                        // inside it is still a truncated stream.
                        self.chunks.skip_payload()?;
                        self.chunks.close()?;
                        self.input_done = true;
                        break;
                    }
                    _ => {
                        // Unknown critical chunks mean the image cannot be
                        // rendered correctly; ancillary ones are skipped
                        // (§5.4).
                        if !self.chunks.is_ancillary() {
                            return Err(PixelsError::malformed(
                                "png",
                                format!("unknown critical chunk `{}`", self.chunks.name()),
                            ));
                        }
                        self.chunks.skip_payload()?;
                        self.chunks.close()?;
                    }
                }
            }
        }
        Ok(false)
    }

    /// Inflate into `out` until it is full or the image data ends; returns
    /// how much of it was filled.
    ///
    /// However far the data expands, no more of it is decoded than fits: what
    /// is left stays compressed for the next call.
    fn inflate(&mut self, out: &mut [u8]) -> Result<usize> {
        let mut filled = 0;
        while filled < out.len() {
            if self.wants == Status::Finished {
                // What `IDAT` data follows is ignored, but the chunks are
                // still checked, up to `IEND`.
                while self.refill()? {}
                break;
            }
            if self.wants == Status::NeedsInput && !self.refill()? {
                // An error, as the stream stopped short.
                self.zlib.finish().map_err(crate::compress_error)?;
                break;
            }
            let step = self
                .zlib
                .decode_into(
                    self.input.get(self.waiting.clone()).unwrap_or(&[]),
                    out.get_mut(filled..).unwrap_or(&mut []),
                )
                .map_err(crate::compress_error)?;
            self.waiting.start += step.consumed;
            filled += step.produced;
            self.wants = step.status;
        }
        Ok(filled)
    }

    /// Consume whatever follows the last scanline, so the stream is verified.
    ///
    /// The zlib Adler-32 and the trailing `IEND` both sit *after* the final
    /// row. A caller that stops reading at the last row would otherwise never
    /// reach them, and a corrupt checksum would pass unnoticed — which is
    /// exactly what PngSuite's `xcsn0g01` checks.
    fn finalize(&mut self) -> Result<()> {
        // Every byte the limit allows is in a scanline by now, so a byte more
        // is the limit's error.
        if self.inflate(&mut [0])? > 0 {
            return Err(PixelsError::malformed(
                "png",
                "image data continues after the last scanline",
            ));
        }
        Ok(())
    }

    /// Reconstruct the next scanline, returning it in PNG sample layout.
    fn next_scanline(&mut self, row_bytes: usize, stride: usize) -> Result<Vec<u8>> {
        let mut line = std::mem::take(&mut self.line);
        line.resize(row_bytes + 1, 0);
        let filled = self.inflate(&mut line)?;
        let (Some((&filter, samples)), true) = (line.split_first(), filled == line.len()) else {
            return Err(PixelsError::malformed(
                "png",
                "image data ends before the last scanline",
            ));
        };
        let filter = Filter::from_byte(filter)?;
        let mut current = samples.to_vec();
        self.line = line;

        unfilter(filter, &mut current, &self.previous, stride)?;
        self.previous.clear();
        self.previous.extend_from_slice(&current);
        Ok(current)
    }
}

/// Parse a `PLTE` payload into RGB triples.
fn parse_plte(data: &[u8]) -> Result<Vec<[u8; 3]>> {
    if !data.len().is_multiple_of(3) || data.is_empty() {
        return Err(PixelsError::malformed(
            "png",
            format!("PLTE length {} is not a positive multiple of 3", data.len()),
        ));
    }
    if data.len() / 3 > 256 {
        return Err(PixelsError::malformed(
            "png",
            "PLTE has more than 256 entries",
        ));
    }
    Ok(data
        .chunks_exact(3)
        .map(|rgb| {
            [
                rgb.first().copied().unwrap_or(0),
                rgb.get(1).copied().unwrap_or(0),
                rgb.get(2).copied().unwrap_or(0),
            ]
        })
        .collect())
}

/// Copy one pixel's bits between rasters, handling sub-byte depths.
fn copy_pixel_bits(
    source_row: &[u8],
    source_x: usize,
    out: &mut [u8],
    row_start: usize,
    dest_x: usize,
    bits_per_pixel: usize,
) {
    if bits_per_pixel >= 8 {
        let bytes = bits_per_pixel / 8;
        for byte in 0..bytes {
            let value = source_row
                .get(source_x * bytes + byte)
                .copied()
                .unwrap_or(0);
            if let Some(slot) = out.get_mut(row_start + dest_x * bytes + byte) {
                *slot = value;
            }
        }
        return;
    }
    // Sub-byte: read the packed field and write it at the destination offset.
    let value = read_bits(source_row, source_x, bits_per_pixel);
    write_bits(out, row_start, dest_x, bits_per_pixel, value);
}

/// Read a packed sub-byte field, most-significant-first within each byte.
fn read_bits(row: &[u8], index: usize, bits: usize) -> u8 {
    let per_byte = 8 / bits;
    let byte = row.get(index / per_byte).copied().unwrap_or(0);
    let shift = 8 - bits * (index % per_byte + 1);
    (byte >> shift) & ((1 << bits) - 1) as u8
}

/// Write a packed sub-byte field.
fn write_bits(out: &mut [u8], row_start: usize, index: usize, bits: usize, value: u8) {
    let per_byte = 8 / bits;
    let offset = row_start + index / per_byte;
    let shift = 8 - bits * (index % per_byte + 1);
    let mask = ((1 << bits) - 1) as u8;
    if let Some(slot) = out.get_mut(offset) {
        *slot = (*slot & !(mask << shift)) | ((value & mask) << shift);
    }
}

/// Read sample `index` of a row at `depth` bits.
fn read_sample(row: &[u8], index: usize, depth: u8) -> u16 {
    match depth {
        16 => {
            // PNG samples are big-endian (§7.1).
            let high = row.get(index * 2).copied().unwrap_or(0);
            let low = row.get(index * 2 + 1).copied().unwrap_or(0);
            u16::from_be_bytes([high, low])
        }
        8 => u16::from(row.get(index).copied().unwrap_or(0)),
        bits => u16::from(read_bits(row, index, bits as usize)),
    }
}

/// Scale a sample from `max` to the full 8-bit range.
///
/// The spec's rule: the value is replicated, not shifted, so 1-bit 1 becomes
/// 255 rather than 128 (§13.13).
const fn scale8(value: u16, max: u16) -> u8 {
    if max == 0 {
        return 0;
    }
    ((value as u32 * 255 + max as u32 / 2) / max as u32) as u8
}

/// Expand one row of 8-bit palette indices, a byte per pixel.
///
/// The per-pixel path handles this too; this one looks each index up once
/// and writes the entry whole, with the same errors.
fn expand_palette_row(
    indices: &[u8],
    format: PixelFormat,
    palette: Option<&[[u8; 3]]>,
    transparency: Option<&Transparency>,
    out: &mut [u8],
) -> Result<()> {
    let entries =
        palette.ok_or_else(|| PixelsError::malformed("png", "palette image without a palette"))?;
    let alphas = match transparency {
        Some(Transparency::Palette(alphas)) => alphas.as_slice(),
        _ => &[],
    };
    let channels = if format == PixelFormat::Rgba8 { 4 } else { 3 };
    for (&index, pixel) in indices.iter().zip(out.chunks_exact_mut(channels)) {
        let index = index as usize;
        let rgb = entries.get(index).ok_or_else(|| {
            PixelsError::malformed(
                "png",
                format!(
                    "palette index {index} is beyond the {}-entry palette",
                    entries.len()
                ),
            )
        })?;
        for (slot, &value) in pixel.iter_mut().zip(rgb) {
            *slot = value;
        }
        if let Some(alpha) = pixel.get_mut(3) {
            // Entries past the tRNS list are fully opaque.
            *alpha = alphas.get(index).copied().unwrap_or(255);
        }
    }
    Ok(())
}

/// Write one output pixel, converting from PNG's layout.
#[allow(
    clippy::too_many_arguments,
    reason = "one pixel conversion needs all of it"
)]
fn write_pixel(
    out: &mut [u8],
    at: &mut usize,
    format: PixelFormat,
    color_type: ColorType,
    channel: &[u16; 4],
    depth: u8,
    max: u16,
    palette: Option<&[[u8; 3]]>,
    transparency: Option<&Transparency>,
) -> Result<()> {
    /// Append one byte.
    fn push(out: &mut [u8], at: &mut usize, value: u8) {
        if let Some(slot) = out.get_mut(*at) {
            *slot = value;
        }
        *at += 1;
    }
    /// Append one native-endian 16-bit sample.
    fn push16(out: &mut [u8], at: &mut usize, value: u16) {
        for byte in value.to_ne_bytes() {
            push(out, at, byte);
        }
    }

    match color_type {
        ColorType::Palette => {
            let index = channel[0] as usize;
            let entries = palette
                .ok_or_else(|| PixelsError::malformed("png", "palette image without a palette"))?;
            let rgb = entries.get(index).copied().ok_or_else(|| {
                PixelsError::malformed(
                    "png",
                    format!(
                        "palette index {index} is beyond the {}-entry palette",
                        entries.len()
                    ),
                )
            })?;
            push(out, at, rgb[0]);
            push(out, at, rgb[1]);
            push(out, at, rgb[2]);
            if format == PixelFormat::Rgba8 {
                let alpha = match transparency {
                    Some(Transparency::Palette(alphas)) => {
                        // Entries past the tRNS list are fully opaque.
                        alphas.get(index).copied().unwrap_or(255)
                    }
                    _ => 255,
                };
                push(out, at, alpha);
            }
        }
        ColorType::Grayscale => {
            let transparent =
                matches!(transparency, Some(Transparency::Gray(key)) if *key == channel[0]);
            match format {
                PixelFormat::Gray8 => push(out, at, scale8(channel[0], max)),
                PixelFormat::Gray16 => push16(out, at, channel[0]),
                PixelFormat::GrayA8 => {
                    push(out, at, scale8(channel[0], max));
                    push(out, at, if transparent { 0 } else { 255 });
                }
                PixelFormat::Rgba16 => {
                    let value = if depth == 16 {
                        channel[0]
                    } else {
                        channel[0] * 257
                    };
                    push16(out, at, value);
                    push16(out, at, value);
                    push16(out, at, value);
                    push16(out, at, if transparent { 0 } else { u16::MAX });
                }
                other => {
                    return Err(PixelsError::unsupported(format!(
                        "greyscale cannot be written as {other}"
                    )));
                }
            }
        }
        ColorType::GrayscaleAlpha => match format {
            PixelFormat::GrayA8 => {
                push(out, at, scale8(channel[0], max));
                push(out, at, scale8(channel[1], max));
            }
            PixelFormat::Rgba16 => {
                push16(out, at, channel[0]);
                push16(out, at, channel[0]);
                push16(out, at, channel[0]);
                push16(out, at, channel[1]);
            }
            other => {
                return Err(PixelsError::unsupported(format!(
                    "grey+alpha cannot be written as {other}"
                )));
            }
        },
        ColorType::Rgb => {
            let transparent = matches!(
                transparency,
                Some(Transparency::Rgb(r, g, b))
                    if *r == channel[0] && *g == channel[1] && *b == channel[2]
            );
            match format {
                PixelFormat::Rgb8 => {
                    for &value in channel.iter().take(3) {
                        push(out, at, scale8(value, max));
                    }
                }
                PixelFormat::Rgb16 => {
                    for &value in channel.iter().take(3) {
                        push16(out, at, value);
                    }
                }
                PixelFormat::Rgba8 => {
                    for &value in channel.iter().take(3) {
                        push(out, at, scale8(value, max));
                    }
                    push(out, at, if transparent { 0 } else { 255 });
                }
                PixelFormat::Rgba16 => {
                    for &value in channel.iter().take(3) {
                        push16(out, at, value);
                    }
                    push16(out, at, if transparent { 0 } else { u16::MAX });
                }
                other => {
                    return Err(PixelsError::unsupported(format!(
                        "RGB cannot be written as {other}"
                    )));
                }
            }
        }
        ColorType::Rgba => match format {
            PixelFormat::Rgba8 => {
                for &value in channel {
                    push(out, at, scale8(value, max));
                }
            }
            PixelFormat::Rgba16 => {
                for &value in channel {
                    push16(out, at, value);
                }
            }
            other => {
                return Err(PixelsError::unsupported(format!(
                    "RGBA cannot be written as {other}"
                )));
            }
        },
    }
    Ok(())
}

/// Parse a `tRNS` payload for `color_type`.
fn parse_trns(data: &[u8], color_type: ColorType) -> Result<Transparency> {
    /// Read a big-endian `u16` at `offset`.
    fn be16(data: &[u8], offset: usize) -> u16 {
        u16::from_be_bytes([
            data.get(offset).copied().unwrap_or(0),
            data.get(offset + 1).copied().unwrap_or(0),
        ])
    }
    match color_type {
        ColorType::Grayscale => {
            if data.len() != 2 {
                return Err(PixelsError::malformed(
                    "png",
                    format!("greyscale tRNS must be 2 bytes, got {}", data.len()),
                ));
            }
            Ok(Transparency::Gray(be16(data, 0)))
        }
        ColorType::Rgb => {
            if data.len() != 6 {
                return Err(PixelsError::malformed(
                    "png",
                    format!("RGB tRNS must be 6 bytes, got {}", data.len()),
                ));
            }
            Ok(Transparency::Rgb(
                be16(data, 0),
                be16(data, 2),
                be16(data, 4),
            ))
        }
        ColorType::Palette => {
            if data.len() > 256 {
                return Err(PixelsError::malformed(
                    "png",
                    format!(
                        "palette tRNS has {} entries, over the 256 maximum",
                        data.len()
                    ),
                ));
            }
            Ok(Transparency::Palette(data.to_vec()))
        }
        // §11.3.2.1: tRNS is forbidden where alpha is already present.
        ColorType::GrayscaleAlpha | ColorType::Rgba => Err(PixelsError::malformed(
            "png",
            "tRNS is not allowed for colour types that already carry alpha",
        )),
    }
}

impl<S: Source + std::fmt::Debug> Decoder for PngDecoder<S> {
    fn descriptor(&self) -> ImageDescriptor {
        self.descriptor
    }

    /// From an `eXIf` chunk before the image data. One after it is not
    /// seen: by then the pipeline has been built, and §5.6 puts `eXIf` first.
    fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// From an `iCCP` chunk before the image data.
    fn icc_profile(&self) -> Option<&[u8]> {
        self.icc.as_deref()
    }

    /// From a `cICP` chunk before the image data.
    fn colour_encoding(&self) -> Option<otf_pixels_core::ColourEncoding> {
        self.cicp
    }

    /// The `eXIf` block, unless it was larger than 64 KiB.
    fn exif(&self) -> Option<&[u8]> {
        self.exif.as_deref()
    }

    /// From an `iTXt` chunk keyed `XML:com.adobe.xmp` before the image data.
    fn xmp(&self) -> Option<&[u8]> {
        self.xmp.as_deref()
    }

    /// Interlace, palette, bit depth, and `pHYs`, `bKGD` and text chunks
    /// before the image data.
    fn source_info(&self) -> SourceInfo {
        self.info.clone()
    }

    fn capability(&self) -> DecodeCapability {
        // The raster is fully materialized before the first row is served, so
        // any region could in principle be answered. Declaring `Sequential`
        // keeps the streaming contract of ADR-0005 and costs nothing, since
        // the scheduler pulls rows in order anyway.
        DecodeCapability::Sequential
    }

    fn read_row(&mut self, out: &mut [u8]) -> Result<()> {
        // Interlaced images need every pass before any row is final, so they
        // take the buffered path; everything else streams.
        if self.header.interlaced {
            return self.read_row_buffered(out);
        }
        if self.stream.is_none() {
            let started = self.begin_streaming()?;
            self.stream = Some(Box::new(started));
        }
        if self.row >= self.descriptor.height {
            return Err(PixelsError::invalid_argument(
                "out",
                format!("all {} rows have already been read", self.descriptor.height),
            ));
        }
        let row_bytes = self.descriptor.row_bytes();
        if out.len() != row_bytes {
            return Err(PixelsError::invalid_argument(
                "out",
                format!("row buffer is {} bytes, expected {row_bytes}", out.len()),
            ));
        }

        let sample_bytes = self.header.row_bytes(self.header.width);
        let stride = self.header.filter_stride();
        let Some(stream) = self.stream.as_mut() else {
            return Err(PixelsError::graph("png stream vanished after starting"));
        };
        let samples = stream.next_scanline(sample_bytes, stride)?;
        let Some(stream) = self.stream.as_deref() else {
            return Err(PixelsError::graph("png stream vanished after starting"));
        };
        self.expand_row(
            &samples,
            stream.palette.as_deref(),
            stream.transparency.as_ref(),
            out,
        )?;
        self.row += 1;

        // The checksum and IEND follow the last scanline, so the stream is
        // only fully verified once it has been read to its end.
        if self.row == self.descriptor.height
            && let Some(stream) = self.stream.as_mut()
        {
            stream.finalize()?;
        }
        Ok(())
    }
}

/// Whether `prefix` starts with the PNG signature.
///
/// Detection is by magic bytes only (SPEC §Formats).
#[must_use]
pub fn probe(prefix: &[u8]) -> bool {
    prefix.get(..8) == Some(&SIGNATURE[..])
}

/// The PNG entry in a sniffing registry.
///
/// Format detection is by magic bytes only (SPEC §Formats); PNG's eight-byte
/// signature is deliberately designed to survive — and detect — the transfer
/// corruptions its §5.2 enumerates, so there is nothing else worth consulting.
#[derive(Debug, Clone, Copy, Default)]
pub struct PngCodec;

impl Codec for PngCodec {
    fn format(&self) -> Format {
        Format::Png
    }

    fn magic_len(&self) -> usize {
        SIGNATURE.len()
    }

    fn probe(&self, prefix: &[u8]) -> bool {
        probe(prefix)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests operate on known-good values")]
mod tests {
    use super::*;
    use otf_compress::Crc32;

    /// A greyscale PNG of `width` by `height` whose filtered data is
    /// `filtered`, compressed and cut into `IDAT`s of `piece` bytes.
    fn png(width: u32, height: u32, interlaced: bool, filtered: &[u8], piece: usize) -> Vec<u8> {
        let mut compressed = crate::zlib_compress(filtered, crate::Level::BEST).unwrap();
        // Bytes after the stream, which are ignored.
        compressed.extend([1, 2, 3]);
        let mut out = SIGNATURE.to_vec();
        let mut chunk = |kind: &[u8; 4], payload: &[u8]| {
            out.extend(u32::try_from(payload.len()).unwrap().to_be_bytes());
            let body = [kind, payload].concat();
            out.extend(&body);
            out.extend(Crc32::of(&body).to_be_bytes());
        };
        let mut ihdr = [width.to_be_bytes(), height.to_be_bytes()].concat();
        ihdr.extend([8, 0, 0, 0, u8::from(interlaced)]);
        chunk(b"IHDR", &ihdr);
        for data in compressed.chunks(piece) {
            chunk(b"IDAT", data);
            chunk(b"IDAT", &[]);
        }
        chunk(b"IEND", &[]);
        out
    }

    fn decode(data: &[u8]) -> Result<Vec<u8>> {
        let mut decoder = PngDecoder::new(data, Limits::default())?;
        let row = decoder.descriptor().row_bytes();
        let mut out = vec![0; row * decoder.descriptor().height as usize];
        for line in out.chunks_mut(row) {
            decoder.read_row(line)?;
        }
        Ok(out)
    }

    /// Filtered data for a picture of zeros.
    fn blank(width: u32, height: u32, interlaced: bool) -> Vec<u8> {
        let header = Header::parse(
            &[
                &width.to_be_bytes()[..],
                &height.to_be_bytes(),
                &[8, 0, 0, 0, u8::from(interlaced)],
            ]
            .concat(),
            &Limits::default(),
        )
        .unwrap();
        vec![0; header.filtered_size()]
    }

    #[test]
    fn a_row_inflates_no_more_than_the_row() {
        // 16 MiB of zeros, whole in the first read of the source.
        let file = png(4096, 4096, false, &blank(4096, 4096, false), usize::MAX);
        assert!(file.len() < READ_CHUNK);
        let mut decoder = PngDecoder::new(&file[..], Limits::default()).unwrap();
        let mut row = vec![0; 4096];
        for _ in 0..3 {
            decoder.read_row(&mut row).unwrap();
            let stream = decoder.stream.as_ref().unwrap();
            assert_eq!(stream.line.len(), 4097);
            assert!(
                stream.waiting.len() > file.len() / 2,
                "the rest is still compressed: {:?} of {}",
                stream.waiting,
                file.len()
            );
        }
    }

    #[test]
    fn data_past_the_last_scanline_is_an_error() {
        for interlaced in [false, true] {
            let mut data = blank(9, 7, interlaced);
            assert_eq!(
                decode(&png(9, 7, interlaced, &data, usize::MAX)).unwrap(),
                [0; 63]
            );
            for extra in [1, 1 << 20] {
                let len = data.len();
                data.resize(len + extra, 0);
                let error = decode(&png(9, 7, interlaced, &data, usize::MAX)).unwrap_err();
                assert_eq!(error.code(), otf_pixels_core::ErrorCode::Malformed);
                data.truncate(len);
            }
            data.pop();
            let error = decode(&png(9, 7, interlaced, &data, usize::MAX)).unwrap_err();
            assert_eq!(error.code(), otf_pixels_core::ErrorCode::Malformed);
        }
    }

    #[test]
    fn pixels_do_not_depend_on_how_the_data_is_cut() {
        for interlaced in [false, true] {
            // Filter 0 or 1 at any place a scanline may start, then noise.
            let mut data = blank(40, 30, interlaced);
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = if i % 3 == 0 { 0 } else { 1 };
            }
            let whole = decode(&png(40, 30, interlaced, &data, usize::MAX)).unwrap();
            assert!(whole.iter().any(|&v| v > 1), "some rows are filtered");
            for piece in [1, 2, 7, 64] {
                let cut = decode(&png(40, 30, interlaced, &data, piece)).unwrap();
                assert!(cut == whole, "{piece}-byte chunks");
            }
        }
    }
}
