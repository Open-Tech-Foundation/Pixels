//! A JPEG's header, read without decoding a pixel: what a container that
//! embeds JPEG data unchanged (PDF's `DCTDecode`) needs to describe it.
//!
//! The bytes need no colour model to be passed through, so a CMYK or YCCK
//! frame is described as it is stored.

use otf_pixels_core::{PixelsError, Result};

use crate::format::{AdobeTransform, Frame, adobe_transform, adobe_ycck, marker};

/// What a JPEG's components hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum JpegColour {
    /// One component.
    Gray,
    /// Three components, YCbCr (the default for three).
    YCbCr,
    /// Three components stored as RGB: an Adobe marker with transform 0, or
    /// components labelled `'R'`, `'G'`, `'B'`.
    Rgb,
    /// Four components stored as CMYK.
    Cmyk,
    /// Four components, the first three YCbCr-transformed (Adobe transform
    /// 2). A PDF reader undoes the transform itself, so it is `DeviceCMYK`
    /// there. A transform other than 0 and 2 counts as this too, as in
    /// libjpeg.
    Ycck,
}

/// Why a four-component JPEG's samples are taken as inverted, 255 being no
/// ink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InkInversion {
    /// It carries an Adobe marker, whose writers store ink so.
    Marked,
    /// It does not, and is assumed to be stored so all the same, as libvips
    /// and Chrome assume (ADR-0025).
    Assumed,
}

/// A JPEG's header: its frame and the Adobe `APP14` marker, read up to the
/// first scan.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct JpegHeader {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bits per sample (8; other precisions are refused).
    pub bits_per_sample: u8,
    /// Component count, 1 to 4.
    pub components: u8,
    /// A progressive (`SOF2`) frame rather than a sequential one.
    pub progressive: bool,
    /// Whether the stream carries an Adobe `APP14` marker at all.
    pub adobe_marker: bool,
    /// The transform that marker declares, if it is one of the known three.
    pub adobe_transform: Option<AdobeTransform>,
    /// What the components hold.
    pub colour: JpegColour,
}

impl JpegHeader {
    /// Whether a four-component image stores its samples inverted (255 for
    /// no ink), as Adobe applications write CMYK and YCCK. Readers, poppler
    /// and pdf.js among them, take an Adobe marker on a four-component
    /// frame to mean this, so a PDF embedding the data needs
    /// `/Decode [1 0 1 0 1 0 1 0]`.
    ///
    /// This goes by the marker alone. Decoding takes four components as
    /// inverted without it too: [`JpegHeader::ink_inversion`] says what the
    /// decoder does, and a PDF that is to look like its output needs the
    /// `/Decode` array wherever that is `Some`.
    #[must_use]
    pub const fn inverted(&self) -> bool {
        self.components == 4 && self.adobe_marker
    }

    /// Whether [`JpegDecoder`] takes the samples as inverted ink amounts, and
    /// whether the file says so or it is assumed. `None` for anything but
    /// four components, which are not ink.
    ///
    /// [`JpegDecoder`]: crate::JpegDecoder
    #[must_use]
    pub const fn ink_inversion(&self) -> Option<InkInversion> {
        match (self.components, self.adobe_marker) {
            (4, true) => Some(InkInversion::Marked),
            (4, false) => Some(InkInversion::Assumed),
            _ => None,
        }
    }
}

/// Read `bytes`' JPEG header, up to its first scan.
///
/// # Errors
///
/// [`PixelsError::Malformed`] if the stream is not a JPEG or ends before its
/// first scan; [`PixelsError::Unsupported`] for a frame other than baseline,
/// extended sequential or progressive Huffman (`SOF0`–`SOF2`), or for one
/// [`Frame::parse`] refuses (12-bit samples, a height deferred to `DNL`).
pub fn read_header(bytes: &[u8]) -> Result<JpegHeader> {
    let malformed = |detail: &str| PixelsError::malformed("jpeg", detail);
    if bytes.get(..2) != Some(&[0xFF, marker::SOI][..]) {
        return Err(malformed("stream does not begin with SOI"));
    }
    let mut at = 2;
    let mut frame: Option<(Frame, bool)> = None;
    let mut adobe_marker = false;
    let mut transform = None;
    let mut ycck = false;
    loop {
        // A marker is 0xFF, any fill 0xFF bytes, then its code.
        if bytes.get(at) != Some(&0xFF) {
            return Err(malformed("expected a marker"));
        }
        while bytes.get(at) == Some(&0xFF) {
            at += 1;
        }
        let Some(&code) = bytes.get(at) else {
            return Err(malformed("stream ends before its first scan"));
        };
        at += 1;
        if marker::is_standalone(code) {
            if code == marker::EOI {
                return Err(malformed("stream ends before its first scan"));
            }
            continue;
        }
        let (Some(&hi), Some(&lo)) = (bytes.get(at), bytes.get(at + 1)) else {
            return Err(malformed("segment length is truncated"));
        };
        let length = usize::from(u16::from_be_bytes([hi, lo]));
        let Some(payload) = length
            .checked_sub(2)
            .and_then(|n| bytes.get(at + 2..at + 2 + n))
        else {
            return Err(malformed("segment runs past the end of the stream"));
        };
        at += length;
        match code {
            marker::SOF0 | marker::SOF1 | marker::SOF2 => {
                if frame.is_some() {
                    return Err(malformed("stream declares more than one frame"));
                }
                frame = Some((Frame::parse(payload)?, code == marker::SOF2));
            }
            code if marker::is_frame(code) => {
                return Err(PixelsError::unsupported(format!(
                    "jpeg: frame type {code:#04x} is not baseline or progressive Huffman"
                )));
            }
            marker::APP14 if payload.starts_with(b"Adobe") => {
                adobe_marker = true;
                transform = adobe_transform(payload);
                ycck = adobe_ycck(payload) == Some(true);
            }
            marker::SOS => break,
            _ => {}
        }
    }
    let Some((frame, progressive)) = frame else {
        return Err(malformed("scan begins before any frame header"));
    };
    let components = frame.components.len();
    let colour = match components {
        1 => JpegColour::Gray,
        3 if transform == Some(AdobeTransform::None)
            || frame.components.iter().map(|c| c.id).eq(*b"RGB") =>
        {
            JpegColour::Rgb
        }
        3 => JpegColour::YCbCr,
        4 if ycck => JpegColour::Ycck,
        4 => JpegColour::Cmyk,
        count => {
            return Err(PixelsError::unsupported(format!(
                "jpeg: {count} components; 1, 3 or 4 are meaningful"
            )));
        }
    };
    Ok(JpegHeader {
        width: u32::from(frame.width),
        height: u32::from(frame.height),
        bits_per_sample: frame.precision,
        components: components as u8,
        progressive,
        adobe_marker,
        adobe_transform: transform,
        colour,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "tests"
)]
mod tests {
    use super::*;

    /// A stream up to its scan header: SOI, optional APP14, a frame of
    /// `ids`, then SOS.
    fn stream(sof: u8, ids: &[u8], adobe: Option<u8>) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        if let Some(transform) = adobe {
            out.extend([0xFF, 0xEE, 0, 14]);
            out.extend(b"Adobe\0\x64\0\0\0\0");
            out.push(transform);
        }
        let n = ids.len() as u8;
        out.extend([0xFF, sof, 0, 8 + 3 * n, 8, 0, 20, 0, 30, n]);
        for (index, &id) in ids.iter().enumerate() {
            out.extend([id, 0x11, index.min(1) as u8]);
        }
        out.extend([0xFF, 0xDA, 0, 8, 1, ids[0], 0, 0, 63, 0]);
        out
    }

    #[test]
    fn reads_each_colour_model() {
        let header = read_header(&stream(0xC0, &[1, 2, 3], None)).unwrap();
        assert_eq!((header.width, header.height), (30, 20));
        assert_eq!(header.colour, JpegColour::YCbCr);
        assert!(!header.progressive && !header.inverted());
        assert_eq!(header.ink_inversion(), None);

        let rgb = read_header(&stream(0xC0, b"RGB", None)).unwrap();
        assert_eq!(rgb.colour, JpegColour::Rgb);
        let rgb = read_header(&stream(0xC0, &[1, 2, 3], Some(0))).unwrap();
        assert_eq!(rgb.colour, JpegColour::Rgb);

        let gray = read_header(&stream(0xC2, &[1], None)).unwrap();
        assert_eq!(gray.colour, JpegColour::Gray);
        assert!(gray.progressive);

        let cmyk = read_header(&stream(0xC0, &[1, 2, 3, 4], Some(0))).unwrap();
        assert_eq!(cmyk.colour, JpegColour::Cmyk);
        assert_eq!(cmyk.adobe_transform, Some(AdobeTransform::None));
        assert!(cmyk.inverted());

        let ycck = read_header(&stream(0xC1, &[1, 2, 3, 4], Some(2))).unwrap();
        assert_eq!(ycck.colour, JpegColour::Ycck);
        assert!(ycck.inverted());

        assert_eq!(ycck.ink_inversion(), Some(InkInversion::Marked));

        // CMYK without Adobe's marker is not said to be inverted, but taken
        // to be.
        let plain = read_header(&stream(0xC0, &[1, 2, 3, 4], None)).unwrap();
        assert_eq!(plain.colour, JpegColour::Cmyk);
        assert!(!plain.inverted());
        assert_eq!(plain.ink_inversion(), Some(InkInversion::Assumed));
    }

    #[test]
    fn an_unknown_adobe_transform_still_marks_inversion() {
        let header = read_header(&stream(0xC0, &[1, 2, 3, 4], Some(9))).unwrap();
        assert!(header.adobe_marker && header.adobe_transform.is_none());
        assert_eq!(header.colour, JpegColour::Ycck, "as libjpeg reads it");
        assert!(header.inverted());
    }

    #[test]
    fn refuses_what_it_cannot_describe() {
        let code = |bytes: &[u8]| read_header(bytes).unwrap_err().code();
        use otf_pixels_core::ErrorCode::{Malformed, Unsupported};
        assert_eq!(code(b"\x89PNG"), Malformed);
        assert_eq!(code(&[0xFF, 0xD8, 0xFF, 0xD9]), Malformed);
        // Truncated anywhere before the scan.
        let full = stream(0xC0, &[1, 2, 3, 4], Some(0));
        for end in 2..full.len() - 10 {
            assert!(read_header(&full[..end]).is_err(), "{end}");
        }
        // Arithmetic and lossless frames.
        assert_eq!(code(&stream(0xC9, &[1, 2, 3], None)), Unsupported);
        assert_eq!(code(&stream(0xC3, &[1], None)), Unsupported);
        // Two components mean nothing standard.
        assert_eq!(code(&stream(0xC0, &[1, 2], None)), Unsupported);
    }
}
