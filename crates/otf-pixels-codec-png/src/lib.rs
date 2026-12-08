//! PNG codec for `otf-pixels`, implemented from scratch.
//!
//! Includes its own DEFLATE implementation per ADR-0010: PNG *is* mostly
//! DEFLATE, so depending on a compression crate would reduce "PNG from
//! scratch" to "PNG container parsing from scratch".
//!
//! Every parser here reads attacker-controlled bytes and returns errors rather
//! than panicking. `unsafe_code = "forbid"` means the classic decompressor
//! failure — an out-of-bounds write through a back-reference — is
//! unrepresentable rather than merely avoided.

mod decoder;
mod encoder;
mod format;

pub use decoder::{PngCodec, PngDecoder, probe};
pub use encoder::PngEncoder;
pub use format::{ColorType, Filter, Header, SIGNATURE};

// Re-exported rather than defined here: the compression primitives live in
// `otf-compress`, shared across the OTF projects (ADR-0012 first moved them
// out of this crate). They stay in this crate's public surface.
pub use otf_compress::{
    Adler32, Crc32, Inflater, Level, ZlibStream, deflate, inflate_to, zlib_compress,
    zlib_decompress,
};

/// Translate a compression failure into this crate's error type.
///
/// `otf-compress` does not depend on `otf-pixels-core`, so the mapping to a
/// stable [`ErrorCode`] lives here, where the format context is known. Every
/// kind maps to `Malformed`, as before the move: a stream over its size
/// limit here is one larger than its image header allows.
///
/// [`ErrorCode`]: otf_pixels_core::ErrorCode
pub(crate) fn compress_error(error: otf_compress::Error) -> otf_pixels_core::PixelsError {
    otf_pixels_core::PixelsError::malformed(error.format(), error.detail().to_owned())
}
