//! Perceptual image hashes: 64-bit fingerprints that stay close (by Hamming
//! distance) when an image is resized, recompressed or slightly edited, for
//! finding duplicates and near-duplicates.
//!
//! The three classic hashes as Python's `imagehash` defines them (aHash,
//! dHash, pHash at hash size 8), with its bit order and hex form, so stored
//! hashes are interchangeable. Each starts from the image as grey (BT.601
//! luma, alpha ignored) resized with Lanczos3; that resize is this
//! library's, not Pillow's, so a hash may differ from `imagehash`'s in a bit
//! or two where a sample sits on its threshold.

#![allow(
    clippy::indexing_slicing,
    reason = "indices are bounded by the fixed 8x8, 9x8 and 32x32 grids"
)]

use otf_pixels_core::{PixelsError, Result};

/// Which hash [`Image::image_hash`](crate::Image::image_hash) computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum HashAlgorithm {
    /// aHash: each of 8x8 grey samples against their mean. Fast; weakest
    /// against contrast and gamma changes.
    Average,
    /// dHash: each of 9x8 grey samples against its right neighbour. Fast,
    /// and robust to brightness and contrast changes.
    Difference,
    /// pHash: the 8x8 lowest frequencies of a 32x32 DCT against their
    /// median. The most robust of the three, and the usual choice.
    #[default]
    Perceptual,
}

impl HashAlgorithm {
    /// The grey image size the hash starts from.
    pub(crate) const fn size(self) -> (u32, u32) {
        match self {
            Self::Average => (8, 8),
            Self::Difference => (9, 8),
            Self::Perceptual => (32, 32),
        }
    }
}

/// A 64-bit perceptual hash. Bit 63 is the first sample of the first row,
/// as `imagehash` orders them; [`ImageHash::to_hex`] is its string form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageHash(pub u64);

impl ImageHash {
    /// The number of bits that differ: 0 for the same image, small (under
    /// about 10) for near-duplicates, around 32 for unrelated images.
    #[must_use]
    pub const fn distance(self, other: Self) -> u32 {
        (self.0 ^ other.0).count_ones()
    }

    /// 16 lowercase hex digits, as `str()` of an `imagehash` hash.
    #[must_use]
    pub fn to_hex(self) -> String {
        format!("{:016x}", self.0)
    }

    /// A hash from [`ImageHash::to_hex`]'s form.
    ///
    /// # Errors
    ///
    /// [`PixelsError::InvalidArgument`] unless `hex` is 16 hex digits.
    pub fn from_hex(hex: &str) -> Result<Self> {
        if hex.len() != 16 {
            return Err(PixelsError::invalid_argument(
                "hex",
                format!("{} characters; a 64-bit hash is 16", hex.len()),
            ));
        }
        u64::from_str_radix(hex, 16)
            .map(Self)
            .map_err(|_| PixelsError::invalid_argument("hex", "not hexadecimal"))
    }
}

impl std::fmt::Display for ImageHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Pack 64 booleans, first as the most significant bit.
fn pack(bits: impl Iterator<Item = bool>) -> ImageHash {
    ImageHash(bits.fold(0, |hash, bit| (hash << 1) | u64::from(bit)))
}

/// The hash of `grey`, row-major samples at `algorithm`'s size.
pub(crate) fn hash(algorithm: HashAlgorithm, grey: &[u8]) -> ImageHash {
    match algorithm {
        HashAlgorithm::Average => {
            let mean = grey.iter().map(|&v| f64::from(v)).sum::<f64>() / 64.0;
            pack(grey.iter().map(|&v| f64::from(v) > mean))
        }
        HashAlgorithm::Difference => pack(
            grey.chunks_exact(9)
                .flat_map(|row| row.windows(2).map(|pair| pair[1] > pair[0])),
        ),
        HashAlgorithm::Perceptual => {
            // scipy's unnormalized DCT-II down the columns, then along the
            // rows; only the 8x8 lowest frequencies are needed.
            let n = 32;
            let basis: Vec<[f64; 32]> = (0..8)
                .map(|k| {
                    std::array::from_fn(|i| {
                        2.0 * (std::f64::consts::PI * k as f64 * (2 * i + 1) as f64
                            / (2 * n) as f64)
                            .cos()
                    })
                })
                .collect();
            // Columns: low[u][x] = sum over y.
            let mut low = [[0.0_f64; 32]; 8];
            for (u, row) in low.iter_mut().enumerate() {
                for (x, cell) in row.iter_mut().enumerate() {
                    *cell = (0..n)
                        .map(|y| f64::from(grey[y * n + x]) * basis[u][y])
                        .sum();
                }
            }
            let mut coefficients = [0.0_f64; 64];
            for u in 0..8 {
                for v in 0..8 {
                    coefficients[u * 8 + v] = (0..n).map(|x| low[u][x] * basis[v][x]).sum();
                }
            }
            let mut sorted = coefficients;
            sorted.sort_by(f64::total_cmp);
            let median = (sorted[31] + sorted[32]) / 2.0;
            pack(coefficients.iter().map(|&c| c > median))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_and_rejects_bad_input() {
        let hash = ImageHash(0x8f37_3714_acfc_f4b0);
        assert_eq!(hash.to_hex(), "8f373714acfcf4b0");
        assert_eq!(ImageHash::from_hex("8f373714acfcf4b0").unwrap(), hash);
        assert!(ImageHash::from_hex("8f37").is_err());
        assert!(ImageHash::from_hex("zz373714acfcf4b0").is_err());
    }

    #[test]
    fn bits_are_row_major_from_the_top() {
        // A dHash whose first row rises everywhere and the rest is flat.
        let mut grey = vec![0_u8; 72];
        for (x, v) in grey[..9].iter_mut().enumerate() {
            *v = x as u8;
        }
        assert_eq!(
            hash(HashAlgorithm::Difference, &grey).0,
            0xff00_0000_0000_0000
        );
    }

    #[test]
    fn distance_counts_differing_bits() {
        assert_eq!(ImageHash(0b1011).distance(ImageHash(0b0110)), 3);
    }
}
