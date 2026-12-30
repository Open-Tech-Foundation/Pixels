//! A colour encoding stated without an ICC profile: primaries, white point
//! and transfer curve, as AVIF's CICP code points (ITU-T H.273) and JPEG
//! XL's header describe them.

/// Chromaticities `[x, y]` of the red, green and blue primaries and the
/// white point.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Primaries {
    /// Red, green and blue.
    pub rgb: [[f64; 2]; 3],
    /// The white point.
    pub white: [f64; 2],
}

const D65: [f64; 2] = [0.3127, 0.3290];
const ILLUMINANT_C: [f64; 2] = [0.310, 0.316];
const DCI_WHITE: [f64; 2] = [0.314, 0.351];
const P3: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];

impl Primaries {
    /// BT.709, sRGB's primaries, with D65 white.
    pub const BT709: Self = Self {
        rgb: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
        white: D65,
    };
    /// BT.2020 (and BT.2100), D65.
    pub const BT2020: Self = Self {
        rgb: [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
        white: D65,
    };
    /// Display P3: DCI-P3 primaries with D65 white.
    pub const DISPLAY_P3: Self = Self {
        rgb: P3,
        white: D65,
    };
    /// DCI-P3 (SMPTE RP 431-2), with the DCI white.
    pub const DCI_P3: Self = Self {
        rgb: P3,
        white: DCI_WHITE,
    };

    /// Primaries and white from their chromaticities.
    #[must_use]
    pub const fn new(rgb: [[f64; 2]; 3], white: [f64; 2]) -> Self {
        Self { rgb, white }
    }

    /// The primaries CICP `ColourPrimaries` code `code` names; `None` for a
    /// reserved code or 10 (CIE XYZ, which is not an RGB space). 2
    /// (unspecified) is taken as BT.709.
    #[must_use]
    pub const fn from_cicp(code: u16) -> Option<Self> {
        Some(match code {
            1 | 2 => Self::BT709,
            4 => Self::new([[0.67, 0.33], [0.21, 0.71], [0.14, 0.08]], ILLUMINANT_C),
            5 => Self::new([[0.64, 0.33], [0.29, 0.60], [0.15, 0.06]], D65),
            6 | 7 => Self::new([[0.630, 0.340], [0.310, 0.595], [0.155, 0.070]], D65),
            8 => Self::new(
                [[0.681, 0.319], [0.243, 0.692], [0.145, 0.049]],
                ILLUMINANT_C,
            ),
            9 => Self::BT2020,
            11 => Self::DCI_P3,
            12 => Self::DISPLAY_P3,
            22 => Self::new([[0.630, 0.340], [0.295, 0.605], [0.155, 0.077]], D65),
            _ => return None,
        })
    }

    /// Whether these are `other` to within `tolerance` in every coordinate.
    #[must_use]
    pub fn near(&self, other: &Self, tolerance: f64) -> bool {
        let close = |a: [f64; 2], b: [f64; 2]| {
            (a[0] - b[0]).abs() <= tolerance && (a[1] - b[1]).abs() <= tolerance
        };
        close(self.white, other.white)
            && self.rgb.iter().zip(&other.rgb).all(|(a, b)| close(*a, *b))
    }
}

/// How stored values map to linear light.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Transfer {
    /// The sRGB curve (IEC 61966-2-1).
    Srgb,
    /// Linear light.
    Linear,
    /// A pure power law: linear = value ^ `exponent` (2.2 for "gamma 2.2").
    Gamma(f64),
    /// BT.709 / BT.601 / BT.2020's camera curve (OETF), inverted.
    Bt709,
    /// SMPTE ST 2084 (PQ), high dynamic range.
    Pq,
    /// ARIB STD-B67 (HLG), high dynamic range.
    Hlg,
    /// Signalled, but not as anything this library knows.
    Unknown,
}

impl Transfer {
    /// The curve CICP `TransferCharacteristics` code `code` names. 2
    /// (unspecified) is taken as sRGB, what still images assume.
    #[must_use]
    pub const fn from_cicp(code: u16) -> Self {
        match code {
            2 | 13 => Self::Srgb,
            1 | 6 | 14 | 15 => Self::Bt709,
            4 => Self::Gamma(2.2),
            5 => Self::Gamma(2.8),
            8 => Self::Linear,
            16 => Self::Pq,
            17 => Self::Gamma(2.6),
            18 => Self::Hlg,
            _ => Self::Unknown,
        }
    }

    /// Whether this is a high-dynamic-range curve, which needs tone mapping
    /// rather than a colour transform to become sRGB.
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Pq | Self::Hlg)
    }
}

/// A colour encoding signalled without an ICC profile.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ColourEncoding {
    /// The primaries; ignored for grey images.
    pub primaries: Primaries,
    /// The transfer curve.
    pub transfer: Transfer,
}

impl ColourEncoding {
    /// sRGB.
    pub const SRGB: Self = Self {
        primaries: Primaries::BT709,
        transfer: Transfer::Srgb,
    };

    /// An encoding from its parts.
    #[must_use]
    pub const fn new(primaries: Primaries, transfer: Transfer) -> Self {
        Self {
            primaries,
            transfer,
        }
    }

    /// The encoding CICP code points name; `None` if the primaries are
    /// reserved or not RGB.
    #[must_use]
    pub const fn from_cicp(primaries: u16, transfer: u16) -> Option<Self> {
        match Primaries::from_cicp(primaries) {
            Some(primaries) => Some(Self::new(primaries, Transfer::from_cicp(transfer))),
            None => None,
        }
    }

    /// Whether this is sRGB (primaries within 0.001).
    #[must_use]
    pub fn is_srgb(&self) -> bool {
        self.transfer == Transfer::Srgb && self.primaries.near(&Primaries::BT709, 1e-3)
    }
}

/// Which well-known RGB space pixels are in, as a renderer needs to know to
/// convert them. Named only when both the primaries and the transfer curve
/// fit: sRGB's curve for sRGB and Display P3, sRGB's or BT.709's for
/// Rec.2020, gamma 2.2 for Adobe RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ColourSpace {
    /// sRGB: what pixels without a profile are.
    #[default]
    Srgb,
    /// Display P3.
    DisplayP3,
    /// Rec.2020 primaries with a standard-range curve.
    Rec2020,
    /// Adobe RGB (1998).
    AdobeRgb,
    /// CMYK ink amounts, with or without a profile. Only a file's stored
    /// pixels are; they are converted to sRGB on opening.
    Cmyk,
    /// Something else: a profile or encoding that is none of the above,
    /// one that cannot be read, or a high-dynamic-range curve.
    Other,
}

impl Primaries {
    /// Adobe RGB (1998), D65.
    pub const ADOBE_RGB: Self = Self {
        rgb: [[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]],
        white: D65,
    };
}

/// Adobe RGB's curve exponent, 563/256.
pub const ADOBE_RGB_GAMMA: f64 = 563.0 / 256.0;

impl ColourEncoding {
    /// The well-known space this encoding is, if any.
    #[must_use]
    pub fn colour_space(&self) -> ColourSpace {
        let near = |p: &Primaries| self.primaries.near(p, 1e-3);
        let gamma =
            |want: f64| matches!(self.transfer, Transfer::Gamma(g) if (g - want).abs() < 0.02);
        match self.transfer {
            Transfer::Srgb if near(&Primaries::BT709) => ColourSpace::Srgb,
            Transfer::Srgb if near(&Primaries::DISPLAY_P3) => ColourSpace::DisplayP3,
            Transfer::Srgb | Transfer::Bt709 if near(&Primaries::BT2020) => ColourSpace::Rec2020,
            _ if gamma(ADOBE_RGB_GAMMA) && near(&Primaries::ADOBE_RGB) => ColourSpace::AdobeRgb,
            _ => ColourSpace::Other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cicp_codes_map_to_their_spaces() {
        assert!(ColourEncoding::from_cicp(1, 13).is_some_and(|e| e.is_srgb()));
        assert!(ColourEncoding::from_cicp(2, 2).is_some_and(|e| e.is_srgb()));
        let p3 = ColourEncoding::from_cicp(12, 13);
        assert_eq!(p3.map(|e| e.primaries), Some(Primaries::DISPLAY_P3));
        assert_eq!(Transfer::from_cicp(16), Transfer::Pq);
        assert!(Transfer::from_cicp(18).is_hdr());
        assert_eq!(Transfer::from_cicp(200), Transfer::Unknown);
        assert!(ColourEncoding::from_cicp(10, 13).is_none());
        assert!(ColourEncoding::from_cicp(3, 13).is_none());
    }

    #[test]
    fn encodings_name_their_spaces() {
        let space = |p, t| ColourEncoding::from_cicp(p, t).map(|e| e.colour_space());
        assert_eq!(space(1, 13), Some(ColourSpace::Srgb));
        assert_eq!(space(12, 13), Some(ColourSpace::DisplayP3));
        assert_eq!(space(9, 1), Some(ColourSpace::Rec2020));
        assert_eq!(space(9, 16), Some(ColourSpace::Other));
        assert_eq!(space(11, 13), Some(ColourSpace::Other));
        let adobe = ColourEncoding::new(Primaries::ADOBE_RGB, Transfer::Gamma(ADOBE_RGB_GAMMA));
        assert_eq!(adobe.colour_space(), ColourSpace::AdobeRgb);
    }
}
