//! CMYK and YCCK files, from bytes to sRGB.
//!
//! The files and references are from
//! `scripts/regenerate-icc-lut-reference.py`: libjpeg's ink amounts, and
//! lcms2's colours for them. See `fixtures/cmyk/README.md`.

#![cfg(all(feature = "jpeg", feature = "tiff", feature = "png", feature = "raw"))]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests operate on known-good values and assert shapes directly"
)]

use std::io::Cursor;

use otf_pixels::{
    CmykConversion, ColourSpace, Decoder, EncodeOptions, ErrorCode, Format, Image, ImageDescriptor,
    InkInversion, JpegDecoder, Limits, OpenOptions, PixelFormat, Unconvertible, read_jpeg_header,
};

/// With a profile, and which; then without.
const TAGGED_JPEGS: [&str; 4] = [
    "adobe.jpg",
    "adobe_progressive.jpg",
    "ycck.jpg",
    "ycck_progressive.jpg",
];
const BARE_JPEGS: [&str; 2] = ["no_profile.jpg", "no_marker.jpg"];

fn fixture(name: &str) -> Vec<u8> {
    let root = env!("CARGO_MANIFEST_DIR");
    std::fs::read(format!("{root}/tests/fixtures/cmyk/{name}")).unwrap()
}

fn open(bytes: Vec<u8>) -> otf_pixels::Result<Image> {
    Image::from_stream(Cursor::new(bytes))
}

fn raw(image: Image) -> Vec<u8> {
    image
        .output(Format::Raw, EncodeOptions::default())
        .bytes()
        .unwrap()
}

fn assert_near(name: &str, ours: &[u8], theirs: &[u8], tolerance: u8) {
    assert_eq!(ours.len(), theirs.len(), "{name}");
    let off = ours.iter().zip(theirs).map(|(a, b)| a.abs_diff(*b));
    let worst = off.clone().max().unwrap();
    let count = off.filter(|&d| d > 0).count();
    println!(
        "{name}: worst {worst}, {count} of {} samples differ",
        ours.len()
    );
    assert!(worst <= tolerance, "{name}: off by up to {worst}");
}

#[test]
fn jpeg_inks_are_libjpegs() {
    for name in TAGGED_JPEGS.iter().chain(&BARE_JPEGS) {
        let file = fixture(name);
        let mut decoder = JpegDecoder::new(&file[..], Limits::default()).unwrap();
        let descriptor = decoder.descriptor();
        assert_eq!(descriptor.pixel, PixelFormat::Cmyk8, "{name}");
        let mut inks = vec![0; descriptor.byte_len().unwrap()];
        for row in inks.chunks_exact_mut(descriptor.row_bytes()) {
            decoder.read_row(row).unwrap();
        }
        // The planes agree within one step; undoing YCCK's transform
        // multiplies chroma's by up to 1.77.
        let tolerance = if name.starts_with("ycck") { 2 } else { 1 };
        let theirs = fixture(&format!("{name}.cmyk.raw"));
        assert_near(name, &inks, &theirs, tolerance);
    }
}

#[test]
fn files_with_a_profile_convert_as_lcms2_does() {
    for name in TAGGED_JPEGS.into_iter().chain(["lzw.tif"]) {
        let image = open(fixture(name)).unwrap();
        assert_eq!(image.metadata().unwrap().pixel, PixelFormat::Rgb8);
        assert_eq!(image.colour_space(), ColourSpace::Srgb);
        // The pixels are sRGB, so the profile no longer describes them; the
        // file's is still there to read.
        assert_eq!(image.icc_profile(), None);
        let source = image.source_metadata().unwrap();
        assert_eq!(source.pixel, PixelFormat::Cmyk8);
        assert_eq!(source.colour_space, ColourSpace::Cmyk);
        assert_eq!(source.cmyk_conversion, Some(CmykConversion::Profile));
        assert_eq!(source.cmyk_profile_error, None);
        assert_eq!(&source.icc.as_ref().unwrap()[16..20], b"CMYK", "{name}");
        let descriptor = ImageDescriptor::new(96, 96, PixelFormat::Cmyk8).unwrap();
        let profile = source.icc.as_deref().map(<[u8]>::to_vec);
        let ours = raw(image);
        let theirs = fixture(&format!("{name}.srgb.raw"));
        if name == "lzw.tif" {
            assert_near(name, &ours, &theirs, 1);
            continue;
        }
        // The same inks as lcms2 had: within one step.
        let inks = fixture(&format!("{name}.cmyk.raw"));
        let same_inks = Image::from_raw(descriptor, inks).unwrap();
        let same_inks = raw(same_inks.with_icc_profile(profile).to_srgb());
        assert_near(name, &same_inks, &theirs, 1);
        // From the file, a step of ink that the JPEG decoders round apart
        // can be several of colour, where a profile is steep; it is rare.
        assert_near(name, &ours, &theirs, 6);
        let off = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
        assert!(off * 100 < ours.len(), "{name}: {off} samples differ");
    }
}

#[test]
fn files_without_a_profile_say_their_colours_are_assumed() {
    for (name, tolerance) in BARE_JPEGS
        .map(|n| (n, 1))
        .into_iter()
        .chain([("sixteen.tif", 0)])
    {
        let image = open(fixture(name)).unwrap();
        let source = image.source_metadata().unwrap();
        assert_eq!(source.icc, None);
        assert_eq!(source.colour_space, ColourSpace::Cmyk);
        assert_eq!(source.cmyk_conversion, Some(CmykConversion::Formula));
        assert_eq!(source.cmyk_profile_error, None);
        let image = if name == "sixteen.tif" {
            assert_eq!(image.metadata().unwrap().pixel, PixelFormat::Rgb16);
            image.to_pixel_format(PixelFormat::Rgb8)
        } else {
            image
        };
        assert_near(
            name,
            &raw(image),
            &fixture(&format!("{name}.srgb.raw")),
            tolerance,
        );
    }
    // Anything but a CMYK file has nothing to say about it.
    let png = Image::open(format!(
        "{}/tests/fixtures/icc/display_p3.png",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    assert_eq!(png.source_metadata().unwrap().cmyk_conversion, None);
}

#[test]
fn cmyk_is_converted_even_when_profiles_are_to_be_left() {
    let options = OpenOptions::default().with_to_srgb(false);
    let image = Image::from_stream_with(Cursor::new(fixture("adobe.jpg")), options).unwrap();
    assert_eq!(image.icc_profile(), None);
    assert_eq!(raw(image), raw(open(fixture("adobe.jpg")).unwrap()));
}

/// `file` with `edit` made to the lookup table of the profile in it.
fn with_table(name: &str, edit: impl Fn(&mut [u8])) -> Vec<u8> {
    let mut file = fixture(name);
    // Once in the profile's tag, and in no compressed data by chance.
    let kind = if name == "lzw.tif" { b"mft2" } else { b"mft1" };
    let at: Vec<usize> = (0..file.len() - 4)
        .filter(|&i| file[i..].starts_with(kind))
        .collect();
    assert_eq!(at.len(), 1);
    edit(&mut file[at[0]..]);
    file
}

#[test]
fn a_damaged_cmyk_profile_falls_back_to_the_formula_and_says_so() {
    for name in ["adobe.jpg", "ycck_progressive.jpg", "lzw.tif"] {
        let damages: [fn(&mut [u8]); 3] = [
            |table| table[..4].copy_from_slice(b"oops"),
            // One grid point, and three device channels.
            |table| table[10] = 1,
            |table| table[8] = 3,
        ];
        for damage in damages {
            let image = open(with_table(name, damage)).unwrap();
            let source = image.source_metadata().unwrap();
            assert_eq!(source.cmyk_conversion, Some(CmykConversion::Formula));
            assert!(
                matches!(source.cmyk_profile_error, Some(Unconvertible::Malformed(_))),
                "{name}"
            );
            // The profile stays in the metadata, and not with the image.
            assert_eq!(&source.icc.as_deref().unwrap()[16..20], b"CMYK");
            assert_eq!(image.icc_profile(), None);
            assert_eq!(raw(image), by_formula(name));
        }
    }
}

/// The colours of `name`'s inks, as our decoder gives them, by formula.
fn by_formula(name: &str) -> Vec<u8> {
    let inks = if name == "lzw.tif" {
        fixture("../icc_lut/cmyk.raw")
    } else {
        let file = fixture(name);
        let mut decoder = JpegDecoder::new(&file[..], Limits::default()).unwrap();
        let descriptor = decoder.descriptor();
        let mut inks = vec![0; descriptor.byte_len().unwrap()];
        for row in inks.chunks_exact_mut(descriptor.row_bytes()) {
            decoder.read_row(row).unwrap();
        }
        inks
    };
    let light =
        |ink: u8, black: u8| ((u32::from(255 - ink) * u32::from(255 - black) + 127) / 255) as u8;
    inks.chunks_exact(4)
        .flat_map(|p| [light(p[0], p[3]), light(p[1], p[3]), light(p[2], p[3])])
        .collect()
}

#[test]
fn an_oversized_table_in_a_cmyk_profile_falls_back_to_the_formula_and_says_so() {
    for name in ["adobe.jpg", "ycck_progressive.jpg", "lzw.tif"] {
        let image = open(with_table(name, |table| table[10] = 255)).unwrap();
        let source = image.source_metadata().unwrap();
        assert_eq!(source.cmyk_conversion, Some(CmykConversion::Formula));
        assert_eq!(
            source.cmyk_profile_error,
            Some(Unconvertible::ClutTooLarge {
                requested: 12_684_751_875,
                allowed: 4_194_304,
            }),
            "{name}"
        );
        assert_eq!(&source.icc.as_deref().unwrap()[16..20], b"CMYK");
        assert_eq!(image.icc_profile(), None);
        assert_eq!(raw(image), by_formula(name));
    }
}

#[test]
fn no_output_carries_the_cmyk_profile() {
    let options = || EncodeOptions::default().with_keep_metadata(true);
    let damaged = |table: &mut [u8]| table[..4].copy_from_slice(b"oops");
    let oversized = |table: &mut [u8]| table[10] = 255;
    for name in ["adobe.jpg", "ycck.jpg", "lzw.tif"] {
        let mut files = vec![fixture(name)];
        if name != "ycck.jpg" {
            files.push(with_table(name, damaged));
            files.push(with_table(name, oversized));
        }
        for file in files {
            for as_stored in [false, true] {
                let open = || {
                    let options = OpenOptions::default().with_to_srgb(!as_stored);
                    Image::from_stream_with(Cursor::new(file.clone()), options).unwrap()
                };
                assert!(open().source_metadata().unwrap().icc.is_some());
                for format in [
                    Format::Png,
                    Format::Jpeg,
                    Format::Tiff,
                    #[cfg(feature = "webp")]
                    Format::WebP,
                    #[cfg(feature = "avif")]
                    Format::Avif,
                    #[cfg(feature = "jxl")]
                    Format::Jxl,
                    #[cfg(feature = "gif")]
                    Format::Gif,
                ] {
                    let image = open().resize(16, 16);
                    let out = image.output(format, options()).bytes().unwrap();
                    // Not by our own reader alone: a profile stored plainly
                    // would show its signature.
                    assert!(!out.windows(4).any(|w| w == b"acsp"), "{name} {format}");
                    let again = Image::from_stream(Cursor::new(out)).unwrap();
                    let source = again.source_metadata().unwrap();
                    assert_eq!(source.icc, None, "{name} as {format}");
                    assert_ne!(source.colour_space, ColourSpace::Cmyk);
                }
            }
        }
    }
}

#[test]
fn a_header_says_whether_inversion_is_marked_or_assumed() {
    for (name, inversion, inverted) in [
        ("adobe.jpg", InkInversion::Marked, true),
        ("ycck_progressive.jpg", InkInversion::Marked, true),
        ("no_profile.jpg", InkInversion::Marked, true),
        ("no_marker.jpg", InkInversion::Assumed, false),
    ] {
        let header = read_jpeg_header(&fixture(name)).unwrap();
        assert_eq!(header.ink_inversion(), Some(inversion), "{name}");
        assert_eq!(header.inverted(), inverted, "{name}");
    }
    // The same data with and without the marker: a PDF that inverts by
    // `ink_inversion` shows both as Pixels does.
    assert_eq!(
        raw(open(fixture("no_marker.jpg")).unwrap()),
        raw(open(fixture("no_profile.jpg")).unwrap())
    );
}

#[test]
fn a_cmyk_jpeg_goes_through_a_pipeline() {
    // Quarter size, which the JPEG decoder does most of.
    for name in ["adobe.jpg", "ycck_progressive.jpg"] {
        let small = raw(open(fixture(name)).unwrap().resize(24, 24));
        let descriptor = open(fixture(name)).unwrap().descriptor().unwrap();
        let whole = raw(open(fixture(name)).unwrap());
        let expected = raw(Image::from_raw(descriptor, whole).unwrap().resize(24, 24));
        let off: u32 = small
            .iter()
            .zip(&expected)
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .sum();
        let mean = f64::from(off) / small.len() as f64;
        assert!(mean < 4.0, "{name}: off by {mean} on average");
    }
    // Written as sRGB, without the CMYK profile.
    let png = open(fixture("ycck.jpg"))
        .unwrap()
        .output(
            Format::Png,
            EncodeOptions::default().with_keep_metadata(true),
        )
        .bytes()
        .unwrap();
    let again = open(png).unwrap();
    assert_eq!(again.source_metadata().unwrap().icc, None);
    assert_eq!(raw(again), raw(open(fixture("ycck.jpg")).unwrap()));
}

#[test]
fn a_sideways_cmyk_jpeg_is_turned_upright() {
    // An EXIF block saying "turn it a quarter right", after SOI.
    let mut file = fixture("adobe.jpg");
    let exif =
        b"\xFF\xE1\x00\x22Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    file.splice(2..2, exif.iter().copied());
    let turned = raw(open(file).unwrap());
    let by_hand = open(fixture("adobe.jpg")).unwrap();
    let by_hand = raw(by_hand.orient(otf_pixels::Orientation::from_exif(6).unwrap()));
    assert_eq!(turned, by_hand);
}

#[test]
fn a_truncated_cmyk_jpeg_never_panics() {
    let file = fixture("ycck_progressive.jpg");
    for length in (0..file.len()).step_by(97) {
        if let Ok(image) = open(file[..length].to_vec()) {
            let _ = image.output(Format::Raw, EncodeOptions::default()).bytes();
        }
    }
}

#[test]
fn a_tiff_of_other_inks_is_unsupported() {
    let mut file = fixture("sixteen.tif");
    // InkSet, SHORT, one value: 1, CMYK.
    let entry = [0x01, 0x4C, 0, 3, 0, 0, 0, 1, 0, 1];
    let at = file.windows(entry.len()).rposition(|w| w == entry).unwrap();
    file[at + 9] = 2;
    assert_eq!(open(file).err().unwrap().code(), ErrorCode::Unsupported);
}

#[test]
fn raw_cmyk_pixels_convert_when_asked() {
    let descriptor = ImageDescriptor::new(1, 1, PixelFormat::Cmyk8).unwrap();
    let image = || Image::from_raw(descriptor, vec![255, 0, 0, 0]).unwrap();
    assert_eq!(image().colour_space(), ColourSpace::Cmyk);
    assert_eq!(raw(image().to_srgb()), [0, 255, 255]);
    let damaged = image().with_icc_profile(Some(b"not a profile".to_vec()));
    let damaged = damaged.to_srgb();
    assert_eq!(damaged.icc_profile(), None);
    assert_eq!(raw(damaged), [0, 255, 255]);
}
