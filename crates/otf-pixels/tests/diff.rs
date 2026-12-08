//! `Image::diff` against pixelmatch 8.
//!
//! `fixtures/pixelmatch-reference.txt` was written by the official
//! `pixelmatch` npm package (8.0.0) over the cases below, drawn identically:
//! per line, the case, the mismatched count, the window maximum (or `-`),
//! and an FNV-1a 64 hash of the diff image.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "tests"
)]

use otf_pixels::{
    DiffOptions, EncodeOptions, ErrorCode, Format, Image, ImageDescriptor, PixelFormat,
};

const REFERENCE: &str = include_str!("fixtures/pixelmatch-reference.txt");
const W: u32 = 64;
const H: u32 = 48;

/// An anti-aliased disc of `fg` on `bg`, as the generator draws it.
fn circle(cx: f64, cy: f64, r: f64, fg: [u8; 4], bg: [u8; 4]) -> Image {
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let d = ((f64::from(x) + 0.5 - cx).powi(2) + (f64::from(y) + 0.5 - cy).powi(2)).sqrt();
            let cov = (r + 0.5 - d).clamp(0.0, 1.0);
            for c in 0..4 {
                let (b, f) = (f64::from(bg[c]), f64::from(fg[c]));
                out.push((b + (f - b) * cov + 0.5).floor() as u8);
            }
        }
    }
    Image::from_raw(ImageDescriptor::new(W, H, PixelFormat::Rgba8).unwrap(), out).unwrap()
}

const RED: [u8; 4] = [220, 30, 40, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const GREY: [u8; 4] = [250, 250, 250, 255];
const BLUE128: [u8; 4] = [0, 0, 255, 128];
const BLUE200: [u8; 4] = [0, 0, 255, 200];
const CLEAR: [u8; 4] = [0, 0, 0, 0];

fn base() -> Image {
    circle(30.0, 24.0, 12.0, RED, WHITE)
}

fn shifted() -> Image {
    circle(31.5, 24.0, 12.0, RED, WHITE)
}

fn case(name: &str) -> (Image, Image, DiffOptions) {
    let default = DiffOptions::default();
    match name {
        "identical" => (base(), base(), default),
        "shift" => (base(), shifted(), default),
        "shift_aa" => (base(), shifted(), default.including_anti_aliasing(true)),
        "shift_strict" => (base(), shifted(), default.with_threshold(0.02)),
        "shift_mask" => (base(), shifted(), default.as_mask(true)),
        "shift_alt" => {
            let mut options = default;
            options.diff_colour_darker = Some([0, 200, 0]);
            (base(), shifted(), options)
        }
        "shift_window" => (base(), shifted(), default.with_window(6)),
        "shift_ignore" => {
            let mask = (0..W * H).map(|i| u8::from(i % W < 32)).collect();
            (base(), shifted(), default.with_ignore_mask(mask))
        }
        "translucent" | "translucent_white" => {
            let mut options = default;
            options.checkerboard = name == "translucent";
            (
                circle(30.0, 24.0, 12.0, BLUE128, CLEAR),
                circle(30.0, 24.0, 12.0, BLUE200, CLEAR),
                options,
            )
        }
        "subtle" => (base(), circle(30.0, 24.0, 12.0, RED, GREY), default),
        "subtle_strict" => (
            base(),
            circle(30.0, 24.0, 12.0, RED, GREY),
            default.with_threshold(0.01),
        ),
        _ => panic!("unknown case {name}"),
    }
}

fn fnv(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn raw(image: Image) -> Vec<u8> {
    image
        .output(Format::Raw, EncodeOptions::default())
        .bytes()
        .unwrap()
}

#[test]
fn counts_and_diff_images_match_pixelmatch() {
    let mut seen = 0;
    for line in REFERENCE.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (name, total, window, hash) = (f[0], f[1], f[2], f[3]);
        let (a, b, options) = case(name);
        let diff = a.diff(&b, &options).unwrap();
        assert_eq!(diff.mismatched.to_string(), total, "{name}");
        let window_max = diff.window_max.map_or("-".to_owned(), |w| w.to_string());
        assert_eq!(window_max, window, "{name}");
        assert_eq!(diff.total, u64::from(W * H));
        assert_eq!(fnv(&raw(diff.image)), hash, "{name} diff image");
        seen += 1;
    }
    assert_eq!(seen, 12);
}

#[test]
fn identical_images_match() {
    let diff = base().diff(&base(), &DiffOptions::default()).unwrap();
    assert!(diff.is_match());
    assert!(diff.ratio().abs() < f64::EPSILON);
}

#[test]
fn other_pixel_formats_compare_as_rgba() {
    // An RGB image and its RGBA twin are the same picture.
    let rgba = raw(base());
    let rgb: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let rgb = Image::from_raw(ImageDescriptor::new(W, H, PixelFormat::Rgb8).unwrap(), rgb).unwrap();
    assert!(
        rgb.diff(&base(), &DiffOptions::default())
            .unwrap()
            .is_match()
    );
}

#[test]
fn bad_arguments_are_refused() {
    let invalid = |result: otf_pixels::Result<otf_pixels::ImageDiff>| {
        assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidArgument);
    };
    let small = Image::from_raw(
        ImageDescriptor::new(2, 2, PixelFormat::Rgba8).unwrap(),
        vec![0; 16],
    )
    .unwrap();
    invalid(base().diff(&small, &DiffOptions::default()));
    invalid(base().diff(&base(), &DiffOptions::default().with_threshold(1.5)));
    invalid(base().diff(
        &base(),
        &DiffOptions::default().with_ignore_mask(vec![0; 3]),
    ));
}
