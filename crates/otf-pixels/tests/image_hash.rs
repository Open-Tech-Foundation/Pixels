//! Perceptual hashes against Python's `imagehash` 4.3.2.
//!
//! `fixtures/hash/` holds four 8-bit PNGs (a 96x72 photograph, from the JPEG
//! XL `photo_d1` fixture's reference decode, and three drawn by Pillow) and
//! `reference.txt`: per line, the name and `imagehash`'s `average_hash`,
//! `dhash` and `phash` of it. Those start from Pillow's Lanczos resize and
//! ours from this library's, so a few bits may differ.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]

use otf_pixels::{EncodeOptions, Format, HashAlgorithm, Image, ImageHash};

const ALGORITHMS: [HashAlgorithm; 3] = [
    HashAlgorithm::Average,
    HashAlgorithm::Difference,
    HashAlgorithm::Perceptual,
];

fn fixture(name: &str) -> Image {
    Image::open(format!(
        "{}/tests/fixtures/hash/{name}.png",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn reference() -> Vec<(String, [ImageHash; 3])> {
    include_str!("fixtures/hash/reference.txt")
        .lines()
        .map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            let hash = |i: usize| ImageHash::from_hex(f[i]).unwrap();
            (f[0].to_owned(), [hash(1), hash(2), hash(3)])
        })
        .collect()
}

#[test]
fn hashes_match_imagehash() {
    let (mut exact, mut total) = (0, 0);
    for (name, expected) in reference() {
        let image = fixture(&name);
        for (k, algorithm) in ALGORITHMS.into_iter().enumerate() {
            let ours = image.image_hash(algorithm).unwrap();
            let d = ours.distance(expected[k]);
            assert!(
                d <= 2,
                "{name} {algorithm:?}: {ours} vs {} ({d} bits)",
                expected[k]
            );
            exact += usize::from(d == 0);
            total += 1;
        }
    }
    // All twelve matched exactly when the fixtures were made.
    assert_eq!(total, 12);
    assert!(exact >= 10, "only {exact} of 12 exact");
}

fn reencoded(image: Image, format: Format) -> Image {
    let bytes = image
        .output(format, EncodeOptions::with_quality(60).unwrap())
        .bytes()
        .unwrap();
    Image::from_stream(std::io::Cursor::new(bytes)).unwrap()
}

#[test]
fn near_duplicates_are_close_and_different_images_far() {
    let names = ["photo", "shapes", "stripes", "clouds"];
    for algorithm in [HashAlgorithm::Difference, HashAlgorithm::Perceptual] {
        for name in names {
            let original = fixture(name).image_hash(algorithm).unwrap();
            let jpeg = reencoded(fixture(name), Format::Jpeg)
                .image_hash(algorithm)
                .unwrap();
            let smaller = fixture(name).resize(64, 48).image_hash(algorithm).unwrap();
            assert!(original.distance(jpeg) <= 6, "{name} {algorithm:?} jpeg");
            assert!(
                original.distance(smaller) <= 6,
                "{name} {algorithm:?} resized"
            );
        }
        for (i, a) in names.iter().enumerate() {
            for b in &names[i + 1..] {
                let d = fixture(a)
                    .image_hash(algorithm)
                    .unwrap()
                    .distance(fixture(b).image_hash(algorithm).unwrap());
                assert!(d >= 16, "{a} vs {b} {algorithm:?}: {d}");
            }
        }
    }
}
