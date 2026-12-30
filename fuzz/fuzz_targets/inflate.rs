//! Inflate arbitrary bytes. The property is that nothing panics and that the
//! output bound is honoured.
//!
//! This is the component where a bad back-reference would be a memory-safety
//! bug in a language that allowed one; `unsafe_code = "forbid"` makes that
//! unrepresentable, and this checks the remaining failure mode — a panic.
//!
//! Each input is inflated as it is. It also stands for a whole stream that
//! `built_deflate` makes of it, which must inflate to what it was made from;
//! for that stream with a few bytes changed; and for data to compress, whose
//! result is changed likewise.
//!
//! An input reaches the target if something but the compressor's own,
//! unchanged output inflates.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_png::{Level, deflate, inflate_to, zlib_decompress};
use otf_pixels_fuzz::{built_deflate, edited, record};

const LIMIT: usize = 1 << 22;

fuzz_target!(|data: &[u8]| {
    let mut reached = false;
    if let Ok(out) = inflate_to(data, LIMIT) {
        reached = true;
        assert!(out.len() <= LIMIT, "inflate exceeded its own bound");
    }
    if let Ok(out) = zlib_decompress(data, LIMIT) {
        reached = true;
        assert!(out.len() <= LIMIT, "zlib_decompress exceeded its own bound");
    }
    let mut damaged = |stream: &[u8]| {
        if let Some(changed) = edited(data, &[stream])
            && let Ok(out) = inflate_to(&changed, LIMIT)
        {
            assert!(out.len() <= LIMIT, "inflate exceeded its own bound");
            reached = true;
        }
    };
    if let Some((&level, rest)) = data.split_first() {
        let level = Level::new(level % 10).expect("0..=9");
        let packed = deflate(rest, level).expect("anything compresses");
        assert_eq!(inflate_to(&packed, LIMIT).expect("our own stream"), rest);
        damaged(&packed);
    }
    // Longer inputs say no more, and could be made to stand for gigabytes.
    if let Some((stream, expected)) = built_deflate(&data[..data.len().min(4096)]) {
        damaged(&stream);
        assert!(expected.len() <= LIMIT, "a built stream is this small");
        let out = inflate_to(&stream, LIMIT).expect("a valid stream");
        assert_eq!(out, expected);
        // One byte short of enough room is an error, not a longer output.
        if let Some(short) = expected.len().checked_sub(1) {
            assert!(inflate_to(&stream, short).is_err());
        }
        reached = true;
    }
    record(reached);
});
