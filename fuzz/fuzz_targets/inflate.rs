//! Inflate arbitrary bytes. The property is that nothing panics and that the
//! output bound is honoured.
//!
//! This is the component where a bad back-reference would be a memory-safety
//! bug in a language that allowed one; `unsafe_code = "forbid"` makes that
//! unrepresentable, and this checks the remaining failure mode — a panic.
//!
//! An input that is neither form also stands for data to compress, with a few
//! bytes of the result changed.
//!
//! An input reaches the target if something inflates.
#![no_main]

use libfuzzer_sys::fuzz_target;
use otf_pixels_codec_png::{Level, deflate, inflate_to, zlib_decompress};
use otf_pixels_fuzz::{edited, record};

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
    if let (false, Some((&level, rest))) = (reached, data.split_first()) {
        let level = Level::new(level % 10).expect("0..=9");
        let packed = deflate(rest, level).expect("anything compresses");
        assert_eq!(inflate_to(&packed, LIMIT).expect("our own stream"), rest);
        if let Some(changed) = edited(data, &[&packed])
            && let Ok(out) = inflate_to(&changed, LIMIT)
        {
            assert!(out.len() <= LIMIT, "inflate exceeded its own bound");
            reached = true;
        }
    }
    record(reached);
});
