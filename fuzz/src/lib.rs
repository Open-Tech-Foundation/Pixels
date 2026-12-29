//! What the fuzz targets share: the count of inputs that got as far as what
//! a target tests, decoding by rows, and PNG checksums made right.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use otf_pixels_codec_png::{ColorType, Crc32, Header, Level, SIGNATURE, zlib_compress};
use otf_pixels_core::{Decoder, Limits};

struct Tally {
    inputs: u64,
    reached: u64,
    printed: Option<Instant>,
}

static TALLY: Mutex<Tally> = Mutex::new(Tally {
    inputs: 0,
    reached: 0,
    printed: None,
});

/// Count an input, and whether it reached what the target tests. The totals
/// go to stderr about once a second, as libFuzzer ends the process without a
/// chance to do it last. `scripts/fuzz.sh` fails a target under a fifth.
pub fn record(reached: bool) {
    let mut tally = TALLY.lock().unwrap();
    tally.inputs += 1;
    tally.reached += u64::from(reached);
    if tally
        .printed
        .is_none_or(|at| at.elapsed() >= Duration::from_secs(1))
    {
        tally.printed = Some(Instant::now());
        eprintln!(
            "reach: {} of {} inputs, {}%",
            tally.reached,
            tally.inputs,
            tally.reached * 100 / tally.inputs
        );
    }
}

/// Read every row of at most `frames` frames, until one fails. Whether the
/// first row came out: then the input got through the headers and into the
/// pixels.
pub fn read_all(decoder: &mut dyn Decoder, frames: u32) -> bool {
    let mut any = false;
    for _ in 0..frames {
        for _ in 0..decoder.descriptor().height {
            // PNG's `tRNS` can widen the format once the stream is parsed,
            // so the row length is read again rather than kept.
            let mut row = vec![0_u8; decoder.descriptor().row_bytes()];
            if decoder.read_row(&mut row).is_err() {
                return any;
            }
            any = true;
        }
        match decoder.advance_frame() {
            Ok(Some(_)) => {}
            Ok(None) | Err(_) => return any,
        }
    }
    any
}

/// `data` as a PNG whose chunks have the right checksums, or `None` if it has
/// none that are wrong. A mutated chunk almost never keeps its own, so without
/// this nearly every input stops there.
pub fn with_png_checksums(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = data.to_vec();
    let mut at = 8;
    while let Some(length) = out.get(at..at + 4) {
        let length = u32::from_be_bytes(length.try_into().unwrap()) as usize;
        let end = at.checked_add(8)?.checked_add(length)?;
        let Some(chunk) = out.get(at + 4..end) else {
            break;
        };
        let crc = Crc32::of(chunk).to_be_bytes();
        let Some(slot) = out.get_mut(end..end + 4) else {
            break;
        };
        slot.copy_from_slice(&crc);
        at = end + 4;
    }
    (out != data).then_some(out)
}

/// The raster of `len` bytes an input stands for: its bytes, repeated if it
/// is too short. `None` if it has none.
pub fn raster(data: &[u8], len: usize) -> Option<Vec<u8>> {
    (!data.is_empty()).then(|| data.iter().copied().cycle().take(len).collect())
}

/// One of `files` with up to four bytes changed, both as `data` says, or
/// `None` if it is too short to say. Damage to a valid file gets deeper than
/// a mutation of one, most of which end in the headers.
pub fn edited(data: &[u8], files: &[&[u8]]) -> Option<Vec<u8>> {
    let [file, count, edits @ ..] = data else {
        return None;
    };
    let mut out = files.get(usize::from(*file) % files.len())?.to_vec();
    let count = usize::from(count % 4) + 1;
    let mut any = false;
    for edit in edits.chunks_exact(3).take(count) {
        let place = usize::from(u16::from_le_bytes([edit[0], edit[1]]));
        let at = place * out.len() / 65_536;
        out[at] ^= edit[2].max(1);
        any = true;
    }
    any.then_some(out)
}

/// A whole PNG that `data` describes: its header, of any colour type, depth
/// and interlacing, up to 40 × 40; its palette and transparency; and its
/// scanlines, each with a filter there is. `None` if `data` is too short.
/// No damage to a real file gets as far: DEFLATE's tables rarely survive it.
pub fn built_png(data: &[u8]) -> Option<Vec<u8>> {
    let [width, height, kind, extra, body @ ..] = data else {
        return None;
    };
    const KINDS: [(ColorType, &[u8]); 5] = [
        (ColorType::Grayscale, &[1, 2, 4, 8, 16]),
        (ColorType::Rgb, &[8, 16]),
        (ColorType::Palette, &[1, 2, 4, 8]),
        (ColorType::GrayscaleAlpha, &[8, 16]),
        (ColorType::Rgba, &[8, 16]),
    ];
    let (color_type, depths) = KINDS[usize::from(kind % 5)];
    let depth = depths[usize::from(kind / 5) % depths.len()];
    let size = [width, height].map(|side| u32::from(side % 40) + 1);
    let mut ihdr = size.map(u32::to_be_bytes).concat();
    ihdr.extend([depth, color_type.to_byte(), 0, 0, extra & 1]);
    let header = Header::parse(&ihdr, &Limits::default()).expect("a header there is");

    let mut lines = raster(body, header.filtered_size())?;
    // Column start and step, then row start and step, of each pass (§8.1).
    const WHOLE: [[u32; 4]; 1] = [[0, 1, 0, 1]];
    const ADAM7: [[u32; 4]; 7] = [
        [0, 8, 0, 8],
        [4, 8, 0, 8],
        [0, 4, 4, 8],
        [2, 4, 0, 4],
        [0, 2, 2, 4],
        [1, 2, 0, 2],
        [0, 1, 1, 2],
    ];
    let passes: &[[u32; 4]] = if header.interlaced { &ADAM7 } else { &WHOLE };
    let mut at = 0;
    for [x, dx, y, dy] in passes {
        let columns = header.width.saturating_sub(*x).div_ceil(*dx);
        let rows = header.height.saturating_sub(*y).div_ceil(*dy);
        for _ in 0..if columns == 0 { 0 } else { rows } {
            lines[at] %= 5;
            at += header.row_bytes(columns) + 1;
        }
    }
    assert_eq!(at, lines.len(), "the passes fill the stream");

    let mut png = SIGNATURE.to_vec();
    let mut chunk = |kind: &[u8; 4], payload: &[u8]| {
        png.extend((payload.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend(kind);
        png.extend(payload);
        let crc = Crc32::of(&png[start..]);
        png.extend(crc.to_be_bytes());
    };
    chunk(b"IHDR", &ihdr);
    let transparent = extra & 2 != 0;
    if color_type == ColorType::Palette {
        // Now and then too short for the indices, which is an error.
        let full = 1_usize << header.bit_depth;
        let entries = if extra & 4 != 0 {
            full.div_ceil(2)
        } else {
            full
        };
        chunk(b"PLTE", &raster(body, entries * 3)?);
        if transparent {
            chunk(
                b"tRNS",
                &raster(body, usize::from(extra >> 3) % entries + 1)?,
            );
        }
    } else if transparent && matches!(color_type, ColorType::Grayscale | ColorType::Rgb) {
        chunk(b"tRNS", &raster(body, color_type.channels() * 2)?);
    }
    chunk(b"IDAT", &zlib_compress(&lines, Level::FAST).unwrap());
    chunk(b"IEND", &[]);
    Some(png)
}
