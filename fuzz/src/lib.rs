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
///
/// An input as short as the longest recipe is one: which file, how many
/// edits, then each one's place and change. Of a longer one the recipe is a
/// hash. Those are mostly mutated files, which all start alike: read as they
/// are, `RIFF` and what follows would name one and the same edit for nearly
/// every input of a grown WebP corpus.
pub fn edited(data: &[u8], files: &[&[u8]]) -> Option<Vec<u8>> {
    const RECIPE: usize = 2 + 4 * 3;
    let hashed = (data.len() > RECIPE).then(|| {
        let mut hash = [0xcbf2_9ce4_8422_2325_u64, 0x9e37_79b9_7f4a_7c15];
        for &byte in data {
            for half in &mut hash {
                *half = (*half ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        // FNV leaves the low bits weak; this is SplitMix64's finish.
        hash.map(|half| {
            let half = (half ^ (half >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let half = (half ^ (half >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (half ^ (half >> 31)).to_le_bytes()
        })
        .concat()
    });
    let [file, count, edits @ ..] = hashed.as_deref().unwrap_or(data) else {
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

/// Writes DEFLATE's bits, the first in the lowest.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    used: u32,
}

impl Bits {
    fn put(&mut self, value: u32, count: u32) {
        for i in 0..count {
            if self.used == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << self.used;
            self.used = (self.used + 1) % 8;
        }
    }

    /// A Huffman code, which goes highest bit first.
    fn code(&mut self, (code, length): (u32, u32)) {
        assert!(length > 0, "a symbol without a code");
        for i in (0..length).rev() {
            self.put(code >> i & 1, 1);
        }
    }
}

/// The canonical code of each symbol (RFC 1951 §3.2.2), and its length.
fn canonical(lengths: &[u32]) -> Vec<(u32, u32)> {
    let mut codes = vec![(0, 0); lengths.len()];
    let mut next = 0;
    for length in 1..=15 {
        for (symbol, _) in lengths.iter().enumerate().filter(|&(_, &l)| l == length) {
            codes[symbol] = (next, length);
            next += 1;
        }
        next <<= 1;
    }
    codes
}

/// The bytes of an input in turn, and zeros after them.
struct Input<'a> {
    data: &'a [u8],
    at: usize,
}

impl Input<'_> {
    fn byte(&mut self) -> usize {
        let byte = self.data.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        usize::from(byte)
    }

    /// Lengths of a complete code for the `used` symbols, at least two: one
    /// leaf, split until there are enough, where the input says.
    fn lengths(&mut self, used: &[bool]) -> Vec<u32> {
        let count = used.iter().filter(|&&u| u).count();
        let mut leaves = vec![0];
        while leaves.len() < count {
            let mut at = self.byte() % leaves.len();
            while leaves[at] == 15 {
                at = (at + 1) % leaves.len();
            }
            leaves[at] += 1;
            leaves.push(leaves[at]);
        }
        let mut leaves = leaves.into_iter();
        used.iter()
            .map(|&u| if u { leaves.next().unwrap() } else { 0 })
            .collect()
    }
}

/// One step of a DEFLATE block.
enum Token {
    Literal(u8),
    /// Length symbol less 257 and its extra bits; distance symbol and its.
    Match([usize; 2], [usize; 2]),
}

/// A whole DEFLATE stream that `data` describes, and what it inflates to:
/// stored, fixed and dynamic blocks, with codes of any shape, literals, and
/// matches of any length and distance there is. `None` if `data` is too
/// short. Damage to a compressed stream seldom gets as far: a table stops
/// being a code, or a distance points before the start.
pub fn built_deflate(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    /// Extra bits of length symbol `s` + 257, and of distance symbol `s`.
    fn extra(s: usize, first: usize, per: usize) -> usize {
        if s < first { 0 } else { s / per - 1 }
    }
    if data.len() < 4 {
        return None;
    }
    // The first length or distance each symbol stands for (§3.2.5).
    let bases = |count: usize, start: usize, first, per| {
        let mut base = start;
        (0..count)
            .map(|s| {
                let this = base;
                base += 1 << extra(s, first, per);
                this
            })
            .collect::<Vec<usize>>()
    };
    let mut length_bases = bases(28, 3, 8, 4);
    length_bases.push(258);
    let distance_bases = bases(30, 1, 4, 2);
    let length_extra = |s| if s == 28 { 0 } else { extra(s, 8, 4) };

    let mut input = Input { data, at: 0 };
    let mut bits = Bits::default();
    let mut out: Vec<u8> = Vec::new();
    loop {
        let head = input.byte();
        let start = out.len();
        let mut tokens = Vec::new();
        for _ in 0..head / 4 {
            let kind = input.byte();
            // A stored block (type 0) has only literals.
            if kind % 2 == 0 || out.is_empty() || head % 4 == 0 {
                out.push(input.byte() as u8);
                tokens.push(Token::Literal(out[out.len() - 1]));
                continue;
            }
            let symbol = kind / 2 % 29;
            let mut more = input.byte() % (1 << length_extra(symbol));
            if symbol == 27 {
                // Its last value, 258, has a symbol of its own.
                more = more.min(30);
            }
            let reach = out.len().min(32_768);
            let distance = 1 + (input.byte() << 8 | input.byte()) % reach;
            let far = distance_bases.partition_point(|&base| base <= distance) - 1;
            for _ in 0..length_bases[symbol] + more {
                out.push(out[out.len() - distance]);
            }
            tokens.push(Token::Match(
                [symbol, more],
                [far, distance - distance_bases[far]],
            ));
        }
        let last = input.at >= data.len();
        bits.put(u32::from(last), 1);
        let (literals, distances) = match head % 4 {
            0 => {
                bits.put(0, 2);
                bits.used = 0;
                let length = (out.len() - start) as u16;
                bits.bytes.extend(length.to_le_bytes());
                bits.bytes.extend((!length).to_le_bytes());
                bits.bytes.extend(&out[start..]);
                if last {
                    return Some((bits.bytes, out));
                }
                continue;
            }
            1 => {
                bits.put(1, 2);
                let lengths = (0..288).map(|s| match s {
                    0..144 => 8,
                    144..256 => 9,
                    256..280 => 7,
                    _ => 8,
                });
                (lengths.collect::<Vec<u32>>(), vec![5; 30])
            }
            _ => {
                bits.put(2, 2);
                // Literal 0 and the end, so there are two; and two distances
                // if there are any.
                let mut literals = vec![false; 286];
                literals[0] = true;
                literals[256] = true;
                let mut distances = vec![false; 30];
                for token in &tokens {
                    match token {
                        Token::Literal(byte) => literals[usize::from(*byte)] = true,
                        Token::Match([length, _], [far, _]) => {
                            literals[257 + length] = true;
                            distances[..2].fill(true);
                            distances[*far] = true;
                        }
                    }
                }
                let cut = |used: &mut Vec<bool>, least: usize| {
                    let end = used.iter().rposition(|&u| u).map_or(0, |at| at + 1);
                    used.truncate(end.max(least));
                };
                cut(&mut literals, 257);
                cut(&mut distances, 1);
                let literals = input.lengths(&literals);
                let distances = if distances.iter().any(|&u| u) {
                    input.lengths(&distances)
                } else {
                    vec![0]
                };
                write_tables(&mut bits, &literals, &distances);
                (literals, distances)
            }
        };
        let (literals, distances) = (canonical(&literals), canonical(&distances));
        for token in tokens {
            match token {
                Token::Literal(byte) => bits.code(literals[usize::from(byte)]),
                Token::Match([length, more], [far, further]) => {
                    bits.code(literals[257 + length]);
                    bits.put(more as u32, length_extra(length) as u32);
                    bits.code(distances[far]);
                    bits.put(further as u32, extra(far, 4, 2) as u32);
                }
            }
        }
        bits.code(literals[256]);
        if last {
            return Some((bits.bytes, out));
        }
    }
}

/// A dynamic block's two tables (RFC 1951 §3.2.7), runs shortened.
fn write_tables(bits: &mut Bits, literals: &[u32], distances: &[u32]) {
    bits.put(literals.len() as u32 - 257, 5);
    bits.put(distances.len() as u32 - 1, 5);
    // Nineteen symbols: thirteen codes of 4 bits and six of 5 are complete.
    let lengths: Vec<u32> = (0..19).map(|s| if s < 13 { 4 } else { 5 }).collect();
    let codes = canonical(&lengths);
    bits.put(19 - 4, 4);
    for symbol in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ] {
        bits.put(lengths[symbol], 3);
    }
    let all = [literals, distances].concat();
    let mut at = 0;
    while let Some(&length) = all.get(at) {
        let run = all[at..].iter().take_while(|&&l| l == length).count();
        at += match (length, run) {
            (0, 11..) => {
                bits.code(codes[18]);
                bits.put(run.min(138) as u32 - 11, 7);
                run.min(138)
            }
            (0, 3..) => {
                bits.code(codes[17]);
                bits.put(run as u32 - 3, 3);
                run
            }
            (1.., 3..) if at > 0 && all[at - 1] == length => {
                bits.code(codes[16]);
                bits.put(run.min(6) as u32 - 3, 2);
                run.min(6)
            }
            _ => {
                bits.code(codes[length as usize]);
                1
            }
        };
    }
}
