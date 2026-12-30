//! LUT-based ICC transforms: `lut8Type`, `lut16Type`, `lutAToBType` and
//! `lutBToAType` (ICC.1:2022 §10.10–10.13), from 3 or 4 device channels to
//! the profile connection space.
//!
//! Interpolation is lcms2's: tetrahedral over the last three channels, and
//! linear over the first of four, so results can be held to it closely.

use super::{Curve, Matrix, Unconvertible, be16, be32, s15};

/// The most values a colour lookup table may hold: grid points to the power
/// of input channels, times output channels.
///
/// Real tables are far smaller: 17 points over CMYK is 250 563, and 33 over
/// CMYK, the largest in common use, 3 557 763.
pub(crate) const MAX_CLUT_VALUES: u64 = 1 << 22;

/// How finely a formula or gamma curve is sampled: 16 steps to each step of
/// 8 bits, so 8-bit values land on a sample.
const CURVE_SAMPLES: usize = 255 * 16 + 1;

/// The profile connection space a table's output is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pcs {
    Xyz,
    Lab,
}

/// A device-to-PCS transform read from a profile's `A2B` tag.
#[derive(Debug)]
pub(super) struct Lut {
    /// Device channels, 3 or 4.
    pub(super) inputs: usize,
    stages: Vec<Stage>,
    pcs: Pcs,
    /// `lut16Type` encodes Lab as ICC v2 did, 100 being 0xFF00 rather than
    /// 0xFFFF, in v4 profiles as well (§10.10).
    old_lab: bool,
}

#[derive(Debug)]
enum Stage {
    /// One sampled curve per channel, over 0..=1.
    Curves(Vec<Vec<f32>>),
    /// A matrix and an offset, on three channels.
    Matrix([[f32; 3]; 3], [f32; 3]),
    Clut(Clut),
}

/// A lookup table: `outputs` values per grid point, the last channel varying
/// fastest.
#[derive(Debug)]
struct Clut {
    /// Grid points along each channel, at least 2.
    grid: Vec<usize>,
    /// How far apart neighbours along each channel are in `values`.
    steps: Vec<usize>,
    /// Three outputs a grid point.
    values: Vec<f32>,
}

type Parsed<T> = std::result::Result<T, Unconvertible>;

const TRUNCATED: Unconvertible = Unconvertible::Malformed("a lookup table runs past its tag");

impl Lut {
    /// Read `tag`, which must take `inputs` channels to the three of `pcs`.
    pub(super) fn parse(tag: &[u8], inputs: usize, pcs: Pcs) -> Parsed<Self> {
        let kind = tag.get(..4).ok_or(TRUNCATED)?;
        let (Some(&i), Some(&o)) = (tag.get(8), tag.get(9)) else {
            return Err(TRUNCATED);
        };
        if usize::from(i) != inputs || o != 3 {
            return Err(Unconvertible::Malformed(
                "a lookup table's channels are not its colour space's",
            ));
        }
        let stages = match kind {
            b"mft1" => Self::old_stages(tag, inputs, Width::Eight)?,
            b"mft2" => Self::old_stages(tag, inputs, Width::Sixteen)?,
            b"mAB " => Self::new_stages(tag, inputs, true)?,
            b"mBA " => Self::new_stages(tag, inputs, false)?,
            _ => {
                return Err(Unconvertible::Malformed(
                    "an A2B tag is not a lookup table type",
                ));
            }
        };
        Ok(Self {
            inputs,
            stages,
            pcs,
            old_lab: kind == b"mft2",
        })
    }

    /// `lut8Type` and `lut16Type`: matrix, input tables, CLUT, output tables.
    fn old_stages(tag: &[u8], inputs: usize, width: Width) -> Parsed<Vec<Stage>> {
        let points = usize::from(*tag.get(10).ok_or(TRUNCATED)?);
        let mut stages = Vec::new();
        // The matrix is for XYZ input, but lcms2 applies it to any three
        // channels, and a profile has the identity where it has no meaning.
        let matrix = read_matrix(tag, 12)?;
        if inputs == 3 && matrix != super::IDENTITY {
            stages.push(Stage::Matrix(narrow(&matrix), [0.0; 3]));
        }
        let (entries_in, entries_out, mut at) = match width {
            Width::Eight => (256, 256, 48),
            Width::Sixteen => (
                usize::from(be16(tag, 48).ok_or(TRUNCATED)?),
                usize::from(be16(tag, 50).ok_or(TRUNCATED)?),
                52,
            ),
        };
        if !(2..=4096).contains(&entries_in) || !(2..=4096).contains(&entries_out) {
            return Err(Unconvertible::Malformed(
                "a lookup table's curves need 2 to 4096 entries",
            ));
        }
        let curves = |channels: usize, entries: usize, at: &mut usize| {
            (0..channels)
                .map(|_| width.read(tag, at, entries))
                .collect::<Parsed<Vec<_>>>()
                .map(Stage::Curves)
        };
        stages.push(curves(inputs, entries_in, &mut at)?);
        stages.push(Stage::Clut(Clut::read(
            tag,
            &mut at,
            vec![points; inputs],
            width,
        )?));
        stages.push(curves(3, entries_out, &mut at)?);
        Ok(stages)
    }

    /// `lutAToBType`: A curves, CLUT, M curves, matrix, B curves; and
    /// `lutBToAType`, the same elements the other way round. All but the B
    /// curves may be absent.
    fn new_stages(tag: &[u8], inputs: usize, a_to_b: bool) -> Parsed<Vec<Stage>> {
        let offset = |at: usize| Ok(be32(tag, at).ok_or(TRUNCATED)? as usize);
        let [b, matrix, m, clut, a] = [12, 16, 20, 24, 28].map(offset);
        let (b, matrix, m, clut, a) = (b?, matrix?, m?, clut?, a?);
        if b == 0 {
            return Err(Unconvertible::Malformed("a lookup table has no B curves"));
        }
        // The CLUT is what changes the channel count, on its A side.
        if clut == 0 && inputs != 3 {
            return Err(Unconvertible::Malformed(
                "a table of four channels has no colour lookup table",
            ));
        }
        let (a_channels, b_channels) = if a_to_b { (inputs, 3) } else { (3, inputs) };
        let mut stages = Vec::new();
        if a != 0 {
            stages.push(read_curves(tag, a, a_channels)?);
        }
        if clut != 0 {
            let grid = tag
                .get(clut..)
                .and_then(|t| t.get(..inputs))
                .ok_or(TRUNCATED)?;
            let width = match tag.get(clut.saturating_add(16)) {
                Some(1) => Width::Eight,
                Some(2) => Width::Sixteen,
                Some(_) => {
                    return Err(Unconvertible::Malformed(
                        "a colour lookup table is neither 8- nor 16-bit",
                    ));
                }
                None => return Err(TRUNCATED),
            };
            let grid = grid.iter().map(|&g| usize::from(g)).collect();
            let mut at = clut.saturating_add(20);
            stages.push(Stage::Clut(Clut::read(tag, &mut at, grid, width)?));
        }
        // On the B side of the table: three channels for `mAB`, and for
        // `mBA` the device's, whose matrix needs them to be three.
        if m != 0 {
            stages.push(read_curves(tag, m, b_channels)?);
        }
        if matrix != 0 && b_channels == 3 {
            let mut offsets = [0.0; 3];
            for (i, slot) in offsets.iter_mut().enumerate() {
                *slot = s15(tag, matrix.saturating_add(36 + 4 * i)).ok_or(TRUNCATED)? as f32;
            }
            stages.push(Stage::Matrix(narrow(&read_matrix(tag, matrix)?), offsets));
        }
        stages.push(read_curves(tag, b, b_channels)?);
        if !a_to_b {
            stages.reverse();
        }
        Ok(stages)
    }

    /// Device values in 0..=1 to XYZ, relative to the D50 of the PCS.
    pub(super) fn to_xyz(&self, device: [f32; 4]) -> [f32; 3] {
        let mut v = device;
        for stage in &self.stages {
            match stage {
                Stage::Curves(curves) => {
                    for (x, curve) in v.iter_mut().zip(curves) {
                        *x = sample(curve, *x);
                    }
                }
                Stage::Matrix(m, offset) => {
                    let [x, y, z, _] = v;
                    for ((out, [a, b, c]), o) in v.iter_mut().zip(m).zip(offset) {
                        *out = a * x + b * y + c * z + o;
                    }
                }
                Stage::Clut(clut) => {
                    let [x, y, z] = clut.at(v);
                    v = [x, y, z, 0.0];
                }
            }
        }
        let [x, y, z, _] = v;
        match self.pcs {
            // 1.0 stands for 1 + 32767/32768 (§6.3.4.2).
            Pcs::Xyz => [x, y, z].map(|c| c * (1.0 + 32767.0 / 32768.0)),
            Pcs::Lab if self.old_lab => {
                let unit = 65535.0 / 65280.0;
                lab_to_xyz([
                    x * 100.0 * unit,
                    y * 255.0 * unit - 128.0,
                    z * 255.0 * unit - 128.0,
                ])
            }
            Pcs::Lab => lab_to_xyz([x * 100.0, y * 255.0 - 128.0, z * 255.0 - 128.0]),
        }
    }
}

/// CIELAB to XYZ relative to D50.
fn lab_to_xyz([l, a, b]: [f32; 3]) -> [f32; 3] {
    let y = (l + 16.0) / 116.0;
    let linear = |t: f32| {
        if t <= 24.0 / 116.0 {
            (108.0 / 841.0) * (t - 16.0 / 116.0)
        } else {
            t * t * t
        }
    };
    let [wx, wy, wz] = super::D50;
    [
        linear(y + a / 500.0) * wx as f32,
        linear(y) * wy as f32,
        linear(y - b / 200.0) * wz as f32,
    ]
}

/// The bytes of a table's samples.
#[derive(Clone, Copy)]
enum Width {
    Eight,
    Sixteen,
}

impl Width {
    /// `count` samples at `at` as 0..=1, moving `at` past them.
    fn read(self, tag: &[u8], at: &mut usize, count: usize) -> Parsed<Vec<f32>> {
        let size = match self {
            Self::Eight => count,
            Self::Sixteen => count.saturating_mul(2),
        };
        let end = at.saturating_add(size);
        // Checked before anything is allocated for it.
        let bytes = tag.get(*at..end).ok_or(TRUNCATED)?;
        *at = end;
        Ok(match self {
            Self::Eight => bytes.iter().map(|&v| f32::from(v) / 255.0).collect(),
            Self::Sixteen => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&v| f32::from(u16::from_be_bytes(v)) / 65535.0)
                .collect(),
        })
    }
}

fn read_matrix(tag: &[u8], at: usize) -> Parsed<Matrix> {
    let mut out = [[0.0; 3]; 3];
    for (i, slot) in out.iter_mut().flatten().enumerate() {
        *slot = s15(tag, at.saturating_add(4 * i)).ok_or(TRUNCATED)?;
    }
    Ok(out)
}

fn narrow(m: &Matrix) -> [[f32; 3]; 3] {
    m.map(|row| row.map(|v| v as f32))
}

/// `channels` curves one after another at `at`, each padded to 4 bytes.
fn read_curves(tag: &[u8], mut at: usize, channels: usize) -> Parsed<Stage> {
    let mut curves = Vec::with_capacity(channels);
    for _ in 0..channels {
        let (curve, size) = Curve::parse(tag.get(at..).ok_or(TRUNCATED)?)?;
        at = at.saturating_add(size.next_multiple_of(4));
        curves.push(match curve {
            Curve::Table(table) => table.iter().map(|&v| v as f32).collect(),
            curve => (0..CURVE_SAMPLES)
                .map(|i| curve.eval(i as f64 / (CURVE_SAMPLES - 1) as f64) as f32)
                .collect(),
        });
    }
    Ok(Stage::Curves(curves))
}

/// `curve` at `x`, clipped to 0..=1, linear between its samples.
fn sample(curve: &[f32], x: f32) -> f32 {
    let last = curve.len().saturating_sub(1);
    let at = unit(x) * last as f32;
    let i = (at as usize).min(last.saturating_sub(1));
    let (a, b) = (
        curve.get(i).copied().unwrap_or(0.0),
        curve.get(i + 1).copied().unwrap_or(0.0),
    );
    a + (b - a) * (at - i as f32)
}

/// `x` clipped to 0..=1, not-a-number being 0.
fn unit(x: f32) -> f32 {
    if x > 0.0 { x.min(1.0) } else { 0.0 }
}

impl Clut {
    /// The table at `at`, moving `at` past it.
    fn read(tag: &[u8], at: &mut usize, grid: Vec<usize>, width: Width) -> Parsed<Self> {
        if grid.iter().any(|&points| points < 2) {
            return Err(Unconvertible::Malformed(
                "a colour lookup table needs 2 grid points a channel",
            ));
        }
        let requested = grid.iter().fold(3_u64, |product, &points| {
            product.saturating_mul(points as u64)
        });
        if requested > MAX_CLUT_VALUES {
            return Err(Unconvertible::ClutTooLarge {
                requested,
                allowed: MAX_CLUT_VALUES,
            });
        }
        let values = width.read(tag, at, requested as usize)?;
        let mut steps = vec![3; grid.len()];
        for i in (1..grid.len()).rev() {
            steps[i - 1] = steps[i] * grid[i];
        }
        Ok(Self {
            grid,
            steps,
            values,
        })
    }

    /// The table at `input`, one value per grid channel.
    fn at(&self, input: [f32; 4]) -> [f32; 3] {
        let mut base = 0;
        // Each channel's step to its next grid point and how far along.
        let mut axes = [(0, 0.0_f32); 4];
        for (((axis, &x), &points), &step) in
            axes.iter_mut().zip(&input).zip(&self.grid).zip(&self.steps)
        {
            let at = unit(x) * (points - 1) as f32;
            let i = (at as usize).min(points - 2);
            base += i * step;
            *axis = (step, at - i as f32);
        }
        match axes {
            [x, y, z, _] if self.grid.len() == 3 => self.tetrahedron(base, [x, y, z]),
            [(step, t), x, y, z] => {
                let from = self.tetrahedron(base, [x, y, z]);
                if t == 0.0 {
                    return from;
                }
                let to = self.tetrahedron(base + step, [x, y, z]);
                [0, 1, 2].map(|c| from[c] + (to[c] - from[c]) * t)
            }
        }
    }

    /// Tetrahedral interpolation in the cell at `base`: along the edges in
    /// order of how far the point is along each, from the near corner to the
    /// far one.
    fn tetrahedron(&self, base: usize, mut axes: [(usize, f32); 3]) -> [f32; 3] {
        axes.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let [(s0, f0), (s1, f1), (s2, f2)] = axes;
        let corner = |at: usize| -> [f32; 3] {
            self.values
                .get(at..at + 3)
                .and_then(|v| v.try_into().ok())
                .unwrap_or_default()
        };
        let corners = [
            (corner(base), 1.0 - f0),
            (corner(base + s0), f0 - f1),
            (corner(base + s0 + s1), f1 - f2),
            (corner(base + s0 + s1 + s2), f2),
        ];
        [0, 1, 2].map(|c| corners.iter().map(|(v, weight)| v[c] * weight).sum())
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests operate on known-good values"
)]
mod tests {
    use super::*;

    /// A `lut8Type` tag: the identity matrix, straight curves, `points` a
    /// channel, and `values` in the table.
    fn lut8(inputs: u8, points: u8, values: &[u8]) -> Vec<u8> {
        let mut tag = b"mft1\0\0\0\0".to_vec();
        tag.extend([inputs, 3, points, 0]);
        for i in 0..9 {
            tag.extend((if i % 4 == 0 { 65536_i32 } else { 0 }).to_be_bytes());
        }
        let straight: Vec<u8> = (0..=255).collect();
        tag.extend(straight.repeat(usize::from(inputs)));
        tag.extend(values);
        tag.extend(straight.repeat(3));
        tag
    }

    fn gamma(g: u16) -> Vec<u8> {
        let mut out = b"curv\0\0\0\0\0\0\0\x01".to_vec();
        out.extend(g.to_be_bytes());
        out.extend([0, 0]);
        out
    }

    /// `mAB ` or `mBA ` from its elements in offset order: B, matrix, M,
    /// CLUT, A.
    fn new_type(kind: &[u8; 4], inputs: u8, parts: [Option<Vec<u8>>; 5]) -> Vec<u8> {
        let mut offsets = Vec::new();
        let mut body = Vec::new();
        for part in parts {
            let at = if part.is_some() { 32 + body.len() } else { 0 };
            offsets.extend((at as u32).to_be_bytes());
            body.extend(part.unwrap_or_default());
            body.resize(body.len().next_multiple_of(4), 0);
        }
        [&kind[..], &[0; 4], &[inputs, 3, 0, 0], &offsets, &body].concat()
    }

    fn clut_part(grid: &[u8], values: &[u8]) -> Vec<u8> {
        let mut out = grid.to_vec();
        out.resize(16, 0);
        out.extend([1, 0, 0, 0]);
        out.extend(values);
        out
    }

    fn matrix_part(m: [f64; 12]) -> Vec<u8> {
        m.iter()
            .flat_map(|v| ((v * 65536.0) as i32).to_be_bytes())
            .collect()
    }

    fn near(got: [f32; 3], want: [f32; 3]) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-4, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn a_grid_point_is_its_value_whichever_the_channel() {
        // 2 points over 4 channels, each corner its own number.
        let values: Vec<u8> = (0..48).map(|v| v * 5).collect();
        let lut = Lut::parse(&lut8(4, 2, &values), 4, Pcs::Xyz).unwrap();
        for corner in 0..16_usize {
            let device = [3, 2, 1, 0].map(|bit| (corner >> bit & 1) as f32);
            let scale = (1.0 + 32767.0 / 32768.0) / 255.0;
            let want = [0, 1, 2].map(|c| f32::from(values[corner * 3 + c]) * scale);
            near(lut.to_xyz(device), want);
        }
    }

    #[test]
    fn interpolation_is_tetrahedral() {
        // Only the far corner is 1: inside the cell the value is the least
        // of the three coordinates, where trilinear would give their product.
        let mut values = [0; 24];
        values[21..].fill(255);
        let lut = Lut::parse(&lut8(3, 2, &values), 3, Pcs::Xyz).unwrap();
        let least = 0.25 * (1.0 + 32767.0 / 32768.0);
        for device in [[0.25, 0.5, 0.75], [0.75, 0.25, 0.5], [0.5, 0.75, 0.25]] {
            let [a, b, c] = device;
            near(lut.to_xyz([a, b, c, 0.0]), [least; 3]);
        }
    }

    #[test]
    fn values_outside_the_range_are_clipped() {
        let values: Vec<u8> = (0..24).map(|v| v * 10).collect();
        let lut = Lut::parse(&lut8(3, 2, &values), 3, Pcs::Xyz).unwrap();
        near(
            lut.to_xyz([f32::NAN, -3.0, f32::NEG_INFINITY, 0.0]),
            lut.to_xyz([0.0; 4]),
        );
        near(
            lut.to_xyz([f32::INFINITY, 2.0, 1.5, 0.0]),
            lut.to_xyz([1.0; 4]),
        );
    }

    #[test]
    fn lab_white_is_d50_in_both_encodings() {
        for (old_lab, top) in [(false, 1.0), (true, 65280.0 / 65535.0)] {
            let neutral = if old_lab {
                32768.0 / 65535.0
            } else {
                128.0 / 255.0
            };
            let lut = Lut {
                inputs: 3,
                stages: Vec::new(),
                pcs: Pcs::Lab,
                old_lab,
            };
            near(
                lut.to_xyz([top, neutral, neutral, 0.0]),
                [0.9642, 1.0, 0.8249],
            );
            near(lut.to_xyz([0.0, neutral, neutral, 0.0]), [0.0; 3]);
        }
    }

    #[test]
    fn mba_runs_the_elements_of_mab_the_other_way() {
        // Squares first or last, around a matrix that halves and adds 0.25.
        let matrix = matrix_part([
            0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.25, 0.25, 0.25,
        ]);
        let parts = || {
            [
                Some(gamma(2 * 256).repeat(3)),
                Some(matrix.clone()),
                Some(gamma(256).repeat(3)),
                None,
                None,
            ]
        };
        let at = |kind| {
            let lut = Lut::parse(&new_type(kind, 3, parts()), 3, Pcs::Xyz).unwrap();
            lut.to_xyz([0.5, 0.5, 0.5, 0.0])[0] / (1.0 + 32767.0 / 32768.0)
        };
        // A to B: halved plus a quarter, then squared. B to A: squared first.
        assert!((at(b"mAB ") - 0.25).abs() < 1e-3);
        assert!((at(b"mBA ") - 0.375).abs() < 1e-3);
    }

    #[test]
    fn mba_reads_four_channels() {
        let values: Vec<u8> = (0..48).map(|v| v * 5).collect();
        let tag = new_type(
            b"mBA ",
            4,
            [
                Some(gamma(256).repeat(4)),
                None,
                None,
                Some(clut_part(&[2; 4], &values)),
                Some(gamma(256).repeat(3)),
            ],
        );
        let old = Lut::parse(&lut8(4, 2, &values), 4, Pcs::Xyz).unwrap();
        let new = Lut::parse(&tag, 4, Pcs::Xyz).unwrap();
        for device in [[0.0; 4], [1.0; 4], [0.2, 0.4, 0.6, 0.8]] {
            near(new.to_xyz(device), old.to_xyz(device));
        }
    }

    #[test]
    fn an_oversized_table_is_refused_before_its_bytes_are_looked_for() {
        // 255 points over 4 channels is 12.7 billion values, and none follow.
        let mut tag = lut8(4, 2, &[0; 48]);
        tag[10] = 255;
        let why = Lut::parse(&tag, 4, Pcs::Lab).unwrap_err();
        assert!(matches!(
            why,
            Unconvertible::ClutTooLarge {
                requested: 12_684_751_875,
                allowed: MAX_CLUT_VALUES,
            }
        ));
        let grid = clut_part(&[255; 4], &[]);
        for kind in [b"mAB ", b"mBA "] {
            let b = gamma(256).repeat(4);
            let tag = new_type(kind, 4, [Some(b), None, None, Some(grid.clone()), None]);
            assert!(matches!(
                Lut::parse(&tag, 4, Pcs::Lab),
                Err(Unconvertible::ClutTooLarge { .. })
            ));
        }
        // 33 points over CMYK are allowed, so what is wrong is their absence.
        tag[10] = 33;
        assert!(matches!(
            Lut::parse(&tag, 4, Pcs::Lab),
            Err(Unconvertible::Malformed(_))
        ));
    }

    #[test]
    fn damaged_tables_are_malformed_at_every_length() {
        let values: Vec<u8> = (0..48).collect();
        let whole = lut8(4, 2, &values);
        assert!(Lut::parse(&whole, 4, Pcs::Lab).is_ok());
        let new = new_type(
            b"mAB ",
            4,
            [
                Some(gamma(256).repeat(3)),
                Some(matrix_part([0.5; 12])),
                Some(gamma(256).repeat(3)),
                Some(clut_part(&[2; 4], &values)),
                Some(gamma(256).repeat(4)),
            ],
        );
        assert!(Lut::parse(&new, 4, Pcs::Lab).is_ok());
        for whole in [&whole, &new] {
            // The last curve's padding is not missed.
            for length in 0..whole.len() - 2 {
                assert!(
                    matches!(
                        Lut::parse(&whole[..length], 4, Pcs::Lab),
                        Err(Unconvertible::Malformed(_))
                    ),
                    "{length} of {} bytes",
                    whole.len()
                );
            }
        }
        // One grid point, channels that are not the profile's, no B curves,
        // and four channels with nothing to make three of them.
        let refused = |tag: &[u8]| {
            assert!(matches!(
                Lut::parse(tag, 4, Pcs::Lab),
                Err(Unconvertible::Malformed(_))
            ));
        };
        for (at, value) in [(10, 1), (8, 3), (9, 4)] {
            let mut tag = whole.clone();
            tag[at] = value;
            refused(&tag);
        }
        refused(&new_type(b"mAB ", 4, [None, None, None, None, None]));
        let b = gamma(256).repeat(3);
        refused(&new_type(b"mAB ", 4, [Some(b), None, None, None, None]));
        refused(b"curv\0\0\0\0\x04\x03\0\0");
    }
}
