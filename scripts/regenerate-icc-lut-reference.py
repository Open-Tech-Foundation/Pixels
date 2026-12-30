#!/usr/bin/env python3
"""Regenerate the LUT-based ICC fixtures for the otf-pixels facade.

Profiles are written here from a made-up ink model and a made-up monitor, not
copied from anywhere, so the fixtures carry no third-party data. lcms2
(through Pillow's ImageCms) converts the same pixels to sRGB, which is the
reference: never our own colour code, which is what is on trial.

The destination is a **v2** matrix/TRC sRGB profile. With a v4 one, which is
what lcms2's and Pillow's built-in sRGB is, lcms2 forces black point
compensation on for the perceptual intent; we do not apply it (ADR-0024).

Profiles, each with only an ``A2B0`` table
--------
``cmyk_v2.icc``      ICC v2 CMYK, ``lut16Type``, 9 points, Lab.
``cmyk_v2_lut8.icc`` ICC v2 CMYK, ``lut8Type``, 7 points, Lab.
``cmyk_v4.icc``      ICC v4 CMYK, ``lutAToBType``, 16-bit, 5x6x7x8 points,
                     Lab, with all five elements.
``rgb_v2_xyz.icc``   ICC v2 RGB, ``lut16Type``, 9 points, XYZ.
``rgb_v2_lut8.icc``  ICC v2 RGB, ``lut8Type`` with a matrix, 9 points, Lab.
``rgb_v4.icc``       ICC v4 RGB, ``lutAToBType``, 8-bit, 9x10x11 points, Lab.
``rgb_v4_xyz.icc``   ICC v4 RGB, ``lutAToBType``, no CLUT, XYZ.

Fixtures
--------
``cmyk.raw``           96x96 CMYK8, 255 being full ink.
``{cmyk_*}.srgb.raw``  lcms2's perceptual conversion of it: RGB8.
``{rgb_*}.png``        an RGB card tagged with the profile, and its
``{rgb_*}.srgb.raw``.

CMYK files, in ``cmyk/`` beside the first directory
----------
``adobe.jpg``          baseline, Adobe marker with transform 0, inverted, with
                       the profile ``cmyk_v2_lut8``.
``adobe_progressive.jpg``  the same, progressive, with ``cmyk_v4``.
``ycck.jpg``           baseline, Adobe marker with transform 2, ``cmyk_v4``.
``ycck_progressive.jpg``   the same, progressive, with ``cmyk_v2_lut8``.
``no_profile.jpg``     ``adobe.jpg`` without its profile.
``no_marker.jpg``      and without its Adobe marker either.
``{jpeg}.cmyk.raw``    libjpeg's decode (through Pillow), 255 being full ink.
``lzw.tif``            8-bit, LZW with a predictor, with ``cmyk_v2``.
``sixteen.tif``        16-bit big-endian, no profile: `cmyk.raw` times 257.
``{file}.srgb.raw``    lcms2's conversion of that decode, for a file with a
                       profile; else (255 - ink)(255 - black) / 255, rounded,
                       which is what Skia does.

Requires Pillow (with lcms2).
"""

import argparse
import importlib.util
import io
import itertools
import os
import struct

from PIL import Image, ImageCms, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("icc_reference", os.path.join(HERE, "regenerate-icc-reference.py"))
icc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(icc)

SRGB_PRIMARIES = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]


def clip(v):
    return min(max(v, 0.0), 1.0)


def u8(v):
    return struct.pack(">B", round(clip(v) * 255))


def u16(v):
    return struct.pack(">H", round(clip(v) * 65535))


def to_lab(xyz):
    def f(t):
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t * (29 / 6) ** 2 / 3 + 4 / 29

    x, y, z = (f(v / w) for v, w in zip(xyz, icc.D50))
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def ink(c, m, y, k):
    """XYZ of overprinted inks: each lets part of X, Y and Z through."""
    paper = (0.86, 0.89, 0.71)
    full = ((0.17, 0.26, 0.62), (0.38, 0.19, 0.18), (0.80, 0.86, 0.09), (0.018, 0.02, 0.021))
    out = []
    for i in range(3):
        v = paper[i]
        for amount, through in zip((c, m, y, k), full):
            v *= (1 - amount) + amount * through[i]
        out.append(v)
    return out


MONITOR = icc.colorants([(0.66, 0.32), (0.27, 0.65), (0.14, 0.07)], icc.D65_XY)


def monitor(r, g, b):
    return [sum(MONITOR[j][i] * v for j, v in enumerate((r, g, b))) for i in range(3)]


# How each table's three outputs, 0..1, stand for a colour.
def lab_v2(xyz):
    """lut16Type: 100 and the zero of a and b are at 0xFF00 and 0x8000."""
    l, a, b = to_lab(xyz)
    return [v * 256 / 65535 for v in (l * 2.55, a + 128, b + 128)]


def lab_v4(xyz):
    l, a, b = to_lab(xyz)
    return [l / 100, (a + 128) / 255, (b + 128) / 255]


def as_xyz(xyz):
    return [v / (1 + 32767 / 32768) for v in xyz]


def grid(points, colour, undo=lambda i, v: v):
    """The table's values in order, the last channel varying fastest."""
    for at in itertools.product(*(range(n) for n in points)):
        values = colour([i / (n - 1) for i, n in zip(at, points)])
        yield from (undo(i, v) for i, v in enumerate(values))


def table(f, n, pack):
    return b"".join(pack(f(i / (n - 1))) for i in range(n))


IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def old_lut(pack, points, curves_in, entries, colour, matrix=IDENTITY):
    """lut8Type or lut16Type, with a slight curve to undo on the way out."""
    n = len(curves_in)
    out = b"mft1\0\0\0\0" if pack is u8 else b"mft2\0\0\0\0"
    out += bytes([n, 3, points, 0]) + b"".join(icc.s15(v) for row in matrix for v in row)
    if pack is u16:
        out += struct.pack(">HH", entries, 2 * entries)
    out += b"".join(table(f, entries, pack) for f in curves_in)
    out += b"".join(map(pack, grid([points] * n, colour, lambda _, v: clip(v) ** (1 / 1.2))))
    return out + table(lambda v: v**1.2, 256 if pack is u8 else 2 * entries, pack) * 3


def para(gamma):
    return b"para\0\0\0\0" + struct.pack(">HH", 0, 0) + icc.s15(gamma)


def pad(data):
    return data + b"\0" * (-len(data) % 4)


def new_lut(pack, b, matrix=None, m=None, clut=None, a=None):
    """lutAToBType. `clut` is (points, values)."""
    inputs = len(clut[0]) if clut else 3
    body, offsets = b"", []
    parts = [b"".join(map(pad, b))]
    parts.append(matrix and b"".join(icc.s15(v) for v in matrix))
    parts.append(m and b"".join(map(pad, m)))
    if clut:
        points, values = clut
        parts.append(bytes(points) + b"\0" * (16 - len(points)) + bytes([1 if pack is u8 else 2, 0, 0, 0])
                     + b"".join(map(pack, values)))
    else:
        parts.append(None)
    parts.append(a and b"".join(map(pad, a)))
    for part in parts:
        offsets.append(32 + len(body) if part else 0)
        body += pad(part or b"")
    return b"mAB \0\0\0\0" + bytes([inputs, 3, 0, 0]) + struct.pack(">5I", *offsets) + body


def lut_profile(name, version, space, pcs, lut):
    v4 = version >= 0x04000000
    raw = icc.profile(version, space, [
        (b"desc", (icc.mluc if v4 else icc.desc_v2)(name)),
        (b"cprt", (icc.mluc if v4 else icc.text_v2)("No copyright, use freely")),
        (b"wtpt", icc.xyz_tag(icc.D50)),
        (b"A2B0", lut),
    ])
    device = b"prtr" if space == b"CMYK" else b"mntr"
    return raw[:12] + device + raw[16:20] + pcs + raw[24:]


def gain(g):
    return lambda v: v**g


def cmyk_v4():
    # The CLUT holds what the M curves, matrix and B curves then make Lab.
    scale, shift = (0.9, 0.8, 0.85), (0.05, 0.1, 0.08)

    def undo(i, v):
        return clip((clip(v) ** (1 / 1.1) - shift[i]) / scale[i]) ** (1 / 0.9)

    values = list(grid([5, 6, 7, 8], lambda v: lab_v4(ink(*v)), undo))
    matrix = [scale[0], 0, 0, 0, scale[1], 0, 0, 0, scale[2], *shift]
    return new_lut(u16, [para(1.1)] * 3, matrix, [para(0.9)] * 3, ([5, 6, 7, 8], values),
                   [para(g) for g in (0.8, 0.85, 0.9, 0.75)])


def rgb_v4_xyz():
    m = [MONITOR[j][i] / (1 + 32767 / 32768) for i in range(3) for j in range(3)]
    return new_lut(u16, [para(1.0)] * 3, [*m, 0.0, 0.0, 0.0], [para(g) for g in (2.2, 2.0, 1.8)])


INKS = [gain(g) for g in (0.8, 0.85, 0.9, 0.75)]
LIGHTS = [gain(g) for g in (2.2, 2.0, 1.8)]
MIX = [[0.9, 0.1, 0.0], [0.05, 0.9, 0.05], [0.0, 0.2, 0.8]]

PROFILES = {
    "cmyk_v2": (0x02100000, b"CMYK", b"Lab ", lambda: old_lut(u16, 9, INKS, 256, lambda v: lab_v2(ink(*v)))),
    "cmyk_v2_lut8": (0x02100000, b"CMYK", b"Lab ", lambda: old_lut(u8, 7, INKS, 256, lambda v: lab_v4(ink(*v)))),
    "cmyk_v4": (0x04300000, b"CMYK", b"Lab ", cmyk_v4),
    "rgb_v2_xyz": (0x02100000, b"RGB ", b"XYZ ", lambda: old_lut(u16, 9, LIGHTS, 1024, lambda v: as_xyz(monitor(*v)))),
    "rgb_v2_lut8": (0x02100000, b"RGB ", b"Lab ", lambda: old_lut(
        u8, 9, [gain(1.0)] * 3, 256, lambda v: lab_v4(monitor(*(x**2.2 for x in v))), MIX)),
    "rgb_v4": (0x04300000, b"RGB ", b"Lab ", lambda: new_lut(
        u8, [para(1.0)] * 3, clut=([9, 10, 11], list(grid([9, 10, 11], lambda v: lab_v4(monitor(*v))))),
        a=[para(g) for g in (2.2, 2.0, 1.8)])),
    "rgb_v4_xyz": (0x04300000, b"RGB ", b"XYZ ", rgb_v4_xyz),
}


def srgb_v2():
    return icc.rgb_profile("sRGB v2 (test)", 0x02100000, SRGB_PRIMARIES, icc.D65_XY, icc.para_srgb())


def to_srgb(image, profile):
    """lcms2's perceptual conversion, unoptimised (full precision)."""
    return ImageCms.profileToProfile(
        image,
        ImageCms.ImageCmsProfile(io.BytesIO(profile)),
        ImageCms.ImageCmsProfile(io.BytesIO(srgb_v2())),
        renderingIntent=ImageCms.Intent.PERCEPTUAL,
        outputMode="RGB",
        flags=ImageCms.Flags.NOOPTIMIZE,
    )


def cmyk_card(size):
    """Hue sweeps down to white, over four strengths of black; a ramp of each
    ink alone, and of all four together."""
    rows = []
    hues = icc.card(size, size).load()
    for y in range(size):
        for x in range(size):
            t = round(255 * x / (size - 1))
            if y < 10:
                rows.append([t if y // 2 in (i, 4) else 0 for i in range(4)])
            else:
                rows.append([255 - v for v in hues[x, y]] + [(0, 40, 111, 230)[y * 4 // size]])
    return Image.frombytes("CMYK", (size, size), bytes(itertools.chain(*rows)))


def without(jpeg, *markers):
    """`jpeg` less its segments of these kinds."""
    out, at = jpeg[:2], 2
    while jpeg[at + 1] != 0xDA:
        end = at + 2 + int.from_bytes(jpeg[at + 2 : at + 4], "big")
        if jpeg[at + 1] not in markers:
            out += jpeg[at:end]
        at = end
    return out + jpeg[at:]


APP2, APP14 = 0xE2, 0xEE


def jpeg_of(inks, **options):
    """Pillow writes CMYK inverted, with an Adobe marker of transform 0."""
    out = io.BytesIO()
    inks.save(out, "JPEG", quality=92, **options)
    return out.getvalue()


def ycck_jpeg(inks, **options):
    """Inverted CMY is an RGB that YCCK defines as inverted again, so it
    stores the YCbCr of the ink amounts, and black inverted. Pillow is given
    the planes inverted, as it inverts them back, and the marker is changed."""
    c, m, y, k = inks.split()
    planes = Image.merge("RGB", (c, m, y)).convert("YCbCr").split()
    planes = [p.point(lambda v: 255 - v) for p in planes]
    data = bytearray(jpeg_of(Image.merge("CMYK", (*planes, k)), **options))
    at = data.index(b"Adobe") + 11
    assert data[at] == 0
    data[at] = 2
    return bytes(data)


def by_formula(inks):
    out = bytearray()
    raw = inks.tobytes()
    for i in range(0, len(raw), 4):
        out += bytes(((255 - v) * (255 - raw[i + 3]) + 127) // 255 for v in raw[i : i + 3])
    return bytes(out)


def tiff16(image):
    """A one-strip 16-bit big-endian CMYK TIFF."""
    width, height = image.size
    data = b"".join(struct.pack(">H", v * 257) for v in image.tobytes())
    bits = 8 + len(data)
    ifd = [(256, 4, 1, width), (257, 4, 1, height), (258, 3, 4, bits), (259, 3, 1, 1 << 16), (262, 3, 1, 5 << 16),
           (273, 4, 1, 8), (277, 3, 1, 4 << 16), (278, 4, 1, height), (279, 4, 1, len(data)), (332, 3, 1, 1 << 16)]
    table = struct.pack(">H", len(ifd)) + b"".join(struct.pack(">HHII", *entry) for entry in ifd) + b"\0" * 4
    return b"MM\0*" + struct.pack(">I", bits + 8) + data + struct.pack(">4H", *[16] * 4) + table


def cmyk_files(out, inks, profiles):
    os.makedirs(out, exist_ok=True)
    # JPEG blurs hard edges, which would only test how much.
    soft = Image.merge("CMYK", [p.filter(ImageFilter.GaussianBlur(1.5)) for p in inks.split()])
    v2, v4 = profiles["cmyk_v2_lut8"], profiles["cmyk_v4"]
    adobe = jpeg_of(soft, icc_profile=v2)
    files = {
        "adobe.jpg": (adobe, v2),
        "adobe_progressive.jpg": (jpeg_of(soft, icc_profile=v4, progressive=True), v4),
        "ycck.jpg": (ycck_jpeg(soft, icc_profile=v4), v4),
        "ycck_progressive.jpg": (ycck_jpeg(soft, icc_profile=v2, progressive=True), v2),
        "no_profile.jpg": (without(adobe, APP2), None),
        "no_marker.jpg": (without(adobe, APP2, APP14), None),
    }
    for name, (data, profile) in files.items():
        # Pillow takes CMYK as inverted with an Adobe marker or without.
        decoded = Image.open(io.BytesIO(data))
        decoded.load()
        write(os.path.join(out, name), data)
        write(os.path.join(out, name + ".cmyk.raw"), decoded.tobytes())
        converted = to_srgb(decoded, profile).tobytes() if profile else by_formula(decoded)
        write(os.path.join(out, name + ".srgb.raw"), converted)
    inks.save(os.path.join(out, "lzw.tif"), compression="tiff_lzw", tiffinfo={317: 2},
              icc_profile=profiles["cmyk_v2"])
    write(os.path.join(out, "lzw.tif.srgb.raw"), to_srgb(inks, profiles["cmyk_v2"]).tobytes())
    write(os.path.join(out, "sixteen.tif"), tiff16(inks))
    write(os.path.join(out, "sixteen.tif.srgb.raw"), by_formula(inks))


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures")
    out = parser.parse_args().fixtures
    os.makedirs(out, exist_ok=True)
    inks, lights = cmyk_card(96), icc.card(96, 64)
    write(os.path.join(out, "cmyk.raw"), inks.tobytes())
    profiles = {}
    for name, (version, space, pcs, lut) in PROFILES.items():
        profile = lut_profile(name + " (test)", version, space, pcs, lut())
        profiles[name] = profile
        write(os.path.join(out, name + ".icc"), profile)
        image = inks if space == b"CMYK" else lights
        if image is lights:
            image.save(os.path.join(out, name + ".png"), icc_profile=profile)
        write(os.path.join(out, name + ".srgb.raw"), to_srgb(image, profile).tobytes())
        print(name, len(profile), "bytes")
    cmyk_files(os.path.join(os.path.dirname(os.path.normpath(out)), "cmyk"), inks, profiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
