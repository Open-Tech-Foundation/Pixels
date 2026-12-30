# The translucent overlay, for otf-compress

A 1200 × 630 RGBA picture, a soft spot of colour fading out through every
alpha, on which otf-compress 0.4 compresses worse than 0.3 did.

| Level | 0.3 | 0.4 | |
|---|---|---|---|
| 1 | 88 018 | 103 196 | +17.2% |
| 7 (Pixels' default) | 62 342 | 64 764 | +3.9% |
| 9 | 53 687 | 61 076 | +13.8% |

Bytes of the whole PNG, 57 of which are not DEFLATE data.

What was compressed is what the files' `IDAT` inflates to: 3 024 630 bytes,
630 rows of a filter byte and 4800 filtered ones. The filters differ by level:

- `overlay-level1.png`: the input at levels 1 to 3.
- `overlay-level7.png`: the input at levels 6 to 9.

To get it, with Python:

```python
import zlib
png, at, data = open("overlay-level1.png", "rb").read(), 8, b""
while at < len(png):
    size = int.from_bytes(png[at : at + 4], "big")
    if png[at + 4 : at + 8] == b"IDAT":
        data += png[at + 8 : at + 8 + size]
    at += 12 + size
open("overlay-level1.bin", "wb").write(zlib.decompress(data))
```

Written by `cargo bench -p otf-pixels --features draw --bench png --
--save=testdata/overlay` (a relative path is from `crates/otf-pixels`), from
a formula. Licence: the repository's.
