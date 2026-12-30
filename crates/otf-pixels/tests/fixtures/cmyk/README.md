# CMYK and YCCK fixtures

Everything here is written by `scripts/regenerate-icc-lut-reference.py`, which
says what each file is: pixels from a formula, encoded with Pillow (libjpeg-
turbo, libtiff) or by the script itself, tagged with the script's own
profiles. The `.cmyk.raw` references are libjpeg-turbo's decode, the
`.srgb.raw` ones LittleCMS's conversion of that. Nothing is copied from
another file.

Licence: the repository's (see `LICENSE` at its root).
