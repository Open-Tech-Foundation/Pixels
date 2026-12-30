#!/usr/bin/env bash
# Run every fuzz target briefly: a regression gate, not a discovery campaign.
# `-max_total_time` bounds each run; any crash fails it, and so does a target
# if under 20% of its inputs got as far as what it tests, or if it does not
# report that. Each says at its top what counts. The codecs' own test
# fixtures seed the decoders. Needs cargo-fuzz and a nightly toolchain.
#
#   scripts/fuzz.sh [seconds-per-target [target...]]   (default 120, all)
#
# With targets named, several of these can run side by side.
#
# `--target` is the nightly toolchain's host, passed explicitly: cargo-fuzz
# otherwise defaults to the triple it was itself built for, and a prebuilt
# cargo-fuzz (as CI installs) is static musl — no std installed for it, and
# the address sanitizer refuses a statically linked libc.
set -euo pipefail

seconds="${1:-120}"
shift || true
targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
    targets=(png_decode inflate png_roundtrip jpeg_decode jpeg_roundtrip avif_decode jxl_decode gif_decode webp_decode icc animated_roundtrip)
fi
target="$(rustc +nightly -vV | sed -n 's/^host: //p')"
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/fuzz"
log="$(mktemp)"
trap 'rm -f "$log"' EXIT

for fuzz_target in "${targets[@]}"; do
    mkdir -p "corpus/$fuzz_target"
    # libFuzzer writes to the first directory only; the rest are read.
    seeds=("corpus/$fuzz_target")
    case "$fuzz_target" in
        *_decode) seeds+=("$root/crates/otf-pixels-codec-${fuzz_target%_decode}/tests/fixtures") ;;
        icc) seeds+=("$root/crates/otf-pixels/tests/fixtures/icc" "$root/crates/otf-pixels/tests/fixtures/icc_lut") ;;
        inflate) seeds+=("$root/crates/otf-pixels-codec-png/tests/fixtures/zlib") ;;
    esac
    cargo +nightly fuzz run --target "$target" "$fuzz_target" "${seeds[@]}" \
        -- -max_total_time="$seconds" 2>&1 | tee "$log"
    reach="$(sed -n 's/^reach: //p' "$log" | tail -n 1)"
    if [ -z "$reach" ]; then
        echo "FAIL $fuzz_target: it did not report its reach"
        exit 1
    fi
    percent="${reach##*, }"
    if [ "${percent%\%}" -lt 20 ]; then
        echo "FAIL $fuzz_target: only $reach reached what it tests; 20% must"
        exit 1
    fi
    echo "ok $fuzz_target: $reach reached what it tests"
done
