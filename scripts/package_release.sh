#!/usr/bin/env bash
# Package the configured build without copying stale shaders from its directory.
set -euo pipefail
build=${1:-build}
out=${2:-runs/releases/local}
name=rdna-infer-linux-x86_64
mkdir -p "$out"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
root="$stage/$name"
cmake --install "$build" --strip --prefix "$root"
binary="$root/build/rdna-infer"
readelf -h "$binary" | grep -q 'Advanced Micro Devices X86-64'
deps=$(ldd -r "$binary")
printf '%s\n' "$deps"
if grep -Eq 'not found|undefined symbol' <<<"$deps"; then exit 1; fi
if readelf -d "$binary" | grep -Eq 'RPATH|RUNPATH'; then
    echo "Release must not depend on a build-time library search path" >&2
    exit 1
fi
(
    cd "$root"
    find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum --check --quiet SHA256SUMS
)
tar --owner=0 --group=0 --numeric-owner -C "$stage" -czf "$out/$name.tar.gz" "$name"
(
    cd "$out"
    sha256sum "$name.tar.gz" > SHA256SUMS
)
