#!/bin/bash
# The image decoders whittle_image links, as static libraries for macOS and iOS (arm64), in
# build/deps/{mac,ios}/{include,lib}:
#
# - libjpeg-turbo 3.1.4.1, the version the served model's image path decodes JPEG with (Pillow 12.3.0
#   bundles it), so a JPEG decodes to the same pixels here, on the phone and on the server. IJG and
#   BSD-3-Clause licences (zlib for parts), LICENSE.md in its source.
# - libpng 1.6.50: PNG is lossless, so any correct decoder gives Pillow's samples; ImageIO does not on
#   iOS, where it premultiplies alpha. PNG Reference Library License v2, LICENSE in its source. It links
#   the system zlib.
#
#   tools/build_image_libs.sh         # needs cmake (brew install cmake) and Xcode for the iOS build
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
D=$ROOT/build/deps
mkdir -p "$D"
command -v cmake >/dev/null || { echo "needs cmake: brew install cmake"; exit 1; }

fetch() {  # fetch <dir name> <url> <sha256>
  local name=$1 url=$2 sha=$3 tgz=$D/$1.tar.gz
  [ -d "$D/$name" ] && return
  [ -f "$tgz" ] || curl -fsSL -o "$tgz" "$url"
  echo "$sha  $tgz" | shasum -a 256 -c - >/dev/null || { echo "$name: sha256 mismatch"; exit 1; }
  tar xzf "$tgz" -C "$D"
}
fetch libjpeg-turbo-3.1.4.1 https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz \
  ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
fetch libpng-1.6.50 https://github.com/pnggroup/libpng/archive/refs/tags/v1.6.50.tar.gz \
  71158e53cfdf2877bc99bcab33641d78df3f48e6e0daad030afe9cb8c031aa46

build() {  # build <source> <platform> <extra cmake args...>
  local src=$1 plat=$2; shift 2
  local b=$D/build-$(basename "$src")-$plat
  cmake -S "$D/$src" -B "$b" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_INSTALL_PREFIX="$D/$plat" "$@" >/dev/null
  cmake --build "$b" -j >/dev/null
  cmake --install "$b" >/dev/null
  echo "$src ($plat): $D/$plat/lib"
}
JPEG=(-DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF)
PNG=(-DPNG_SHARED=OFF -DPNG_STATIC=ON -DPNG_TESTS=OFF -DPNG_TOOLS=OFF -DPNG_FRAMEWORK=OFF)
MAC=(-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0)
# iOS as libjpeg-turbo's BUILDING.md has it: the iPhoneOS SDK as the sysroot, the host's arm64 processor
# (CMAKE_SYSTEM_NAME=iOS leaves the processor unset, which its CMakeLists cannot take)
IOS=(-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_SYSROOT="$(xcrun --sdk iphoneos --show-sdk-path)"
     -DCMAKE_C_COMPILER="$(xcrun --sdk iphoneos -f clang)")
build libjpeg-turbo-3.1.4.1 mac "${JPEG[@]}" "${MAC[@]}"
build libpng-1.6.50 mac "${PNG[@]}" "${MAC[@]}"
CFLAGS="-miphoneos-version-min=17.0 -funwind-tables" build libjpeg-turbo-3.1.4.1 ios "${JPEG[@]}" "${IOS[@]}"
CFLAGS="-miphoneos-version-min=17.0" build libpng-1.6.50 ios "${PNG[@]}" "${IOS[@]}" -DPNG_HARDWARE_OPTIMIZATIONS=ON
