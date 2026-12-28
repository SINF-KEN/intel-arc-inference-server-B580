#!/bin/sh
# Assembles the Linux release tarball beside the Docker image:
# intel-inference-server-<version>-linux-x86_64.tar.gz, extracting to intel-inference-server-<version>/.
# <version> is the project's version in CMakeLists.txt. A build whose kernels target another die than the default
# bmg-g31 (B70_OCLOC_DEVICE in the build's CMake cache) carries it in both names: the Arc Pro B60's build is
# intel-inference-server-<version>-bmg-g21-linux-x86_64.tar.gz.
#
#   tools/release/make_tarball.sh <build dir> <output dir>
#
# Run it in the Dockerfile's builder stage (Ubuntu 26.04, GCC 16.2), so the glibc floor is that release's:
#
#   docker build --target tarball --output <output dir> .
#
# The B60's tarball: the same with --build-arg B70_OCLOC_DEVICE=bmg-g21 on the docker build.
set -eu

build=${1:?usage: make_tarball.sh <build dir> <output dir>}
out=${2:?usage: make_tarball.sh <build dir> <output dir>}
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)

version=$(sed -n 's/^project(b70_inference_server VERSION \([0-9][0-9.]*\).*/\1/p' "$root/CMakeLists.txt")
[ -n "$version" ] || { echo "make_tarball.sh: no project version in $root/CMakeLists.txt" >&2; exit 1; }
device=$(sed -n 's/^B70_OCLOC_DEVICE:[A-Z]*=//p' "$build/CMakeCache.txt")
[ -n "$device" ] || { echo "make_tarball.sh: no B70_OCLOC_DEVICE in $build/CMakeCache.txt" >&2; exit 1; }
name="intel-inference-server-$version"
[ "$device" = bmg-g31 ] || name="$name-$device"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/$name/bin" "$stage/$name/kernels" "$stage/$name/lib"

cp "$build/src/cli/b70-serve" "$build/src/cli/b70-decode" "$build/src/cli/b70-visiond" "$stage/$name/bin/"
cp -a "$build/kernels/." "$stage/$name/kernels/"
# GCC 16's libstdc++ and libgcc_s, which the binaries find through their $ORIGIN/../lib rpath.
cxx=${CXX:-/usr/local/bin/g++-16.2}
libdir=$(dirname "$("$cxx" -print-file-name=libstdc++.so)")
cp -a "$libdir"/libstdc++.so.6* "$libdir/libgcc_s.so.1" "$stage/$name/lib/"
cp "$root/tools/release/README.md" "$stage/$name/README.md"
cp "$root/LICENSE" "$root/LICENSING.md" "$root/ADDITIONAL-PERMISSIONS.md" "$root/THIRD-PARTY-NOTICES" \
  "$root/LICENSES/LicenseRef-Proprietary-Components.txt" "$stage/$name/"
printf 'Source code: https://github.com/urakozz/intel-arc-inference-server\nTag: v%s\n' "$version" > "$stage/$name/SOURCE"

mkdir -p "$out"
tar -czf "$out/$name-linux-x86_64.tar.gz" -C "$stage" "$name"
echo "$out/$name-linux-x86_64.tar.gz"
