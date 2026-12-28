# syntax=docker/dockerfile:1
#
# b70-serve for Intel Arc Pro B70 and B65 cards (B60 with the bmg-g21 build), in stages: GCC 16.2 built from source, a
# toolchain with the Intel compute stack, CMake and Rust, a builder that compiles the engine in it, and a slim runtime
# with the Level Zero runtime libraries, GCC 16.2's libstdc++, the binaries and the compiled device kernels.
#
#   docker build -t urakozz/intel-arc-inference-server \
#       --build-arg VCS_REF=$(git rev-parse HEAD) --build-arg VERSION=1.2.3 .
#
#   VCS_REF and VERSION only fill the image's OCI labels (source revision and release version); both default to
#   "unknown".
#
#   docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
#       -v ~/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 \
#       urakozz/intel-arc-inference-server urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
#
# - The host needs the `xe` kernel driver; the image brings the user-space runtime, not the driver.
# - `--device /dev/dri` hands over every card. `--group-add` with the host's render group id lets the server open the
#   render nodes (`stat -c %g /dev/dri/renderD128` names it). The fast single session on two cards needs
#   peer-to-peer between them, native from kernel 7.4.
# - The engine never downloads: fetch the model into the Hugging Face cache on the host first (see the README) and
#   mount the cache as above. The server listens on port 8000. The entrypoint is b70-serve, so the arguments after
#   the image name are the model and its flags.

ARG UBUNTU=ubuntu:26.04
ARG GCC_VERSION=16.2.0
# The GCC stage the build copies from: the published build of the gcc-source stage below, so an image build never
# downloads or compiles GCC. --build-arg GCC_IMAGE=gcc-source builds it from source again; push that stage as
# urakozz/b70-gcc:<version> (docker build --target gcc-source) when GCC_VERSION changes.
ARG GCC_IMAGE=urakozz/b70-gcc:16.2
ARG RUST_VERSION=1.93.1

# ---- GCC 16.2 ------------------------------------------------------------------------------------------------------
# Built from the GNU source tarball. The build needs GCC 16.2 (C++26 with -freflection and contracts), which no
# distribution ships. It installs as /usr/local/bin/g++-16.2, the
# path the top-level CMakeLists.txt looks for.
FROM ${UBUNTU} AS gcc-source
ARG GCC_VERSION
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl xz-utils bzip2 file flex bison texinfo \
    && apt-get clean && find /var/lib/apt/lists -type f -delete
WORKDIR /gcc
RUN curl -fsSL "https://ftp.gnu.org/gnu/gcc/gcc-${GCC_VERSION}/gcc-${GCC_VERSION}.tar.xz" | tar -xJ \
    && cd "gcc-${GCC_VERSION}" && ./contrib/download_prerequisites
RUN mkdir build && cd build \
    && "../gcc-${GCC_VERSION}/configure" --prefix=/usr/local --enable-languages=c,c++ --disable-multilib \
           --disable-bootstrap --program-suffix=-16.2 \
    && make -j"$(nproc)" && make install-strip DESTDIR=/gcc-root

FROM ${GCC_IMAGE} AS gcc

# ---- Toolchain -----------------------------------------------------------------------------------------------------
# Everything the build needs and none of the source: the host-test workflow builds the engine inside this stage.
# libwebp7: the host tests decode their WebP images through it, as b70-serve does (the runtime stage installs it too).
# libclang-dev: bindgen runs against it when compiling onig_sys in the Rust tokenizer crate (staticlib only).
FROM ${UBUNTU} AS toolchain
ARG RUST_VERSION
# Intel's compute stack, the same packages and versions as the machine the engine is tested on, pinned by hand and moved
# together version by version: compute-runtime (ocloc, the OpenCL and Level Zero drivers), the IGC it is built with,
# gmmlib and the Level Zero loader, from Intel's graphics PPA (the newest release there; a newer GitHub release is
# installed with tools/install_intel_compute.sh instead). The engine
# needs compute-runtime 26.44.40734 or newer.
ARG INTEL_COMPUTE_VERSION=26.44.40734.11-1~26.04~ppa1
ARG INTEL_IGC_VERSION=2.43.10-1~26.04
ARG INTEL_GMM_VERSION=22.10.2-1~26.04~ppa1
ARG LEVEL_ZERO_VERSION=1.34.0-1~26.04~ppa1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl git cmake ninja-build pkg-config python3 build-essential ccache \
        libssl-dev libwebp7 libclang-dev \
    && add-apt-repository -y ppa:kobuk-team/intel-graphics \
    && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libze1=${LEVEL_ZERO_VERSION} libze-dev=${LEVEL_ZERO_VERSION} \
        intel-ocloc=${INTEL_COMPUTE_VERSION} intel-opencl-icd=${INTEL_COMPUTE_VERSION} \
        libze-intel-gpu1=${INTEL_COMPUTE_VERSION} \
        libigc2=${INTEL_IGC_VERSION} libigdfcl2=${INTEL_IGC_VERSION} libigdgmm12=${INTEL_GMM_VERSION} \
    && apt-get clean && find /var/lib/apt/lists -type f -delete
COPY --from=gcc /gcc-root/usr/local /usr/local
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"
ENV PATH=/root/.cargo/bin:${PATH}

# ---- Builder -------------------------------------------------------------------------------------------------------
# The kernel cache to start from: empty unless the build names one (--build-context ocloc-seed=<an ocloc cache
# directory>, tools/ocloc_cache.py's layout, made by the same compiler on the same device for a hit).
FROM scratch AS ocloc-seed

FROM toolchain AS builder
ARG B70_OCLOC_DEVICE=bmg-g31
WORKDIR /opt/b70
COPY . .
# The kernel directory's path is compiled into the binaries, so the runtime stage keeps /opt/b70/build/kernels.
# ccache and the kernel cache (tools/ocloc_cache.py) live in BuildKit cache mounts, so a rebuild recompiles only changed
# C++ and kernels. A kernel's cache key is its compiler's identity (ocloc, libocloc and IGC: version, path, size and
# mtime), the device, every option and every file its source can include, so an entry only ever replaces a compile
# that would give the same binary. The seed's entries are copied in first (existing ones kept); the build prints its
# hits and misses.
ENV CCACHE_DIR=/root/.cache/ccache B70_OCLOC_CACHE_DIR=/root/.cache/b70-ocloc
RUN --mount=type=cache,id=b70-ccache,target=/root/.cache/ccache \
    --mount=type=cache,id=b70-ocloc,target=/root/.cache/b70-ocloc \
    --mount=type=bind,from=ocloc-seed,target=/opt/ocloc-seed \
    (cp -rn /opt/ocloc-seed/?? /root/.cache/b70-ocloc/ 2>/dev/null || true) \
    && python3 tools/ocloc_cache.py --zero-stats \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DB70_OCLOC_DEVICE=${B70_OCLOC_DEVICE} \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    && cmake --build build --target release_files -j"$(nproc)" \
    && python3 tools/ocloc_cache.py --stats \
    && find build/kernels -name '*.spv' -delete   # the SPIR-V is a build step; the engine loads only the .bin files

# ---- Runtime -------------------------------------------------------------------------------------------------------
FROM ${UBUNTU} AS runtime
# libssl3t64 (libssl.so.3) and ca-certificates: b70-serve's new-version check (HTTPS to api.github.com, verified
# against the system CA store). ca-certificates already pulls libssl3t64 in through openssl; named so it stays.
# libwebp7 (libwebp.so.7): WebP image input (b70-serve opens it at run time; without it WebP images are refused).
# The Level Zero driver: the same packages and versions as the build stage.
ARG INTEL_COMPUTE_VERSION=26.44.40734.11-1~26.04~ppa1
ARG INTEL_IGC_VERSION=2.43.10-1~26.04
ARG INTEL_GMM_VERSION=22.10.2-1~26.04~ppa1
ARG LEVEL_ZERO_VERSION=1.34.0-1~26.04~ppa1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl libssl3t64 libwebp7 \
    && add-apt-repository -y ppa:kobuk-team/intel-graphics \
    && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libze1=${LEVEL_ZERO_VERSION} libze-intel-gpu1=${INTEL_COMPUTE_VERSION} \
        libigc2=${INTEL_IGC_VERSION} libigdfcl2=${INTEL_IGC_VERSION} libigdgmm12=${INTEL_GMM_VERSION} \
    && apt-get purge -y software-properties-common curl && apt-get autoremove -y \
    && apt-get clean && find /var/lib/apt/lists -type f -delete
# GCC 16.2's libstdc++ and libgcc_s are newer than the system's; the binaries find them through the rpath the build
# links in (/usr/local/lib64).
COPY --from=gcc /gcc-root/usr/local/lib64/libstdc++.so.6* /gcc-root/usr/local/lib64/libgcc_s.so.1 /usr/local/lib64/
COPY --from=builder /opt/b70/build/src/cli/b70-serve /opt/b70/build/src/cli/b70-decode \
     /opt/b70/build/src/cli/b70-visiond /opt/b70/build/src/cli/
COPY --from=builder /opt/b70/build/kernels /opt/b70/build/kernels
COPY --from=builder /opt/b70/LICENSE /opt/b70/LICENSING.md /opt/b70/ADDITIONAL-PERMISSIONS.md /opt/b70/THIRD-PARTY-NOTICES \
     /opt/b70/LICENSES/LicenseRef-Proprietary-Components.txt /opt/b70/
ARG VCS_REF=unknown
ARG VERSION=unknown
# The official image also names the license of its proprietary components (LICENSING.md)
ARG IMAGE_LICENSES="AGPL-3.0-only OR LicenseRef-Commercial"
LABEL org.opencontainers.image.source="https://github.com/urakozz/intel-arc-inference-server" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="${IMAGE_LICENSES}"
ENV HF_HOME=/root/.cache/huggingface
EXPOSE 8000
ENTRYPOINT ["/opt/b70/build/src/cli/b70-serve"]

# ---- Tarball -------------------------------------------------------------------------------------------------------
# The no-Docker release form, built in the same builder (Ubuntu 26.04, GCC 16.2, so the glibc floor is that
# release's): tools/release/make_tarball.sh assembles intel-inference-server-<version>/ and writes
# intel-inference-server-<version>-linux-x86_64.tar.gz to /out.
#
# The tarball stage holds that file alone, and --output writes it to a directory of the host:
#
#   docker build --target tarball --output <output dir> .
FROM builder AS tarball-build
RUN mkdir -p /out && tools/release/make_tarball.sh build /out

FROM scratch AS tarball
COPY --from=tarball-build /out/ /
