#!/bin/sh
# Builds and tests the Node and Python packages in a rust:alpine container:
#   docker run --rm -v "$PWD:/src" -w /src rust:1-alpine sh scripts/build-bindings-musl.sh
# There are no ONNX Runtime binaries for musl, so neither has a local embedder.
set -eu
apk add --no-cache g++ make musl-dev nodejs npm python3 py3-pip patchelf
# Rust links musl statically by default, which cannot make a loadable library.
export RUSTFLAGS="-C target-feature=-crt-static"
# The napi command otherwise looks for a cross-compiler.
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=gcc
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=gcc

(cd crates/veracache-node && npm ci && npm run build -- --no-default-features && npm test)

python3 -m venv /tmp/venv
/tmp/venv/bin/pip install --quiet 'maturin>=1.9.4,<2' pytest
/tmp/venv/bin/maturin build --release --no-default-features --out dist \
  --manifest-path crates/veracache-py/Cargo.toml
/tmp/venv/bin/pip install --quiet dist/*musllinux*.whl
/tmp/venv/bin/pytest crates/veracache-py/tests
