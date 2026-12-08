#!/bin/sh
# Build the web page into rust/web/dist: ./web/build.sh (needs the wasm32-unknown-unknown target and
# wasm-bindgen-cli at the same version as the wasm-bindgen crate in Cargo.lock).
set -e
cd "$(dirname "$0")/.."
cargo build -p rocket-lander --profile web --target wasm32-unknown-unknown
rm -rf web/dist
wasm-bindgen --target web --no-typescript --out-dir web/dist target/wasm32-unknown-unknown/web/rocket-lander.wasm
cp web/index.html web/worker.js web/privacy.html web/terms.html web/favicon.svg web/dist/
