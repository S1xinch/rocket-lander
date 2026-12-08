#!/bin/sh
# Build the site into rust/web/dist: the download page, and the app under play/: ./web/build.sh (needs the wasm32-unknown-unknown target and
# wasm-bindgen-cli at the same version as the wasm-bindgen crate in Cargo.lock).
set -e
cd "$(dirname "$0")/.."
cargo build -p rocket-lander --profile web --target wasm32-unknown-unknown
rm -rf web/dist
wasm-bindgen --target web --no-typescript --out-dir web/dist/play target/wasm32-unknown-unknown/web/rocket-lander.wasm
cp web/play/index.html web/play/worker.js web/dist/play/
cp web/index.html web/privacy.html web/terms.html web/favicon.svg web/screenshot.png web/dist/
