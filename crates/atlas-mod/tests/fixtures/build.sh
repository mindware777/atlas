#!/bin/sh
# Rebuilds the test modules. Needs: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")"
for f in ops hello_mod spin_mod; do
    rustc --edition 2024 --target wasm32-unknown-unknown --crate-type cdylib \
        -C opt-level=2 -C panic=abort -C strip=symbols -o "$f.wasm" "$f.rs"
done
