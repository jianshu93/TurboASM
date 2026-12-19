# Rust diagnostic viewer

All diagnostic browser interactions live in `src/`: contig selection, evidence
filters, genomic navigation, hover inspection, repeat plots, read-pileup loading,
row packing and SVG downloads. The module compiles to WebAssembly using
`wasm-bindgen` and `web-sys`; it does not run mapping or change diagnostic calls.

`../src/diagnostics/browser.bundle` is a necessary, generated runtime asset: an eight-byte
`TASMUI01` marker, a little-endian u32 binding length, generated wasm-bindgen
bindings, then the compiled Wasm module. It contains no maintained JavaScript
application source. Normal TurboASM builds embed this asset and require no extra
frontend tools. Keep it in source distributions.

Generated reports contain one local `assets/diagnostics.js` file, combining the
generated browser bindings, embedded module bytes and a small bootstrap. Browsers
still require these JavaScript bindings to call DOM APIs. Passing the module bytes
directly avoids fetching a `.wasm` file, so reports work offline through `file://`
and need neither a server nor a CDN. Pileup data scripts are generated data
containers, not application logic.

To rebuild after editing the viewer:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
cargo run --manifest-path tools/build-diagnostics-web/Cargo.toml --release
cargo test --manifest-path diagnostics-web/Cargo.toml --locked
cargo build --release --locked
```

The build tool also accepts the path to `wasm-bindgen` as its first argument.
The crate and CLI versions must match. No Node, npm or JavaScript bundler is used.

The on-screen pileup loads bounded chunks and virtualizes rows. **Save whole
pileup SVG** separately loads every indexed chunk for the selected window and
exports every packed row, including rows outside the scroll area. Exporting does
not change the pinned window or on-screen subset. If a chunk is missing or an
overlapping alignment is malformed, it reports an error instead of saving a
partial figure. Exporting a large window necessarily retains the complete
selected-window figure until it has been saved.
