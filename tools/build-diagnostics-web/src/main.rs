//! Rebuild the checked-in offline browser asset from the Rust frontend.
use std::{
    env, fs,
    path::PathBuf,
    process::{Command, ExitStatus},
};
fn run(mut command: Command) -> Result<(), Box<dyn std::error::Error>> {
    let status: ExitStatus = command.status()?;
    if !status.success() {
        return Err(format!("frontend build failed: {status}").into());
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let frontend = root.join("diagnostics-web");
    let mut cargo = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo
        .arg("build")
        .arg("--manifest-path")
        .arg(frontend.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(frontend.join("target"))
        .args([
            "--target",
            "wasm32-unknown-unknown",
            "--release",
            "--locked",
        ]);
    run(cargo)?;
    let temp = frontend.join("target/bindgen");
    fs::create_dir_all(&temp)?;
    let mut bindgen = Command::new(
        env::args_os()
            .nth(1)
            .unwrap_or_else(|| "wasm-bindgen".into()),
    );
    bindgen
        .arg(frontend.join("target/wasm32-unknown-unknown/release/turboasm_diagnostics_web.wasm"))
        .args([
            "--target",
            "no-modules",
            "--no-typescript",
            "--out-name",
            "turboasm_web",
            "--out-dir",
        ])
        .arg(&temp);
    run(bindgen)?;
    let javascript = fs::read(temp.join("turboasm_web.js"))?;
    let wasm = fs::read(temp.join("turboasm_web_bg.wasm"))?;
    let mut bundle = b"TASMUI01".to_vec();
    bundle.extend_from_slice(&u32::try_from(javascript.len())?.to_le_bytes());
    bundle.extend_from_slice(&javascript);
    bundle.extend_from_slice(&wasm);
    let output = root.join("src/diagnostics/browser.bundle");
    if fs::read(&output).ok().as_deref() != Some(&bundle) {
        fs::write(&output, &bundle)?;
    }
    println!(
        "Built {} ({} bytes generated bindings, {} bytes WebAssembly)",
        output.display(),
        javascript.len(),
        wasm.len()
    );
    Ok(())
}
