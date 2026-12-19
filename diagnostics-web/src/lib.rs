//! Browser interactions for the offline diagnostic report, compiled from Rust.
mod index;
mod pileup;
mod viewer;

use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() -> Result<(), JsValue> {
    let document = web_sys::window()
        .ok_or_else(|| JsValue::from_str("No browser window"))?
        .document()
        .ok_or_else(|| JsValue::from_str("No document"))?;
    if document.get_element_by_id("summary-data").is_some() {
        index::start()?;
    } else if document.get_element_by_id("contig-data").is_some() {
        viewer::start()?;
        pileup::start()?;
    }
    Ok(())
}
