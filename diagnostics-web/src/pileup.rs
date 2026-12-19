//! Offline, position-only read viewer. All scheduling and drawing are Rust.
#[path = "pileup_model.rs"]
mod model;
use futures_channel::oneshot;
use futures_util::future::{Either, select};
use gloo_timers::{callback::Timeout, future::TimeoutFuture};
use model::{AXIS_HEIGHT, Layout, ROW_HEIGHT, Record, Region, number, pack};
use serde::Deserialize;
use serde_json::Value;
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, VecDeque},
    rc::Rc,
};
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::{JsFuture, future_to_promise, spawn_local};
use web_sys::{
    Element, Event, EventTarget, HtmlButtonElement, HtmlElement, HtmlSelectElement, PointerEvent,
};

const INITIAL_PARTS: usize = 4;
const MAX_PARTS: usize = 32;
const CACHE_PARTS: usize = 8;
fn doc() -> web_sys::Document {
    web_sys::window().unwrap().document().unwrap()
}
fn el(id: &str) -> Element {
    doc().get_element_by_id(id).unwrap()
}
fn text(id: &str, value: &str) {
    el(id).set_text_content(Some(value));
}
fn hidden(id: &str, value: bool) {
    el(id).unchecked_ref::<HtmlElement>().set_hidden(value);
}
fn disabled(id: &str, value: bool) {
    el(id)
        .unchecked_ref::<HtmlButtonElement>()
        .set_disabled(value);
}
fn on(
    target: &EventTarget,
    event: &str,
    handler: impl FnMut(Event) + 'static,
) -> Result<(), JsValue> {
    let c = Closure::wrap(Box::new(handler) as Box<dyn FnMut(Event)>);
    target.add_event_listener_with_callback(event, c.as_ref().unchecked_ref())?;
    c.forget();
    Ok(())
}
fn err(s: impl AsRef<str>) -> JsValue {
    JsValue::from_str(s.as_ref())
}
fn message(error: JsValue) -> String {
    error
        .as_string()
        .or_else(|| {
            js_sys::Reflect::get(&error, &"message".into())
                .ok()
                .and_then(|v| v.as_string())
        })
        .unwrap_or_else(|| "Cannot load local read positions.".into())
}

#[derive(Clone, Deserialize)]
struct Tile {
    tile: usize,
    parts: usize,
}
#[derive(Clone, Deserialize)]
struct Manifest {
    version: u32,
    contig: usize,
    length: i64,
    circular: bool,
    tile_bases: i64,
    tiles: Vec<Tile>,
}
#[derive(Deserialize)]
struct Chunk {
    contig: usize,
    tile: usize,
    part: usize,
    alignments: Vec<Record>,
}
type Response = Result<JsValue, JsValue>;
#[derive(Default)]
struct Loader {
    active: usize,
    waiting: HashMap<String, oneshot::Sender<Response>>,
    pending: HashMap<String, js_sys::Promise>,
    cache: VecDeque<(String, JsValue)>,
}
impl Loader {
    fn fail(&mut self, key: &str, reason: &str) {
        if let Some(sender) = self.waiting.remove(key) {
            let _ = sender.send(Err(err(reason)));
        }
    }
    async fn load(this: Rc<RefCell<Self>>, key: String, url: String) -> Response {
        {
            let mut state = this.borrow_mut();
            if let Some(index) = state.cache.iter().position(|(k, _)| k == &key) {
                let item = state.cache.remove(index).unwrap();
                let value = item.1.clone();
                state.cache.push_back(item);
                return Ok(value);
            }
        }
        let pending = this.borrow().pending.get(&key).cloned();
        let promise = if let Some(promise) = pending {
            promise
        } else {
            let loader = this.clone();
            let request_key = key.clone();
            let promise = future_to_promise(async move {
                while loader.borrow().active >= 4 {
                    TimeoutFuture::new(10).await;
                }
                loader.borrow_mut().active += 1;
                let (sender, receiver) = oneshot::channel();
                loader
                    .borrow_mut()
                    .waiting
                    .insert(request_key.clone(), sender);
                let script = doc().create_element("script")?;
                let onload = {
                    let loader = loader.clone();
                    let key = request_key.clone();
                    Closure::wrap(Box::new(move || {
                        loader.borrow_mut().fail(
                            &key,
                            "Read-position chunk did not contain its expected data.",
                        )
                    }) as Box<dyn FnMut()>)
                };
                let onerror = {
                    let loader = loader.clone();
                    let key = request_key.clone();
                    Closure::wrap(Box::new(move || {
                        loader.borrow_mut().fail(
                            &key,
                            "Cannot load read positions. Keep the pileup folder with this report.",
                        )
                    }) as Box<dyn FnMut()>)
                };
                script.set_attribute("src", &url)?;
                script.add_event_listener_with_callback("load", onload.as_ref().unchecked_ref())?;
                script
                    .add_event_listener_with_callback("error", onerror.as_ref().unchecked_ref())?;
                doc().head().unwrap().append_child(&script)?;
                let response = match select(receiver, Box::pin(TimeoutFuture::new(15000))).await {
                    Either::Left((Ok(value), _)) => value,
                    Either::Left((Err(_), _)) => Err(err("Read-position request was interrupted.")),
                    Either::Right(_) => Err(err("Timed out loading local read positions.")),
                };
                script
                    .remove_event_listener_with_callback("load", onload.as_ref().unchecked_ref())?;
                script.remove_event_listener_with_callback(
                    "error",
                    onerror.as_ref().unchecked_ref(),
                )?;
                script.remove();
                let mut state = loader.borrow_mut();
                state.active -= 1;
                state.waiting.remove(&request_key);
                state.pending.remove(&request_key);
                if let Ok(value) = &response {
                    state.cache.push_back((request_key, value.clone()));
                    while state.cache.len() > CACHE_PARTS {
                        state.cache.pop_front();
                    }
                }
                response
            });
            this.borrow_mut().pending.insert(key, promise.clone());
            promise
        };
        JsFuture::from(promise).await
    }
}

#[derive(Clone)]
struct View {
    region: Region,
    token: u64,
    records: BTreeMap<(u64, u32), Record>,
    tiles: Vec<Tile>,
    tile_index: usize,
    page: usize,
    loaded: usize,
    complete: bool,
    loading: bool,
    layout: Layout,
}
struct State {
    loader: Rc<RefCell<Loader>>,
    manifest: Option<Manifest>,
    contig: usize,
    length: i64,
    name: String,
    serial: u64,
    current: Option<View>,
    pinned: bool,
    down: Option<(i32, i32)>,
    suppress_click: bool,
    last_hover: Option<i64>,
    timer: Option<Timeout>,
    frame_pending: bool,
    exporting: bool,
}
type Shared = Rc<RefCell<State>>;
impl State {
    fn save_state(&self) {
        disabled(
            "pileup-save-svg",
            self.exporting
                || self
                    .current
                    .as_ref()
                    .is_none_or(|v| v.loading || v.token != self.serial),
        );
    }
    fn render(&self) {
        let Some(view) = &self.current else {
            return;
        };
        let scroll = el("pileup-scroll");
        let scroll = scroll.unchecked_ref::<HtmlElement>();
        let width = scroll.client_width().max(400) as f64;
        let top = scroll.scroll_top().max(0) as f64;
        let height = (AXIS_HEIGHT + view.layout.rows * ROW_HEIGHT + 10).max(110);
        let svg = el("pileup-plot");
        let _ = svg.set_attribute("height", &height.to_string());
        let _ = svg.set_attribute("width", &width.to_string());
        let _ = svg.set_attribute("style", &format!("height:{height}px"));
        let _ = svg.set_attribute("viewBox", &format!("0 0 {width} {height}"));
        let _ = svg.set_attribute("preserveAspectRatio", "none");
        svg.set_inner_html(&model::drawing(
            view.region,
            &view.layout,
            width,
            top,
            scroll.client_height().max(320) as f64,
            false,
            view.complete,
        ));
    }
    fn update_status(&self) {
        let Some(view) = &self.current else {
            self.save_state();
            return;
        };
        text(
            "pileup-status",
            &format!(
                "{}: {}. {} placements from {} distinct source reads in view. {}{}{}",
                if self.pinned {
                    "Pinned"
                } else {
                    "Hover preview"
                },
                view.region.label(),
                number(view.layout.items.len()),
                number(view.layout.unique_reads),
                if view.complete {
                    "All indexed evidence for this window is loaded."
                } else {
                    "Partial evidence loaded; coverage above still uses the complete mappings."
                },
                if view.loaded >= MAX_PARTS && !view.complete {
                    " Browser display limit reached; additional alignments remain in the report data."
                } else {
                    ""
                },
                if view.layout.invalid > 0 {
                    format!(
                        " {} invalid records were not drawn.",
                        number(view.layout.invalid)
                    )
                } else {
                    String::new()
                }
            ),
        );
        hidden("pileup-load-more", view.complete);
        disabled("pileup-load-more", view.loading || view.loaded >= MAX_PARTS);
        disabled("pileup-unpin", !self.pinned);
        self.save_state();
    }
}

async fn manifest(state: &Shared) -> Result<Manifest, JsValue> {
    if let Some(info) = &state.borrow().manifest {
        return Ok(info.clone());
    }
    let (loader, contig, length) = {
        let state = state.borrow();
        (state.loader.clone(), state.contig, state.length)
    };
    let raw = Loader::load(
        loader,
        format!("m:{contig}"),
        format!("../pileup/{contig:08}/manifest.js"),
    )
    .await?;
    let info: Manifest = serde_wasm_bindgen::from_value(raw)
        .map_err(|_| err("Read-position manifest is invalid."))?;
    if info.version != 1
        || info.contig != contig
        || info.length != length
        || info.tile_bases <= 0
        || info
            .tiles
            .iter()
            .any(|tile| tile.tile >= ((length - 1) / info.tile_bases + 1) as usize)
    {
        return Err(err("Read-position manifest does not match this contig."));
    }
    state.borrow_mut().manifest = Some(info.clone());
    Ok(info)
}
async fn part(state: &Shared, tile: usize, page: usize) -> Result<Vec<Record>, JsValue> {
    let (loader, contig) = {
        let state = state.borrow();
        (state.loader.clone(), state.contig)
    };
    let raw = Loader::load(
        loader,
        format!("t:{contig}:{tile}:{page}"),
        format!("../pileup/{contig:08}/{tile:08}-{page:04}.js"),
    )
    .await?;
    let chunk: Chunk = serde_wasm_bindgen::from_value(raw)
        .map_err(|_| err("Read-position chunk contains invalid records."))?;
    if chunk.contig != contig || chunk.tile != tile || chunk.part != page {
        return Err(err("Read-position chunk does not match its index."));
    }
    Ok(chunk.alignments)
}
fn advance(view: &mut View) {
    while view.tile_index < view.tiles.len() && view.page >= view.tiles[view.tile_index].parts {
        view.tile_index += 1;
        view.page = 0;
    }
    view.complete = view.tile_index >= view.tiles.len();
}
async fn load_more(state: Shared, token: u64) {
    {
        let mut s = state.borrow_mut();
        if token != s.serial {
            return;
        }
        let Some(v) = &mut s.current else {
            return;
        };
        if v.loading {
            return;
        }
        v.loading = true;
        s.update_status();
    }
    let result: Result<(), JsValue> = async {
        for _ in 0..INITIAL_PARTS {
            let next = {
                let mut s = state.borrow_mut();
                if token != s.serial {
                    return Ok(());
                }
                let v = s.current.as_mut().unwrap();
                advance(v);
                if v.complete || v.loaded >= MAX_PARTS {
                    None
                } else {
                    Some((v.tiles[v.tile_index].tile, v.page))
                }
            };
            let Some((tile, page)) = next else {
                break;
            };
            let records = part(&state, tile, page).await?;
            let mut s = state.borrow_mut();
            if token != s.serial {
                return Ok(());
            }
            let v = s.current.as_mut().unwrap();
            for r in records {
                v.records.insert(r.key(), r);
            }
            v.page += 1;
            v.loaded += 1;
        }
        let mut s = state.borrow_mut();
        if token == s.serial {
            let v = s.current.as_mut().unwrap();
            advance(v);
            v.layout = pack(v.region, &v.records);
            s.render();
        }
        Ok(())
    }
    .await;
    let mut s = state.borrow_mut();
    if token != s.serial {
        return;
    }
    if let Some(v) = &mut s.current {
        v.loading = false;
    }
    s.update_status();
    if let Err(error) = result {
        text("pileup-status", &message(error));
        disabled("pileup-save-svg", true);
    }
}
async fn show(state: Shared, center: i64) {
    let token = {
        let mut s = state.borrow_mut();
        s.serial += 1;
        s.current = None;
        el("pileup-plot").set_inner_html("");
        s.save_state();
        s.serial
    };
    text("pileup-status", "Loading read positions…");
    disabled("pileup-load-more", true);
    let result: Result<(), JsValue> = async {
        let info = manifest(&state).await?;
        if token != state.borrow().serial {
            return Ok(());
        }
        let width = el("pileup-window")
            .unchecked_ref::<HtmlSelectElement>()
            .value()
            .parse()
            .unwrap_or(5000);
        let region = Region::new(center, width, info.length, info.circular);
        let ids = region.tile_ids(info.tile_bases);
        let tiles = info
            .tiles
            .into_iter()
            .filter(|t| ids.contains(&t.tile))
            .collect();
        {
            let mut s = state.borrow_mut();
            s.current = Some(View {
                region,
                token,
                records: BTreeMap::new(),
                tiles,
                tile_index: 0,
                page: 0,
                loaded: 0,
                complete: false,
                loading: false,
                layout: Layout::default(),
            });
            el("pileup-scroll")
                .unchecked_ref::<HtmlElement>()
                .set_scroll_top(0);
            s.render();
        }
        text(
            "pileup-read-details",
            "Hover over or focus a read row to inspect its placement, strand, MAPQ and clipping.",
        );
        load_more(state.clone(), token).await;
        Ok(())
    }
    .await;
    if token == state.borrow().serial {
        if let Err(error) = result {
            text("pileup-status", &message(error));
        }
    }
}

async fn download(state: Shared) {
    let snapshot = {
        let mut s = state.borrow_mut();
        if s.exporting {
            return;
        }
        let Some(view) = s
            .current
            .clone()
            .filter(|v| !v.loading && v.token == s.serial)
        else {
            return;
        };
        s.exporting = true;
        s.save_state();
        (view.region, view.tiles, s.name.clone())
    };
    let (region, tiles, name) = snapshot;
    let result:Result<(),JsValue>=async {
        let total:usize=tiles.iter().map(|t|t.parts).sum();let mut records=BTreeMap::new();let mut loaded=0;
        for tile in &tiles {for page in 0..tile.parts {
            text("pileup-export-status",&format!("Preparing complete SVG: {} of {} chunks…",number(loaded),number(total)));
            for r in part(&state,tile.tile,page).await? {if !region.shifts(&r).is_empty() {records.insert(r.key(),r);}}
            loaded+=1;
        }}
        let layout=pack(region,&records);
        if layout.invalid>0 {return Err(err("Cannot export a complete pileup: invalid alignment records were found."));}
        let svg=model::full_svg(region,&layout,&name);
        let filename=format!("{}-{}-{}{}-pileup.svg",safe_name(&name),region.canonical(region.start)+1,region.canonical(region.end-1)+1,if region.wraps(){"-origin"}else{""});
        save(&svg,&filename)?;
        text("pileup-export-status",&format!("Saved complete window: {} placements from {} source reads across {} rows (all {} indexed chunks).",number(layout.items.len()),number(layout.unique_reads),number(layout.rows),number(total)));Ok(())
    }.await;
    if let Err(error) = result {
        text(
            "pileup-export-status",
            &format!("SVG was not downloaded: {}", message(error)),
        );
    }
    let mut s = state.borrow_mut();
    s.exporting = false;
    s.save_state();
}
fn safe_name(name: &str) -> String {
    let s: String = name
        .chars()
        .take(120)
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "contig".into() } else { s }
}
fn save(svg: &str, filename: &str) -> Result<(), JsValue> {
    let pieces = js_sys::Array::new();
    pieces.push(&JsValue::from_str(svg));
    let options = web_sys::BlobPropertyBag::new();
    options.set_type("image/svg+xml");
    let blob = web_sys::Blob::new_with_str_sequence_and_options(&pieces, &options)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)?;
    let link = doc()
        .create_element("a")?
        .dyn_into::<web_sys::HtmlAnchorElement>()?;
    link.set_href(&url);
    link.set_download(filename);
    link.click();
    Timeout::new(1000, move || {
        let _ = web_sys::Url::revoke_object_url(&url);
    })
    .forget();
    Ok(())
}
fn hover(state: &State, event: &PointerEvent) -> Option<i64> {
    let bounds = el("plot-shell").get_bounding_client_rect();
    if bounds.width() <= 0. || bounds.height() <= 0. {
        return None;
    }
    let signal = el("signal-plot");
    let height = signal
        .get_attribute("data-plot-height")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(600.);
    let y = (event.client_y() as f64 - bounds.top()) / bounds.height() * height;
    if !(10.0..=165.0).contains(&y)
        || (event.client_x() as f64) < bounds.left()
        || event.client_x() as f64 > bounds.right()
    {
        return None;
    }
    let b: Vec<f64> = signal
        .get_attribute("viewBox")?
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter_map(|s| s.parse().ok())
        .collect();
    if b.len() != 4 {
        return None;
    }
    let fraction = ((event.client_x() as f64 - bounds.left()) / bounds.width()).clamp(0., 1.);
    Some(
        (((b[0] + fraction * b[2]) * state.length as f64 / 1000.).floor() as i64)
            .clamp(0, state.length - 1),
    )
}
fn request_render(state: Shared) {
    {
        let mut s = state.borrow_mut();
        if s.frame_pending {
            return;
        }
        s.frame_pending = true;
    }
    let cb = Closure::once_into_js(move || {
        let mut s = state.borrow_mut();
        s.frame_pending = false;
        s.render();
    });
    let _ = web_sys::window()
        .unwrap()
        .request_animation_frame(cb.unchecked_ref());
}

pub fn start() -> Result<(), JsValue> {
    if doc().get_element_by_id("pileup-panel").is_none() {
        return Ok(());
    }
    let data: Value = serde_json::from_str(&el("contig-data").text_content().unwrap_or_default())
        .map_err(|e| err(e.to_string()))?;
    if data["pileup"]["available"] != true {
        text(
            "pileup-status",
            "Read positions are not available in this report. Run diagnostics again to collect them.",
        );
        return Ok(());
    }
    let Some(contig) = data["pileup"]["contig"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
    else {
        return Err(err("Read-position contig index is invalid."));
    };
    let Some(length) = data["contig"]["length"].as_i64().filter(|n| *n > 0) else {
        return Err(err("Read-position contig length is invalid."));
    };
    let loader = Rc::new(RefCell::new(Loader::default()));
    let receive = {
        let loader = loader.clone();
        Closure::wrap(Box::new(move |key: String, payload: JsValue| {
            if let Some(sender) = loader.borrow_mut().waiting.remove(&key) {
                let _ = sender.send(Ok(payload));
            }
        }) as Box<dyn FnMut(String, JsValue)>)
    };
    js_sys::Reflect::set(
        web_sys::window().unwrap().as_ref(),
        &"turboasmPileupReceive".into(),
        receive.as_ref(),
    )?;
    receive.forget();
    let state = Rc::new(RefCell::new(State {
        loader,
        manifest: None,
        contig,
        length,
        name: data["contig"]["id"].as_str().unwrap_or("contig").into(),
        serial: 0,
        current: None,
        pinned: false,
        down: None,
        suppress_click: false,
        last_hover: None,
        timer: None,
        frame_pending: false,
        exporting: false,
    }));
    hidden("pileup-panel", false);
    let shell: EventTarget = el("plot-shell").into();
    {
        let state = state.clone();
        on(&shell, "pointerdown", move |e| {
            let e = e.unchecked_ref::<PointerEvent>();
            if e.button() != 0 {
                return;
            }
            let mut s = state.borrow_mut();
            s.down = Some((e.client_x(), e.client_y()));
            s.suppress_click = false;
            s.timer = None;
        })?;
    }
    {
        let state = state.clone();
        on(&shell, "pointermove", move |e| {
            let e = e.unchecked_ref::<PointerEvent>();
            let mut s = state.borrow_mut();
            if let Some((x, y)) = s.down {
                if ((e.client_x() - x) as f64).hypot((e.client_y() - y) as f64) > 4. {
                    s.suppress_click = true;
                }
                return;
            }
            if s.pinned {
                return;
            }
            let pos = hover(&s, e);
            s.timer = None;
            let Some(pos) = pos else {
                return;
            };
            s.last_hover = Some(pos);
            if s.current.as_ref().is_some_and(|v| {
                (pos - v.region.center).abs() < 10.max((v.region.end - v.region.start) / 20)
            }) {
                return;
            }
            let state = state.clone();
            s.timer = Some(Timeout::new(200, move || spawn_local(show(state, pos))));
        })?;
    }
    for event in ["pointerup", "pointercancel"] {
        let state = state.clone();
        on(&shell, event, move |_| {
            let mut s = state.borrow_mut();
            s.down = None;
            if event == "pointercancel" {
                s.suppress_click = true;
            }
        })?;
    }
    {
        let state = state.clone();
        on(&shell, "pointerleave", move |_| {
            state.borrow_mut().timer = None;
        })?;
    }
    {
        let state = state.clone();
        on(&shell, "click", move |e| {
            let e = e.unchecked_ref::<PointerEvent>();
            let position = {
                let mut s = state.borrow_mut();
                if s.suppress_click {
                    s.suppress_click = false;
                    return;
                }
                let pos = hover(&s, e);
                if pos.is_some() {
                    s.timer = None;
                    s.pinned = true;
                    s.last_hover = pos;
                }
                pos
            };
            if let Some(pos) = position {
                spawn_local(show(state.clone(), pos));
            }
        })?;
    }
    {
        let state = state.clone();
        on(el("pileup-unpin").as_ref(), "click", move |_| {
            let mut s = state.borrow_mut();
            s.pinned = false;
            s.update_status();
        })?;
    }
    {
        let state = state.clone();
        on(el("pileup-window").as_ref(), "change", move |_| {
            let center = {
                let s = state.borrow();
                s.current.as_ref().map(|v| v.region.center).or(s.last_hover)
            };
            if let Some(center) = center {
                spawn_local(show(state.clone(), center));
            }
        })?;
    }
    {
        let state = state.clone();
        on(el("pileup-load-more").as_ref(), "click", move |_| {
            let token = state.borrow().current.as_ref().map(|v| v.token);
            if let Some(token) = token {
                spawn_local(load_more(state.clone(), token));
            }
        })?;
    }
    {
        let state = state.clone();
        on(el("pileup-save-svg").as_ref(), "click", move |_| {
            spawn_local(download(state.clone()))
        })?;
    }
    {
        let state = state.clone();
        on(el("pileup-scroll").as_ref(), "scroll", move |_| {
            request_render(state.clone())
        })?;
    }
    {
        let state = state.clone();
        on(web_sys::window().unwrap().as_ref(), "resize", move |_| {
            request_render(state.clone())
        })?;
    }
    for event in ["pointerover", "focusin", "click"] {
        let state = state.clone();
        on(el("pileup-plot").as_ref(), event, move |e| {
            let Some(target) = e.target().and_then(|v| v.dyn_into::<Element>().ok()) else {
                return;
            };
            let Ok(Some(group)) = target.closest(".pileup-read") else {
                return;
            };
            let key = group
                .get_attribute("data-read")
                .and_then(|v| v.parse::<u64>().ok())
                .zip(
                    group
                        .get_attribute("data-alignment")
                        .and_then(|v| v.parse::<u32>().ok()),
                );
            if let Some(key) = key {
                if let Some(r) = state
                    .borrow()
                    .current
                    .as_ref()
                    .and_then(|v| v.records.get(&key))
                {
                    text("pileup-read-details", &r.description());
                }
            }
        })?;
    }
    text(
        "pileup-status",
        "Hover over the coverage track to preview nearby read alignments. Click to pin the window.",
    );
    text(
        "pileup-read-details",
        "Read positions and CIGAR geometry are shown; nucleotide mismatches and base qualities are not included.",
    );
    hidden("pileup-load-more", true);
    disabled("pileup-unpin", true);
    state.borrow().save_state();
    Ok(())
}
