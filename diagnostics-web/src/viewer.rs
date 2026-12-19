//! Contig inspection, evidence tables, repeat filters and SVG downloads.
//! All browser behavior is Rust; wasm-bindgen supplies the browser API bindings.
use serde_json::Value;
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{
    Element, Event, EventTarget, HtmlElement, HtmlInputElement, HtmlSelectElement, PointerEvent,
    WheelEvent,
};

mod evidence;

const NS: &str = "http://www.w3.org/2000/svg";
type Shared = Rc<RefCell<State>>;
#[derive(Clone)]
struct RepeatFilter {
    min_length: f64,
    min_identity: f64,
    orientation: String,
}
struct State {
    data: Value,
    len: f64,
    first: f64,
    last: f64,
    plot_height: f64,
    max_depth: f64,
    drag: Option<(f64, f64, f64)>,
    repeat_filter: RepeatFilter,
}
fn document() -> web_sys::Document {
    web_sys::window().unwrap().document().unwrap()
}
fn el(id: &str) -> Element {
    document()
        .get_element_by_id(id)
        .unwrap_or_else(|| panic!("missing viewer element: {id}"))
}
fn text(id: &str, value: &str) {
    el(id).set_text_content(Some(value));
}
fn attr(node: &Element, key: &str, value: impl ToString) {
    let _ = node.set_attribute(key, &value.to_string());
}
fn input(id: &str) -> String {
    let e = el(id);
    if let Some(x) = e.dyn_ref::<HtmlInputElement>() {
        x.value()
    } else if let Some(x) = e.dyn_ref::<HtmlSelectElement>() {
        x.value()
    } else {
        String::new()
    }
}
fn set_input(id: &str, value: f64) {
    if let Some(x) = el(id).dyn_ref::<HtmlInputElement>() {
        x.set_value(&value.to_string());
    }
}
fn checked(id: &str) -> bool {
    el(id)
        .dyn_ref::<HtmlInputElement>()
        .is_some_and(|x| x.checked())
}
fn hidden(id: &str, yes: bool) {
    if let Some(e) = el(id).dyn_ref::<HtmlElement>() {
        e.set_hidden(yes);
    }
}
fn display(node: &Element, yes: bool) {
    attr(node, "style", if yes { "" } else { "display:none" });
}
fn displayed(node: &Element) -> bool {
    !node
        .get_attribute("style")
        .unwrap_or_default()
        .contains("display: none")
        && !node
            .get_attribute("style")
            .unwrap_or_default()
            .contains("display:none")
}
fn nodes(root: &Element, selector: &str) -> Vec<Element> {
    root.query_selector_all(selector)
        .ok()
        .into_iter()
        .flat_map(|list| {
            (0..list.length())
                .filter_map(move |i| list.item(i).and_then(|n| n.dyn_into::<Element>().ok()))
        })
        .collect()
}
fn on(target: &EventTarget, event: &str, f: impl FnMut(Event) + 'static) -> Result<(), JsValue> {
    let closure = Closure::<dyn FnMut(Event)>::new(f);
    let options = web_sys::AddEventListenerOptions::new();
    options.set_passive(false);
    target.add_event_listener_with_callback_and_add_event_listener_options(
        event,
        closure.as_ref().unchecked_ref(),
        &options,
    )?;
    closure.forget();
    Ok(())
}
fn listen(
    id: &str,
    event: &str,
    state: &Shared,
    f: impl Fn(&Shared, Event) + 'static,
) -> Result<(), JsValue> {
    let s = state.clone();
    on(el(id).as_ref(), event, move |e| f(&s, e))
}
fn num(v: &Value) -> f64 {
    v.as_f64().filter(|x| x.is_finite()).unwrap_or(0.)
}
fn val<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or("")
}
fn array<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map(Vec::as_slice).unwrap_or(&[])
}
fn yes(v: &Value, key: &str) -> bool {
    v[key].as_bool() == Some(true)
}
#[cfg(target_arch = "wasm32")]
thread_local! {
    // Match Number.toLocaleString() without constructing an Intl formatter for
    // every table cell or coordinate tick.
    static NUMBER_FORMAT: js_sys::Function = js_sys::Intl::NumberFormat::new(
        &js_sys::Array::new(), &js_sys::Object::new()
    ).format();
}
fn n(v: f64) -> String {
    #[cfg(target_arch = "wasm32")]
    {
        NUMBER_FORMAT.with(|format| {
            format
                .call1(&JsValue::UNDEFINED, &JsValue::from_f64(v))
                .ok()
                .and_then(|value| value.as_string())
                .unwrap_or_else(|| v.to_string())
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        v.to_string()
    }
}
fn fixed(value: f64, places: u8) -> String {
    // Use ECMAScript's precise toFixed rounding, as the previous viewer did.
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Number::from(value)
            .to_fixed(places)
            .ok()
            .map(String::from)
            .unwrap_or_else(|| value.to_string())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        format!("{:.*}", places as usize, value)
    }
}
fn nv(v: &Value) -> String {
    n(num(v))
}
fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
fn pct(v: &Value) -> String {
    v.as_f64()
        .filter(|x| x.is_finite())
        .map(|x| format!("{}%", fixed(100. * x, 2)))
        .unwrap_or_else(|| "Not assessed".into())
}
fn depth(v: &Value) -> String {
    v.as_f64()
        .filter(|x| x.is_finite())
        .map(|x| format!("{}×", fixed(x, 2)))
        .unwrap_or_else(|| "Not assessed".into())
}
fn flag_count(v: &Value, prefix: &str) -> f64 {
    [
        "minority_snvs",
        "unsupported_snvs",
        "minority_indels",
        "unsupported_indels",
    ]
    .iter()
    .map(|k| num(&v[format!("{prefix}{k}")]))
    .sum()
}
fn confidence_eligible(s: &State) -> bool {
    yes(&s.data["variants"], "mapping_confidence_eligible")
}

fn clamped_range(len: f64, a: f64, b: f64) -> (f64, f64) {
    let width = (b - a).max(1.).min(len);
    let start = a.max(0.).min(len - width);
    (start, start + width)
}
fn view(s: &mut State, a: f64, b: f64) {
    (s.first, s.last) = clamped_range(s.len, a, b);
    let width = s.last - s.first;
    attr(
        &el("signal-plot"),
        "viewBox",
        format!(
            "{} 0 {} {}",
            1000. * s.first / s.len,
            1000. * width / s.len,
            s.plot_height
        ),
    );
    set_input("from", s.first.floor() + 1.);
    set_input("to", s.last.ceil().min(s.len));
    text(
        "view-range",
        &format!(
            "Bases {}–{} · {} bp shown",
            n(s.first.floor() + 1.),
            n(s.last.ceil()),
            n(width.ceil())
        ),
    );
    el("x-axis").set_inner_html(
        &(0..5)
            .map(|i| {
                format!(
                    "<span>{}</span>",
                    n((s.first + (width - 1.) * i as f64 / 4.)
                        .floor()
                        .min(s.len - 1.)
                        + 1.)
                )
            })
            .collect::<String>(),
    );
}
fn zoom(s: &mut State, factor: f64, center: Option<f64>) {
    let center = center.unwrap_or((s.first + s.last) / 2.);
    let width = s.last - s.first;
    let left = (center - s.first) / width;
    let new_width = width * factor;
    view(
        s,
        center - new_width * left,
        center + new_width * (1. - left),
    );
}
fn focus(s: &mut State, a: f64, b: f64) {
    let width = (b - a).max(100.);
    view(s, (a + b) / 2. - width * 0.7, (a + b) / 2. + width * 0.7);
    let options = web_sys::ScrollIntoViewOptions::new();
    options.set_block(web_sys::ScrollLogicalPosition::Nearest);
    options.set_behavior(web_sys::ScrollBehavior::Smooth);
    el("plot-shell").scroll_into_view_with_scroll_into_view_options(&options);
}
fn coordinate(s: &State, x: f64) -> f64 {
    let r = el("plot-shell").get_bounding_client_rect();
    (s.first + (x - r.left()) / r.width() * (s.last - s.first))
        .max(s.first)
        .min(s.last)
}
fn find_bin(list: &[Value], pos: f64) -> Option<&Value> {
    let index = list.partition_point(|x| num(&x["end"]) <= pos);
    list.get(index)
        .filter(|x| num(&x["start"]) <= pos && pos < num(&x["end"]))
}

pub fn start() -> Result<(), JsValue> {
    let Some(source) = document().get_element_by_id("contig-data") else {
        return Ok(());
    };
    let data: Value = serde_json::from_str(&source.text_content().unwrap_or_default())
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let len = num(&data["contig"]["length"]).max(1.);
    let svg = el("signal-plot");
    let state = Rc::new(RefCell::new(State {
        data,
        len,
        first: 0.,
        last: len,
        plot_height: svg
            .get_attribute("data-plot-height")
            .and_then(|s| s.parse().ok())
            .unwrap_or(600.),
        max_depth: svg
            .get_attribute("data-max-depth")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1.),
        drag: None,
        repeat_filter: RepeatFilter {
            min_length: 0.,
            min_identity: 0.,
            orientation: "all".into(),
        },
    }));
    initialize_summary(&state.borrow());
    evidence::render(&state)?;
    evidence::bind(&state)?;
    evidence::assessment(&state.borrow());
    {
        let s = state.borrow();
        if let Some(e) = document().query_selector(".depth-max")? {
            e.set_text_content(Some(&format!("{}×", n(s.max_depth))))
        }
        if let Some(e) = document().query_selector(".depth-half")? {
            e.set_text_content(Some(&format!("{}×", n(s.max_depth / 2.))))
        }
    }
    listen("apply", "click", &state, |s, _| {
        let a = input("from").parse::<f64>();
        let b = input("to").parse::<f64>();
        if let (Ok(a), Ok(b)) = (a, b) {
            if a.is_finite() && b.is_finite() && a >= 1. && b >= a {
                view(&mut s.borrow_mut(), a - 1., b)
            }
        }
    })?;
    listen("reset", "click", &state, |s, _| {
        let len = s.borrow().len;
        view(&mut s.borrow_mut(), 0., len)
    })?;
    for (id, factor) in [("zoom-in", 0.5), ("zoom-out", 2.)] {
        listen(id, "click", &state, move |s, _| {
            zoom(&mut s.borrow_mut(), factor, None)
        })?;
    }
    for (id, sign) in [("pan-left", -1.), ("pan-right", 1.)] {
        listen(id, "click", &state, move |s, _| {
            let mut s = s.borrow_mut();
            let d = (s.last - s.first) * 0.4 * sign;
            let (a, b) = (s.first + d, s.last + d);
            view(&mut s, a, b)
        })?;
    }
    for control in nodes(&document().document_element().unwrap(), "[data-track]") {
        let apply = |control: &Element| {
            let track = control.get_attribute("data-track").unwrap_or_default();
            if let Ok(Some(g)) =
                el("signal-plot").query_selector(&format!("[data-signal=\"{track}\"]"))
            {
                display(
                    &g,
                    control
                        .dyn_ref::<HtmlInputElement>()
                        .is_some_and(|x| x.checked()),
                )
            }
        };
        apply(&control);
        let c = control.clone();
        on(control.as_ref(), "change", move |_| apply(&c))?;
    }
    listen("plot-shell", "wheel", &state, |s, e| {
        if let Some(e) = e.dyn_ref::<WheelEvent>() {
            e.prevent_default();
            let center = coordinate(&s.borrow(), e.client_x() as f64);
            zoom(
                &mut s.borrow_mut(),
                if e.delta_y() > 0. { 1.25 } else { 0.8 },
                Some(center),
            );
        }
    })?;
    listen("plot-shell", "pointerdown", &state, |s, e| {
        if let Some(e) = e.dyn_ref::<PointerEvent>() {
            if e.button() != 0 {
                return;
            }
            let mut s = s.borrow_mut();
            s.drag = Some((e.client_x() as f64, s.first, s.last));
            let shell = el("plot-shell");
            let _ = shell.set_pointer_capture(e.pointer_id());
            let _ = shell.class_list().add_1("dragging");
        }
    })?;
    for event in ["pointerup", "pointercancel"] {
        listen("plot-shell", event, &state, |s, _| {
            s.borrow_mut().drag = None;
            let _ = el("plot-shell").class_list().remove_1("dragging");
        })?;
    }
    listen("plot-shell", "pointermove", &state, |s, e| {
        if let Some(e) = e.dyn_ref::<PointerEvent>() {
            pointer_move(s, e)
        }
    })?;
    listen("plot-shell", "pointerleave", &state, |s, _| {
        if s.borrow().drag.is_none() {
            hidden("tooltip", true);
            attr(&el("crosshair"), "visibility", "hidden")
        }
    })?;
    listen("variant-filter", "change", &state, |s, _| {
        let _ = evidence::render(s);
    })?;
    for (id, event) in [
        ("repeat-min-length", "input"),
        ("repeat-min-identity", "input"),
        ("repeat-orientation", "change"),
    ] {
        listen(id, event, &state, |s, _| {
            filter_repeats(&mut s.borrow_mut())
        })?;
    }
    filter_repeats(&mut state.borrow_mut());
    listen("save-repeat-svg", "click", &state, |s, _| {
        if let Err(e) = repeat_export(&s.borrow()) {
            web_sys::console::error_1(&e)
        }
    })?;
    listen("save-svg", "click", &state, |s, _| {
        if let Err(e) =
            signal_export(&s.borrow()).and_then(|svg| save_svg(&svg, "contig-region.svg"))
        {
            web_sys::console::error_1(&e)
        }
    })?;
    view(&mut state.borrow_mut(), 0., len);
    Ok(())
}

fn initialize_summary(s: &State) {
    let d = &s.data;
    let c = &d["contig"];
    let variants = &d["variants"];
    let rp = &d["rp"];
    let repeats = &d["repeats"];
    let structure = &d["structure"];
    let chimera = &structure["chimera"];
    let eligible = confidence_eligible(s);
    let flags = flag_count(variants, "");
    let confident = if eligible {
        flag_count(variants, "mapping_confident_")
    } else {
        0.
    };
    let topology = match d["circular_status"].as_bool() {
        Some(true) => "circular",
        Some(false) => "linear",
        None => "circular status unknown",
    };
    text(
        "contig-metrics",
        &format!(
            "{} bp · mean depth {}× · GC {} · {} predicted genes · {topology}",
            nv(&c["length"]),
            fixed(num(&c["mean_depth"]), 2),
            pct(&structure["gc_fraction"]),
            nv(&d["gene_count"])
        ),
    );
    let mut badges = String::new();
    let mut add = |class: &str, label: String| {
        badges.push_str(&format!(
            "<span class=\"badge {}\">{}</span>",
            esc(class),
            esc(&label)
        ));
    };
    for (class, count, label) in [
        (
            "gap",
            array(c, "zero_coverage_gaps").len() as f64,
            "zero-coverage gap",
        ),
        (
            "clip",
            array(c, "paper_clipping_events")
                .iter()
                .filter(|x| yes(x, "flag"))
                .count() as f64,
            "flagged exact clipping site",
        ),
        (
            "clip",
            array(c, "clipping_alarms").len() as f64,
            "unsupported junction",
        ),
        ("variant", flags, "all-mapping disagreement"),
    ] {
        if count > 0. {
            add(
                class,
                format!("{} {label}{}", n(count), if count == 1. { "" } else { "s" }),
            )
        }
    }
    if confident > 0. {
        add(
            "ambiguous",
            format!("{} optional mapping-confident", n(confident)),
        )
    }
    if num(&variants["ambiguous_evidence_sites"]) > 0. {
        add(
            "ambiguous",
            format!(
                "{} · {}",
                nv(&variants["ambiguous_evidence_sites"]),
                if eligible {
                    "Ambiguous mapping evidence"
                } else {
                    "Mapping confidence unassessed"
                }
            ),
        )
    }
    if yes(chimera, "flag") {
        add("chimera", "Possible chimera".into())
    }
    if yes(repeats, "flag") {
        add("repeat", "Repeat-rich circle".into())
    }
    if val(repeats, "status").starts_with("partial:") || repeats["detail_complete"] == false {
        add("unknown", "Repeat search incomplete".into())
    }
    if yes(rp, "flag") {
        add(
            "rp",
            format!("RP circle · {} families", nv(&rp["family_count"])),
        )
    }
    if d["circular_status"].is_null() {
        add(
            "unknown",
            "Circular flags not assessed · topology unknown".into(),
        )
    }
    if badges.is_empty() {
        badges = "<span class=\"badge\">No screening flag</span>".into()
    }
    el("flag-badges").set_inner_html(&badges);
    text("variant-confidence-status",&format!("All retained mappings: {} minority / unsupported sites or alleles. Secondary reference and alternate alignment records both contribute. {}{}",n(flags),if eligible{format!("Optional mapping-confident subset: {} corroborated disagreements. ",n(confident))}else{"Only the optional mapping-confidence tier is unassessed; all-mapping counts and flags remain active. ".into()},variants["mapping_confidence_note"].as_str().unwrap_or("The optional tier uses unique unconflicted nonsecondary MAPQ ≥10 source-read votes. Neither view confirms an assembly error.")));
}

fn pointer_move(shared: &Shared, event: &PointerEvent) {
    let mut s = shared.borrow_mut();
    let shell = el("plot-shell");
    let rect = shell.get_bounding_client_rect();
    if let Some((x, a, b)) = s.drag {
        let d = (event.client_x() as f64 - x) / rect.width() * (b - a);
        view(&mut s, a - d, b - d);
        return;
    }
    let pos = coordinate(&s, event.client_x() as f64)
        .floor()
        .min(s.len - 1.);
    let d = &s.data;
    let b = find_bin(array(&d["contig"], "depth_bins"), pos);
    let g = find_bin(array(&d["structure"], "gc_bins"), pos);
    let v = find_bin(array(&d["variants"], "bins"), pos);
    attr(
        &el("crosshair"),
        "d",
        format!("M{} 0V{}", 1000. * pos / s.len, s.plot_height),
    );
    attr(&el("crosshair"), "visibility", "visible");
    let mut message = format!("Base {}", n(pos + 1.));
    if let Some(b) = b {
        message.push_str(&format!(
            "\nDepth bin {}–{}: mean {}×; min–max {}–{}×",
            n(num(&b["start"]) + 1.),
            nv(&b["end"]),
            fixed(num(&b["mean_depth"]), 2),
            nv(&b["min_depth"]),
            nv(&b["max_depth"])
        ))
    }
    if let Some(g) = g {
        message.push_str(&format!(
            "\nGC {} in {}–{} ({} canonical bases)",
            pct(&g["gc_fraction"]),
            n(num(&g["start"]) + 1.),
            nv(&g["end"]),
            nv(&g["canonical_bases"])
        ))
    }
    if checked("show-raw-clips") {
        if let Some(b) = b {
            if num(&b["clipped_reads"]) > 0. {
                message.push_str(&format!("\nRaw context: {} reads with endpoints anywhere in this bin (not an exact-site clipping fraction)",nv(&b["clipped_reads"])))
            }
        }
    }
    if let Some(v) = v {
        message.push_str(&format!("\nVariants in display bin: {} SNV sites, {} indel alleles; {} raw minority / unsupported; {} mapping-confident disagreements; {} ambiguous mapping evidence",nv(&v["snv_sites"]),nv(&v["indel_sites"]),n(flag_count(v,"")),n(if confidence_eligible(&s){flag_count(v,"mapping_confident_")}else{0.}),nv(&v["ambiguous_evidence_sites"])))
    }
    text("hover-status", &message.replace('\n', " · "));
    text("tooltip", &message);
    hidden("tooltip", false);
    attr(
        &el("tooltip"),
        "style",
        format!(
            "left:{}px;top:{}px",
            (event.client_x() as f64 - rect.left() + 12.)
                .min(rect.width() - 270.)
                .max(0.),
            (event.client_y() as f64 - rect.top() + 12.)
                .min(s.plot_height - 150.)
                .max(0.)
        ),
    );
}

fn repeat_spans(hits: &[Value], filter: &RepeatFilter, len: f64) -> Vec<(f64, f64)> {
    let mut spans = Vec::new();
    for hit in hits {
        let (Some(qs), Some(qe), Some(ts), Some(te), Some(identity)) = (
            hit["query_start"].as_f64(),
            hit["query_end"].as_f64(),
            hit["target_start"].as_f64(),
            hit["target_end"].as_f64(),
            hit["identity"].as_f64(),
        ) else {
            continue;
        };
        let direction = if val(hit, "strand") == "-" {
            "inverted"
        } else {
            "direct"
        };
        if num(&hit["alignment_length"]) < filter.min_length
            || ![qs, qe, ts, te, identity].iter().all(|x| x.is_finite())
            || identity < filter.min_identity
            || identity > 1.
            || filter.orientation != "all" && filter.orientation != direction
            || qs < 0.
            || ts < 0.
            || qs >= qe
            || ts >= te
            || qe > len
            || te > len
            || direction == "direct" && qs == ts && qe == te
        {
            continue;
        }
        spans.push((qs, qe));
        spans.push((ts, te));
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for span in spans {
        if let Some(last) = merged.last_mut() {
            if span.0 <= last.1 {
                last.1 = last.1.max(span.1);
                continue;
            }
        }
        merged.push(span)
    }
    merged
}
fn finite_input(id: &str) -> f64 {
    input(id)
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .unwrap_or(0.)
}
fn filter_repeats(s: &mut State) {
    s.repeat_filter = RepeatFilter {
        min_length: finite_input("repeat-min-length").max(0.),
        min_identity: finite_input("repeat-min-identity").clamp(0., 100.) / 100.,
        orientation: input("repeat-orientation"),
    };
    let f = &s.repeat_filter;
    let plot = el("repeat-dotplot");
    let lines = nodes(&plot, ".repeat-hit");
    let mut shown = 0;
    for line in &lines {
        let number = |key: &str| {
            line.get_attribute(key)
                .and_then(|x| x.parse::<f64>().ok())
                .unwrap_or(f64::NAN)
        };
        let visible = number("data-aligned-bases") >= f.min_length
            && number("data-identity") >= f.min_identity
            && (f.orientation == "all"
                || line.get_attribute("data-orientation").as_deref() == Some(&f.orientation));
        display(line, visible);
        if visible {
            shown += 1
        }
    }
    if let Ok(Some(empty)) = plot.query_selector(".repeat-filter-empty") {
        display(&empty, shown == 0)
    }
    text(
        "repeat-visible-count",
        &format!(
            "{} of {} retained alignments shown.",
            n(shown as f64),
            n(lines.len() as f64)
        ),
    );
    if let Ok(Some(overview)) = el("signal-plot").query_selector("[data-signal=\"repeats\"]") {
        overview.set_inner_html("");
        for (a, b) in repeat_spans(array(&s.data["repeats"], "alignments"), f, s.len) {
            if let Ok(rect) = svg_node(
                Some(&overview),
                "rect",
                &[
                    ("x", (1000. * a / s.len).to_string()),
                    ("y", "508".into()),
                    ("width", (1000. * (b - a) / s.len).to_string()),
                    ("height", "24".into()),
                ],
                None,
            ) {
                let _ = svg_node(
                    Some(&rect),
                    "title",
                    &[],
                    Some(&format!(
                        "Repeat alignment positions {}–{}; display minimum {} bp",
                        n(a + 1.),
                        n(b),
                        n(f.min_length)
                    )),
                );
            }
        }
    }
}
fn svg_node(
    parent: Option<&Element>,
    tag: &str,
    attrs: &[(&str, String)],
    content: Option<&str>,
) -> Result<Element, JsValue> {
    let node = document().create_element_ns(Some(NS), tag)?;
    for (key, value) in attrs {
        node.set_attribute(key, value)?
    }
    if let Some(value) = content {
        node.set_text_content(Some(value))
    }
    if let Some(parent) = parent {
        parent.append_child(&node)?;
    }
    Ok(node)
}
fn shape(parent: &Element, tag: &str, attrs: &[(&str, f64)]) -> Result<Element, JsValue> {
    svg_node(
        Some(parent),
        tag,
        &attrs
            .iter()
            .map(|(k, v)| (*k, v.to_string()))
            .collect::<Vec<_>>(),
        None,
    )
}
fn svg_text(
    parent: &Element,
    x: f64,
    y: f64,
    content: &str,
    attrs: &[(&str, &str)],
) -> Result<Element, JsValue> {
    let mut values = vec![("x", x.to_string()), ("y", y.to_string())];
    values.extend(attrs.iter().map(|(k, v)| (*k, (*v).to_owned())));
    svg_node(Some(parent), "text", &values, Some(content))
}
fn line(parent: &Element, x1: f64, y1: f64, x2: f64, y2: f64) -> Result<(), JsValue> {
    let node = shape(
        parent,
        "line",
        &[("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)],
    )?;
    attr(&node, "stroke", "#526677");
    attr(&node, "stroke-width", 1);
    Ok(())
}
fn save_svg(copy: &Element, filename: &str) -> Result<(), JsValue> {
    let serialized = web_sys::XmlSerializer::new()?.serialize_to_string(copy)?;
    let strings = js_sys::Array::new();
    strings.push(&JsValue::from_str(&serialized));
    let options = web_sys::BlobPropertyBag::new();
    options.set_type("image/svg+xml");
    let blob = web_sys::Blob::new_with_str_sequence_and_options(&strings, &options)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)?;
    let a = document()
        .create_element("a")?
        .dyn_into::<web_sys::HtmlAnchorElement>()?;
    a.set_href(&url);
    a.set_download(filename);
    a.click();
    let callback = Closure::once_into_js(move || {
        let _ = web_sys::Url::revoke_object_url(&url);
    });
    web_sys::window()
        .unwrap()
        .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 1000)?;
    Ok(())
}
fn repeat_export(s: &State) -> Result<(), JsValue> {
    let copy = el("repeat-dotplot")
        .clone_node_with_deep(true)?
        .dyn_into::<Element>()?;
    for (k, v) in [
        ("viewBox", "-80 -40 720 760"),
        ("width", "720"),
        ("height", "760"),
    ] {
        attr(&copy, k, v)
    }
    if let Some(background) = copy.query_selector(".repeat-plot-background")? {
        for (k, v) in [
            ("x", "-80"),
            ("y", "-40"),
            ("width", "720"),
            ("height", "760"),
        ] {
            attr(&background, k, v)
        }
    }
    for hit in nodes(&copy, ".repeat-hit") {
        if !displayed(&hit) {
            hit.remove()
        }
    }
    for (x, color, label) in [
        (64., "#167d8d", "Direct (+)"),
        (220., "#8753a5", "Inverted (−)"),
    ] {
        let l = shape(
            &copy,
            "line",
            &[("x1", x), ("y1", 650.), ("x2", x + 24.), ("y2", 650.)],
        )?;
        attr(&l, "stroke", color);
        attr(&l, "stroke-width", 3);
        svg_text(
            &copy,
            x + 32.,
            654.,
            label,
            &[("font-family", "sans-serif"), ("font-size", "12")],
        )?;
    }
    svg_text(
        &copy,
        -36.,
        688.,
        "Opacity 0.2–1: 80–100% identity (clamped). Dashed diagonal: guide only; not exhaustive.",
        &[("font-family", "sans-serif"), ("font-size", "11")],
    )?;
    let count = el("repeat-visible-count")
        .text_content()
        .unwrap_or_default();
    let count = count.split(" retained").next().unwrap_or("");
    svg_text(
        &copy,
        -36.,
        710.,
        &format!(
            "Display minimum {} bp; {}% identity; {}; {count} retained pairs shown.",
            n(s.repeat_filter.min_length),
            fixed(100. * s.repeat_filter.min_identity, 1),
            s.repeat_filter.orientation
        ),
        &[("font-family", "sans-serif"), ("font-size", "10")],
    )?;
    save_svg(&copy, "contig-self-alignment.svg")
}
fn track_visible(svg: &Element, name: &str) -> bool {
    svg.query_selector(&format!("[data-signal=\"{name}\"]"))
        .ok()
        .flatten()
        .is_some_and(|e| displayed(&e))
}
fn signal_export(s: &State) -> Result<Element, JsValue> {
    let (left, top, width) = (215., 64., 1000.);
    let bottom = top + s.plot_height;
    let id = val(&s.data["contig"], "id");
    let out = svg_node(
        None,
        "svg",
        &[
            ("xmlns", NS.into()),
            ("width", "1250".into()),
            ("height", "850".into()),
            ("viewBox", "0 0 1250 850".into()),
            ("role", "img".into()),
            (
                "aria-label",
                format!("Read support and diagnostic evidence for {id}"),
            ),
        ],
        None,
    )?;
    let background = shape(&out, "rect", &[("width", 1250.), ("height", 850.)])?;
    attr(&background, "fill", "white");
    svg_node(
        Some(&out),
        "title",
        &[],
        Some(&format!(
            "{id} — bases {}–{}",
            n(s.first.floor() + 1.),
            n(s.last.ceil())
        )),
    )?;
    let labels = svg_node(
        Some(&out),
        "g",
        &[
            ("font-family", "sans-serif".into()),
            ("font-size", "12".into()),
            ("fill", "#23364a".into()),
        ],
        None,
    )?;
    svg_text(
        &labels,
        left,
        26.,
        &format!("{id} — read support and diagnostic evidence"),
        &[("font-size", "17"), ("font-weight", "600")],
    )?;
    svg_text(
        &labels,
        left,
        46.,
        &format!(
            "Bases {}–{}; enabled tracks and selected region",
            n(s.first.floor() + 1.),
            n(s.last.ceil())
        ),
        &[],
    )?;
    let svg = el("signal-plot");
    let copy = svg.clone_node_with_deep(true)?.dyn_into::<Element>()?;
    if let Some(cross) = copy.query_selector("#crosshair")? {
        cross.remove()
    }
    for (k, v) in [
        ("x", left.to_string()),
        ("y", top.to_string()),
        ("width", width.to_string()),
        ("height", s.plot_height.to_string()),
        ("overflow", "hidden".into()),
        ("preserveAspectRatio", "none".into()),
    ] {
        attr(&copy, k, v)
    }
    out.append_child(&copy)?;
    let axes = svg_node(
        Some(&out),
        "g",
        &[
            ("data-export-axes", "signal".into()),
            ("font-family", "sans-serif".into()),
            ("font-size", "12".into()),
            ("fill", "#23364a".into()),
        ],
        None,
    )?;
    let tick = |y: f64, label: &str| -> Result<(), JsValue> {
        line(&axes, left - 6., top + y, left, top + y)?;
        svg_text(
            &axes,
            left - 10.,
            top + y + 4.,
            label,
            &[("text-anchor", "end")],
        )?;
        Ok(())
    };
    if track_visible(&svg, "coverage") {
        line(&axes, left, top + 10., left, top + 165.)?;
        for (y, value) in [(10., s.max_depth), (87.5, s.max_depth / 2.), (165., 0.)] {
            tick(y, &n(value))?
        }
        svg_node(
            Some(&axes),
            "text",
            &[
                (
                    "transform",
                    format!("translate(74 {}) rotate(-90)", top + 87.5),
                ),
                ("text-anchor", "middle".into()),
            ],
            Some("Depth (distinct reads)"),
        )?;
    }
    if track_visible(&svg, "gc") {
        line(&axes, left, top + 190., left, top + 290.)?;
        for (y, value) in [(190., 100), (240., 50), (290., 0)] {
            tick(y, &format!("{value}%"))?
        }
        svg_node(
            Some(&axes),
            "text",
            &[
                (
                    "transform",
                    format!("translate(74 {}) rotate(-90)", top + 240.),
                ),
                ("text-anchor", "middle".into()),
            ],
            Some("GC content (%)"),
        )?;
    }
    for (name, y, title) in [
        ("snvs", 452., "SNV sites/bin"),
        ("indels", 492., "Indel alleles/bin"),
    ] {
        if track_visible(&svg, name) {
            let count = svg
                .query_selector(&format!("[data-signal=\"{name}\"]"))?
                .and_then(|x| x.get_attribute("data-max-count"))
                .and_then(|x| x.parse().ok())
                .unwrap_or(1.);
            line(&axes, left, top + y - 27., left, top + y)?;
            tick(y - 27., &n(count))?;
            tick(y, "0")?;
            svg_text(
                &axes,
                left - 76.,
                top + y - 10.,
                title,
                &[("text-anchor", "end"), ("font-size", "11")],
            )?;
        }
    }
    for (names, y, title) in [
        (vec!["gaps"], 320., "Zero depth"),
        (vec!["clips", "clip-context"], 360., "Clipping"),
        (vec!["chimera"], 400., "Breakpoints"),
        (vec!["repeats"], 520., "Repeats"),
        (vec!["rp"], 560., "RP genes"),
    ] {
        if names.iter().any(|name| track_visible(&svg, name)) {
            tick(y, title)?
        }
    }
    svg_node(
        Some(&axes),
        "text",
        &[
            (
                "transform",
                format!("translate(22 {}) rotate(-90)", top + s.plot_height / 2.),
            ),
            ("text-anchor", "middle".into()),
            ("font-size", "14".into()),
        ],
        Some("Read support and diagnostic tracks"),
    )?;
    line(&axes, left, bottom, left + width, bottom)?;
    let lo = (s.first.ceil() + 1.).min(s.len);
    let hi = s.last.ceil().min(s.len);
    let count = (hi - lo + 1.).clamp(1., 5.) as usize;
    let mut seen = Vec::new();
    for i in 0..count {
        let position = lo
            + ((hi - lo)
                * if count == 1 {
                    0.
                } else {
                    i as f64 / (count - 1) as f64
                })
            .floor();
        if seen.contains(&position) {
            continue;
        }
        seen.push(position);
        let x = left + width * (position - 1. - s.first) / (s.last - s.first);
        line(&axes, x, bottom, x, bottom + 7.)?;
        let label = svg_text(
            &axes,
            x,
            bottom + 26.,
            &n(position),
            &[("text-anchor", "middle")],
        )?;
        attr(&label, "data-position-bp", position);
    }
    svg_text(
        &axes,
        left + width / 2.,
        bottom + 52.,
        "Contig position (bp; 1-based)",
        &[("text-anchor", "middle"), ("font-size", "14")],
    )?;
    let notes = svg_node(
        Some(&out),
        "g",
        &[
            ("font-family", "sans-serif".into()),
            ("font-size", "11".into()),
            ("fill", "#526677".into()),
        ],
        None,
    )?;
    for(i,message)in[
        "Depth: blue mean, pale minimum–maximum; GC: green. Variant bins: gray observed, colored reference minority or unsupported.".to_owned(),
        "Clipping: orange exact-site warnings; dashed unsupported junctions; faint gray optional raw endpoint context.".to_owned(),
        "Breakpoints: gray structural read evidence; red possible chimera. Gray evidence alone does not establish a misassembly.".to_owned(),
        format!("Repeat spans: purple, display minimum {} bp; ribosomal-protein genes: teal. Display filters leave screening flags and measurements unchanged.",n(s.repeat_filter.min_length))
    ].iter().enumerate(){svg_text(&notes,left,bottom+82.+20.*i as f64,message,&[])?;}
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn ranges_stay_within_contig_and_never_collapse() {
        assert_eq!(clamped_range(1000., -50., 50.), (0., 100.));
        assert_eq!(clamped_range(1000., 950., 1100.), (850., 1000.));
        assert_eq!(clamped_range(1., 0., 0.), (0., 1.));
    }
    #[test]
    fn repeat_filter_thresholds_matches_before_merging_and_rejects_diagonal() {
        let filter = RepeatFilter {
            min_length: 5000.,
            min_identity: 0.8,
            orientation: "all".into(),
        };
        let hits = json!([
      {"query_start":0,"query_end":3000,"target_start":3000,"target_end":6000,"alignment_length":3000,"identity":1.0,"strand":"+"},
      {"query_start":3000,"query_end":6000,"target_start":6000,"target_end":9000,"alignment_length":3000,"identity":1.0,"strand":"+"},
      {"query_start":10000,"query_end":15000,"target_start":20000,"target_end":25000,"alignment_length":5000,"identity":0.95,"strand":"+"},
      {"query_start":0,"query_end":50000,"target_start":0,"target_end":50000,"alignment_length":50000,"identity":1.0,"strand":"+"}]);
        assert_eq!(
            repeat_spans(hits.as_array().unwrap(), &filter, 50000.),
            vec![(10000., 15000.), (20000., 25000.)]
        );
    }
}
