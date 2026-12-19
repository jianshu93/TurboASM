//! Contig selection and report methods for the diagnostics index page.

use std::{cell::RefCell, cmp::Ordering, fmt::Write, rc::Rc};

use js_sys::{Array, Function, Intl::NumberFormat, JsString, Number, Object};
use serde_json::Value;
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{Document, Element, Event, HtmlInputElement, HtmlSelectElement};

const PAGE_SIZE: usize = 200;

struct Index {
    all: Vec<Value>,
    selected: Option<usize>,
    limit: usize,
    number_format: Function,
}

type State = Rc<RefCell<Index>>;

fn document() -> Result<Document, JsValue> {
    web_sys::window()
        .and_then(|window| window.document())
        .ok_or_else(|| JsValue::from_str("No browser document"))
}

fn el(id: &str) -> Result<Element, JsValue> {
    document()?
        .get_element_by_id(id)
        .ok_or_else(|| JsValue::from_str(&format!("Missing report element: {id}")))
}

fn json(id: &str) -> Result<Value, JsValue> {
    serde_json::from_str(&el(id)?.text_content().unwrap_or_default())
        .map_err(|error| JsValue::from_str(&format!("Invalid {id}: {error}")))
}

fn number(value: &Value, key: &str) -> f64 {
    value[key].as_f64().unwrap_or(0.0)
}

fn flag(value: &Value, key: &str) -> bool {
    value[key].as_bool().unwrap_or(false)
}

fn id(value: &Value) -> &str {
    value["id"].as_str().unwrap_or_default()
}

fn index(value: &Value) -> usize {
    value["index"].as_u64().unwrap_or_default() as usize
}

fn variant_count(value: &Value) -> f64 {
    number(value, "variant_flags")
}

fn confident_count(value: &Value) -> f64 {
    if flag(value, "variant_confidence_eligible") {
        number(value, "mapping_confident_flags")
    } else {
        0.0
    }
}

fn count(value: &Value) -> usize {
    usize::from(number(value, "gaps") > 0.0)
        + usize::from(number(value, "clips") > 0.0 || number(value, "unsupported_junctions") > 0.0)
        + usize::from(variant_count(value) > 0.0)
        + usize::from(flag(value, "chimera_flag"))
        + usize::from(flag(value, "repeat_flag"))
        + usize::from(flag(value, "rp_flag"))
}

fn signal(value: &Value, filter: &str) -> bool {
    match filter {
        "all" => true,
        "gap" => number(value, "gaps") > 0.0,
        "clip" => number(value, "clips") > 0.0 || number(value, "unsupported_junctions") > 0.0,
        "variant" => variant_count(value) > 0.0,
        "confident" => confident_count(value) > 0.0,
        "ambiguous" => number(value, "ambiguous_variant_sites") > 0.0,
        "raw" => number(value, "raw_variant_flags") > 0.0,
        "observed" => number(value, "snvs") > 0.0 || number(value, "small_indels") > 0.0,
        "chimera" => flag(value, "chimera_flag"),
        "breakpoint" => number(value, "breakpoints") > 0.0,
        "repeat" => flag(value, "repeat_flag"),
        "self-repeat" => number(value, "repeat_alignment_count") > 0.0,
        "incomplete" => flag(value, "repeat_partial"),
        "rp" => flag(value, "rp_flag"),
        "unknown" => value["circular"].is_null(),
        _ => false,
    }
}

fn escape(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&#39;"),
            _ => output.push(character),
        }
    }
    output
}

fn fixed_one(value: f64) -> String {
    Number::from(value)
        .to_fixed(1)
        .ok()
        .map(String::from)
        .unwrap_or_else(|| value.to_string())
}

impl Index {
    /// Use the browser's default locale, as the former toLocaleString() did.
    fn n(&self, value: f64) -> String {
        self.number_format
            .call1(&JsValue::UNDEFINED, &JsValue::from_f64(value))
            .ok()
            .and_then(|formatted| formatted.as_string())
            .unwrap_or_else(|| value.to_string())
    }

    fn badges(&self, value: &Value) -> String {
        let mut output = String::new();
        let mut badge = |class: &str, text: String| {
            let _ = write!(output, "<span class=\"badge{class}\">{text}</span>");
        };
        for (key, class, label) in [
            ("gaps", " gap", "gap"),
            ("clips", " clip", "exact clip"),
            ("unsupported_junctions", " clip", "unsupported junction"),
            ("variant_flags", " variant", "all-mapping disagreement"),
        ] {
            let amount = number(value, key);
            if amount != 0.0 {
                badge(
                    class,
                    format!(
                        "{} {label}{}",
                        self.n(amount),
                        if amount == 1.0 { "" } else { "s" }
                    ),
                );
            }
        }
        let confident = confident_count(value);
        if confident != 0.0 {
            badge(
                " ambiguous",
                format!("{} optional mapping-confident", self.n(confident)),
            );
        }
        let ambiguous = number(value, "ambiguous_variant_sites");
        if ambiguous != 0.0 {
            badge(
                " ambiguous",
                format!(
                    "{} · {}",
                    self.n(ambiguous),
                    if flag(value, "variant_confidence_eligible") {
                        "Ambiguous mapping evidence"
                    } else {
                        "Mapping confidence unassessed"
                    }
                ),
            );
        }
        for (key, class, label) in [
            ("chimera_flag", " chimera", "Possible chimera"),
            ("repeat_flag", " repeat", "Repeat circle"),
            ("repeat_partial", " unknown", "Repeat search incomplete"),
        ] {
            if flag(value, key) {
                badge(class, label.to_owned());
            }
        }
        let alignments = number(value, "repeat_alignment_count");
        if alignments != 0.0 {
            badge(
                "",
                format!(
                    "{} repeat alignments · {} families",
                    self.n(alignments),
                    self.n(number(value, "repeat_family_count"))
                ),
            );
        }
        if flag(value, "rp_flag") {
            badge(" rp", "RP circle".to_owned());
        }
        if value["circular"].is_null() {
            badge(" unknown", "Circular status unknown".to_owned());
        }
        output
    }
}

fn choose(state: &State, selected: usize) -> Result<(), JsValue> {
    state.borrow_mut().selected = Some(selected);
    el("viewer")?.set_attribute("src", &format!("contigs/{selected:08}.html"))?;
    let buttons = document()?.query_selector_all(".contig-button")?;
    for item in 0..buttons.length() {
        if let Some(button) = buttons
            .item(item)
            .and_then(|node| node.dyn_into::<Element>().ok())
        {
            let current = button
                .get_attribute("data-index")
                .and_then(|value| value.parse::<usize>().ok())
                == Some(selected);
            button.set_attribute("aria-current", if current { "true" } else { "false" })?;
        }
    }
    Ok(())
}

fn descending(left: f64, right: f64) -> Ordering {
    right.partial_cmp(&left).unwrap_or(Ordering::Equal)
}

fn render(state: &State) -> Result<(), JsValue> {
    let search = el("search")?.dyn_into::<HtmlInputElement>()?.value();
    let search: String = JsString::from(search).to_lower_case().into();
    let filter = el("signal-filter")?
        .dyn_into::<HtmlSelectElement>()?
        .value();
    let flagged = el("flagged")?.dyn_into::<HtmlInputElement>()?.checked();
    let sort = el("sort")?.dyn_into::<HtmlSelectElement>()?.value();
    let state_ref = state.borrow();
    let mut rows: Vec<&Value> = state_ref
        .all
        .iter()
        .filter(|value| {
            let name: String = JsString::from(id(value)).to_lower_case().into();
            name.contains(&search) && (!flagged || count(value) > 0) && signal(value, &filter)
        })
        .collect();
    let locales = Array::new();
    let options = Object::new();
    rows.sort_by(|left, right| {
        if sort == "name" {
            return JsString::from(id(left))
                .locale_compare(id(right), &locales, &options)
                .cmp(&0);
        }
        let order = match sort.as_str() {
            "depth" => descending(number(left, "depth"), number(right, "depth")),
            "length" => descending(number(left, "length"), number(right, "length")),
            _ => count(right)
                .cmp(&count(left))
                .then_with(|| descending(number(left, "length"), number(right, "length"))),
        };
        order.then_with(|| index(left).cmp(&index(right)))
    });
    let mut shown = format!(
        "{} of {} contigs",
        state_ref.n(rows.len() as f64),
        state_ref.n(state_ref.all.len() as f64)
    );
    if rows.len() > state_ref.limit {
        let _ = write!(
            shown,
            " · showing first {}",
            state_ref.n(state_ref.limit as f64)
        );
    }
    el("shown")?.set_text_content(Some(&shown));
    let mut buttons = String::new();
    for value in rows.iter().take(state_ref.limit) {
        let row_index = index(value);
        let circular = match value["circular"].as_bool() {
            Some(true) => "circular",
            Some(false) => "linear",
            None => "unknown",
        };
        let gc = value["gc_fraction"]
            .as_f64()
            .map(|fraction| format!("{}% GC · ", fixed_one(100.0 * fraction)))
            .unwrap_or_default();
        let _ = write!(
            buttons,
            "<button class=\"contig-button\" data-index=\"{row_index}\" aria-current=\"{}\"><strong>{}</strong><span>{} bp · {}× · {gc}{circular}</span><span class=\"badges\">{}</span></button>",
            state_ref.selected == Some(row_index),
            escape(id(value)),
            state_ref.n(number(value, "length")),
            fixed_one(number(value, "depth")),
            state_ref.badges(value),
        );
    }
    el("contig-list")?.set_inner_html(&buttons);
    let more = el("more")?;
    if rows.len() <= state_ref.limit {
        more.set_attribute("hidden", "")?;
    } else {
        more.remove_attribute("hidden")?;
    }
    let first = if state_ref.selected.is_none() {
        rows.first().map(|value| index(value))
    } else {
        None
    };
    drop(state_ref);
    if let Some(first) = first {
        choose(state, first)?;
    }
    Ok(())
}

fn report_error(error: JsValue) {
    web_sys::console::error_1(&error);
}

fn on(id: &str, event: &str, handler: impl FnMut(Event) + 'static) -> Result<(), JsValue> {
    let handler = Closure::<dyn FnMut(Event)>::new(handler);
    el(id)?.add_event_listener_with_callback(event, handler.as_ref().unchecked_ref())?;
    // These fixed controls live for the report's entire lifetime. Contig buttons
    // use one delegated listener, so pagination does not retain old callbacks.
    handler.forget();
    Ok(())
}

fn methods(meta: &Value) -> Result<(), JsValue> {
    let document = document()?;
    let methods = el("method-details")?;
    let paragraph = document.create_element("p")?;
    paragraph.set_text_content(Some(meta["coverage_policy"].as_str().unwrap_or_default()));
    methods.append_child(&paragraph)?;
    if let Some(notes) = meta["notes"].as_array() {
        for note in notes {
            let paragraph = document.create_element("p")?;
            paragraph.set_text_content(Some(note.as_str().unwrap_or_default()));
            methods.append_child(&paragraph)?;
        }
    }
    if let Some(paper) = meta["paper"]
        .as_str()
        .filter(|paper| paper.starts_with("https://"))
    {
        let anchor = document.create_element("a")?;
        anchor.set_attribute("href", paper)?;
        anchor.set_attribute("target", "_blank")?;
        anchor.set_attribute("rel", "noreferrer")?;
        anchor.set_text_content(Some("Paper"));
        methods.append_child(&anchor)?;
    }
    let config = document.create_element("pre")?;
    let formatted = serde_json::to_string_pretty(&meta["config"])
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    config.set_text_content(Some(&formatted));
    methods.append_child(&config)?;
    Ok(())
}

pub fn start() -> Result<(), JsValue> {
    let all = json("summary-data")?
        .as_array()
        .cloned()
        .ok_or_else(|| JsValue::from_str("Contig summary must be an array"))?;
    let meta = json("method-data")?;
    let state = Rc::new(RefCell::new(Index {
        all,
        selected: None,
        limit: PAGE_SIZE,
        number_format: NumberFormat::new(&Array::new(), &Object::new()).format(),
    }));
    {
        let state = state.borrow();
        let dataset = format!(
            "{} reads · {} assembled bases · {} flagged contigs",
            state.n(number(&meta, "input_reads")),
            state.n(number(&meta, "assembly_bases")),
            state.n(state.all.iter().filter(|value| count(value) > 0).count() as f64)
        );
        el("dataset")?.set_text_content(Some(&dataset));
    }
    methods(&meta)?;
    for control in ["search", "flagged", "signal-filter", "sort"] {
        let state = state.clone();
        on(
            control,
            if control == "search" {
                "input"
            } else {
                "change"
            },
            move |_| {
                let result = (|| {
                    if control == "signal-filter" {
                        let value = el(control)?.dyn_into::<HtmlSelectElement>()?.value();
                        if ["ambiguous", "raw", "observed", "self-repeat"].contains(&value.as_str())
                        {
                            el("flagged")?
                                .dyn_into::<HtmlInputElement>()?
                                .set_checked(false);
                        }
                    }
                    state.borrow_mut().limit = PAGE_SIZE;
                    render(&state)
                })();
                if let Err(error) = result {
                    report_error(error);
                }
            },
        )?;
    }
    {
        let state = state.clone();
        on("more", "click", move |_| {
            state.borrow_mut().limit += PAGE_SIZE;
            if let Err(error) = render(&state) {
                report_error(error);
            }
        })?;
    }
    {
        let state = state.clone();
        on("contig-list", "click", move |event| {
            let result = (|| {
                let Some(target) = event
                    .target()
                    .and_then(|target| target.dyn_into::<Element>().ok())
                else {
                    return Ok(());
                };
                let Some(button) = target.closest(".contig-button")? else {
                    return Ok(());
                };
                if let Some(selected) = button
                    .get_attribute("data-index")
                    .and_then(|index| index.parse().ok())
                {
                    choose(&state, selected)?;
                }
                Ok::<(), JsValue>(())
            })();
            if let Err(error) = result {
                report_error(error);
            }
        })?;
    }
    render(&state)?;
    if state.borrow().all.is_empty() {
        el("shown")?.set_text_content(Some("No contigs are available."));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn flag_count_groups_clips_and_excludes_optional_evidence() {
        let contig = json!({
            "gaps": 2, "clips": 3, "unsupported_junctions": 4,
            "variant_flags": 1, "chimera_flag": true, "repeat_flag": true,
            "rp_flag": true, "breakpoints": 7, "repeat_partial": true,
            "repeat_alignment_count": 8, "ambiguous_variant_sites": 9
        });
        assert_eq!(count(&contig), 6);
        assert_eq!(
            count(&json!({"breakpoints": 4, "repeat_alignment_count": 3})),
            0
        );
    }

    #[test]
    fn mapping_confidence_filter_requires_eligibility() {
        let mut contig = json!({"mapping_confident_flags": 5, "variant_flags": 1});
        assert!(!signal(&contig, "confident"));
        assert!(signal(&contig, "variant"));
        contig["variant_confidence_eligible"] = Value::Bool(true);
        assert!(signal(&contig, "confident"));
    }

    #[test]
    fn special_filters_retain_secondary_evidence() {
        let contig = json!({
            "unsupported_junctions": 1, "small_indels": 1,
            "repeat_partial": true, "circular": null, "repeat_alignment_count": 2
        });
        for filter in ["clip", "observed", "incomplete", "unknown", "self-repeat"] {
            assert!(signal(&contig, filter), "{filter}");
        }
        assert!(!signal(&contig, "repeat"));
        assert!(!signal(&json!({"circular": false}), "unknown"));
    }

    #[test]
    fn contig_names_are_escaped_for_the_button_markup() {
        assert_eq!(escape("a<&\"'>"), "a&lt;&amp;&quot;&#39;&gt;");
    }
}
