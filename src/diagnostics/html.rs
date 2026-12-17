//! Offline, one-contig-at-a-time diagnostic viewer.
//!
//! Rust renders the signal tracks as SVG. The small, local browser script only
//! selects contigs, changes the visible coordinate range and inspects bins; no
//! mapping, gene calling or diagnostic decisions run in the browser.

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{Value, json};
use std::{fmt::Write as _, fs, path::Path};

#[derive(Serialize)]
struct Summary {
    index: usize,
    id: String,
    length: usize,
    depth: f64,
    circular: Option<bool>,
    gaps: usize,
    clips: usize,
    repeat_flag: bool,
    repeat_partial: bool,
    rp_flag: bool,
}

pub fn write_report(out: &Path, report: &super::DiagnosticsReport) -> Result<()> {
    fs::create_dir_all(out.join("assets"))?;
    fs::create_dir_all(out.join("contigs"))?;
    fs::write(out.join("assets/report.css"), STYLE)?;
    fs::write(out.join("assets/index.js"), INDEX_SCRIPT)?;
    fs::write(out.join("assets/viewer.js"), VIEWER_SCRIPT)?;
    let mut summaries = Vec::with_capacity(report.validation.contigs.len());
    for (i, contig) in report.validation.contigs.iter().enumerate() {
        let repeats = report
            .repeats
            .get(i)
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or(Value::Null);
        let rp = report
            .rp
            .get(i)
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or(Value::Null);
        let circular = report.circular_status.get(i).copied().flatten();
        let data = json!({
            "contig": contig,
            "circular_status": circular,
            "repeats": repeats,
            "rp": rp,
        });
        summaries.push(Summary {
            index: i,
            id: contig.id.clone(),
            length: contig.length,
            depth: contig.mean_depth,
            circular,
            gaps: contig.zero_coverage_gaps.len(),
            clips: array(&data["contig"], "paper_clipping_events")
                .iter()
                .filter(|event| event["flag"].as_bool().unwrap_or(false))
                .count(),
            repeat_flag: data["repeats"]["flag"].as_bool().unwrap_or(false),
            repeat_partial: data["repeats"]["status"]
                .as_str()
                .is_some_and(|s| s.starts_with("partial:")),
            rp_flag: data["rp"]["flag"].as_bool().unwrap_or(false),
        });
        fs::write(
            out.join(format!("contigs/{i:08}.html")),
            contig_page(&data)?,
        )
        .with_context(|| format!("writing diagnostic view for {}", contig.id))?;
    }
    let notes = json!({
        "paper": report.paper,
        "notes": report.notes,
        "coverage_policy": report.validation.coverage_policy,
        "config": report.validation.config,
        "input_reads": report.validation.input_reads,
        "input_bases": report.validation.input_bases,
        "assembly_bases": report.validation.assembly_bases,
        "reference_partitions": report.validation.reference_partitions,
    });
    fs::write(
        out.join("report.html"),
        index_page(&serde_json::to_value(summaries)?, &notes)?,
    )?;
    Ok(())
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// JSON inside a script element must not contain an HTML closing-script token.
fn script_json(value: &Value) -> Result<String> {
    Ok(serde_json::to_string(value)?
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029"))
}

fn index_page(summaries: &Value, notes: &Value) -> Result<String> {
    Ok(format!(
        r##"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TurboASM assembly diagnostics</title><link rel="stylesheet" href="assets/report.css"></head>
<body class="index-page"><aside class="contig-sidebar">
<h1>Assembly diagnostics</h1><p class="muted">Choose one contig to inspect its read support and screening flags.</p>
<p id="dataset" class="small"></p><label for="search">Find a contig</label>
<input id="search" type="search" placeholder="Contig name" autocomplete="off">
<div class="filter-grid"><label><input id="flagged" type="checkbox"> Flagged only</label>
<label for="signal-filter">Signal</label><select id="signal-filter"><option value="all">All signals</option><option value="gap">Zero-coverage gap</option><option value="clip">Clipping alarm</option><option value="repeat">Repeat-rich circle</option><option value="incomplete">Repeat search incomplete</option><option value="rp">RP circle</option><option value="unknown">Circular status unknown</option></select>
<label for="sort">Sort contigs</label><select id="sort"><option value="flags">Flags, then length</option><option value="length">Length</option><option value="depth">Mean depth</option><option value="name">Name</option></select></div>
<p id="shown" class="small muted" aria-live="polite"></p><div id="contig-list" class="contig-list" aria-label="Contigs"></div>
<button id="more" hidden>Show 200 more</button>
<details class="methods"><summary>Methods and interpretation</summary>
<p>These are screening signals, not confirmed assembly errors. Absence of a flag does not establish a correct assembly.</p>
<p>Coverage plots show display bins. Zero-coverage intervals and flagged clipping sites are computed independently at their original coordinates.</p>
<p>Coordinates in this viewer are 1-based and inclusive. Machine-readable JSON uses 0-based, half-open intervals.</p>
<div id="method-details"></div><p><a href="report.json">Machine-readable report</a></p></details>
</aside><main class="selected-contig"><iframe id="viewer" title="Selected contig diagnostics"></iframe><noscript>This report needs JavaScript for contig selection. Individual views are in the contigs folder.</noscript></main>
<script id="summary-data" type="application/json">{}</script><script id="method-data" type="application/json">{}</script>
<script src="assets/index.js"></script></body></html>"##,
        script_json(summaries)?,
        script_json(notes)?
    ))
}

fn contig_page(data: &Value) -> Result<String> {
    let name = data["contig"]["id"].as_str().unwrap_or("Contig");
    let svg = signal_svg(data);
    Ok(format!(
        r##"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{} — assembly diagnostics</title><link rel="stylesheet" href="../assets/report.css"></head>
<body class="contig-page"><header><h1>{}</h1><p id="contig-metrics"></p><div id="flag-badges" class="badges"></div></header>
<div class="viewer-layout"><aside class="inspection-controls"><h2>Inspect a region</h2>
<label for="from">First base</label><input id="from" type="number" min="1" step="1">
<label for="to">Last base</label><input id="to" type="number" min="1" step="1">
<div class="button-row"><button id="apply">Show region</button><button id="reset">Full contig</button></div>
<div class="button-row"><button id="zoom-in" aria-label="Zoom in">Zoom +</button><button id="zoom-out" aria-label="Zoom out">Zoom −</button></div>
<div class="button-row"><button id="pan-left" aria-label="Move left">← Move</button><button id="pan-right" aria-label="Move right">Move →</button></div>
<h2>Track legend</h2><label><input type="checkbox" data-track="coverage" checked><span class="swatch coverage"></span>Aligned-base depth</label>
<p class="small muted">Line: bin mean. Pale band: minimum–maximum depth.</p>
<label><input type="checkbox" data-track="gaps" checked><span class="swatch gaps"></span>Zero coverage &gt;1 kb</label>
<label><input type="checkbox" data-track="clips" checked><span class="swatch clips"></span>Clipping events</label>
<p class="small muted">Pale spans: reads with clipped ends, by bin. Orange ticks: flagged exact positions.</p>
<label><input type="checkbox" data-track="repeats" checked><span class="swatch repeats"></span>Self-alignment repeats</label>
<label><input type="checkbox" data-track="rp" checked><span class="swatch rp"></span>Ribosomal-protein genes</label>
<p class="small muted">Click an evidence interval below to center it. Scroll over the plot to zoom; drag to move.</p>
<button id="save-svg">Save current SVG</button><p class="small caution">Screening flags are candidates for investigation, not proof of an assembly error.</p></aside>
<section class="plot-panel"><h2>Read support along the contig</h2><p id="view-range" class="small muted"></p>
<div class="plot-row"><div class="track-labels"><span class="depth-max"></span><span class="depth-half"></span><span class="depth-zero">0×</span><span class="gap-label">Zero depth</span><span class="clip-label">Clipping</span><span class="repeat-label">Repeats</span><span class="rp-label">RP genes</span></div>
<div id="plot-shell" class="plot-shell">{svg}<div id="tooltip" class="plot-tooltip" hidden></div></div></div>
<div id="x-axis" class="x-axis"></div><p id="hover-status" class="small hover-status" aria-live="off">Move over the plot to inspect a coordinate.</p>
<details open><summary>Evidence intervals and gene hits</summary><div id="evidence"></div></details>
<details><summary>Assessment details</summary><div id="assessment-details"></div></details>
</section></div><script id="contig-data" type="application/json">{}</script><script src="../assets/viewer.js"></script></body></html>"##,
        escape_html(name),
        escape_html(name),
        script_json(data)?
    ))
}

fn number(v: &Value, key: &str) -> f64 {
    v[key].as_f64().filter(|x| x.is_finite()).unwrap_or(0.0)
}

fn array<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map_or(&[], Vec::as_slice)
}

/// Split an origin-crossing interval into ordinary spans for plotting.
fn spans(start: f64, end: f64, length: f64, wraps: bool) -> Vec<(f64, f64)> {
    if wraps && start >= end {
        vec![(start.min(length), length), (0.0, end.min(length))]
    } else {
        vec![(start.clamp(0.0, length), end.clamp(0.0, length))]
    }
}

fn signal_svg(data: &Value) -> String {
    let c = &data["contig"];
    let length = number(c, "length").max(1.0);
    let bins = array(c, "depth_bins");
    let max_depth = bins
        .iter()
        .map(|b| number(b, "max_depth").max(number(b, "mean_depth")))
        .fold(1.0, f64::max);
    let x = |p: f64| 1000.0 * p.clamp(0.0, length) / length;
    let y = |d: f64| 205.0 - 195.0 * d.clamp(0.0, max_depth) / max_depth;
    let mut svg = format!(
        r##"<svg id="signal-plot" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coverage and diagnostic evidence tracks" viewBox="0 0 1000 370" preserveAspectRatio="none" data-max-depth="{max_depth:.6}"><rect x="0" y="0" width="1000" height="370" fill="white"/><g stroke="#dce4ec" stroke-width="1" vector-effect="non-scaling-stroke"><path d="M0 10H1000M0 107.5H1000M0 205H1000M0 245H1000M0 285H1000M0 325H1000M0 365H1000"/></g>"##
    );
    let mut envelope = String::new();
    for (i, b) in bins.iter().enumerate() {
        let command = if i == 0 { 'M' } else { 'L' };
        let _ = write!(
            envelope,
            "{command}{:.3},{:.3}L{:.3},{:.3}",
            x(number(b, "start")),
            y(number(b, "max_depth")),
            x(number(b, "end")),
            y(number(b, "max_depth"))
        );
    }
    for b in bins.iter().rev() {
        let _ = write!(
            envelope,
            "L{:.3},{:.3}L{:.3},{:.3}",
            x(number(b, "end")),
            y(number(b, "min_depth")),
            x(number(b, "start")),
            y(number(b, "min_depth"))
        );
    }
    let mut line = String::new();
    for (i, b) in bins.iter().enumerate() {
        let command = if i == 0 { 'M' } else { 'L' };
        let _ = write!(
            line,
            "{command}{:.3},{:.3}L{:.3},{:.3}",
            x(number(b, "start")),
            y(number(b, "mean_depth")),
            x(number(b, "end")),
            y(number(b, "mean_depth"))
        );
    }
    if !envelope.is_empty() {
        envelope.push('Z');
    }
    let _ = write!(
        svg,
        r##"<g data-signal="coverage"><path d="{envelope}" fill="#d6e8f5"/><path d="{line}" fill="none" stroke="#17669b" stroke-width="1.5" vector-effect="non-scaling-stroke"/></g>"##
    );
    svg.push_str(r##"<g data-signal="gaps" fill="#cf3f4e">"##);
    for gap in array(c, "zero_coverage_gaps") {
        for (start, end) in spans(
            number(gap, "start"),
            number(gap, "end"),
            length,
            gap["wraps_origin"].as_bool().unwrap_or(false),
        ) {
            if end > start {
                let _ = write!(
                    svg,
                    r##"<rect x="{:.3}" y="218" width="{:.3}" height="24"><title>Zero coverage: {:.0}–{:.0}</title></rect>"##,
                    x(start),
                    x(end) - x(start),
                    start + 1.0,
                    end
                );
            }
        }
    }
    svg.push_str(r##"</g><g data-signal="clips"><g fill="#c36a10" opacity="0.2">"##);
    for bin in bins.iter().filter(|b| number(b, "clipped_reads") > 0.0) {
        let _ = write!(
            svg,
            r##"<rect x="{:.3}" y="258" width="{:.3}" height="20"/>"##,
            x(number(bin, "start")),
            x(number(bin, "end")) - x(number(bin, "start"))
        );
    }
    svg.push_str(
        r##"</g><g stroke="#c36a10" stroke-width="2" vector-effect="non-scaling-stroke">"##,
    );
    for clip in array(c, "paper_clipping_events")
        .iter()
        .filter(|event| event["flag"].as_bool().unwrap_or(false))
    {
        let pos = number(clip, "position");
        let _ = write!(
            svg,
            r##"<path d="M{:.3} 255V280" vector-effect="non-scaling-stroke"><title>Flagged clipping at {:.0}; {:.0} clipped reads</title></path>"##,
            x(pos),
            pos + 1.0,
            number(clip, "clipped_reads")
        );
    }
    svg.push_str(r##"</g></g><g data-signal="repeats" fill="#8b5ab5">"##);
    for r in array(&data["repeats"], "intervals") {
        let start = number(r, "start");
        let end = number(r, "end");
        let _ = write!(
            svg,
            r##"<rect x="{:.3}" y="298" width="{:.3}" height="24"><title>Repeat: {:.0}–{:.0}</title></rect>"##,
            x(start),
            (x(end) - x(start)).max(0.0),
            start + 1.0,
            end
        );
    }
    svg.push_str(r##"</g><g data-signal="rp" fill="#268478">"##);
    for hit in array(&data["rp"], "hits") {
        let start = number(hit, "start");
        let end = number(hit, "end");
        let family = escape_html(hit["family"].as_str().unwrap_or("RP"));
        let _ = write!(
            svg,
            r##"<rect x="{:.3}" y="338" width="{:.3}" height="24"><title>{family}: {:.0}–{:.0}</title></rect>"##,
            x(start),
            (x(end) - x(start)).max(0.0),
            start + 1.0,
            end
        );
    }
    svg.push_str(r##"</g><path id="crosshair" d="M0 0V370" stroke="#485968" stroke-width="1" stroke-dasharray="3 3" vector-effect="non-scaling-stroke" visibility="hidden"/></svg>"##);
    svg
}

const STYLE: &str = r##"
:root{font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#23364a;background:#f5f8fb;font-size:14px;color-scheme:light}*{box-sizing:border-box}body{margin:0}h1{font-size:1.5rem;line-height:1.3;margin:0 0 12px;overflow-wrap:anywhere}h2{font-size:1.03rem;margin:0 0 12px}p{line-height:1.5;margin:8px 0 14px}button,input,select{font:inherit}button,input[type=search],input[type=number],select{border:1px solid #b7c6d4;border-radius:5px;background:white;color:#23364a;padding:8px;max-width:100%}button{cursor:pointer}button:hover{background:#eaf3fa}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #8bb9da;outline-offset:2px}input[type=search],input[type=number],select{width:100%}label{display:block;margin:9px 0 5px;line-height:1.4}input[type=checkbox]{vertical-align:middle;margin-right:7px;accent-color:#17669b}.small{font-size:.85rem}.muted{color:#5c6b7b}.caution{color:#714b1e;background:#fff7e6;padding:10px;border-radius:5px}.index-page{display:grid;grid-template-columns:300px minmax(0,1fr);height:100vh;overflow:hidden}.contig-sidebar{padding:24px 18px;overflow:auto;background:#fff;border-right:1px solid #d7e1ea}.selected-contig{min-width:0;height:100vh}.selected-contig iframe{width:100%;height:100%;border:0}.contig-list{display:flex;flex-direction:column;gap:5px}.contig-button{width:100%;text-align:left;background:#f9fbfd;padding:10px;border-color:#d8e1e9}.contig-button[aria-current=true]{background:#e5f1fa;border-color:#17669b;box-shadow:inset 3px 0 #17669b}.contig-button strong{display:block;overflow-wrap:anywhere;font-size:.92rem;margin-bottom:5px}.contig-button span{font-size:.79rem}.contig-button .badges{margin-top:5px}.badges{display:flex;gap:5px;flex-wrap:wrap}.badge{font-size:.76rem;padding:3px 7px;border-radius:4px;background:#edf2f7;color:#445367}.badge.gap{background:#fbe7e9;color:#a02d3a}.badge.clip{background:#fff0db;color:#925009}.badge.repeat{background:#f0e8f8;color:#714597}.badge.rp{background:#dff2ed;color:#186356}.badge.unknown{background:#f0f0f0;color:#626262}.methods{margin-top:22px;border-top:1px solid #d7e1ea;padding-top:14px}.methods p{font-size:.85rem}.methods a{color:#17669b}.methods pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.78rem}summary{cursor:pointer;font-weight:600;line-height:1.5}.contig-page{padding:24px}.contig-page header{margin-bottom:24px}.contig-page header p{color:#53667a}.viewer-layout{display:grid;grid-template-columns:215px minmax(0,1fr);gap:30px}.inspection-controls{padding:18px;background:#fff;border:1px solid #d7e1ea;border-radius:8px;align-self:start}.inspection-controls h2:not(:first-child){margin-top:25px}.inspection-controls .small{line-height:1.45}.button-row{display:flex;gap:6px;margin-top:8px}.button-row button{flex:1;font-size:.8rem;padding:7px 5px}.swatch{display:inline-block;width:11px;height:11px;margin-right:6px;border-radius:2px;vertical-align:baseline}.coverage{background:#17669b}.gaps{background:#cf3f4e}.clips{background:#c36a10}.repeats{background:#8b5ab5}.rp{background:#268478}.plot-panel{min-width:0;background:#fff;border:1px solid #d7e1ea;border-radius:8px;padding:20px}.plot-row{display:flex;margin-top:18px;height:370px}.track-labels{position:relative;width:74px;flex-shrink:0;color:#5b6c7e;font-size:.77rem}.track-labels span{position:absolute;right:9px}.depth-max{top:3px}.depth-half{top:100px}.depth-zero{top:198px}.gap-label{top:223px}.clip-label{top:263px}.repeat-label{top:303px}.rp-label{top:343px}.plot-shell{position:relative;min-width:0;flex:1;touch-action:none;cursor:crosshair}.plot-shell svg{display:block;width:100%;height:370px;overflow:hidden}.plot-shell.dragging{cursor:grabbing}.plot-tooltip{position:absolute;z-index:2;pointer-events:none;background:#203548;color:white;padding:7px 9px;border-radius:5px;font-size:.78rem;line-height:1.5;box-shadow:0 2px 8px #0002;white-space:pre-line;max-width:250px}.x-axis{display:flex;justify-content:space-between;margin-left:74px;font-size:.75rem;color:#5b6c7e;padding-top:7px;gap:5px}.hover-status{min-height:2.8em;color:#53667a;margin-left:74px}.plot-panel details{border-top:1px solid #e0e7ee;margin-top:18px;padding-top:14px}.evidence-group{margin:16px 0 24px;overflow:auto}.evidence-group h3{font-size:.95rem;margin:10px 0}.evidence-group table{border-collapse:collapse;width:100%;font-size:.82rem}.evidence-group th,.evidence-group td{text-align:left;border-bottom:1px solid #e5ebf0;padding:8px 9px;white-space:nowrap}.evidence-group th{color:#54677a;background:#f6f9fc}.evidence-group button{font-size:.8rem;padding:3px 6px}.assessment-line{padding:8px 0;border-bottom:1px solid #e5ebf0;line-height:1.5;overflow-wrap:anywhere}.error{color:#b0283a;padding:20px}#more{width:100%;margin-top:10px}a{color:#17669b}@media(max-width:1050px){.index-page{grid-template-columns:240px minmax(0,1fr)}.viewer-layout{grid-template-columns:1fr;gap:18px}.inspection-controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 14px}.inspection-controls h2,.inspection-controls p,.inspection-controls .button-row,.inspection-controls>button{grid-column:1/-1}.inspection-controls h2:not(:first-child){margin-top:12px}.contig-page{padding:18px}.plot-panel{padding:14px}}@media(max-width:650px){.index-page{grid-template-columns:1fr;grid-template-rows:260px minmax(0,1fr)}.contig-sidebar{border-right:0;border-bottom:1px solid #d7e1ea;padding:14px}.selected-contig{height:auto;min-height:0}.contig-sidebar>h1{font-size:1.2rem}.contig-sidebar>p,.contig-sidebar>.methods{display:none}.contig-list{max-height:100px;overflow:auto}.filter-grid{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.filter-grid label{font-size:.8rem;margin:4px 0}.filter-grid select{width:auto;font-size:.8rem}.contig-page{padding:12px}.plot-panel{padding:10px}.track-labels{width:60px}.x-axis,.hover-status{margin-left:60px}.x-axis span:nth-child(2),.x-axis span:nth-child(4){display:none}}@media print{.index-page{display:block;height:auto;overflow:visible}.contig-sidebar{display:none}.selected-contig{height:100vh}.inspection-controls{display:none}.viewer-layout{display:block}.contig-page{padding:0}.plot-panel{border:0}button{display:none}}
"##;

const INDEX_SCRIPT: &str = r##"
(()=>{'use strict';
const all=JSON.parse(document.getElementById('summary-data').textContent), meta=JSON.parse(document.getElementById('method-data').textContent);
const el=id=>document.getElementById(id), n=x=>Number(x||0).toLocaleString(), esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let selected=-1, limit=200;
const count=c=>Number(c.gaps>0)+Number(c.clips>0)+Number(c.repeat_flag)+Number(c.rp_flag);
function badges(c){let b='';if(c.gaps)b+='<span class="badge gap">'+n(c.gaps)+' gap'+(c.gaps===1?'':'s')+'</span>';if(c.clips)b+='<span class="badge clip">'+n(c.clips)+' clip'+(c.clips===1?'':'s')+'</span>';if(c.repeat_flag)b+='<span class="badge repeat">Repeat circle</span>';if(c.repeat_partial)b+='<span class="badge unknown">Repeat search incomplete</span>';if(c.rp_flag)b+='<span class="badge rp">RP circle</span>';if(c.circular===null)b+='<span class="badge unknown">Circular status unknown</span>';return b;}
function choose(c){selected=c.index;el('viewer').src='contigs/'+String(c.index).padStart(8,'0')+'.html';document.querySelectorAll('.contig-button').forEach(b=>b.setAttribute('aria-current',String(Number(b.dataset.index)===selected)));}
function render(){let q=el('search').value.toLowerCase(), f=el('signal-filter').value;let rows=all.filter(c=>c.id.toLowerCase().includes(q)&&(!el('flagged').checked||count(c)>0)&&(f==='all'||f==='gap'&&c.gaps>0||f==='clip'&&c.clips>0||f==='repeat'&&c.repeat_flag||f==='incomplete'&&c.repeat_partial||f==='rp'&&c.rp_flag||f==='unknown'&&c.circular===null));const s=el('sort').value;rows.sort((a,b)=>s==='name'?a.id.localeCompare(b.id):s==='depth'?b.depth-a.depth||a.index-b.index:s==='length'?b.length-a.length||a.index-b.index:count(b)-count(a)||b.length-a.length||a.index-b.index);el('shown').textContent=n(rows.length)+' of '+n(all.length)+' contigs'+(rows.length>limit?' · showing first '+n(limit):'');el('contig-list').innerHTML=rows.slice(0,limit).map(c=>'<button class="contig-button" data-index="'+c.index+'" aria-current="'+(c.index===selected)+'"><strong>'+esc(c.id)+'</strong><span>'+n(c.length)+' bp · '+c.depth.toFixed(1)+'× · '+(c.circular===null?'unknown':c.circular?'circular':'linear')+'</span><span class="badges">'+badges(c)+'</span></button>').join('');el('more').hidden=rows.length<=limit;el('contig-list').querySelectorAll('button').forEach(b=>b.onclick=()=>choose(all[Number(b.dataset.index)]));if(selected<0&&rows.length)choose(rows[0]);}
el('dataset').textContent=n(meta.input_reads)+' reads · '+n(meta.assembly_bases)+' assembled bases · '+n(all.filter(c=>count(c)>0).length)+' flagged contigs';
const methods=el('method-details');const policy=document.createElement('p');policy.textContent=meta.coverage_policy||'';methods.appendChild(policy);for(const note of meta.notes||[]){const p=document.createElement('p');p.textContent=note;methods.appendChild(p);}if(typeof meta.paper==='string'&&/^https:\/\//.test(meta.paper)){const a=document.createElement('a');a.href=meta.paper;a.textContent='Paper';a.target='_blank';a.rel='noreferrer';methods.appendChild(a);}const conf=document.createElement('pre');conf.textContent=JSON.stringify(meta.config,null,2);methods.appendChild(conf);
for(const id of ['search','flagged','signal-filter','sort'])el(id).addEventListener(id==='search'?'input':'change',()=>{limit=200;render();});el('more').onclick=()=>{limit+=200;render();};render();if(!all.length)el('shown').textContent='No contigs are available.';
})();
"##;

const VIEWER_SCRIPT: &str = r##"
(()=>{'use strict';
const data=JSON.parse(document.getElementById('contig-data').textContent), c=data.contig, rp=data.rp||{}, repeats=data.repeats||{};
const el=id=>document.getElementById(id), n=x=>Number(x||0).toLocaleString(), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const len=Math.max(1,Number(c.length)||1), svg=el('signal-plot'), shell=el('plot-shell'), bins=c.depth_bins||[], gaps=c.zero_coverage_gaps||[], clips=(c.paper_clipping_events||[]).filter(x=>x.flag), conservative=c.clipping_alarms||[], hits=rp.hits||[], intervals=repeats.intervals||[];
let first=0,last=len,drag=null;
el('contig-metrics').textContent=n(c.length)+' bp · mean depth '+Number(c.mean_depth||0).toFixed(2)+'× · '+(data.circular_status===null?'circular status unknown':data.circular_status?'circular':'linear');
let badges='';if(gaps.length)badges+='<span class="badge gap">'+n(gaps.length)+' zero-coverage gap'+(gaps.length===1?'':'s')+'</span>';if(clips.length)badges+='<span class="badge clip">'+n(clips.length)+' flagged clipping site'+(clips.length===1?'':'s')+'</span>';if(repeats.flag)badges+='<span class="badge repeat">Repeat-rich circle</span>';if(String(repeats.status||'').startsWith('partial:'))badges+='<span class="badge unknown">Repeat search incomplete</span>';if(rp.flag)badges+='<span class="badge rp">RP circle · '+n(rp.family_count)+' families</span>';if(data.circular_status===null)badges+='<span class="badge unknown">Circular flags not assessed · topology unknown</span>';if(!badges)badges='<span class="badge">No screening flag</span>';el('flag-badges').innerHTML=badges;
const max=Number(svg.dataset.maxDepth||1);document.querySelector('.depth-max').textContent=n(max)+'×';document.querySelector('.depth-half').textContent=n(max/2)+'×';
function view(a,b){let width=Math.min(len,Math.max(1,b-a));a=Math.max(0,Math.min(len-width,a));first=a;last=a+width;svg.setAttribute('viewBox',(1000*first/len)+' 0 '+(1000*width/len)+' 370');el('from').value=Math.floor(first)+1;el('to').value=Math.min(len,Math.ceil(last));el('view-range').textContent='Bases '+n(Math.floor(first)+1)+'–'+n(Math.ceil(last))+' · '+n(Math.ceil(width))+' bp shown';el('x-axis').innerHTML=Array.from({length:5},(_,i)=>'<span>'+n(Math.min(len,Math.floor(first+(width-1)*i/4)+1))+'</span>').join('');}
function focus(a,b){let width=Math.max(100,b-a);view((a+b)/2-width*.7,(a+b)/2+width*.7);shell.scrollIntoView({block:'nearest',behavior:'smooth'});}
function zoom(factor,center=(first+last)/2){const width=last-first, left=(center-first)/width,newWidth=width*factor;view(center-newWidth*left,center+newWidth*(1-left));}
el('apply').onclick=()=>{const a=Number(el('from').value),b=Number(el('to').value);if(Number.isFinite(a)&&Number.isFinite(b)&&a>=1&&b>=a)view(a-1,b);};el('reset').onclick=()=>view(0,len);el('zoom-in').onclick=()=>zoom(.5);el('zoom-out').onclick=()=>zoom(2);el('pan-left').onclick=()=>view(first-(last-first)*.4,last-(last-first)*.4);el('pan-right').onclick=()=>view(first+(last-first)*.4,last+(last-first)*.4);
for(const control of document.querySelectorAll('[data-track]'))control.onchange=()=>{const g=svg.querySelector('[data-signal="'+control.dataset.track+'"]');if(g)g.style.display=control.checked?'':'none';};
function findBin(pos){let lo=0,hi=bins.length;while(lo<hi){let m=(lo+hi)>>1;if(bins[m].end<=pos)lo=m+1;else hi=m;}const b=bins[lo];return b&&b.start<=pos&&pos<b.end?b:null;}
function coordinate(e){const r=shell.getBoundingClientRect();return Math.max(first,Math.min(last,first+(e.clientX-r.left)/r.width*(last-first)));}
shell.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?1.25:.8,coordinate(e));},{passive:false});
shell.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={x:e.clientX,a:first,b:last};shell.setPointerCapture(e.pointerId);shell.classList.add('dragging');});
shell.addEventListener('pointerup',()=>{drag=null;shell.classList.remove('dragging');});shell.addEventListener('pointercancel',()=>{drag=null;shell.classList.remove('dragging');});
shell.addEventListener('pointermove',e=>{if(drag){const d=(e.clientX-drag.x)/shell.getBoundingClientRect().width*(drag.b-drag.a);view(drag.a-d,drag.b-d);return;}const pos=Math.min(len-1,Math.floor(coordinate(e))),b=findBin(pos),cross=el('crosshair');cross.setAttribute('d','M'+(1000*pos/len)+' 0V370');cross.setAttribute('visibility','visible');let text='Base '+n(pos+1);if(b)text+='\nDisplay bin '+n(b.start+1)+'–'+n(b.end)+'\nMean '+Number(b.mean_depth||0).toFixed(2)+'×; min–max '+n(b.min_depth)+'–'+n(b.max_depth)+'×';if(b&&b.clipped_reads)text+='\n'+n(b.clipped_reads)+' reads with clipped ends in bin';el('hover-status').textContent=text.replace(/\n/g,' · ');const tip=el('tooltip');tip.textContent=text;tip.hidden=false;const r=shell.getBoundingClientRect();tip.style.left=Math.max(0,Math.min(r.width-250,e.clientX-r.left+12))+'px';tip.style.top=Math.max(0,Math.min(260,e.clientY-r.top+12))+'px';});
shell.addEventListener('pointerleave',()=>{if(!drag){el('tooltip').hidden=true;el('crosshair').setAttribute('visibility','hidden');}});
function regionButton(a,b,wrap){const label=n(a+1)+'–'+n(b)+(wrap?' (across origin)':'');return '<button data-a="'+Number(a)+'" data-b="'+Number(b)+'" data-wrap="'+Boolean(wrap)+'">'+label+'</button>';}
function table(title,heads,rows){return '<section class="evidence-group"><h3>'+esc(title)+'</h3>'+(rows.length?'<table><thead><tr>'+heads.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.slice(0,500).map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'+(rows.length>500?'<p class="small">First 500 entries shown. Full evidence is in report.json.</p>':''):'<p class="small muted">No entries.</p>')+'</section>';}
let evidence=table('Zero-coverage intervals >1 kb',['Region','Length','Context'],gaps.map(g=>[regionButton(g.start,g.end,g.wraps_origin),n(g.length)+' bp',g.wraps_origin?'Origin crossing':g.terminal?'Terminal':'Internal']));
evidence+=table('Flagged exact clipping sites',['Position','Clipped reads / depth','Clipping fraction'],clips.map(x=>[regionButton(x.position,x.position+1,false),n(x.clipped_reads)+' / '+n(x.depth),(Number(x.clipping_fraction||0)*100).toFixed(1)+'%']));
evidence+=table('Conservative clipping alarms',['Position','Clipped / nearby reads','Spanning reads','Fraction','Ambiguous clipped reads'],conservative.map(x=>[regionButton(x.position,x.position+1,false),n(x.clipped_reads)+' / '+n(x.nearby_reads),n(x.spanning_reads),(Number(x.clipping_fraction||0)*100).toFixed(1)+'%',n(x.ambiguous_clipped_reads)+(x.uncertain?' · uncertain':'')]));
evidence+=table('Repeat-covered spans',['Region','Length'],intervals.map(x=>[regionButton(x.start,x.end,false),n(x.end-x.start)+' bp']));
evidence+=table('Ribosomal-protein hits',['Family','Gene region','Strand','Score'],hits.map(x=>[esc(x.family),regionButton(x.start,x.end,false),esc(x.strand),Number(x.score||0).toFixed(2)]));
el('evidence').innerHTML=evidence;el('evidence').querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>{if(b.dataset.wrap==='true')view(0,len);else focus(Number(b.dataset.a),Number(b.dataset.b));});
let details=[['Repeat assessment',repeats.status||'Not assessed'],['Repeat-covered fraction',(Number(repeats.repeat_fraction||0)*100).toFixed(2)+'% ('+n(repeats.repeat_bases)+' bp)'],['RP assessment',rp.status||'Not assessed'],['Distinct RP families',n(rp.family_count)],['Circular status',data.circular_status===null?'Unknown; circular flags cannot be established':data.circular_status?'Circular':'Linear'],['Display resolution',bins.length?n(bins.length)+' bins. Zoom does not reconstruct within-bin depth.':'No display bins available.'],['Clipping display','Pale orange spans indicate bins with clipped reads, counted once per source read; orange ticks identify flagged exact sites. Unflagged exact endpoints are not retained in the report.'],['Coordinates','Viewer: 1-based inclusive; JSON: 0-based half-open.'],['Interpretation','Candidate signals. This report does not establish assembly correctness or assess strain phasing.']];el('assessment-details').innerHTML=details.map(([k,v])=>'<div class="assessment-line"><strong>'+esc(k)+': </strong>'+esc(v)+'</div>').join('');
el('save-svg').onclick=()=>{const copy=svg.cloneNode(true);const cross=copy.querySelector('#crosshair');if(cross)cross.remove();const blob=new Blob([new XMLSerializer().serializeToString(copy)],{type:'image/svg+xml'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='contig-region.svg';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};view(0,len);
})();
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_embedded_json_cannot_close_html_elements() {
        let name = "bad</script><img src=x onerror=alert(1)>&\"'";
        let data = json!({"contig":{"id":name,"length":10},"rp":{"hits":[{"family":name,"start":0,"end":2}]}});
        let page = contig_page(&data).unwrap();
        assert!(!page.contains("<img src=x"));
        assert!(!script_json(&data).unwrap().contains("</script>"));
        assert!(page.contains("&lt;/script&gt;"));
        let escaped = script_json(&json!("x\u{2028}\u{2029}&<>")).unwrap();
        assert!(escaped.contains("\\u2028\\u2029\\u0026\\u003c\\u003e"));
    }

    #[test]
    fn index_loads_only_selected_numeric_page_and_no_remote_assets() {
        let page = index_page(&json!([]), &json!({})).unwrap();
        assert_eq!(page.matches("<iframe").count(), 1);
        assert!(!page.contains("src=\"contigs/"));
        assert!(!page.contains("https://"));
        assert!(!INDEX_SCRIPT.contains("fetch("));
        assert!(INDEX_SCRIPT.contains("padStart(8,'0')"));
        assert!(INDEX_SCRIPT.contains("slice(0,limit)"));
    }

    #[test]
    fn circular_gap_is_split_without_filling_supported_middle() {
        assert_eq!(
            spans(900.0, 100.0, 1000.0, true),
            vec![(900.0, 1000.0), (0.0, 100.0)]
        );
        let svg = signal_svg(
            &json!({"contig":{"length":1000,"zero_coverage_gaps":[{"start":900,"end":100,"wraps_origin":true}]}}),
        );
        assert!(svg.contains("x=\"900.000\" y=\"218\" width=\"100.000\""));
        assert!(svg.contains("x=\"0.000\" y=\"218\" width=\"100.000\""));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn empty_zero_depth_and_single_base_views_have_finite_coordinates() {
        for length in [0, 1, 100] {
            let svg = signal_svg(
                &json!({"contig":{"length":length,"depth_bins":[{"start":0,"end":length,"mean_depth":0,"min_depth":0,"max_depth":0}]}}),
            );
            assert!(!svg.contains("NaN"));
            assert!(!svg.contains("inf"));
            assert!(svg.contains("data-max-depth=\"1.000000\""));
        }
    }

    #[test]
    fn clipping_track_distinguishes_bin_support_from_exact_flags() {
        let svg = signal_svg(&json!({"contig":{
            "length":1000,
            "depth_bins":[{"start":0,"end":100,"clipped_reads":2}],
            "paper_clipping_events":[
                {"position":250,"clipped_reads":11,"flag":true},
                {"position":750,"clipped_reads":2,"flag":false}
            ],
            "clipping_alarms":[{"position":900,"clipped_reads":50}]
        }}));
        assert!(svg.contains("opacity=\"0.2\""));
        assert!(svg.contains("M250.000 255V280"));
        assert!(!svg.contains("M750.000 255V280"));
        assert!(!svg.contains("M900.000 255V280"));
    }
}
