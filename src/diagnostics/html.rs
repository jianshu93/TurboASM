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
    gc_fraction: Option<f64>,
    circular: Option<bool>,
    gaps: usize,
    clips: usize,
    unsupported_junctions: usize,
    snvs: usize,
    small_indels: usize,
    variant_flags: usize,
    raw_variant_flags: usize,
    mapping_confident_flags: usize,
    ambiguous_variant_sites: usize,
    variant_confidence_eligible: bool,
    chimera_flag: bool,
    breakpoints: usize,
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
        let structure = report
            .structure
            .get(i)
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or(Value::Null);
        let variants = report
            .variants
            .get(i)
            .map(serde_json::to_value)
            .transpose()?
            .unwrap_or(Value::Null);
        let data = json!({
            "contig": contig,
            "circular_status": circular,
            "repeats": repeats,
            "rp": rp,
            "structure": structure,
            "variants": variants,
            "gene_count": report.gene_counts.get(i).copied().unwrap_or(0),
        });
        summaries.push(Summary {
            index: i,
            id: contig.id.clone(),
            length: contig.length,
            depth: contig.mean_depth,
            gc_fraction: data["structure"]["gc_fraction"].as_f64(),
            circular,
            gaps: contig.zero_coverage_gaps.len(),
            clips: array(&data["contig"], "paper_clipping_events")
                .iter()
                .filter(|event| event["flag"].as_bool().unwrap_or(false))
                .count(),
            unsupported_junctions: contig.clipping_alarms.len(),
            snvs: number(&data["variants"], "snv_sites") as usize,
            small_indels: number(&data["variants"], "indel_sites") as usize,
            variant_flags: variant_flag_count(&data["variants"]),
            raw_variant_flags: raw_variant_flag_count(&data["variants"]),
            mapping_confident_flags: mapping_confident_flag_count(&data["variants"]),
            ambiguous_variant_sites: number(&data["variants"], "ambiguous_evidence_sites") as usize,
            variant_confidence_eligible: data["variants"]["mapping_confidence_eligible"]
                .as_bool()
                .unwrap_or(false),
            chimera_flag: data["structure"]["chimera"]["flag"]
                .as_bool()
                .unwrap_or(false),
            breakpoints: array(&data["structure"]["chimera"], "candidates").len(),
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
<label for="signal-filter">Signal</label><select id="signal-filter"><option value="all">All signals</option><option value="gap">Zero-coverage gap</option><option value="clip">Clipping / unsupported junction</option><option value="variant">All mappings: minority / unsupported variants</option><option value="confident">Optional mapping-confident disagreements</option><option value="ambiguous">Ambiguous mapping evidence</option><option value="observed">Any observed small variant</option><option value="chimera">Possible chimera</option><option value="breakpoint">Structural breakpoint evidence</option><option value="repeat">Repeat-rich circle</option><option value="incomplete">Repeat search incomplete</option><option value="rp">RP circle</option><option value="unknown">Circular status unknown</option></select>
<label for="sort">Sort contigs</label><select id="sort"><option value="flags">Flags, then length</option><option value="length">Length</option><option value="depth">Mean depth</option><option value="name">Name</option></select></div>
<p id="shown" class="small muted" aria-live="polite"></p><div id="contig-list" class="contig-list" aria-label="Contigs"></div>
<button id="more" hidden>Show 200 more</button>
<details class="methods"><summary>Methods and interpretation</summary>
<p>These are screening signals, not confirmed assembly errors. Absence of a flag does not establish a correct assembly.</p>
<p>Coverage and GC content share the same contig coordinates. Their axes are independent: depth in reads and GC in percent of canonical A/C/G/T bases. Exact zero-coverage intervals and clipping sites are computed before display binning. Coverage uses distinct source-read unions; variant evidence counts retained alignment records. Multiple mappings from a source read can raise variant depth above coverage depth.</p><p>Default variant evidence uses <strong>All retained mappings</strong>: primary, supplementary and secondary alignment records, including low-MAPQ records, contribute reference and alternate alleles without a base-quality filter. Reference minority means below 50% support; unsupported means zero support at callable depth. An optional mapping-confidence view uses unique, unconflicted nonsecondary MAPQ ≥10 source-read votes; it does not replace the all-mapping counts. Partitioning disables only the optional confidence tier. This Rust mapper and circular-index copy handling are adaptations, not a bit-identical reproduction of the paper’s anvi’o workflow. Chimera candidates combine junction support with composition and depth; taxonomy is not inferred from GC.</p>
<p><a href="small_variants.tsv">Complete small-variant evidence</a> · <a href="genes.tsv">Predicted genes</a></p>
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
<h2>Track legend</h2><label><input type="checkbox" data-track="coverage" checked><span class="swatch coverage"></span>Aligned-base unique-read depth</label>
<p class="small muted">Line: bin mean of distinct source-read depth. Pale band: minimum–maximum depth. Variant tables count alignment observations, so their depth can differ.</p>
<label><input type="checkbox" data-track="gc" checked><span class="swatch gc"></span>GC content (0–100%)</label>
<p class="small muted">G+C / A+C+G+T in display windows; ambiguous bases excluded. Breaks indicate no canonical bases.</p>
<label><input type="checkbox" data-track="gaps" checked><span class="swatch gaps"></span>Zero coverage &gt;1 kb</label>
<label><input type="checkbox" data-track="clips" checked><span class="swatch clips"></span>Clipping events</label>
<p class="small muted">Pale spans: reads with clipped ends, by bin. Orange ticks: flagged exact positions. Dashed ticks: conservative unsupported junctions.</p>
<label><input type="checkbox" data-track="chimera" checked><span class="swatch chimera"></span>Structural breakpoints</label>
<p class="small muted">Gray: read-support evidence. Red: possible chimera with a GC or depth shift. These are screening candidates.</p>
<label><input type="checkbox" data-track="snvs" checked><span class="swatch snvs"></span>SNV sites per display bin</label>
<label><input type="checkbox" data-track="indels" checked><span class="swatch indels"></span>Small-indel alleles per bin</label>
<p class="small muted">Gray bars: all observed alternatives. Colored bars: all-retained-mapping reference-minority or unsupported sites, including secondary and low-MAPQ records. Separate SNV and indel scales. Optional confidence filters affect the table; tracks retain the all-mapping counts.</p>
<label for="variant-filter">Variant table</label><select id="variant-filter"><option value="flagged" selected>All retained mappings: minority / unsupported</option><option value="all">All retained mapping examples</option><option value="confident">Optional mapping-confident disagreements</option><option value="ambiguous">Ambiguous mapping annotation</option><option value="unsupported">All mappings: reference unsupported</option><option value="minority">All mappings: reference minority</option><option value="low_depth">All mappings: below callable depth</option><option value="unassessed">Unassessed / conflicting evidence</option></select>
<p class="small"><a href="../small_variants.tsv">Complete variant evidence (TSV)</a> · <a href="../genes.tsv">Predicted genes (TSV)</a></p>
<label><input type="checkbox" data-track="repeats" checked><span class="swatch repeats"></span>Self-alignment repeats</label>
<label><input type="checkbox" data-track="rp" checked><span class="swatch rp"></span>Ribosomal-protein genes</label>
<p class="small muted">Click an evidence interval below to center it. Scroll over the plot to zoom; drag to move.</p>
<button id="save-svg">Save current SVG</button><p class="small caution">Screening flags are candidates for investigation, not proof of an assembly error.</p></aside>
<section class="plot-panel"><h2>Read support along the contig</h2><p id="view-range" class="small muted"></p>
<div class="plot-row"><div class="track-labels"><span class="depth-max"></span><span class="depth-half"></span><span class="depth-zero">0×</span><span class="gc-max">100% GC</span><span class="gc-half">50%</span><span class="gc-zero">0%</span><span class="gap-label">Zero depth</span><span class="clip-label">Clipping</span><span class="chimera-label">Breakpoints</span><span class="snv-label">SNV sites</span><span class="indel-label">Indel alleles</span><span class="repeat-label">Repeats</span><span class="rp-label">RP genes</span></div>
<div id="plot-shell" class="plot-shell">{svg}<div id="tooltip" class="plot-tooltip" hidden></div></div></div>
<div id="x-axis" class="x-axis"></div><p id="hover-status" class="small hover-status" aria-live="off">Move over the plot to inspect a coordinate.</p>
<p id="variant-confidence-status" class="small evidence-note"></p>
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

fn raw_variant_flag_count(v: &Value) -> usize {
    [
        "minority_snvs",
        "unsupported_snvs",
        "minority_indels",
        "unsupported_indels",
    ]
    .iter()
    .map(|k| number(v, k) as usize)
    .sum()
}

/// Default flags use all retained mappings, including secondary alignments.
fn variant_flag_count(v: &Value) -> usize {
    raw_variant_flag_count(v)
}

/// This optional source-read confidence tier never replaces counts.
fn mapping_confident_flag_count(v: &Value) -> usize {
    if v["mapping_confidence_eligible"].as_bool() != Some(true) {
        return 0;
    }
    [
        "mapping_confident_minority_snvs",
        "mapping_confident_unsupported_snvs",
        "mapping_confident_minority_indels",
        "mapping_confident_unsupported_indels",
    ]
    .iter()
    .map(|k| number(v, k) as usize)
    .sum()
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
    let y = |d: f64| 165.0 - 155.0 * d.clamp(0.0, max_depth) / max_depth;
    let mut svg = format!(
        r##"<svg id="signal-plot" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Aligned coverage, GC content and diagnostic evidence tracks" viewBox="0 0 1000 600" preserveAspectRatio="none" data-plot-height="600" data-max-depth="{max_depth:.6}"><rect x="0" y="0" width="1000" height="600" fill="white"/><g stroke="#dce4ec" stroke-width="1" vector-effect="non-scaling-stroke"><path d="M0 10H1000M0 87.5H1000M0 165H1000M0 190H1000M0 240H1000M0 290H1000M0 335H1000M0 375H1000M0 415H1000M0 455H1000M0 495H1000M0 535H1000M0 575H1000"/></g>"##
    );
    let mut envelope = String::new();
    let mut line = String::new();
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
        let _ = write!(
            line,
            "{command}{:.3},{:.3}L{:.3},{:.3}",
            x(number(b, "start")),
            y(number(b, "mean_depth")),
            x(number(b, "end")),
            y(number(b, "mean_depth"))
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
    if !envelope.is_empty() {
        envelope.push('Z');
    }
    let _ = write!(
        svg,
        r##"<g data-signal="coverage"><path d="{envelope}" fill="#d6e8f5"/><path d="{line}" fill="none" stroke="#17669b" stroke-width="1.5" vector-effect="non-scaling-stroke"/></g>"##
    );

    // The GC axis is always 0–100%, independent of coverage and selected region.
    // Start a new path after an all-ambiguous bin, rather than implying zero GC.
    let mut gc_path = String::new();
    let mut connected = false;
    for b in array(&data["structure"], "gc_bins") {
        if let Some(gc) = b["gc_fraction"].as_f64().filter(|v| v.is_finite()) {
            let command = if connected { 'L' } else { 'M' };
            let yy = 290.0 - 100.0 * gc.clamp(0.0, 1.0);
            let _ = write!(
                gc_path,
                "{command}{:.3},{yy:.3}L{:.3},{yy:.3}",
                x(number(b, "start")),
                x(number(b, "end"))
            );
            connected = true;
        } else {
            connected = false;
        }
    }
    let _ = write!(
        svg,
        r##"<g data-signal="gc"><path d="{gc_path}" fill="none" stroke="#397d47" stroke-width="1.7" vector-effect="non-scaling-stroke"/></g>"##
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
                    r##"<rect x="{:.3}" y="308" width="{:.3}" height="24"><title>Zero coverage: {:.0}–{:.0}</title></rect>"##,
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
            r##"<rect x="{:.3}" y="348" width="{:.3}" height="24"/>"##,
            x(number(bin, "start")),
            x(number(bin, "end")) - x(number(bin, "start"))
        );
    }
    svg.push_str(r##"</g><g stroke="#c36a10" stroke-width="2">"##);
    for clip in array(c, "paper_clipping_events")
        .iter()
        .filter(|e| e["flag"].as_bool().unwrap_or(false))
    {
        let pos = number(clip, "position");
        let _ = write!(
            svg,
            r##"<path d="M{:.3} 345V370" vector-effect="non-scaling-stroke"><title>Flagged exact clipping at {:.0}; {:.0} clipped reads</title></path>"##,
            x(pos),
            pos + 1.0,
            number(clip, "clipped_reads")
        );
    }
    svg.push_str(r##"</g><g stroke="#925009" stroke-width="2" stroke-dasharray="3 2">"##);
    for clip in array(c, "clipping_alarms") {
        let pos = number(clip, "position");
        let _ = write!(
            svg,
            r##"<path d="M{:.3} 345V370" vector-effect="non-scaling-stroke"><title>Conservative unsupported junction at {:.0}; {:.0} clipped, {:.0} spanning reads</title></path>"##,
            x(pos),
            pos + 1.0,
            number(clip, "clipped_reads"),
            number(clip, "spanning_reads")
        );
    }
    svg.push_str(r##"</g></g><g data-signal="chimera">"##);
    for candidate in array(&data["structure"]["chimera"], "candidates") {
        let possible = candidate["possible_chimera"].as_bool().unwrap_or(false);
        let color = if possible { "#ad3449" } else { "#778391" };
        let pos = number(candidate, "position");
        let label = if possible {
            "Possible chimera"
        } else {
            "Structural breakpoint evidence"
        };
        let _ = write!(
            svg,
            r##"<path d="M{:.3} 385V412" stroke="{color}" stroke-width="2.5" vector-effect="non-scaling-stroke"><title>{label} at {:.0}</title></path>"##,
            x(pos),
            pos + 1.0
        );
        for (start, end) in spans(
            number(candidate, "start"),
            number(candidate, "end"),
            length,
            candidate["wraps_origin"].as_bool().unwrap_or(false),
        ) {
            if end > start + 1.0 {
                let _ = write!(
                    svg,
                    r##"<rect x="{:.3}" y="388" width="{:.3}" height="24" fill="{color}" opacity="0.3"/>"##,
                    x(start),
                    x(end) - x(start)
                );
            }
        }
    }
    svg.push_str("</g>");
    for (track, observed, minority, unsupported, baseline, color) in [
        (
            "snvs",
            "snv_sites",
            "minority_snvs",
            "unsupported_snvs",
            452.0,
            "#a13d52",
        ),
        (
            "indels",
            "indel_sites",
            "minority_indels",
            "unsupported_indels",
            492.0,
            "#704fa2",
        ),
    ] {
        let vbins = array(&data["variants"], "bins");
        let max_count = vbins
            .iter()
            .map(|b| number(b, observed))
            .fold(1.0, f64::max);
        let _ = write!(
            svg,
            r##"<g data-signal="{track}" data-max-count="{max_count:.0}">"##
        );
        for b in vbins {
            let count = number(b, observed);
            let flags = number(b, minority) + number(b, unsupported);
            let height = 27.0 * count / max_count;
            let flagged_height = 27.0 * flags / max_count;
            let xx = x(number(b, "start"));
            let width = (x(number(b, "end")) - xx).max(0.0);
            if count > 0.0 {
                let _ = write!(
                    svg,
                    r##"<rect x="{xx:.3}" y="{:.3}" width="{width:.3}" height="{height:.3}" fill="#b6c0cb" opacity="0.5"><title>{count:.0} observed alternatives; {flags:.0} all-mapping minority or unsupported sites</title></rect>"##,
                    baseline - height
                );
            }
            if flags > 0.0 {
                let _ = write!(
                    svg,
                    r##"<rect x="{xx:.3}" y="{:.3}" width="{width:.3}" height="{flagged_height:.3}" fill="{color}"/>"##,
                    baseline - flagged_height
                );
            }
        }
        svg.push_str("</g>");
    }
    svg.push_str(r##"<g data-signal="repeats" fill="#8b5ab5">"##);
    for r in array(&data["repeats"], "intervals") {
        let start = number(r, "start");
        let end = number(r, "end");
        let _ = write!(
            svg,
            r##"<rect x="{:.3}" y="508" width="{:.3}" height="24"><title>Repeat: {:.0}–{:.0}</title></rect>"##,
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
            r##"<rect x="{:.3}" y="548" width="{:.3}" height="24"><title>{family}: {:.0}–{:.0}</title></rect>"##,
            x(start),
            (x(end) - x(start)).max(0.0),
            start + 1.0,
            end
        );
    }
    svg.push_str(r##"</g><path id="crosshair" d="M0 0V600" stroke="#485968" stroke-width="1" stroke-dasharray="3 3" vector-effect="non-scaling-stroke" visibility="hidden"/></svg>"##);
    svg
}

const STYLE: &str = r##"
:root{font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#23364a;background:#f5f8fb;font-size:14px;color-scheme:light}*{box-sizing:border-box}body{margin:0}h1{font-size:1.5rem;line-height:1.3;margin:0 0 12px;overflow-wrap:anywhere}h2{font-size:1.03rem;margin:0 0 12px}p{line-height:1.5;margin:8px 0 14px}button,input,select{font:inherit}button,input[type=search],input[type=number],select{border:1px solid #b7c6d4;border-radius:5px;background:white;color:#23364a;padding:8px;max-width:100%}button{cursor:pointer}button:hover{background:#eaf3fa}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #8bb9da;outline-offset:2px}input[type=search],input[type=number],select{width:100%}label{display:block;margin:9px 0 5px;line-height:1.4}input[type=checkbox]{vertical-align:middle;margin-right:7px;accent-color:#17669b}.small{font-size:.85rem}.muted{color:#5c6b7b}.caution{color:#714b1e;background:#fff7e6;padding:10px;border-radius:5px}.index-page{display:grid;grid-template-columns:300px minmax(0,1fr);height:100vh;overflow:hidden}.contig-sidebar{padding:24px 18px;overflow:auto;background:#fff;border-right:1px solid #d7e1ea}.selected-contig{min-width:0;height:100vh}.selected-contig iframe{width:100%;height:100%;border:0}.contig-list{display:flex;flex-direction:column;gap:5px}.contig-button{width:100%;text-align:left;background:#f9fbfd;padding:10px;border-color:#d8e1e9}.contig-button[aria-current=true]{background:#e5f1fa;border-color:#17669b;box-shadow:inset 3px 0 #17669b}.contig-button strong{display:block;overflow-wrap:anywhere;font-size:.92rem;margin-bottom:5px}.contig-button span{font-size:.79rem}.contig-button .badges{margin-top:5px}.badges{display:flex;gap:5px;flex-wrap:wrap}.badge{font-size:.76rem;padding:3px 7px;border-radius:4px;background:#edf2f7;color:#445367}.badge.gap{background:#fbe7e9;color:#a02d3a}.badge.clip{background:#fff0db;color:#925009}.badge.repeat{background:#f0e8f8;color:#714597}.badge.ambiguous{background:#e7edf4;color:#475b70}.evidence-note{background:#eef3f7;padding:10px;border-radius:5px;color:#475b70}.badge.variant{background:#f7e7ef;color:#9a3854}.badge.chimera{background:#f9e4e9;color:#a12d46}.badge.rp{background:#dff2ed;color:#186356}.badge.unknown{background:#f0f0f0;color:#626262}.methods{margin-top:22px;border-top:1px solid #d7e1ea;padding-top:14px}.methods p{font-size:.85rem}.methods a{color:#17669b}.methods pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.78rem}summary{cursor:pointer;font-weight:600;line-height:1.5}.contig-page{padding:24px}.contig-page header{margin-bottom:24px}.contig-page header p{color:#53667a}.viewer-layout{display:grid;grid-template-columns:215px minmax(0,1fr);gap:30px}.inspection-controls{padding:18px;background:#fff;border:1px solid #d7e1ea;border-radius:8px;align-self:start}.inspection-controls h2:not(:first-child){margin-top:25px}.inspection-controls .small{line-height:1.45}.button-row{display:flex;gap:6px;margin-top:8px}.button-row button{flex:1;font-size:.8rem;padding:7px 5px}.swatch{display:inline-block;width:11px;height:11px;margin-right:6px;border-radius:2px;vertical-align:baseline}.coverage{background:#17669b}.gc{background:#397d47}.chimera{background:#ad3449}.snvs{background:#a13d52}.indels{background:#704fa2}.gaps{background:#cf3f4e}.clips{background:#c36a10}.repeats{background:#8b5ab5}.rp{background:#268478}.plot-panel{min-width:0;background:#fff;border:1px solid #d7e1ea;border-radius:8px;padding:20px}.plot-row{display:flex;margin-top:18px;height:600px}.track-labels{position:relative;width:74px;flex-shrink:0;color:#5b6c7e;font-size:.77rem}.track-labels span{position:absolute;right:9px}.depth-max{top:3px}.depth-half{top:80px}.depth-zero{top:158px}.gc-max{top:183px}.gc-half{top:233px}.gc-zero{top:283px}.gap-label{top:313px}.clip-label{top:353px}.chimera-label{top:393px}.snv-label{top:433px}.indel-label{top:473px}.repeat-label{top:513px}.rp-label{top:553px}.plot-shell{position:relative;min-width:0;flex:1;touch-action:none;cursor:crosshair}.plot-shell svg{display:block;width:100%;height:600px;overflow:hidden}.plot-shell.dragging{cursor:grabbing}.plot-tooltip{position:absolute;z-index:2;pointer-events:none;background:#203548;color:white;padding:7px 9px;border-radius:5px;font-size:.78rem;line-height:1.5;box-shadow:0 2px 8px #0002;white-space:pre-line;max-width:250px}.x-axis{display:flex;justify-content:space-between;margin-left:74px;font-size:.75rem;color:#5b6c7e;padding-top:7px;gap:5px}.hover-status{min-height:2.8em;color:#53667a;margin-left:74px}.plot-panel details{border-top:1px solid #e0e7ee;margin-top:18px;padding-top:14px}.evidence-group{margin:16px 0 24px;overflow:auto}.evidence-group h3{font-size:.95rem;margin:10px 0}.evidence-group table{border-collapse:collapse;width:100%;font-size:.82rem}.evidence-group th,.evidence-group td{text-align:left;border-bottom:1px solid #e5ebf0;padding:8px 9px;white-space:nowrap}.evidence-group th{color:#54677a;background:#f6f9fc}.evidence-group button{font-size:.8rem;padding:3px 6px}.assessment-line{padding:8px 0;border-bottom:1px solid #e5ebf0;line-height:1.5;overflow-wrap:anywhere}.error{color:#b0283a;padding:20px}#more{width:100%;margin-top:10px}a{color:#17669b}@media(max-width:1050px){.index-page{grid-template-columns:240px minmax(0,1fr)}.viewer-layout{grid-template-columns:1fr;gap:18px}.inspection-controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 14px}.inspection-controls h2,.inspection-controls p,.inspection-controls .button-row,.inspection-controls>button{grid-column:1/-1}.inspection-controls h2:not(:first-child){margin-top:12px}.contig-page{padding:18px}.plot-panel{padding:14px}}@media(max-width:650px){.index-page{grid-template-columns:1fr;grid-template-rows:260px minmax(0,1fr)}.contig-sidebar{border-right:0;border-bottom:1px solid #d7e1ea;padding:14px}.selected-contig{height:auto;min-height:0}.contig-sidebar>h1{font-size:1.2rem}.contig-sidebar>p,.contig-sidebar>.methods{display:none}.contig-list{max-height:100px;overflow:auto}.filter-grid{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.filter-grid label{font-size:.8rem;margin:4px 0}.filter-grid select{width:auto;font-size:.8rem}.contig-page{padding:12px}.plot-panel{padding:10px}.track-labels{width:60px}.x-axis,.hover-status{margin-left:60px}.x-axis span:nth-child(2),.x-axis span:nth-child(4){display:none}}@media print{.index-page{display:block;height:auto;overflow:visible}.contig-sidebar{display:none}.selected-contig{height:100vh}.inspection-controls{display:none}.viewer-layout{display:block}.contig-page{padding:0}.plot-panel{border:0}button{display:none}}
"##;

const INDEX_SCRIPT: &str = r##"
(()=>{'use strict';
const all=JSON.parse(document.getElementById('summary-data').textContent), meta=JSON.parse(document.getElementById('method-data').textContent);
const el=id=>document.getElementById(id), n=x=>Number(x||0).toLocaleString(), esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let selected=-1, limit=200;
const variantCount=c=>Number(c.variant_flags||0), confidentCount=c=>c.variant_confidence_eligible===true?Number(c.mapping_confident_flags||0):0;
const count=c=>Number(c.gaps>0)+Number(c.clips>0||c.unsupported_junctions>0)+Number(variantCount(c)>0)+Number(c.chimera_flag)+Number(c.repeat_flag)+Number(c.rp_flag);
function badges(c){let b='';
 if(c.gaps)b+='<span class="badge gap">'+n(c.gaps)+' gap'+(c.gaps===1?'':'s')+'</span>';
 if(c.clips)b+='<span class="badge clip">'+n(c.clips)+' exact clip'+(c.clips===1?'':'s')+'</span>';
 if(c.unsupported_junctions)b+='<span class="badge clip">'+n(c.unsupported_junctions)+' unsupported junction'+(c.unsupported_junctions===1?'':'s')+'</span>';
 if(variantCount(c))b+='<span class="badge variant">'+n(variantCount(c))+' all-mapping disagreement'+(variantCount(c)===1?'':'s')+'</span>';
 if(confidentCount(c))b+='<span class="badge ambiguous">'+n(confidentCount(c))+' optional mapping-confident</span>';
 if(c.ambiguous_variant_sites)b+='<span class="badge ambiguous">'+n(c.ambiguous_variant_sites)+' · '+(c.variant_confidence_eligible?'Ambiguous mapping evidence':'Mapping confidence unassessed')+'</span>';
 if(c.chimera_flag)b+='<span class="badge chimera">Possible chimera</span>';
 if(c.repeat_flag)b+='<span class="badge repeat">Repeat circle</span>';
 if(c.repeat_partial)b+='<span class="badge unknown">Repeat search incomplete</span>';
 if(c.rp_flag)b+='<span class="badge rp">RP circle</span>';
 if(c.circular===null)b+='<span class="badge unknown">Circular status unknown</span>';return b;
}
function choose(c){selected=c.index;el('viewer').src='contigs/'+String(c.index).padStart(8,'0')+'.html';document.querySelectorAll('.contig-button').forEach(b=>b.setAttribute('aria-current',String(Number(b.dataset.index)===selected)));}
function signal(c,f){return f==='all'||f==='gap'&&c.gaps>0||f==='clip'&&(c.clips>0||c.unsupported_junctions>0)||f==='variant'&&variantCount(c)>0||f==='confident'&&confidentCount(c)>0||f==='ambiguous'&&c.ambiguous_variant_sites>0||f==='raw'&&c.raw_variant_flags>0||f==='observed'&&(c.snvs>0||c.small_indels>0)||f==='chimera'&&c.chimera_flag||f==='breakpoint'&&c.breakpoints>0||f==='repeat'&&c.repeat_flag||f==='incomplete'&&c.repeat_partial||f==='rp'&&c.rp_flag||f==='unknown'&&c.circular===null;}
function render(){let q=el('search').value.toLowerCase(), f=el('signal-filter').value;let rows=all.filter(c=>c.id.toLowerCase().includes(q)&&(!el('flagged').checked||count(c)>0)&&signal(c,f));const s=el('sort').value;rows.sort((a,b)=>s==='name'?a.id.localeCompare(b.id):s==='depth'?b.depth-a.depth||a.index-b.index:s==='length'?b.length-a.length||a.index-b.index:count(b)-count(a)||b.length-a.length||a.index-b.index);el('shown').textContent=n(rows.length)+' of '+n(all.length)+' contigs'+(rows.length>limit?' · showing first '+n(limit):'');el('contig-list').innerHTML=rows.slice(0,limit).map(c=>'<button class="contig-button" data-index="'+c.index+'" aria-current="'+(c.index===selected)+'"><strong>'+esc(c.id)+'</strong><span>'+n(c.length)+' bp · '+c.depth.toFixed(1)+'× · '+(typeof c.gc_fraction==='number'?(100*c.gc_fraction).toFixed(1)+'% GC · ':'')+(c.circular===null?'unknown':c.circular?'circular':'linear')+'</span><span class="badges">'+badges(c)+'</span></button>').join('');el('more').hidden=rows.length<=limit;el('contig-list').querySelectorAll('button').forEach(b=>b.onclick=()=>choose(all[Number(b.dataset.index)]));if(selected<0&&rows.length)choose(rows[0]);}
el('dataset').textContent=n(meta.input_reads)+' reads · '+n(meta.assembly_bases)+' assembled bases · '+n(all.filter(c=>count(c)>0).length)+' flagged contigs';
const methods=el('method-details');const policy=document.createElement('p');policy.textContent=meta.coverage_policy||'';methods.appendChild(policy);for(const note of meta.notes||[]){const p=document.createElement('p');p.textContent=note;methods.appendChild(p);}if(typeof meta.paper==='string'&&/^https:\/\//.test(meta.paper)){const a=document.createElement('a');a.href=meta.paper;a.textContent='Paper';a.target='_blank';a.rel='noreferrer';methods.appendChild(a);}const conf=document.createElement('pre');conf.textContent=JSON.stringify(meta.config,null,2);methods.appendChild(conf);
for(const id of ['search','flagged','signal-filter','sort'])el(id).addEventListener(id==='search'?'input':'change',()=>{if(id==='signal-filter'&&['ambiguous','raw','observed'].includes(el(id).value))el('flagged').checked=false;limit=200;render();});el('more').onclick=()=>{limit+=200;render();};render();if(!all.length)el('shown').textContent='No contigs are available.';
})();
"##;

const VIEWER_SCRIPT: &str = r##"
(()=>{'use strict';
const data=JSON.parse(document.getElementById('contig-data').textContent), c=data.contig, rp=data.rp||{}, repeats=data.repeats||{}, structure=data.structure||{}, chimera=structure.chimera||{}, variants=data.variants||{};
const el=id=>document.getElementById(id), n=x=>Number(x||0).toLocaleString(), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>typeof x==='number'&&Number.isFinite(x)?(x*100).toFixed(2)+'%':'Not assessed', depth=x=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(2)+'×':'Not assessed';
const len=Math.max(1,Number(c.length)||1), svg=el('signal-plot'), plotHeight=Number(svg.dataset.plotHeight)||600, shell=el('plot-shell'), bins=c.depth_bins||[], gcBins=structure.gc_bins||[], variantBins=variants.bins||[], gaps=c.zero_coverage_gaps||[], clips=(c.paper_clipping_events||[]).filter(x=>x.flag), conservative=c.clipping_alarms||[], candidates=chimera.candidates||[], hits=rp.hits||[], intervals=repeats.intervals||[];
const confidenceEligible=variants.mapping_confidence_eligible===true;
const flagCount=Number(variants.minority_snvs||0)+Number(variants.unsupported_snvs||0)+Number(variants.minority_indels||0)+Number(variants.unsupported_indels||0);
const confidentFlagCount=confidenceEligible?Number(variants.mapping_confident_minority_snvs||0)+Number(variants.mapping_confident_unsupported_snvs||0)+Number(variants.mapping_confident_minority_indels||0)+Number(variants.mapping_confident_unsupported_indels||0):0;
const confidentSite=x=>confidenceEligible&&x.mapping_confident_disagreement===true, ambiguousSite=x=>x.ambiguous_mapping_evidence===true;
let first=0,last=len,drag=null;
el('contig-metrics').textContent=n(c.length)+' bp · mean depth '+Number(c.mean_depth||0).toFixed(2)+'× · GC '+pct(structure.gc_fraction)+' · '+n(data.gene_count)+' predicted genes · '+(data.circular_status===null?'circular status unknown':data.circular_status?'circular':'linear');
let badges='';
if(gaps.length)badges+='<span class="badge gap">'+n(gaps.length)+' zero-coverage gap'+(gaps.length===1?'':'s')+'</span>';
if(clips.length)badges+='<span class="badge clip">'+n(clips.length)+' flagged exact clipping site'+(clips.length===1?'':'s')+'</span>';
if(conservative.length)badges+='<span class="badge clip">'+n(conservative.length)+' unsupported junction'+(conservative.length===1?'':'s')+'</span>';
if(flagCount)badges+='<span class="badge variant">'+n(flagCount)+' all-mapping disagreement'+(flagCount===1?'':'s')+'</span>';
if(confidentFlagCount)badges+='<span class="badge ambiguous">'+n(confidentFlagCount)+' optional mapping-confident</span>';
if(variants.ambiguous_evidence_sites)badges+='<span class="badge ambiguous">'+n(variants.ambiguous_evidence_sites)+' · '+(confidenceEligible?'Ambiguous mapping evidence':'Mapping confidence unassessed')+'</span>';
if(chimera.flag)badges+='<span class="badge chimera">Possible chimera</span>';
if(repeats.flag)badges+='<span class="badge repeat">Repeat-rich circle</span>';
if(String(repeats.status||'').startsWith('partial:'))badges+='<span class="badge unknown">Repeat search incomplete</span>';
if(rp.flag)badges+='<span class="badge rp">RP circle · '+n(rp.family_count)+' families</span>';
if(data.circular_status===null)badges+='<span class="badge unknown">Circular flags not assessed · topology unknown</span>';
if(!badges)badges='<span class="badge">No screening flag</span>';el('flag-badges').innerHTML=badges;
el('variant-confidence-status').textContent='All retained mappings: '+n(flagCount)+' minority / unsupported sites or alleles. Secondary reference and alternate alignment records both contribute. '+(confidenceEligible?'Optional mapping-confident subset: '+n(confidentFlagCount)+' corroborated disagreements. ':'Only the optional mapping-confidence tier is unassessed; all-mapping counts and flags remain active. ')+(variants.mapping_confidence_note||'The optional tier uses unique unconflicted nonsecondary MAPQ ≥10 source-read votes. Neither view confirms an assembly error.');
const max=Number(svg.dataset.maxDepth||1);document.querySelector('.depth-max').textContent=n(max)+'×';document.querySelector('.depth-half').textContent=n(max/2)+'×';
function view(a,b){let width=Math.min(len,Math.max(1,b-a));a=Math.max(0,Math.min(len-width,a));first=a;last=a+width;svg.setAttribute('viewBox',(1000*first/len)+' 0 '+(1000*width/len)+' '+plotHeight);el('from').value=Math.floor(first)+1;el('to').value=Math.min(len,Math.ceil(last));el('view-range').textContent='Bases '+n(Math.floor(first)+1)+'–'+n(Math.ceil(last))+' · '+n(Math.ceil(width))+' bp shown';el('x-axis').innerHTML=Array.from({length:5},(_,i)=>'<span>'+n(Math.min(len,Math.floor(first+(width-1)*i/4)+1))+'</span>').join('');}
function focus(a,b){let width=Math.max(100,b-a);view((a+b)/2-width*.7,(a+b)/2+width*.7);shell.scrollIntoView({block:'nearest',behavior:'smooth'});}
function zoom(factor,center=(first+last)/2){const width=last-first, left=(center-first)/width,newWidth=width*factor;view(center-newWidth*left,center+newWidth*(1-left));}
el('apply').onclick=()=>{const a=Number(el('from').value),b=Number(el('to').value);if(Number.isFinite(a)&&Number.isFinite(b)&&a>=1&&b>=a)view(a-1,b);};el('reset').onclick=()=>view(0,len);el('zoom-in').onclick=()=>zoom(.5);el('zoom-out').onclick=()=>zoom(2);el('pan-left').onclick=()=>view(first-(last-first)*.4,last-(last-first)*.4);el('pan-right').onclick=()=>view(first+(last-first)*.4,last+(last-first)*.4);
for(const control of document.querySelectorAll('[data-track]'))control.onchange=()=>{const g=svg.querySelector('[data-signal="'+control.dataset.track+'"]');if(g)g.style.display=control.checked?'':'none';};
function findBin(list,pos){let lo=0,hi=list.length;while(lo<hi){let m=(lo+hi)>>1;if(list[m].end<=pos)lo=m+1;else hi=m;}const b=list[lo];return b&&b.start<=pos&&pos<b.end?b:null;}
function coordinate(e){const r=shell.getBoundingClientRect();return Math.max(first,Math.min(last,first+(e.clientX-r.left)/r.width*(last-first)));}
shell.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?1.25:.8,coordinate(e));},{passive:false});
shell.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={x:e.clientX,a:first,b:last};shell.setPointerCapture(e.pointerId);shell.classList.add('dragging');});
shell.addEventListener('pointerup',()=>{drag=null;shell.classList.remove('dragging');});shell.addEventListener('pointercancel',()=>{drag=null;shell.classList.remove('dragging');});
shell.addEventListener('pointermove',e=>{if(drag){const d=(e.clientX-drag.x)/shell.getBoundingClientRect().width*(drag.b-drag.a);view(drag.a-d,drag.b-d);return;}
 const pos=Math.min(len-1,Math.floor(coordinate(e))),b=findBin(bins,pos),g=findBin(gcBins,pos),v=findBin(variantBins,pos),cross=el('crosshair');cross.setAttribute('d','M'+(1000*pos/len)+' 0V'+plotHeight);cross.setAttribute('visibility','visible');let text='Base '+n(pos+1);
 if(b)text+='\nDepth bin '+n(b.start+1)+'–'+n(b.end)+': mean '+Number(b.mean_depth||0).toFixed(2)+'×; min–max '+n(b.min_depth)+'–'+n(b.max_depth)+'×';
 if(g)text+='\nGC '+pct(g.gc_fraction)+' in '+n(g.start+1)+'–'+n(g.end)+' ('+n(g.canonical_bases)+' canonical bases)';
 if(b&&b.clipped_reads)text+='\n'+n(b.clipped_reads)+' reads with clipped ends in depth bin';
 if(v)text+='\nVariants in display bin: '+n(v.snv_sites)+' SNV sites, '+n(v.indel_sites)+' indel alleles; '+n(Number(v.minority_snvs||0)+Number(v.unsupported_snvs||0)+Number(v.minority_indels||0)+Number(v.unsupported_indels||0))+' raw minority / unsupported; '+n(confidenceEligible?Number(v.mapping_confident_minority_snvs||0)+Number(v.mapping_confident_unsupported_snvs||0)+Number(v.mapping_confident_minority_indels||0)+Number(v.mapping_confident_unsupported_indels||0):0)+' mapping-confident disagreements; '+n(v.ambiguous_evidence_sites)+' ambiguous mapping evidence';
 el('hover-status').textContent=text.replace(/\n/g,' · ');const tip=el('tooltip');tip.textContent=text;tip.hidden=false;const r=shell.getBoundingClientRect();tip.style.left=Math.max(0,Math.min(r.width-270,e.clientX-r.left+12))+'px';tip.style.top=Math.max(0,Math.min(plotHeight-150,e.clientY-r.top+12))+'px';
});
shell.addEventListener('pointerleave',()=>{if(!drag){el('tooltip').hidden=true;el('crosshair').setAttribute('visibility','hidden');}});
function regionButton(a,b,wrap){a=Number(a);b=Number(b);wrap=Boolean(wrap)||b>len;const end=wrap?((b%len)+len)%len:b,label=n(a+1)+'–'+n(wrap&&end===0?len:end)+(wrap?' (across origin)':'');return '<button data-a="'+a+'" data-b="'+end+'" data-wrap="'+wrap+'">'+label+'</button>';}
function variantRegion(x){const end=Number(x.end),a=Number(x.position)||0;return regionButton(a,Number.isFinite(end)&&end!==a?end:a+1,Boolean(x.wraps_origin));}
function table(title,heads,rows){return '<section class="evidence-group"><h3>'+esc(title)+'</h3>'+(rows.length?'<table><thead><tr>'+heads.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.slice(0,500).map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'+(rows.length>500?'<p class="small">First 500 matching entries shown. Full small-variant evidence is in small_variants.tsv; structural evidence is in report.json.</p>':''):'<p class="small muted">No entries.</p>')+'</section>';}
const supportUnit=u=>u==='alignment_records_with_circular_index_copy_deduplication'?'Retained alignment observations; equivalent artificial circular-index copies count once':u==='unique_unconflicted_source_reads'?'Unique source reads with unconflicted allele support':String(u||'Not assessed');
const supportLabel=s=>s==='unsupported'?'Reference unsupported':s==='minority'?'Reference minority (<50%)':s==='majority'?'Reference supported (≥50%)':s==='low_depth'?'Below callable depth':s==='ambiguous_reference'?'Ambiguous reference':s==='unassessed_conflicting'?'Unassessed: conflicting allele placements':s==='unassessed_anchors'?'Unassessed: insufficient indel anchors':String(s||'Not assessed').replace(/_/g,' ');
const confidenceReason=x=>({partitioned_reference:'reference mapping ranks are partitioned',unassessed_conflicting:'conflicting allele placements',ambiguous_reference:'ambiguous reference',no_confident_votes:'no nonsecondary MAPQ ≥10 votes',low_confident_depth:'nonsecondary MAPQ ≥10 depth below the callable threshold',discordant_confident_support:'nonsecondary MAPQ ≥10 votes do not corroborate raw support',reference_supported:'reference supported by qualifying votes'}[x.confidence]||'qualifying support not established');
const confidenceLabel=x=>confidentSite(x)?'Mapping-confident disagreement':x.confidence==='partitioned_reference'||!confidenceEligible?'Mapping confidence unassessed (partitioned reference or unavailable)':ambiguousSite(x)?'Ambiguous mapping evidence · '+confidenceReason(x):x.confidence==='unassessed_conflicting'?'Unassessed: conflicting allele placements':x.confidence==='ambiguous_reference'?'Ambiguous reference':'No mapping-confident disagreement';

const confidentSupport=x=>(confidenceEligible?'':'Panel-local only; global tier not assessed · ')+supportLabel(x.confident_support);
function acceptedSite(x){const f=el('variant-filter').value,kind=String(x.support||'');return f==='confident'&&confidentSite(x)||f==='ambiguous'&&ambiguousSite(x)||f==='all'||f==='flagged'&&(kind==='minority'||kind==='unsupported')||f==='unsupported'&&kind==='unsupported'||f==='minority'&&kind==='minority'||f==='low_depth'&&kind==='low_depth'||f==='unassessed'&&(!['unsupported','minority','majority','low_depth'].includes(kind)||['unassessed_conflicting','ambiguous_reference','partitioned_reference'].includes(x.confidence));}

function renderEvidence(){
 let evidence=table('Zero-coverage intervals >1 kb',['Region','Length','Context'],gaps.map(g=>[regionButton(g.start,g.end,g.wraps_origin),n(g.length)+' bp',g.wraps_origin?'Origin crossing':g.terminal?'Terminal':'Internal']));
 evidence+=table('Flagged exact clipping sites',['Position','Clipped reads / depth','Clipping fraction'],clips.map(x=>[regionButton(x.position,x.position+1,false),n(x.clipped_reads)+' / '+n(x.depth),pct(x.clipping_fraction)]));
 evidence+=table('Conservative clipping alarms',['Position','Clipped / nearby reads','Spanning reads','Fraction','Ambiguous clipped reads'],conservative.map(x=>[regionButton(x.position,x.position+1,false),n(x.clipped_reads)+' / '+n(x.nearby_reads),n(x.spanning_reads),pct(x.clipping_fraction),n(x.ambiguous_clipped_reads)+(x.uncertain?' · uncertain':'')]));
 evidence+=table('Chimera screening and structural breakpoints',['Region','Assessment','Read evidence','GC left → right','GC difference','Depth left → right','Depth ratio','Signals'],candidates.map(x=>[regionButton(x.start,x.end,x.wraps_origin),esc(x.possible_chimera?'Possible chimera':x.unsupported_junction?'Unsupported junction':'Structural evidence')+(x.uncertain?' · uncertain':'')+(x.terminal?' · terminal':''),n(x.support_reads)+' support; '+(x.spanning_reads===null?'spanning not assessed':n(x.spanning_reads)+' spanning')+'; '+n(x.ambiguous_reads)+' ambiguous',pct(x.left_gc)+' → '+pct(x.right_gc),typeof x.gc_delta==='number'?(100*x.gc_delta).toFixed(2)+' percentage points':'Not assessed',depth(x.left_depth)+' → '+depth(x.right_depth),typeof x.depth_ratio==='number'?x.depth_ratio.toFixed(2)+'×':'Not assessed',esc((x.evidence||[]).join('; '))]));
 const sites=(variants.sites||[]).filter(acceptedSite);
 evidence+=table('Small-variant examples (complete evidence in linked TSV)',['Position / region','Type','Reference → alternate','All retained mappings support class','Optional mapping-confidence annotation','Optional nonsecondary MAPQ ≥10 support class','Optional unique-read ref / alt / other / depth','All mappings ref / callable records','Alternate records','Other-allele records','Unanchored records','All mappings A / C / G / T (SNVs)','Unknown records / conflicting unique reads / ambiguous records','Affected genes / indel length'],sites.map(x=>[variantRegion(x),esc(x.kind),esc(x.reference)+' → '+esc(x.alternate),esc(supportLabel(x.support))+(x.reference_fraction_ci95?' (alignment-record fraction, nominal Wilson 95% interval '+pct(x.reference_fraction_ci95[0])+'–'+pct(x.reference_fraction_ci95[1])+')':''),'<span class="badge ambiguous">'+esc(confidenceLabel(x))+'</span>',esc(confidentSupport(x)),(confidenceEligible?'':'Panel-local only; global tier not assessed · ')+n(x.confident_reference_reads)+' / '+n(x.confident_alternate_reads)+' / '+n(x.confident_other_allele_reads)+' / '+n(x.confident_depth),n(x.reference_reads)+' / '+n(x.callable_depth),n(x.alternate_reads),n(x.other_allele_reads),n(x.unanchored_reads),x.kind==='snv'?(x.base_counts||[0,0,0,0]).map(n).join(' / '):'—',n(x.unknown_reads)+' / '+n(x.conflicting_reads)+' / '+n(x.ambiguous_mapping_reads),esc((x.genes||[]).join(', '))+(x.frameshift?(x.genes||[]).length?' · potential alternate-allele frameshift (length not divisible by 3)':'Non-triplet indel (outside predicted genes)':'')]));

 if(variants.sites_truncated)evidence+='<p class="small caution">The report retains bounded variant examples. Use <a href="../small_variants.tsv">small_variants.tsv</a> for every observed site; filtering this table only searches retained examples. Example retention is bounded; the complete TSV retains every observed site. Optional mapping-confidence annotations do not remove all-mapping flags.</p>';
 evidence+=table('Large-indel read evidence',['Region','Type','Length','Supporting reads','Ambiguous reads'],(c.large_indels||[]).map(x=>[regionButton(x.start,x.end,x.wraps_origin),esc(x.kind),n(x.length)+' bp',n(x.read_support),n(x.ambiguous_reads)+(x.uncertain?' · uncertain':'')]));
 evidence+=table('Repeat-covered spans',['Region','Length'],intervals.map(x=>[regionButton(x.start,x.end,false),n(x.end-x.start)+' bp']));
 evidence+=table('Ribosomal-protein hits',['Family','Gene region','Strand','Score'],hits.map(x=>[esc(x.family),regionButton(x.start,x.end,false),esc(x.strand),Number(x.score||0).toFixed(2)]));
 el('evidence').innerHTML=evidence;el('evidence').querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>{if(b.dataset.wrap==='true')view(0,len);else focus(Number(b.dataset.a),Number(b.dataset.b));});
}
el('variant-filter').onchange=renderEvidence;renderEvidence();
let details=[['Whole-contig GC',pct(structure.gc_fraction)+'; denominator is canonical A/C/G/T only.'],['GC display',n(gcBins.length)+' windows on a fixed 0–100% axis; undefined windows are gaps. GC and depth use independent display bins on aligned coordinates.'],['Chimera assessment',chimera.status||'Not assessed'],['Chimera method',chimera.method||'Not assessed'],['Taxonomy','Not assessed. GC or coverage shifts alone do not establish a taxonomic chimera. Multi-copy single-copy-gene screening is also not assessed; RP hits are a separate circle-specific check.'],['Mapping-confidence status',variants.mapping_confidence_status||'Not assessed'],['Mapping-confidence scope',variants.mapping_confidence_scope||'The optional tier requires nonsecondary MAPQ ≥10 votes at callable depth ≥10 to corroborate the raw disagreement.'],['Mapping-confidence note',variants.mapping_confidence_note||'Mapping confidence does not establish an assembly error. Base qualities and strand balance are not filtered.'],['Default variant disagreements',n(flagCount)+' all-retained-mapping minority or unsupported sites or alleles. Secondary and low-MAPQ records remain included. The optional confidence annotation does not suppress these flags.'],['Mapping-confident unsupported',n(confidenceEligible?variants.mapping_confident_unsupported_snvs:0)+' SNVs; '+n(confidenceEligible?variants.mapping_confident_unsupported_indels:0)+' small indels.'],['Mapping-confident minority',n(confidenceEligible?variants.mapping_confident_minority_snvs:0)+' SNVs; '+n(confidenceEligible?variants.mapping_confident_minority_indels:0)+' small indels.'],['All retained mappings','Alignment-record allele evidence includes primary, supplementary and secondary mappings without a MAPQ or base-quality filter. Minority evidence may reflect strain mixture, ambiguous mapping or read error. This is an adaptation of the paper workflow, not a bit-identical anvi’o reproduction.'],['Variant support unit',supportUnit(variants.support_unit||'alignment_records_with_circular_index_copy_deduplication')],['Optional confidence support unit',supportUnit(variants.confident_support_unit||'unique_unconflicted_source_reads')],['Coverage and variant depth','The coverage track counts distinct source-read unions. Variant allele depth counts retained alignment observations, so multiple mappings can increase variant depth above plotted coverage. Circular index-copy-equivalent placements count once.'],['All-mapping observed small variants',n(variants.snv_sites)+' SNV sites; '+n(variants.indel_sites)+' indel alleles. Pale bars include low-depth alternatives.'],['All-mapping reference unsupported',n(variants.unsupported_snvs)+' SNVs; '+n(variants.unsupported_indels)+' small indels.'],['All-mapping reference minority',n(variants.minority_snvs)+' SNVs; '+n(variants.minority_indels)+' small indels.'],['All-mapping variant support rule','Callable depth at least '+n(variants.min_callable_depth||10)+'; reference unsupported means zero reference support, reference minority means reference support below 50%, while ≥50% is reference supported. Small indels are 1–'+n(variants.max_indel_length||50)+' bp. No base-quality filter; repetitive/alternative alignments may be ambiguous.'],['All-mapping callable positions',n(variants.callable_bases)+' bases with callable support; '+n(variants.low_depth_sites)+' observed sites below callable depth; '+n(variants.unassessed_sites)+' ambiguous or unassessed sites.'],['All-mapping unsupported variant rate',Number(variants.unsupported_per_mb_assembly||0).toFixed(2)+' SNV sites + indel alleles per Mb of assembly; '+(variants.unsupported_per_mb_callable==null?'SNV callable-base rate not assessed':Number(variants.unsupported_per_mb_callable).toFixed(2)+' SNV sites per Mb of callable bases')],['All-mapping minority variant rate',Number(variants.minority_per_mb_assembly||0).toFixed(2)+' SNV sites + indel alleles per Mb of assembly; '+(variants.minority_per_mb_callable==null?'SNV callable-base rate not assessed':Number(variants.minority_per_mb_callable).toFixed(2)+' SNV sites per Mb of callable bases')],['Alignment observations and ambiguity','Reference and alternate alleles from different retained alignments of the same read both contribute. Other-allele alignment records contribute to callable depth. Indel alignment records without sufficient anchors are shown separately. Conflicting-read counts describe unique source reads with incompatible placements; they are a separate diagnostic and are not added to the alignment-record denominator. Optional confidence annotations use only unique unconflicted source-read votes.'],['Reference fraction interval','Nominal Wilson 95% intervals describe the observed alignment-record fraction. Alternative mappings from a source read are not independent. These intervals are not calibrated confidence intervals for an assembly error and do not model read error or strain mixture.'],['Mapping-confident gene impact',n((variants.mapping_confident_affected_genes||[]).length)+' predicted genes overlap a mapping-confident disagreement; this remains a candidate signal, not proven loss of function.'],['Mapping-confident potential frameshift genes',n((variants.mapping_confident_frameshift_genes||[]).length)+' genes overlap a mapping-confident non-triplet indel.'],['All-mapping gene impact',n((variants.affected_genes||[]).length)+' predicted genes overlap reference-minority or unsupported variants; predicted overlap does not prove loss of function.'],['All-mapping unsupported-variant genes',n((variants.unsupported_genes||[]).length)+' genes overlap a reference-unsupported site.'],['All-mapping minority-variant genes',n((variants.minority_genes||[]).length)+' genes overlap a reference-minority site.'],['All-mapping potential frameshift genes',n((variants.frameshift_genes||[]).length)+' genes overlap a reference-minority or unsupported indel whose length is not divisible by 3; this is a predicted coding effect, not a proven disrupted gene.'],['Repeat assessment',repeats.status||'Not assessed'],['Repeat-covered fraction',(Number(repeats.repeat_fraction||0)*100).toFixed(2)+'% ('+n(repeats.repeat_bases)+' bp)'],['RP assessment',rp.status||'Not assessed'],['Distinct RP families',n(rp.family_count)],['Circular status',data.circular_status===null?'Unknown; circular flags cannot be established':data.circular_status?'Circular':'Linear'],['Display resolution',bins.length?n(bins.length)+' depth bins. Zoom does not reconstruct within-bin values.':'No depth display bins available.'],['Clipping display','Pale orange spans indicate bins with clipped reads; solid orange ticks identify flagged exact sites, dashed ticks conservative unsupported junctions.'],['Coordinates','Viewer: 1-based inclusive; JSON and TSV: 0-based half-open. Circular deletion ends may exceed contig length in JSON/TSV; this viewer wraps those regions across the origin.'],['Interpretation','Candidate signals. This report does not establish assembly correctness or assess strain phasing.']];el('assessment-details').innerHTML=details.map(([k,v])=>'<div class="assessment-line"><strong>'+esc(k)+': </strong>'+esc(v)+'</div>').join('');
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
        assert!(svg.contains("x=\"900.000\" y=\"308\" width=\"100.000\""));
        assert!(svg.contains("x=\"0.000\" y=\"308\" width=\"100.000\""));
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
        assert!(svg.contains("M250.000 345V370"));
        assert!(!svg.contains("M750.000 345V370"));
        assert!(svg.contains("M900.000 345V370"));
        assert!(svg.contains("stroke-dasharray=\"3 2\""));
        assert!(svg.contains("Conservative unsupported junction at 901"));
    }

    #[test]
    fn gc_uses_percent_axis_and_breaks_across_ambiguous_windows() {
        let svg = signal_svg(&json!({"contig":{"length":1000},"structure":{
            "gc_bins":[
                {"start":0,"end":200,"gc_fraction":0.0},
                {"start":200,"end":400,"gc_fraction":null},
                {"start":400,"end":700,"gc_fraction":0.5},
                {"start":700,"end":1000,"gc_fraction":1.0}
            ]
        }}));
        assert!(svg.contains("M0.000,290.000L200.000,290.000M400.000,240.000"));
        assert!(svg.contains("L700.000,190.000L1000.000,190.000"));
        assert!(!svg.contains("L400.000,290.000"));
        assert!(svg.contains("data-signal=\"gc\""));
    }

    #[test]
    fn variants_distinguish_observations_from_calls_and_keep_track_scales_separate() {
        let svg = signal_svg(
            &json!({"contig":{"length":1000},"variants":{"mapping_confidence_eligible":true,"bins":[
                {"start":0,"end":500,"snv_sites":100,"indel_sites":2,
                 "unsupported_snvs":30,"minority_snvs":20,"unsupported_indels":1,"minority_indels":0,
                 "mapping_confident_unsupported_snvs":1,"mapping_confident_minority_snvs":1,
                 "mapping_confident_unsupported_indels":1,"mapping_confident_minority_indels":0},
                {"start":500,"end":1000,"snv_sites":0,"indel_sites":1,
                 "unsupported_snvs":0,"minority_snvs":0,"unsupported_indels":0,"minority_indels":0}
            ]}}),
        );
        assert!(svg.contains("data-signal=\"snvs\" data-max-count=\"100\""));
        assert!(svg.contains("data-signal=\"indels\" data-max-count=\"2\""));
        assert!(
            svg.contains("100 observed alternatives; 50 all-mapping minority or unsupported sites")
        );
        assert!(
            svg.contains("2 observed alternatives; 1 all-mapping minority or unsupported sites")
        );
        assert!(svg.contains("fill=\"#b6c0cb\" opacity=\"0.5\""));
        assert_eq!(
            mapping_confident_flag_count(
                &json!({"mapping_confidence_eligible":true,"unsupported_snvs":20,"minority_snvs":30,
                    "mapping_confident_unsupported_snvs":2,"mapping_confident_minority_snvs":3,
                    "mapping_confident_unsupported_indels":4,"mapping_confident_minority_indels":5})
            ),
            14
        );
        assert_eq!(
            variant_flag_count(&json!({"unsupported_snvs":20,"minority_snvs":30})),
            50
        );
    }

    #[test]
    fn all_mapping_flags_include_secondary_evidence_and_survive_partitioning() {
        let mut v = json!({"mapping_confidence_eligible":true,"unsupported_snvs":12,
        "minority_snvs":8,"ambiguous_evidence_sites":20,"bins":[
            {"start":0,"end":1000,"snv_sites":20,"unsupported_snvs":12,"minority_snvs":8}
        ]});
        assert_eq!(raw_variant_flag_count(&v), 20);
        assert_eq!(variant_flag_count(&v), 20);
        assert_eq!(mapping_confident_flag_count(&v), 0);
        let svg = signal_svg(&json!({"contig":{"length":1000},"variants":v}));
        assert!(
            svg.contains("20 observed alternatives; 20 all-mapping minority or unsupported sites")
        );
        assert!(svg.contains("fill=\"#a13d52\""));

        // Even a stale/nonzero counter cannot enable a tier disabled because
        // mapping ranks were computed over more than one reference partition.
        v["mapping_confidence_eligible"] = json!(false);
        v["mapping_confident_unsupported_snvs"] = json!(12);
        v["bins"][0]["mapping_confident_unsupported_snvs"] = json!(12);
        assert_eq!(variant_flag_count(&v), 20);
        assert_eq!(mapping_confident_flag_count(&v), 0);
        let svg = signal_svg(&json!({"contig":{"length":1000},"variants":v}));
        assert!(svg.contains("fill=\"#a13d52\""));
    }

    #[test]
    fn secondary_reference_support_does_not_become_an_unsupported_ui_flag() {
        let v = json!({"mapping_confidence_eligible":true,"snv_sites":1,
            "unsupported_snvs":0,"minority_snvs":0,"bins":[
                {"start":0,"end":1000,"snv_sites":1,"unsupported_snvs":0,"minority_snvs":0}
            ],"sites":[{"reference_reads":24,"alternate_reads":12,"callable_depth":36,"support":"majority"}]});
        assert_eq!(variant_flag_count(&v), 0);
        let svg = signal_svg(&json!({"contig":{"length":1000},"variants":v}));
        assert!(
            svg.contains("1 observed alternatives; 0 all-mapping minority or unsupported sites")
        );
        assert!(!svg.contains("fill=\"#a13d52\""));
    }

    #[test]
    fn chimera_candidates_do_not_color_every_breakpoint_as_a_chimera() {
        let data = json!({"contig":{"length":1000},"structure":{"chimera":{"candidates":[
            {"position":200,"start":200,"end":201,"possible_chimera":false},
            {"position":800,"start":800,"end":801,"possible_chimera":true}
        ]}}});
        let svg = signal_svg(&data);
        assert!(svg.contains("M200.000 385V412\" stroke=\"#778391\""));
        assert!(svg.contains("M800.000 385V412\" stroke=\"#ad3449\""));
        let page = contig_page(&data).unwrap();
        assert!(page.contains("data-track=\"gc\""));
        assert!(page.contains("../small_variants.tsv"));
        assert!(page.contains("../genes.tsv"));
        assert!(page.contains("data-plot-height=\"600\""));
    }
}
