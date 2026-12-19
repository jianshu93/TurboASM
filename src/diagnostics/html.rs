//! Offline, one-contig-at-a-time diagnostic viewer.
//!
//! Rust renders the signal tracks as SVG. The small, local browser script only
//! selects contigs, changes the visible coordinate range and inspects bins; no
//! mapping, gene calling or diagnostic decisions run in the browser.

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};
use std::{fmt::Write as _, fs, path::Path};

const DEFAULT_REPEAT_DISPLAY_BP: usize = 5_000;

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
    repeat_alignment_count: usize,
    repeat_family_count: usize,
    repeat_max_observed_copy_count: Option<usize>,
    rp_flag: bool,
}

pub fn write_report(out: &Path, report: &super::DiagnosticsReport) -> Result<()> {
    fs::create_dir_all(out.join("assets"))?;
    fs::create_dir_all(out.join("contigs"))?;
    fs::write(out.join("assets/report.css"), STYLE)?;
    fs::write(out.join("assets/index.js"), INDEX_SCRIPT)?;
    fs::write(out.join("assets/viewer.js"), VIEWER_SCRIPT)?;
    fs::write(
        out.join("assets/pileup.js"),
        include_str!("pileup_viewer.js"),
    )?;
    fs::write(out.join("assets/pileup.css"), include_str!("pileup.css"))?;
    // Each page owns its temporary JSON/SVG and a distinct numeric path. Keep
    // indexed collection order so the summary and default selection are stable
    // across worker counts, then publish the index after every page is written.
    let summaries = report
        .validation
        .contigs
        .par_iter()
        .enumerate()
        .map(|(i, contig)| -> Result<Summary> {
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
                "pileup": {
                    "available": out.join(format!("pileup/{i:08}/manifest.js")).is_file(),
                    "contig": i,
                    "tile_bases": super::pileup::TILE_BASES,
                },
            });
            let summary = Summary {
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
                ambiguous_variant_sites: number(&data["variants"], "ambiguous_evidence_sites")
                    as usize,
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
                    .is_some_and(|s| s.starts_with("partial:"))
                    || data["repeats"]["detail_complete"].as_bool() == Some(false),
                repeat_alignment_count: number(&data["repeats"]["stats"], "alignment_count")
                    as usize,
                repeat_family_count: number(&data["repeats"]["stats"], "family_count") as usize,
                repeat_max_observed_copy_count: data["repeats"]["stats"]["max_observed_copy_count"]
                    .as_u64()
                    .map(|n| n as usize),
                rp_flag: data["rp"]["flag"].as_bool().unwrap_or(false),
            };
            fs::write(
                out.join(format!("contigs/{i:08}.html")),
                contig_page(&data)?,
            )
            .with_context(|| format!("writing diagnostic view for {}", contig.id))?;
            Ok(summary)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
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
<label for="signal-filter">Signal</label><select id="signal-filter"><option value="all">All signals</option><option value="gap">Zero-coverage gap</option><option value="clip">Clipping / unsupported junction</option><option value="variant">All mappings: minority / unsupported variants</option><option value="confident">Optional mapping-confident disagreements</option><option value="ambiguous">Ambiguous mapping evidence</option><option value="observed">Any observed small variant</option><option value="chimera">Possible chimera</option><option value="breakpoint">Structural breakpoint evidence</option><option value="repeat">Repeat-rich circle</option><option value="self-repeat">Has repeat self-alignments</option><option value="incomplete">Repeat search incomplete</option><option value="rp">RP circle</option><option value="unknown">Circular status unknown</option></select>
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
    let repeat_panel = repeat_panel(data);
    Ok(format!(
        r##"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{} — assembly diagnostics</title><link rel="stylesheet" href="../assets/report.css"><link rel="stylesheet" href="../assets/pileup.css"></head>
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
<label><input type="checkbox" data-track="clips" checked><span class="swatch clips"></span>Clipping warnings</label>
<p class="small muted">Orange ticks: 100% clipping at an exact position with at least 11 distinct aligned reads. Dashed ticks: conservative unsupported junctions. Linear terminal 100 bp are excluded from exact-site flags.</p>
<label><input id="show-raw-clips" type="checkbox" data-track="clip-context"><span class="swatch clip-context"></span>Raw clipped-read endpoints (context)</label>
<p class="small muted">Off by default. Faint gray spans pool endpoints anywhere in a display bin; they are not warnings or a clipping percentage at one position.</p>
<label><input type="checkbox" data-track="chimera" checked><span class="swatch chimera"></span>Structural breakpoints</label>
<p class="small muted">Gray: structural read evidence, including large indels; this can reflect biological variation or uncertain mapping. Red: possible chimera with an unsupported join and a GC or depth shift. These are screening candidates.</p>
<label><input type="checkbox" data-track="snvs" checked><span class="swatch snvs"></span>SNV sites per display bin</label>
<label><input type="checkbox" data-track="indels" checked><span class="swatch indels"></span>Small-indel alleles per bin</label>
<p class="small muted">Gray bars: all observed alternatives. Colored bars: all-retained-mapping reference-minority or unsupported sites, including secondary and low-MAPQ records. Separate SNV and indel scales. Optional confidence filters affect the table; tracks retain the all-mapping counts.</p>
<label for="variant-filter">Variant table</label><select id="variant-filter"><option value="flagged" selected>All retained mappings: minority / unsupported</option><option value="all">All retained mapping examples</option><option value="confident">Optional mapping-confident disagreements</option><option value="ambiguous">Ambiguous mapping annotation</option><option value="unsupported">All mappings: reference unsupported</option><option value="minority">All mappings: reference minority</option><option value="low_depth">All mappings: below callable depth</option><option value="unassessed">Unassessed / conflicting evidence</option></select>
<p class="small"><a href="../small_variants.tsv">Complete variant evidence (TSV)</a> · <a href="../genes.tsv">Predicted genes (TSV)</a></p>
<label><input type="checkbox" data-track="repeats" checked><span class="swatch repeats"></span>Self-alignment repeats</label>
<p class="small muted">Only alignments at least 5 kb are highlighted initially. Change Minimum alignment length below to inspect shorter matches. This display filter does not change repeat-rich-circle flags or measurements.</p>
<label><input type="checkbox" data-track="rp" checked><span class="swatch rp"></span>Ribosomal-protein genes</label>
<p class="small muted">Click an evidence interval below to center it. Scroll over the plot to zoom; drag to move.</p>
<button id="save-svg">Save current SVG</button><p class="small caution">Screening flags are candidates for investigation, not proof of an assembly error.</p></aside>
<section class="plot-panel"><h2>Read support along the contig</h2><p id="view-range" class="small muted"></p>
<div class="plot-row"><div class="track-labels"><span class="depth-max"></span><span class="depth-half"></span><span class="depth-zero">0×</span><span class="gc-max">100% GC</span><span class="gc-half">50%</span><span class="gc-zero">0%</span><span class="gap-label">Zero depth</span><span class="clip-label">Clipping</span><span class="chimera-label">Breakpoints</span><span class="snv-label">SNV sites</span><span class="indel-label">Indel alleles</span><span class="repeat-label">Repeats</span><span class="rp-label">RP genes</span></div>
<div id="plot-shell" class="plot-shell">{svg}<div id="tooltip" class="plot-tooltip" hidden></div></div></div>
<div id="x-axis" class="x-axis"></div><p id="hover-status" class="small hover-status" aria-live="off">Move over the plot to inspect a coordinate.</p>
<section id="pileup-panel" class="pileup-panel" hidden aria-labelledby="pileup-heading"><h2 id="pileup-heading">Read-position pileup</h2>
<p class="small muted">Pause over coverage to preview nearby reads; click coverage to pin the window. Gray: aligned blocks; red: clipped ends; blue: indels; teal: supplementary placements. Dashed/light: secondary or MAPQ 0 evidence. Nonoverlapping reads share rows. Positions and CIGAR geometry only; no base letters or quality shading.</p>
<div class="pileup-controls"><label for="pileup-window">Window</label><select id="pileup-window"><option value="1000">1 kb</option><option value="5000" selected>5 kb</option><option value="10000">10 kb</option><option value="25000">25 kb</option><option value="50000">50 kb</option></select><button id="pileup-unpin">Follow hover</button><button id="pileup-load-more" hidden>Load more alignments</button></div>
<p id="pileup-status" class="small pileup-status" aria-live="polite">Hover over the coverage plot to inspect a local pileup.</p>
<div id="pileup-scroll" class="pileup-scroll"><svg id="pileup-plot" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Local read alignment positions"></svg></div>
<p id="pileup-read-details" class="small muted pileup-read-details" aria-live="polite">Move over a read to inspect its coordinates, strand, mapping role and clipping.</p></section>
<p id="variant-confidence-status" class="small evidence-note"></p>
{repeat_panel}
<details open><summary>Evidence intervals and gene hits</summary><div id="evidence"></div></details>
<details><summary>Assessment details</summary><div id="assessment-details"></div></details>
</section></div><script id="contig-data" type="application/json">{}</script><script src="../assets/viewer.js"></script><script src="../assets/pileup.js"></script></body></html>"##,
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

fn repeat_panel(data: &Value) -> String {
    let repeats = &data["repeats"];
    let stats = &repeats["stats"];
    let status = repeats["detail_status"].as_str().unwrap_or("Not assessed");
    let complete = repeats["detail_complete"].as_bool() == Some(true);
    let truncated = repeats["alignments_truncated"].as_bool() == Some(true);
    let percent = |value: &Value| {
        value.as_f64().filter(|v| v.is_finite()).map_or_else(
            || "Not assessed".to_owned(),
            |v| format!("{:.2}%", 100.0 * v),
        )
    };
    let length_range = stats["min_alignment_length"].as_u64().map_or_else(
        || "Not assessed".to_owned(),
        |min| {
            format!(
                "{min}–{} bp",
                number(stats, "max_alignment_length") as usize
            )
        },
    );
    let mean_length = stats["mean_alignment_length"]
        .as_f64()
        .map_or_else(|| "Not assessed".to_owned(), |mean| format!("{mean:.1} bp"));
    let identity_range = if stats["min_identity"].is_number() {
        format!(
            "{}–{}",
            percent(&stats["min_identity"]),
            percent(&stats["max_identity"])
        )
    } else {
        "Not assessed".to_owned()
    };
    let mut html = format!(
        r##"<section class="repeat-inspection" aria-labelledby="repeat-heading"><h2 id="repeat-heading">Within-contig self-alignment</h2>
<div class="repeat-layout"><aside class="repeat-controls"><h3>Repeat plot controls</h3>
<label for="repeat-min-length">Minimum alignment length (bp)</label><input id="repeat-min-length" type="number" min="0" step="1" value="{DEFAULT_REPEAT_DISPLAY_BP}">
<label for="repeat-min-identity">Minimum identity (%)</label><input id="repeat-min-identity" type="number" min="0" max="100" step="0.1" value="0">
<label for="repeat-orientation">Orientation</label><select id="repeat-orientation"><option value="all">Direct and inverted</option><option value="direct">Direct only</option><option value="inverted">Inverted only</option></select>
<h3>Legend</h3><p class="small"><span class="swatch repeat-direct"></span>Direct repeat (+)<br><span class="swatch repeat-inverted"></span>Inverted repeat (−)</p>
<p class="small muted">Opacity ranges from 0.2 at 80% identity to 1 at 100%, clamped outside that range. Hover over a line for coordinates, length, identity and evidence source. Each retained pair is shown once; reciprocal hits are not mirrored.</p>
<p class="small muted">Dashed gray diagonal: identity guide only, excluded from alignment counts. Both axes use 0-based contig boundaries, with units shown in the axis titles; intervals are half-open.</p>
<p class="small muted">The initial 5 kb cutoff emphasizes long matches in both plots; it is a display preference, not a paper-defined alarm. Shorter matches remain in the data. The paper's repeat-rich-circle screen uses short circles and the fraction covered by repeats, independently of this filter.</p>
<button id="save-repeat-svg">Save repeat SVG</button><p id="repeat-visible-count" class="small" aria-live="polite"></p>
<h3>Retained-hit statistics</h3><dl class="repeat-stats"><dt>Candidate observations before deduplication</dt><dd>{}</dd><dt>Representative alignments</dt><dd>{}</dd><dt>Direct / inverted</dt><dd>{} / {}</dd><dt>Alignment length, min–max</dt><dd>{}</dd><dt>Mean alignment length</dt><dd>{}</dd><dt>Identity, min–max</dt><dd>{}</dd><dt>Mean identity</dt><dd>{}</dd><dt>Repeat families</dt><dd>{}</dd><dt>Resolved / unresolved families</dt><dd>{} / {}</dd><dt>Maximum observed distinct loci</dt><dd>{}</dd></dl>
<p class="small repeat-detail-status">{}</p>"##,
        number(repeats, "alignment_candidates") as usize,
        number(stats, "alignment_count") as usize,
        number(stats, "direct_alignment_count") as usize,
        number(stats, "inverted_alignment_count") as usize,
        length_range,
        mean_length,
        identity_range,
        percent(&stats["mean_identity"]),
        number(stats, "family_count") as usize,
        number(stats, "resolved_family_count") as usize,
        number(stats, "unresolved_family_count") as usize,
        stats["max_observed_copy_count"]
            .as_u64()
            .map_or_else(|| "Unresolved".into(), |v| v.to_string()),
        escape_html(status),
    );
    if truncated {
        html.push_str("<p class=\"small caution\">Alignment detail limit reached. Statistics and families describe retained representative hits.</p>");
    }
    if !complete {
        html.push_str("<p class=\"small caution\">Partial detail search. A blank plot does not establish absence of repeats.</p>");
    }
    if repeats["search_exhaustive"].as_bool() != Some(true) {
        html.push_str("<p class=\"small muted\">Repeat discovery is not exhaustive. Sequence similarity and observed loci do not establish biological copy number or an assembly error.</p>");
    }
    html.push_str("<p class=\"small\"><a href=\"../repeat_alignments.tsv\">Alignments TSV</a> · <a href=\"../repeat_families.tsv\">Families TSV</a> · <a href=\"../repeat_summary.tsv\">Summary TSV</a></p></aside><div class=\"repeat-results\"><div class=\"repeat-dotplot\">");
    html.push_str(&repeat_dotplot_svg(data));
    html.push_str("</div><p class=\"small muted\">Only this contig is shown. Display filters change the plotted retained alignments; statistics and families remain unfiltered.</p><section class=\"evidence-group\"><h3>Repeat families and observed loci</h3>");
    let families = array(repeats, "families");
    if families.is_empty() {
        html.push_str("<p class=\"small muted\">No repeat families retained. See the search status before interpreting an empty result.</p>");
    } else {
        html.push_str("<p class=\"small muted\">Locus strands are relative to the family's leftmost representative. The longest alignment is not an inferred repeat-unit length; see the assessment for unresolved overlap or tandem structure.</p><table><thead><tr><th>Family</th><th>Longest alignment (bp)</th><th>Identity range</th><th>Observed distinct loci</th><th>Loci [start, end), strand</th><th>Assessment</th></tr></thead><tbody>");
        for family in families {
            let loci = array(family, "loci")
                .iter()
                .map(|locus| {
                    format!(
                        "[{}, {}), {}",
                        number(locus, "start") as usize,
                        number(locus, "end") as usize,
                        escape_html(locus["strand"].as_str().unwrap_or("?"))
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            let _ = write!(
                html,
                "<tr><td>{}</td><td>{}</td><td>{}–{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                number(family, "id") as usize,
                number(family, "repeat_length") as usize,
                percent(&family["min_identity"]),
                percent(&family["max_identity"]),
                family["observed_copy_count"]
                    .as_u64()
                    .map_or_else(|| "Unresolved".into(), |v| v.to_string()),
                loci,
                escape_html(family["status"].as_str().unwrap_or("Unresolved")),
            );
        }
        html.push_str("</tbody></table>");
    }
    html.push_str("</section></div></div></section>");
    html
}

fn repeat_dotplot_svg(data: &Value) -> String {
    let boundary_length = data["contig"]["length"]
        .as_u64()
        .unwrap_or_else(|| number(&data["contig"], "length").max(0.0).floor() as u64);
    let length = boundary_length.max(1) as f64;
    let (unit, scale) = [
        ("Eb", 1_000_000_000_000_000_000u64),
        ("Pb", 1_000_000_000_000_000),
        ("Tb", 1_000_000_000_000),
        ("Gb", 1_000_000_000),
        ("Mb", 1_000_000),
        ("kb", 1_000),
        ("bp", 1),
    ]
    .into_iter()
    .find(|&(_, scale)| boundary_length >= scale)
    .unwrap_or(("bp", 1));
    let x = |p: f64| 64.0 + 512.0 * p / length;
    let y = |p: f64| 576.0 - 512.0 * p / length;
    let mut svg = String::from(
        r##"<svg id="repeat-dotplot" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="repeat-dotplot-title" viewBox="-80 -40 720 720" width="720" height="720"><rect class="repeat-plot-background" x="-80" y="-40" width="720" height="720" fill="white"/>"##,
    );
    let contig_id = data["contig"]["id"].as_str().unwrap_or("");
    let title = if contig_id.is_empty() {
        "Within-contig self-alignment".to_owned()
    } else {
        format!("Self-alignment: {contig_id}")
    };
    let visible_title = if title.chars().count() > 48 {
        format!("{}…", title.chars().take(47).collect::<String>())
    } else {
        title.clone()
    };
    let _ = write!(
        svg,
        r##"<title id="repeat-dotplot-title">{}; direct and inverted repeats</title><text class="repeat-plot-title" data-contig-id="{}" x="320" y="28" text-anchor="middle" fill="#23364a" font-family="sans-serif" font-size="13">{}</text><path d="M64 576L576 64" fill="none" stroke="#9aa7b2" stroke-dasharray="5 5"><title>Identity guide only; not an alignment</title></path><g class="repeat-axes" data-export-axes="true" fill="#526677" font-family="sans-serif" font-size="11"><path class="repeat-axis-lines" d="M64 64V576H576" fill="none" stroke="#526677"/>"##,
        escape_html(&title),
        escape_html(contig_id),
        escape_html(&visible_title),
    );
    let mut previous = None;
    for tick in 0..=4 {
        // Integer boundary ticks avoid rounded duplicate labels on tiny
        // contigs. The exact bp value remains available even for scaled axes.
        let position = (u128::from(boundary_length) * tick / 4) as u64;
        if previous == Some(position) {
            continue;
        }
        previous = Some(position);
        let p = position as f64;
        let label = if scale == 1 {
            position.to_string()
        } else {
            format!("{:.3}", p / scale as f64)
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_owned()
        };
        let _ = write!(
            svg,
            r##"<path class="repeat-axis-tick" data-axis="query" data-position-bp="{position}" d="M{:.3} 576v6" fill="none" stroke="#526677"/><path class="repeat-axis-tick" data-axis="target" data-position-bp="{position}" d="M64 {:.3}h-6" fill="none" stroke="#526677"/><text class="repeat-axis-label" data-axis="query" data-position-bp="{position}" x="{:.3}" y="602" text-anchor="middle">{label}<title>{position} bp</title></text><text class="repeat-axis-label" data-axis="target" data-position-bp="{position}" x="52" y="{:.3}" text-anchor="end">{label}<title>{position} bp</title></text>"##,
            x(p),
            y(p),
            x(p),
            y(p) + 4.0,
        );
    }
    let _ = write!(
        svg,
        r##"<text class="repeat-axis-title" data-axis="query" x="320" y="632" text-anchor="middle" font-size="12">Query contig position ({unit})</text><text class="repeat-axis-title" data-axis="target" transform="translate(-36 320) rotate(-90)" text-anchor="middle" font-size="12">Target contig position ({unit})</text><text class="repeat-axis-origin" x="320" y="48" text-anchor="middle" font-size="10">0-based boundary coordinates; tick labels in {unit}</text></g><g id="repeat-hit-lines" stroke-width="2" stroke-linecap="round">"##,
    );
    let mut retained = 0;
    let mut displayed = 0;
    for hit in array(&data["repeats"], "alignments") {
        let (qs, qe, ts, te) = (
            number(hit, "query_start"),
            number(hit, "query_end"),
            number(hit, "target_start"),
            number(hit, "target_end"),
        );
        let Some(identity) = hit["identity"]
            .as_f64()
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        else {
            continue;
        };
        let inverted = hit["strand"].as_str() == Some("-");
        if qs < 0.0
            || ts < 0.0
            || qs >= qe
            || ts >= te
            || qe > boundary_length as f64
            || te > boundary_length as f64
            || (!inverted && qs == ts && qe == te)
        {
            continue;
        }
        let (orientation, color) = if inverted {
            ("inverted", "#8753a5")
        } else {
            ("direct", "#167d8d")
        };
        let title = format!(
            "{} repeat; query [{qs:.0}, {qe:.0}); target [{ts:.0}, {te:.0}); {} bp; {:.2}% identity; source: {}; family: {}",
            if inverted { "Inverted" } else { "Direct" },
            number(hit, "alignment_length") as usize,
            identity * 100.0,
            hit["source"].as_str().unwrap_or("unknown"),
            hit["family_id"]
                .as_u64()
                .map_or_else(|| "unresolved".into(), |v| v.to_string()),
        );
        let hidden = if number(hit, "alignment_length") < DEFAULT_REPEAT_DISPLAY_BP as f64 {
            " style=\"display:none\""
        } else {
            displayed += 1;
            ""
        };
        let _ = write!(
            svg,
            r##"<line class="repeat-hit" data-aligned-bases="{}" data-identity="{identity:.9}" data-orientation="{orientation}" x1="{:.3}" y1="{:.3}" x2="{:.3}" y2="{:.3}" stroke="{color}" stroke-opacity="{:.3}"{hidden}><title>{}</title></line>"##,
            number(hit, "alignment_length") as usize,
            x(qs),
            y(if inverted { te } else { ts }),
            x(qe),
            y(if inverted { ts } else { te }),
            0.2 + 0.8 * ((identity - 0.8) / 0.2).clamp(0.0, 1.0),
            escape_html(&title),
        );
        retained += 1;
    }
    svg.push_str("</g>");
    if retained == 0 {
        svg.push_str("<text x=\"320\" y=\"310\" text-anchor=\"middle\" fill=\"#526677\" font-family=\"sans-serif\" font-size=\"13\">No retained off-diagonal alignments</text>");
    } else {
        let hidden = if displayed > 0 {
            " style=\"display:none\""
        } else {
            ""
        };
        let _ = write!(
            svg,
            "<text class=\"repeat-filter-empty\" x=\"320\" y=\"310\" text-anchor=\"middle\" fill=\"#526677\" font-family=\"sans-serif\" font-size=\"13\"{hidden}>No alignments meet the display filter</text>"
        );
    }
    svg.push_str("</svg>");
    svg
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

fn long_repeat_spans(data: &Value) -> Vec<(f64, f64)> {
    let length = number(&data["contig"], "length");
    let mut spans = Vec::new();
    for hit in array(&data["repeats"], "alignments") {
        if number(hit, "alignment_length") < DEFAULT_REPEAT_DISPLAY_BP as f64 {
            continue;
        }
        let (qs, qe, ts, te) = (
            number(hit, "query_start"),
            number(hit, "query_end"),
            number(hit, "target_start"),
            number(hit, "target_end"),
        );
        if hit["identity"]
            .as_f64()
            .is_none_or(|identity| !identity.is_finite() || !(0.0..=1.0).contains(&identity))
            || qs < 0.0
            || ts < 0.0
            || qs >= qe
            || ts >= te
            || qe > length
            || te > length
            || (hit["strand"].as_str() != Some("-") && qs == ts && qe == te)
        {
            continue;
        }
        spans.extend([(qs, qe), (ts, te)]);
    }
    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (start, end) in spans {
        if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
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
    // A bin pools endpoints at unrelated positions. Keep this context separate
    // from exact-site warnings, hidden even before JavaScript runs or on export.
    svg.push_str(r##"</g><g data-signal="clip-context" style="display:none" fill="#778391" opacity="0.12">"##);
    for bin in bins.iter().filter(|b| number(b, "clipped_reads") > 0.0) {
        let _ = write!(
            svg,
            r##"<rect x="{:.3}" y="348" width="{:.3}" height="24"><title>Raw context only: {:.0} distinct reads with endpoints anywhere in this bin; not an exact-site clipping fraction</title></rect>"##,
            x(number(bin, "start")),
            x(number(bin, "end")) - x(number(bin, "start")),
            number(bin, "clipped_reads")
        );
    }
    svg.push_str(r##"</g><g data-signal="clips"><g stroke="#c36a10" stroke-width="2">"##);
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
    for (start, end) in long_repeat_spans(data) {
        let _ = write!(
            svg,
            r##"<rect x="{:.3}" y="508" width="{:.3}" height="24"><title>Repeat alignment at least 5 kb: {:.0}–{:.0}</title></rect>"##,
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
.swatch.clip-context{background:#778391;opacity:.35}
.repeat-inspection{margin:28px 0;padding-top:22px;border-top:1px solid #d7e1ea}.repeat-layout{display:grid;grid-template-columns:210px minmax(0,1fr);gap:24px}.repeat-controls{padding:16px;background:#f6f9fc;border:1px solid #d7e1ea;border-radius:6px;align-self:start}.repeat-controls h3{font-size:.95rem;margin:20px 0 10px}.repeat-controls h3:first-child{margin-top:0}.repeat-results{min-width:0}.repeat-dotplot{max-width:760px;margin:0 auto}.repeat-dotplot svg{display:block;width:100%;height:auto;aspect-ratio:1}.repeat-direct{background:#167d8d}.repeat-inverted{background:#8753a5}.repeat-hit{cursor:help}.repeat-hit:hover{stroke-width:4;stroke-opacity:1}.repeat-stats{font-size:.82rem;line-height:1.4;margin:0}.repeat-stats dt{color:#53667a;margin-top:9px}.repeat-stats dd{margin:2px 0 0;font-weight:600}.repeat-detail-status{overflow-wrap:anywhere}@media(max-width:850px){.repeat-layout{grid-template-columns:1fr}.repeat-controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 14px}.repeat-controls h3,.repeat-controls p,.repeat-controls dl,.repeat-controls button{grid-column:1/-1}.repeat-controls label{grid-column:1}.repeat-controls input,.repeat-controls select{grid-column:2;align-self:center}.repeat-stats{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);column-gap:10px}.repeat-stats dt,.repeat-stats dd{margin-top:7px}.repeat-stats dd{text-align:right}}@media print{.repeat-controls input,.repeat-controls select,.repeat-controls button{display:none}.repeat-layout{grid-template-columns:210px minmax(0,1fr)}}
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
 if(c.repeat_alignment_count)b+='<span class="badge">'+n(c.repeat_alignment_count)+' repeat alignments · '+n(c.repeat_family_count)+' families</span>';
 if(c.rp_flag)b+='<span class="badge rp">RP circle</span>';
 if(c.circular===null)b+='<span class="badge unknown">Circular status unknown</span>';return b;
}
function choose(c){selected=c.index;el('viewer').src='contigs/'+String(c.index).padStart(8,'0')+'.html';document.querySelectorAll('.contig-button').forEach(b=>b.setAttribute('aria-current',String(Number(b.dataset.index)===selected)));}
function signal(c,f){return f==='all'||f==='gap'&&c.gaps>0||f==='clip'&&(c.clips>0||c.unsupported_junctions>0)||f==='variant'&&variantCount(c)>0||f==='confident'&&confidentCount(c)>0||f==='ambiguous'&&c.ambiguous_variant_sites>0||f==='raw'&&c.raw_variant_flags>0||f==='observed'&&(c.snvs>0||c.small_indels>0)||f==='chimera'&&c.chimera_flag||f==='breakpoint'&&c.breakpoints>0||f==='repeat'&&c.repeat_flag||f==='self-repeat'&&c.repeat_alignment_count>0||f==='incomplete'&&c.repeat_partial||f==='rp'&&c.rp_flag||f==='unknown'&&c.circular===null;}
function render(){let q=el('search').value.toLowerCase(), f=el('signal-filter').value;let rows=all.filter(c=>c.id.toLowerCase().includes(q)&&(!el('flagged').checked||count(c)>0)&&signal(c,f));const s=el('sort').value;rows.sort((a,b)=>s==='name'?a.id.localeCompare(b.id):s==='depth'?b.depth-a.depth||a.index-b.index:s==='length'?b.length-a.length||a.index-b.index:count(b)-count(a)||b.length-a.length||a.index-b.index);el('shown').textContent=n(rows.length)+' of '+n(all.length)+' contigs'+(rows.length>limit?' · showing first '+n(limit):'');el('contig-list').innerHTML=rows.slice(0,limit).map(c=>'<button class="contig-button" data-index="'+c.index+'" aria-current="'+(c.index===selected)+'"><strong>'+esc(c.id)+'</strong><span>'+n(c.length)+' bp · '+c.depth.toFixed(1)+'× · '+(typeof c.gc_fraction==='number'?(100*c.gc_fraction).toFixed(1)+'% GC · ':'')+(c.circular===null?'unknown':c.circular?'circular':'linear')+'</span><span class="badges">'+badges(c)+'</span></button>').join('');el('more').hidden=rows.length<=limit;el('contig-list').querySelectorAll('button').forEach(b=>b.onclick=()=>choose(all[Number(b.dataset.index)]));if(selected<0&&rows.length)choose(rows[0]);}
el('dataset').textContent=n(meta.input_reads)+' reads · '+n(meta.assembly_bases)+' assembled bases · '+n(all.filter(c=>count(c)>0).length)+' flagged contigs';
const methods=el('method-details');const policy=document.createElement('p');policy.textContent=meta.coverage_policy||'';methods.appendChild(policy);for(const note of meta.notes||[]){const p=document.createElement('p');p.textContent=note;methods.appendChild(p);}if(typeof meta.paper==='string'&&/^https:\/\//.test(meta.paper)){const a=document.createElement('a');a.href=meta.paper;a.textContent='Paper';a.target='_blank';a.rel='noreferrer';methods.appendChild(a);}const conf=document.createElement('pre');conf.textContent=JSON.stringify(meta.config,null,2);methods.appendChild(conf);
for(const id of ['search','flagged','signal-filter','sort'])el(id).addEventListener(id==='search'?'input':'change',()=>{if(id==='signal-filter'&&['ambiguous','raw','observed','self-repeat'].includes(el(id).value))el('flagged').checked=false;limit=200;render();});el('more').onclick=()=>{limit+=200;render();};render();if(!all.length)el('shown').textContent='No contigs are available.';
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
if(String(repeats.status||'').startsWith('partial:')||repeats.detail_complete===false)badges+='<span class="badge unknown">Repeat search incomplete</span>';
if(rp.flag)badges+='<span class="badge rp">RP circle · '+n(rp.family_count)+' families</span>';
if(data.circular_status===null)badges+='<span class="badge unknown">Circular flags not assessed · topology unknown</span>';
if(!badges)badges='<span class="badge">No screening flag</span>';el('flag-badges').innerHTML=badges;
el('variant-confidence-status').textContent='All retained mappings: '+n(flagCount)+' minority / unsupported sites or alleles. Secondary reference and alternate alignment records both contribute. '+(confidenceEligible?'Optional mapping-confident subset: '+n(confidentFlagCount)+' corroborated disagreements. ':'Only the optional mapping-confidence tier is unassessed; all-mapping counts and flags remain active. ')+(variants.mapping_confidence_note||'The optional tier uses unique unconflicted nonsecondary MAPQ ≥10 source-read votes. Neither view confirms an assembly error.');
const max=Number(svg.dataset.maxDepth||1);document.querySelector('.depth-max').textContent=n(max)+'×';document.querySelector('.depth-half').textContent=n(max/2)+'×';
function view(a,b){let width=Math.min(len,Math.max(1,b-a));a=Math.max(0,Math.min(len-width,a));first=a;last=a+width;svg.setAttribute('viewBox',(1000*first/len)+' 0 '+(1000*width/len)+' '+plotHeight);el('from').value=Math.floor(first)+1;el('to').value=Math.min(len,Math.ceil(last));el('view-range').textContent='Bases '+n(Math.floor(first)+1)+'–'+n(Math.ceil(last))+' · '+n(Math.ceil(width))+' bp shown';el('x-axis').innerHTML=Array.from({length:5},(_,i)=>'<span>'+n(Math.min(len,Math.floor(first+(width-1)*i/4)+1))+'</span>').join('');}
function focus(a,b){let width=Math.max(100,b-a);view((a+b)/2-width*.7,(a+b)/2+width*.7);shell.scrollIntoView({block:'nearest',behavior:'smooth'});}
function zoom(factor,center=(first+last)/2){const width=last-first, left=(center-first)/width,newWidth=width*factor;view(center-newWidth*left,center+newWidth*(1-left));}
el('apply').onclick=()=>{const a=Number(el('from').value),b=Number(el('to').value);if(Number.isFinite(a)&&Number.isFinite(b)&&a>=1&&b>=a)view(a-1,b);};el('reset').onclick=()=>view(0,len);el('zoom-in').onclick=()=>zoom(.5);el('zoom-out').onclick=()=>zoom(2);el('pan-left').onclick=()=>view(first-(last-first)*.4,last-(last-first)*.4);el('pan-right').onclick=()=>view(first+(last-first)*.4,last+(last-first)*.4);
for(const control of document.querySelectorAll('[data-track]')){control.onchange=()=>{const g=svg.querySelector('[data-signal="'+control.dataset.track+'"]');if(g)g.style.display=control.checked?'':'none';};control.onchange();}
function findBin(list,pos){let lo=0,hi=list.length;while(lo<hi){let m=(lo+hi)>>1;if(list[m].end<=pos)lo=m+1;else hi=m;}const b=list[lo];return b&&b.start<=pos&&pos<b.end?b:null;}
function coordinate(e){const r=shell.getBoundingClientRect();return Math.max(first,Math.min(last,first+(e.clientX-r.left)/r.width*(last-first)));}
shell.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY>0?1.25:.8,coordinate(e));},{passive:false});
shell.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={x:e.clientX,a:first,b:last};shell.setPointerCapture(e.pointerId);shell.classList.add('dragging');});
shell.addEventListener('pointerup',()=>{drag=null;shell.classList.remove('dragging');});shell.addEventListener('pointercancel',()=>{drag=null;shell.classList.remove('dragging');});
shell.addEventListener('pointermove',e=>{if(drag){const d=(e.clientX-drag.x)/shell.getBoundingClientRect().width*(drag.b-drag.a);view(drag.a-d,drag.b-d);return;}
 const pos=Math.min(len-1,Math.floor(coordinate(e))),b=findBin(bins,pos),g=findBin(gcBins,pos),v=findBin(variantBins,pos),cross=el('crosshair');cross.setAttribute('d','M'+(1000*pos/len)+' 0V'+plotHeight);cross.setAttribute('visibility','visible');let text='Base '+n(pos+1);
 if(b)text+='\nDepth bin '+n(b.start+1)+'–'+n(b.end)+': mean '+Number(b.mean_depth||0).toFixed(2)+'×; min–max '+n(b.min_depth)+'–'+n(b.max_depth)+'×';
 if(g)text+='\nGC '+pct(g.gc_fraction)+' in '+n(g.start+1)+'–'+n(g.end)+' ('+n(g.canonical_bases)+' canonical bases)';
 if(el('show-raw-clips').checked&&b&&b.clipped_reads)text+='\nRaw context: '+n(b.clipped_reads)+' reads with endpoints anywhere in this bin (not an exact-site clipping fraction)';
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
let details=[['Whole-contig GC',pct(structure.gc_fraction)+'; denominator is canonical A/C/G/T only.'],['GC display',n(gcBins.length)+' windows on a fixed 0–100% axis; undefined windows are gaps. GC and depth use independent display bins on aligned coordinates.'],['Chimera assessment',chimera.status||'Not assessed'],['Chimera method',chimera.method||'Not assessed'],['Taxonomy','Not assessed. GC or coverage shifts alone do not establish a taxonomic chimera. Multi-copy single-copy-gene screening is also not assessed; RP hits are a separate circle-specific check.'],['Mapping-confidence status',variants.mapping_confidence_status||'Not assessed'],['Mapping-confidence scope',variants.mapping_confidence_scope||'The optional tier requires nonsecondary MAPQ ≥10 votes at callable depth ≥10 to corroborate the raw disagreement.'],['Mapping-confidence note',variants.mapping_confidence_note||'Mapping confidence does not establish an assembly error. Base qualities and strand balance are not filtered.'],['Default variant disagreements',n(flagCount)+' all-retained-mapping minority or unsupported sites or alleles. Secondary and low-MAPQ records remain included. The optional confidence annotation does not suppress these flags.'],['Mapping-confident unsupported',n(confidenceEligible?variants.mapping_confident_unsupported_snvs:0)+' SNVs; '+n(confidenceEligible?variants.mapping_confident_unsupported_indels:0)+' small indels.'],['Mapping-confident minority',n(confidenceEligible?variants.mapping_confident_minority_snvs:0)+' SNVs; '+n(confidenceEligible?variants.mapping_confident_minority_indels:0)+' small indels.'],['All retained mappings','Alignment-record allele evidence includes primary, supplementary and secondary mappings without a MAPQ or base-quality filter. Minority evidence may reflect strain mixture, ambiguous mapping or read error. This is an adaptation of the paper workflow, not a bit-identical anvi’o reproduction.'],['Variant support unit',supportUnit(variants.support_unit||'alignment_records_with_circular_index_copy_deduplication')],['Optional confidence support unit',supportUnit(variants.confident_support_unit||'unique_unconflicted_source_reads')],['Coverage and variant depth','The coverage track counts distinct source-read unions. Variant allele depth counts retained alignment observations, so multiple mappings can increase variant depth above plotted coverage. Circular index-copy-equivalent placements count once.'],['All-mapping observed small variants',n(variants.snv_sites)+' SNV sites; '+n(variants.indel_sites)+' indel alleles. Pale bars include low-depth alternatives.'],['All-mapping reference unsupported',n(variants.unsupported_snvs)+' SNVs; '+n(variants.unsupported_indels)+' small indels.'],['All-mapping reference minority',n(variants.minority_snvs)+' SNVs; '+n(variants.minority_indels)+' small indels.'],['All-mapping variant support rule','Callable depth at least '+n(variants.min_callable_depth||10)+'; reference unsupported means zero reference support, reference minority means reference support below 50%, while ≥50% is reference supported. Small indels are 1–'+n(variants.max_indel_length||50)+' bp. No base-quality filter; repetitive/alternative alignments may be ambiguous.'],['All-mapping callable positions',n(variants.callable_bases)+' bases with callable support; '+n(variants.low_depth_sites)+' observed sites below callable depth; '+n(variants.unassessed_sites)+' ambiguous or unassessed sites.'],['All-mapping unsupported variant rate',Number(variants.unsupported_per_mb_assembly||0).toFixed(2)+' SNV sites + indel alleles per Mb of assembly; '+(variants.unsupported_per_mb_callable==null?'SNV callable-base rate not assessed':Number(variants.unsupported_per_mb_callable).toFixed(2)+' SNV sites per Mb of callable bases')],['All-mapping minority variant rate',Number(variants.minority_per_mb_assembly||0).toFixed(2)+' SNV sites + indel alleles per Mb of assembly; '+(variants.minority_per_mb_callable==null?'SNV callable-base rate not assessed':Number(variants.minority_per_mb_callable).toFixed(2)+' SNV sites per Mb of callable bases')],['Alignment observations and ambiguity','Reference and alternate alleles from different retained alignments of the same read both contribute. Other-allele alignment records contribute to callable depth. Indel alignment records without sufficient anchors are shown separately. Conflicting-read counts describe unique source reads with incompatible placements; they are a separate diagnostic and are not added to the alignment-record denominator. Optional confidence annotations use only unique unconflicted source-read votes.'],['Reference fraction interval','Nominal Wilson 95% intervals describe the observed alignment-record fraction. Alternative mappings from a source read are not independent. These intervals are not calibrated confidence intervals for an assembly error and do not model read error or strain mixture.'],['Mapping-confident gene impact',n((variants.mapping_confident_affected_genes||[]).length)+' predicted genes overlap a mapping-confident disagreement; this remains a candidate signal, not proven loss of function.'],['Mapping-confident potential frameshift genes',n((variants.mapping_confident_frameshift_genes||[]).length)+' genes overlap a mapping-confident non-triplet indel.'],['All-mapping gene impact',n((variants.affected_genes||[]).length)+' predicted genes overlap reference-minority or unsupported variants; predicted overlap does not prove loss of function.'],['All-mapping unsupported-variant genes',n((variants.unsupported_genes||[]).length)+' genes overlap a reference-unsupported site.'],['All-mapping minority-variant genes',n((variants.minority_genes||[]).length)+' genes overlap a reference-minority site.'],['All-mapping potential frameshift genes',n((variants.frameshift_genes||[]).length)+' genes overlap a reference-minority or unsupported indel whose length is not divisible by 3; this is a predicted coding effect, not a proven disrupted gene.'],['Repeat assessment',repeats.status||'Not assessed'],['Repeat-covered fraction',(Number(repeats.repeat_fraction||0)*100).toFixed(2)+'% ('+n(repeats.repeat_bases)+' bp)'],['RP assessment',rp.status||'Not assessed'],['Distinct RP families',n(rp.family_count)],['Circular status',data.circular_status===null?'Unknown; circular flags cannot be established':data.circular_status?'Circular':'Linear'],['Display resolution',bins.length?n(bins.length)+' depth bins. Zoom does not reconstruct within-bin values.':'No depth display bins available.'],['Clipping display','Solid orange ticks identify flagged exact sites; dashed ticks identify conservative unsupported junctions. Raw endpoint bins are optional, initially hidden gray context; pooled bin counts are not exact-site clipping fractions.'],['Breakpoint display','Gray markers summarize structural read evidence, including large indels; they are not confirmed bad joins. Red identifies the stricter possible-chimera heuristic. Both are visible by default.'],['Coordinates','Viewer: 1-based inclusive; JSON and TSV: 0-based half-open. Circular deletion ends may exceed contig length in JSON/TSV; this viewer wraps those regions across the origin.'],['Interpretation','Candidate signals. This report does not establish assembly correctness or assess strain phasing.']];el('assessment-details').innerHTML=details.map(([k,v])=>'<div class="assessment-line"><strong>'+esc(k)+': </strong>'+esc(v)+'</div>').join('');
const repeatPlot=el('repeat-dotplot'),repeatLines=Array.from(repeatPlot.querySelectorAll('.repeat-hit'));
let appliedRepeatFilter={minLength:0,minIdentity:0,orientation:'all'};
function filterRepeatPlot(){
 const numeric=value=>Number.isFinite(Number(value))?Number(value):0;
 const minLength=Math.max(0,numeric(el('repeat-min-length').value)),minIdentity=Math.max(0,Math.min(100,numeric(el('repeat-min-identity').value)))/100,orientation=el('repeat-orientation').value;let shown=0;
 appliedRepeatFilter={minLength,minIdentity,orientation};
 for(const line of repeatLines){const visible=Number(line.dataset.alignedBases)>=minLength&&Number(line.dataset.identity)>=minIdentity&&(orientation==='all'||line.dataset.orientation===orientation);line.style.display=visible?'':'none';if(visible)shown++;}
 const empty=repeatPlot.querySelector('.repeat-filter-empty');if(empty)empty.style.display=shown?'none':'';
 el('repeat-visible-count').textContent=n(shown)+' of '+n(repeatLines.length)+' retained alignments shown.';
 const overview=svg.querySelector('[data-signal="repeats"]');
 if(overview){
  const spans=[];
  for(const hit of repeats.alignments||[]){
   const qs=Number(hit.query_start),qe=Number(hit.query_end),ts=Number(hit.target_start),te=Number(hit.target_end),identity=Number(hit.identity),dir=hit.strand==='-'?'inverted':'direct';
   if(!(Number(hit.alignment_length)>=minLength)||typeof hit.identity!=='number'||!Number.isFinite(identity)||identity<minIdentity||identity>1||orientation!=='all'&&orientation!==dir||![qs,qe,ts,te].every(Number.isFinite)||qs<0||ts<0||qs>=qe||ts>=te||qe>len||te>len||dir==='direct'&&qs===ts&&qe===te)continue;
   spans.push([qs,qe],[ts,te]);
  }
  spans.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);const merged=[];
  for(const span of spans){const last=merged[merged.length-1];if(last&&span[0]<=last[1])last[1]=Math.max(last[1],span[1]);else merged.push(span.slice());}
  overview.innerHTML='';
  for(const [a,b] of merged){const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');for(const [key,value] of Object.entries({x:1000*a/len,y:508,width:1000*(b-a)/len,height:24}))rect.setAttribute(key,value);const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent='Repeat alignment positions '+n(a+1)+'–'+n(b)+'; display minimum '+n(minLength)+' bp';rect.appendChild(title);overview.appendChild(rect);}
 }
}
for(const id of ['repeat-min-length','repeat-min-identity'])el(id).addEventListener('input',filterRepeatPlot);el('repeat-orientation').addEventListener('change',filterRepeatPlot);filterRepeatPlot();
el('save-repeat-svg').onclick=()=>{
 const copy=repeatPlot.cloneNode(true);for(const [key,value] of Object.entries({viewBox:'-80 -40 720 760',width:720,height:760}))copy.setAttribute(key,value);
 const background=copy.querySelector('.repeat-plot-background');if(background)for(const [key,value] of Object.entries({x:-80,y:-40,width:720,height:760}))background.setAttribute(key,value);
 copy.querySelectorAll('.repeat-hit').forEach(line=>{if(line.style.display==='none')line.remove();});
 for(const [x,color,label] of [[64,'#167d8d','Direct (+)'],[220,'#8753a5','Inverted (−)']]){svgNode(copy,'line',{x1:x,y1:650,x2:x+24,y2:650,stroke:color,'stroke-width':3});svgNode(copy,'text',{x:x+32,y:654,'font-family':'sans-serif','font-size':12},label);}
 svgNode(copy,'text',{x:-36,y:688,'font-family':'sans-serif','font-size':11},'Opacity 0.2–1: 80–100% identity (clamped). Dashed diagonal: guide only; not exhaustive.');
 svgNode(copy,'text',{x:-36,y:710,'font-family':'sans-serif','font-size':10},'Display minimum '+n(appliedRepeatFilter.minLength)+' bp; '+(100*appliedRepeatFilter.minIdentity).toFixed(1)+'% identity; '+appliedRepeatFilter.orientation+'; '+el('repeat-visible-count').textContent.split(' retained')[0]+' retained pairs shown.');
 saveSvg(copy,'contig-self-alignment.svg');
};
// Export axes in a fixed outer canvas. The nested signal SVG keeps the current
// genomic viewBox; zooming therefore cannot stretch or crop labels and titles.
const svgNs='http://www.w3.org/2000/svg';
function svgNode(parent,tag,attrs={},text=null){const node=document.createElementNS(svgNs,tag);for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);if(text!==null)node.textContent=text;if(parent)parent.appendChild(node);return node;}
function saveSvg(copy,filename){const blob=new Blob([new XMLSerializer().serializeToString(copy)],{type:'image/svg+xml'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function signalExport(){
 const left=215,top=64,width=1000,bottom=top+plotHeight;
 const out=svgNode(null,'svg',{xmlns:svgNs,width:1250,height:850,viewBox:'0 0 1250 850',role:'img','aria-label':'Read support and diagnostic evidence for '+c.id});
 svgNode(out,'rect',{width:1250,height:850,fill:'white'});
 svgNode(out,'title',{},c.id+' — bases '+n(Math.floor(first)+1)+'–'+n(Math.ceil(last)));
 const labels=svgNode(out,'g',{'font-family':'sans-serif','font-size':12,fill:'#23364a'});
 svgNode(labels,'text',{x:left,y:26,'font-size':17,'font-weight':600},c.id+' — read support and diagnostic evidence');
 svgNode(labels,'text',{x:left,y:46},'Bases '+n(Math.floor(first)+1)+'–'+n(Math.ceil(last))+'; enabled tracks and selected region');
 const copy=svg.cloneNode(true),cross=copy.querySelector('#crosshair');if(cross)cross.remove();
 for(const [key,value] of Object.entries({x:left,y:top,width,height:plotHeight,overflow:'hidden',preserveAspectRatio:'none'}))copy.setAttribute(key,value);
 out.appendChild(copy);
 const axes=svgNode(out,'g',{'data-export-axes':'signal','font-family':'sans-serif','font-size':12,fill:'#23364a'});
 const line=(x1,y1,x2,y2)=>svgNode(axes,'line',{x1,y1,x2,y2,stroke:'#526677','stroke-width':1});
 const tick=(y,text)=>{line(left-6,top+y,left,top+y);svgNode(axes,'text',{x:left-10,y:top+y+4,'text-anchor':'end'},text);};
 const axis=(a,b)=>line(left,top+a,left,top+b);
 const visible=name=>{const g=svg.querySelector('[data-signal="'+name+'"]');return Boolean(g)&&g.style.display!=='none';};
 if(visible('coverage')){axis(10,165);for(const [y,value] of [[10,max],[87.5,max/2],[165,0]])tick(y,n(value));svgNode(axes,'text',{transform:'translate(74 '+(top+87.5)+') rotate(-90)','text-anchor':'middle'},'Depth (distinct reads)');}
 if(visible('gc')){axis(190,290);for(const [y,value] of [[190,100],[240,50],[290,0]])tick(y,value+'%');svgNode(axes,'text',{transform:'translate(74 '+(top+240)+') rotate(-90)','text-anchor':'middle'},'GC content (%)');}
 for(const [name,y,title] of [['snvs',452,'SNV sites/bin'],['indels',492,'Indel alleles/bin']])if(visible(name)){const g=svg.querySelector('[data-signal="'+name+'"]'),count=Number(g.dataset.maxCount)||1;axis(y-27,y);tick(y-27,n(count));tick(y,'0');svgNode(axes,'text',{x:left-76,y:top+y-10,'text-anchor':'end','font-size':11},title);}
 for(const [names,y,title] of [[['gaps'],320,'Zero depth'],[['clips','clip-context'],360,'Clipping'],[['chimera'],400,'Breakpoints'],[['repeats'],520,'Repeats'],[['rp'],560,'RP genes']])if(names.some(visible))tick(y,title);
 svgNode(axes,'text',{transform:'translate(22 '+(top+plotHeight/2)+') rotate(-90)','text-anchor':'middle','font-size':14},'Read support and diagnostic tracks');
 line(left,bottom,left+width,bottom);
 const lo=Math.min(len,Math.ceil(first)+1),hi=Math.min(len,Math.ceil(last)),count=Math.min(5,Math.max(1,hi-lo+1)),seen=new Set();
 for(let i=0;i<count;i++){const position=lo+Math.floor((hi-lo)*(count===1?0:i/(count-1)));if(seen.has(position))continue;seen.add(position);const x=left+width*(position-1-first)/(last-first);line(x,bottom,x,bottom+7);svgNode(axes,'text',{x,y:bottom+26,'text-anchor':'middle','data-position-bp':position},n(position));}
 svgNode(axes,'text',{x:left+width/2,y:bottom+52,'text-anchor':'middle','font-size':14},'Contig position (bp; 1-based)');
 const notes=svgNode(out,'g',{'font-family':'sans-serif','font-size':11,fill:'#526677'});
 for(const [i,text] of [
  'Depth: blue mean, pale minimum–maximum; GC: green. Variant bins: gray observed, colored reference minority or unsupported.',
  'Clipping: orange exact-site warnings; dashed unsupported junctions; faint gray optional raw endpoint context.',
  'Breakpoints: gray structural read evidence; red possible chimera. Gray evidence alone does not establish a misassembly.',
  'Repeat spans: purple, display minimum '+n(appliedRepeatFilter.minLength)+' bp; ribosomal-protein genes: teal. Display filters leave screening flags and measurements unchanged.'
 ].entries())svgNode(notes,'text',{x:left,y:bottom+82+20*i},text);
 return out;
}
el('save-svg').onclick=()=>saveSvg(signalExport(),'contig-region.svg');view(0,len);
})();
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_dotplot_preserves_direct_and_inverted_geometry_without_identity_hits() {
        let svg = repeat_dotplot_svg(&json!({"contig":{"length":1000},"repeats":{"alignments":[
            {"query_start":100,"query_end":300,"target_start":500,"target_end":700,"strand":"+","alignment_length":200,"identity":0.95,"source":"exact","family_id":1},
            {"query_start":400,"query_end":600,"target_start":100,"target_end":300,"strand":"-","alignment_length":200,"identity":0.9,"source":"seeded","family_id":2},
            {"query_start":0,"query_end":1000,"target_start":0,"target_end":1000,"strand":"+","alignment_length":1000,"identity":1.0,"source":"exact","family_id":null}
        ]}}));
        assert_eq!(svg.matches("class=\"repeat-hit\"").count(), 2);
        assert!(svg.contains("data-orientation=\"direct\" x1=\"115.200\" y1=\"320.000\" x2=\"217.600\" y2=\"217.600\""));
        assert!(svg.contains("data-orientation=\"inverted\" x1=\"268.800\" y1=\"422.400\" x2=\"371.200\" y2=\"524.800\""));
        assert!(svg.contains("stroke=\"#167d8d\" stroke-opacity=\"0.800\""));
        assert!(svg.contains("stroke=\"#8753a5\" stroke-opacity=\"0.600\""));
        assert!(svg.contains("Identity guide only; not an alignment"));
        assert!(svg.contains("stroke-dasharray=\"5 5\""));
        assert!(svg.contains("95.00% identity; source: exact; family: 1"));
    }

    #[test]
    fn repeat_overview_thresholds_individual_matches_before_merging_spans() {
        let data = json!({"contig":{"length":50000},"repeats":{
            "flag":true,"repeat_fraction":0.9,
            "intervals":[{"start":0,"end":50000}],
            "alignments":[
                {"query_start":0,"query_end":3000,"target_start":3000,"target_end":6000,"strand":"+","alignment_length":3000,"identity":1.0},
                {"query_start":3000,"query_end":6000,"target_start":6000,"target_end":9000,"strand":"+","alignment_length":3000,"identity":1.0},
                {"query_start":0,"query_end":4999,"target_start":5000,"target_end":9999,"strand":"+","alignment_length":4999,"identity":1.0},
                {"query_start":10000,"query_end":15000,"target_start":20000,"target_end":25000,"strand":"+","alignment_length":5000,"identity":1.0},
                {"query_start":35000,"query_end":41000,"target_start":42000,"target_end":48000,"strand":"-","alignment_length":6000,"identity":0.9}
            ]
        }});
        assert_eq!(
            long_repeat_spans(&data),
            vec![
                (10000.0, 15000.0),
                (20000.0, 25000.0),
                (35000.0, 41000.0),
                (42000.0, 48000.0)
            ]
        );
        let page = contig_page(&data).unwrap();
        assert!(page.contains(
            "id=\"repeat-min-length\" type=\"number\" min=\"0\" step=\"1\" value=\"5000\""
        ));
        let plot = repeat_dotplot_svg(&data);
        assert_eq!(plot.matches("style=\"display:none\"").count(), 4); // Three short pairs and empty-filter message.
        assert!(plot.contains("data-aligned-bases=\"5000\""));
    }

    #[test]
    fn repeat_dotplot_has_exportable_ticks_titles_units_and_origin() {
        let svg = repeat_dotplot_svg(&json!({
            "contig":{"id":"contig_<one>","length":1_000_000},
            "repeats":{"alignments":[]}
        }));
        assert!(svg.contains("viewBox=\"-80 -40 720 720\""));
        assert!(svg.contains(
            "class=\"repeat-plot-background\" x=\"-80\" y=\"-40\" width=\"720\" height=\"720\""
        ));
        assert!(svg.contains("class=\"repeat-axes\" data-export-axes=\"true\""));
        assert_eq!(svg.matches("class=\"repeat-axis-tick\"").count(), 10);
        assert!(svg.contains("data-axis=\"query\" data-position-bp=\"0\" d=\"M64.000 576v6\""));
        assert!(
            svg.contains("data-axis=\"query\" data-position-bp=\"1000000\" d=\"M576.000 576v6\"")
        );
        assert!(
            svg.contains("data-axis=\"target\" data-position-bp=\"1000000\" d=\"M64 64.000h-6\"")
        );
        assert!(svg.contains("Query contig position (Mb)"));
        assert!(svg.contains("Target contig position (Mb)"));
        assert!(svg.contains("translate(-36 320) rotate(-90)"));
        assert!(svg.contains("0-based boundary coordinates; tick labels in Mb"));
        assert!(svg.contains("data-position-bp=\"250000\" x=\"192.000\" y=\"602\" text-anchor=\"middle\">0.25<title>250000 bp</title>"));
        assert!(svg.contains("Self-alignment: contig_&lt;one&gt;"));
        assert!(!svg.contains("contig_<one>"));
    }

    #[test]
    fn repeat_dotplot_tick_labels_are_unique_for_tiny_and_large_contigs() {
        for length in [0u64, 1, 2, 3, 4, 5, 999_999, 1_000_003, u64::MAX] {
            let svg = repeat_dotplot_svg(&json!({
                "contig":{"length":length},"repeats":{"alignments":[]}
            }));
            let labels: Vec<_> = svg
                .split("class=\"repeat-axis-label\" data-axis=\"query\"")
                .skip(1)
                .map(|part| part.split_once('>').unwrap().1.split_once('<').unwrap().0)
                .collect();
            let unique: std::collections::BTreeSet<_> = labels.iter().copied().collect();
            let expected = length.min(4) as usize + 1;
            assert_eq!(labels.len(), expected, "length {length}");
            assert_eq!(
                unique.len(),
                expected,
                "duplicate labels at length {length}"
            );
            assert_eq!(
                svg.matches("class=\"repeat-axis-tick\"").count(),
                2 * expected
            );
            assert!(svg.contains(&format!(
                "data-axis=\"query\" data-position-bp=\"{length}\""
            )));
            assert!(!svg.contains("NaN"));
            assert!(!svg.contains("inf"));
        }
    }

    #[test]
    fn repeat_panel_keeps_status_legend_and_controls_outside_plot_and_escapes_details() {
        let hostile = "<script>alert('repeat')</script>";
        let data = json!({"contig":{"length":1000},"repeats":{
            "detail_status":hostile,"detail_complete":false,"search_exhaustive":false,"alignments_truncated":true,
            "stats":{"alignment_count":1,"family_count":1,"resolved_family_count":0,"unresolved_family_count":1,"max_observed_copy_count":null},
            "alignments":[{"query_start":10,"query_end":300,"target_start":500,"target_end":790,"strand":"+","alignment_length":290,"identity":0.99,"source":hostile,"family_id":null}],
            "families":[{"id":1,"repeat_length":290,"min_identity":0.99,"max_identity":0.99,"observed_copy_count":null,"status":hostile,"loci":[{"start":10,"end":300,"strand":hostile}]}]
        }});
        let panel = repeat_panel(&data);
        assert!(!panel.contains("<script>"));
        assert!(panel.contains("&lt;script&gt;"));
        assert!(panel.contains("<td>Unresolved</td>"));
        assert!(!panel.contains("<td>0</td>"));
        assert!(panel.contains("Alignment detail limit reached"));
        assert!(panel.contains("Partial detail search"));
        assert!(panel.contains("Repeat discovery is not exhaustive"));
        assert!(panel.contains("do not establish biological copy number or an assembly error"));
        assert!(panel.find("repeat-controls").unwrap() < panel.find("repeat-dotplot").unwrap());
        for link in [
            "repeat_alignments.tsv",
            "repeat_families.tsv",
            "repeat_summary.tsv",
        ] {
            assert!(panel.contains(&format!("../{link}")));
        }
        assert!(VIEWER_SCRIPT.contains("minLength"));
        assert!(VIEWER_SCRIPT.contains("minIdentity"));
        assert!(VIEWER_SCRIPT.contains("line.dataset.orientation===orientation"));
        assert!(VIEWER_SCRIPT.contains("contig-self-alignment.svg"));
    }

    #[test]
    fn repeat_dotplot_empty_and_invalid_records_have_finite_coordinates() {
        for length in [0, 1, 1000] {
            let svg = repeat_dotplot_svg(
                &json!({"contig":{"length":length},"repeats":{"alignments":[
                    {"query_start":0,"query_end":0,"target_start":0,"target_end":0,"identity":1.0},
                    {"query_start":0,"query_end":2000,"target_start":0,"target_end":2000,"identity":0.9},
                    {"query_start":0,"query_end":1,"target_start":0,"target_end":1,"identity":null}
                ]}}),
            );
            assert!(!svg.contains("NaN"));
            assert!(!svg.contains("inf"));
            assert!(!svg.contains("class=\"repeat-hit\""));
            assert!(svg.contains("No retained off-diagonal alignments"));
        }
        let page = index_page(&json!([]), &json!({})).unwrap();
        assert!(page.contains("Has repeat self-alignments"));
        assert!(INDEX_SCRIPT.contains("f==='self-repeat'&&c.repeat_alignment_count>0"));
    }

    #[test]
    fn report_files_are_identical_across_worker_counts() -> Result<()> {
        use crate::{
            dedup::ContigRecord,
            read_validation::{
                ContigValidation, DepthBin, PaperClippingEvent, ValidationConfig, ValidationReport,
            },
        };
        use std::collections::BTreeMap;

        fn files(root: &Path) -> Result<BTreeMap<std::path::PathBuf, Vec<u8>>> {
            fn visit(
                root: &Path,
                dir: &Path,
                result: &mut BTreeMap<std::path::PathBuf, Vec<u8>>,
            ) -> Result<()> {
                for entry in fs::read_dir(dir)? {
                    let path = entry?.path();
                    if path.is_dir() {
                        visit(root, &path, result)?;
                    } else {
                        result.insert(path.strip_prefix(root)?.to_owned(), fs::read(path)?);
                    }
                }
                Ok(())
            }
            let mut result = BTreeMap::new();
            visit(root, root, &mut result)?;
            Ok(result)
        }

        let contigs: Vec<_> = [8, 3, 19, 0, 11, 2, 5, 1]
            .into_iter()
            .enumerate()
            .map(|(index, id)| ContigRecord {
                id: format!("contig_{id:02}<&>"),
                sequence: b"ACGTGCCN"
                    .iter()
                    .copied()
                    .cycle()
                    .take(1000 + index * 137)
                    .collect(),
                coverage: 12.0 + index as f64,
                circular: index % 2 == 0,
            })
            .collect();
        let validation = ValidationReport {
            input_reads: 42,
            input_bases: 42000,
            assembly_bases: contigs.iter().map(|c| c.sequence.len()).sum(),
            reference_partitions: 1,
            retained_alignments: 42,
            secondary_alignments: 2,
            supplementary_alignments: 1,
            ambiguous_alignments: 2,
            aligned_read_target_pairs: 40,
            alarms_are_confirmed_errors: false,
            assesses_strain_phasing: false,
            coverage_policy: "fixture <coverage>".into(),
            config: ValidationConfig::default(),
            contigs: contigs
                .iter()
                .map(|c| ContigValidation {
                    id: c.id.clone(),
                    length: c.sequence.len(),
                    circular: c.circular,
                    aligned_bases: c.sequence.len() * 12,
                    mean_depth: c.coverage,
                    depth_bins: vec![DepthBin {
                        start: 0,
                        end: c.sequence.len(),
                        mean_depth: c.coverage,
                        min_depth: 12,
                        max_depth: 20,
                        clipped_reads: 12,
                    }],
                    zero_coverage_gaps: Vec::new(),
                    clipping_alarms: Vec::new(),
                    paper_clipping_events: vec![PaperClippingEvent {
                        position: 500,
                        clipped_reads: 12,
                        depth: 12,
                        clipping_fraction: 1.0,
                        flag: true,
                    }],
                    large_indels: Vec::new(),
                })
                .collect(),
        };
        let mut expected = None;
        for threads in [1, 4] {
            let out = tempfile::tempdir()?;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            pool.install(|| -> Result<()> {
                let report = super::super::DiagnosticsReport {
                    schema_version: 1,
                    software: json!({"test": true}),
                    paper: "fixture".into(),
                    notes: vec!["fixture <note>".into()],
                    validation: validation.clone(),
                    circular_status: contigs.iter().map(|c| Some(c.circular)).collect(),
                    repeats: Vec::new(),
                    rp: Vec::new(),
                    gene_counts: vec![3; contigs.len()],
                    variants: Vec::new(),
                    structure: super::super::structure::assess(&contigs, &validation),
                };
                write_report(out.path(), &report)
            })?;
            let actual = files(out.path())?;
            assert_eq!(actual.len(), contigs.len() + 6);
            if let Some(expected) = &expected {
                assert_eq!(&actual, expected);
            } else {
                expected = Some(actual);
            }
        }
        Ok(())
    }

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
        let data = json!({"contig":{
            "length":1000,
            "depth_bins":[{"start":0,"end":100,"clipped_reads":2},
                          {"start":100,"end":200,"clipped_reads":34}],
            "paper_clipping_events":[
                {"position":250,"clipped_reads":11,"flag":true},
                {"position":750,"clipped_reads":2,"flag":false}
            ],
            "clipping_alarms":[{"position":900,"clipped_reads":50}]
        }});
        let svg = signal_svg(&data);
        let raw = svg.split("data-signal=\"clip-context\"").nth(1).unwrap();
        let (raw, warnings) = raw.split_once("</g><g data-signal=\"clips\"").unwrap();
        assert!(raw.starts_with(" style=\"display:none\""));
        assert!(raw.contains("Raw context only: 2 distinct reads"));
        assert!(raw.contains("Raw context only: 34 distinct reads"));
        assert!(
            !warnings
                .split("data-signal=\"chimera\"")
                .next()
                .unwrap()
                .contains("display:none")
        );
        assert!(svg.contains("M250.000 345V370"));
        assert!(!svg.contains("M750.000 345V370"));
        assert!(svg.contains("M900.000 345V370"));
        assert!(svg.contains("stroke-dasharray=\"3 2\""));
        assert!(svg.contains("Conservative unsupported junction at 901"));
        let page = contig_page(&data).unwrap();
        assert!(page.contains("data-track=\"clips\" checked"));
        assert!(page.contains("data-track=\"clip-context\"><span"));
        assert!(page.contains("at least 11 distinct aligned reads"));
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
