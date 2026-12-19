use super::*;
fn region(s: &State, a: f64, b: f64, wrap: bool) -> String {
    let wrap = wrap || b > s.len;
    let end = if wrap { b.rem_euclid(s.len) } else { b };
    let label_end = if wrap && end == 0. { s.len } else { end };
    format!(
        "<button data-a=\"{a}\" data-b=\"{end}\" data-wrap=\"{wrap}\">{}–{}{}</button>",
        n(a + 1.),
        n(label_end),
        if wrap { " (across origin)" } else { "" }
    )
}
fn region_value(s: &State, x: &Value) -> String {
    region(s, num(&x["start"]), num(&x["end"]), yes(x, "wraps_origin"))
}
fn position(s: &State, x: &Value) -> String {
    let a = num(&x["position"]);
    region(s, a, a + 1., false)
}
fn variant_region(s: &State, x: &Value) -> String {
    let a = num(&x["position"]);
    let end = x["end"]
        .as_f64()
        .filter(|b| b.is_finite() && *b != a)
        .unwrap_or(a + 1.);
    region(s, a, end, yes(x, "wraps_origin"))
}
fn table(title: &str, heads: &[&str], rows: Vec<Vec<String>>) -> String {
    let mut out = format!("<section class=\"evidence-group\"><h3>{}</h3>", esc(title));
    if rows.is_empty() {
        out.push_str("<p class=\"small muted\">No entries.</p>")
    } else {
        out.push_str("<table><thead><tr>");
        for h in heads {
            out.push_str(&format!("<th>{}</th>", esc(h)))
        }
        out.push_str("</tr></thead><tbody>");
        for row in rows.iter().take(500) {
            out.push_str("<tr>");
            for cell in row {
                out.push_str(&format!("<td>{cell}</td>"))
            }
            out.push_str("</tr>")
        }
        out.push_str("</tbody></table>");
        if rows.len() > 500 {
            out.push_str("<p class=\"small\">First 500 matching entries shown. Full small-variant evidence is in small_variants.tsv; structural evidence is in report.json.</p>")
        }
    }
    out.push_str("</section>");
    out
}
fn support_unit(value: &str) -> String {
    match value{"alignment_records_with_circular_index_copy_deduplication"=>"Retained alignment observations; equivalent artificial circular-index copies count once".into(),"unique_unconflicted_source_reads"=>"Unique source reads with unconflicted allele support".into(),""=>"Not assessed".into(),other=>other.into()}
}
fn support_label(value: &str) -> String {
    match value {
        "unsupported" => "Reference unsupported".into(),
        "minority" => "Reference minority (<50%)".into(),
        "majority" => "Reference supported (≥50%)".into(),
        "low_depth" => "Below callable depth".into(),
        "ambiguous_reference" => "Ambiguous reference".into(),
        "unassessed_conflicting" => "Unassessed: conflicting allele placements".into(),
        "unassessed_anchors" => "Unassessed: insufficient indel anchors".into(),
        "" => "Not assessed".into(),
        other => other.replace('_', " "),
    }
}
fn confidence_reason(x: &Value) -> &'static str {
    match val(x, "confidence") {
        "partitioned_reference" => "reference mapping ranks are partitioned",
        "unassessed_conflicting" => "conflicting allele placements",
        "ambiguous_reference" => "ambiguous reference",
        "no_confident_votes" => "no nonsecondary MAPQ ≥10 votes",
        "low_confident_depth" => "nonsecondary MAPQ ≥10 depth below the callable threshold",
        "discordant_confident_support" => {
            "nonsecondary MAPQ ≥10 votes do not corroborate raw support"
        }
        "reference_supported" => "reference supported by qualifying votes",
        _ => "qualifying support not established",
    }
}
fn confidence_label(eligible: bool, x: &Value) -> String {
    if eligible && yes(x, "mapping_confident_disagreement") {
        "Mapping-confident disagreement".into()
    } else if val(x, "confidence") == "partitioned_reference" || !eligible {
        "Mapping confidence unassessed (partitioned reference or unavailable)".into()
    } else if yes(x, "ambiguous_mapping_evidence") {
        format!("Ambiguous mapping evidence · {}", confidence_reason(x))
    } else if val(x, "confidence") == "unassessed_conflicting" {
        "Unassessed: conflicting allele placements".into()
    } else if val(x, "confidence") == "ambiguous_reference" {
        "Ambiguous reference".into()
    } else {
        "No mapping-confident disagreement".into()
    }
}
fn accepted_site(filter: &str, eligible: bool, x: &Value) -> bool {
    let kind = val(x, "support");
    match filter {
        "confident" => eligible && yes(x, "mapping_confident_disagreement"),
        "ambiguous" => yes(x, "ambiguous_mapping_evidence"),
        "all" => true,
        "flagged" => matches!(kind, "minority" | "unsupported"),
        "unsupported" => kind == "unsupported",
        "minority" => kind == "minority",
        "low_depth" => kind == "low_depth",
        "unassessed" => {
            !matches!(kind, "unsupported" | "minority" | "majority" | "low_depth")
                || matches!(
                    val(x, "confidence"),
                    "unassessed_conflicting" | "ambiguous_reference" | "partitioned_reference"
                )
        }
        _ => false,
    }
}
fn joined(x: &Value, key: &str, separator: &str) -> String {
    array(x, key)
        .iter()
        .map(|v| v.as_str().unwrap_or(""))
        .collect::<Vec<_>>()
        .join(separator)
}
fn uncertain(x: &Value, key: &str) -> String {
    format!(
        "{}{}",
        nv(&x[key]),
        if yes(x, "uncertain") {
            " · uncertain"
        } else {
            ""
        }
    )
}

pub(super) fn render(shared: &Shared) -> Result<(), JsValue> {
    let s = shared.borrow();
    let data = &s.data;
    let c = &data["contig"];
    let variants = &data["variants"];
    let eligible = confidence_eligible(&s);
    let mut evidence = String::new();
    evidence.push_str(&table(
        "Zero-coverage intervals >1 kb",
        &["Region", "Length", "Context"],
        array(c, "zero_coverage_gaps")
            .iter()
            .map(|g| {
                vec![
                    region_value(&s, g),
                    format!("{} bp", nv(&g["length"])),
                    if yes(g, "wraps_origin") {
                        "Origin crossing"
                    } else if yes(g, "terminal") {
                        "Terminal"
                    } else {
                        "Internal"
                    }
                    .into(),
                ]
            })
            .collect(),
    ));
    evidence.push_str(&table(
        "Flagged exact clipping sites",
        &["Position", "Clipped reads / depth", "Clipping fraction"],
        array(c, "paper_clipping_events")
            .iter()
            .filter(|x| yes(x, "flag"))
            .map(|x| {
                vec![
                    position(&s, x),
                    format!("{} / {}", nv(&x["clipped_reads"]), nv(&x["depth"])),
                    pct(&x["clipping_fraction"]),
                ]
            })
            .collect(),
    ));
    evidence.push_str(&table(
        "Conservative clipping alarms",
        &[
            "Position",
            "Clipped / nearby reads",
            "Spanning reads",
            "Fraction",
            "Ambiguous clipped reads",
        ],
        array(c, "clipping_alarms")
            .iter()
            .map(|x| {
                vec![
                    position(&s, x),
                    format!("{} / {}", nv(&x["clipped_reads"]), nv(&x["nearby_reads"])),
                    nv(&x["spanning_reads"]),
                    pct(&x["clipping_fraction"]),
                    uncertain(x, "ambiguous_clipped_reads"),
                ]
            })
            .collect(),
    ));
    evidence.push_str(&table(
        "Chimera screening and structural breakpoints",
        &[
            "Region",
            "Assessment",
            "Read evidence",
            "GC left → right",
            "GC difference",
            "Depth left → right",
            "Depth ratio",
            "Signals",
        ],
        array(&data["structure"]["chimera"], "candidates")
            .iter()
            .map(|x| {
                vec![
                    region_value(&s, x),
                    format!(
                        "{}{}{}",
                        if yes(x, "possible_chimera") {
                            "Possible chimera"
                        } else if yes(x, "unsupported_junction") {
                            "Unsupported junction"
                        } else {
                            "Structural evidence"
                        },
                        if yes(x, "uncertain") {
                            " · uncertain"
                        } else {
                            ""
                        },
                        if yes(x, "terminal") {
                            " · terminal"
                        } else {
                            ""
                        }
                    ),
                    format!(
                        "{} support; {}; {} ambiguous",
                        nv(&x["support_reads"]),
                        if x["spanning_reads"].is_null() {
                            "spanning not assessed".into()
                        } else {
                            format!("{} spanning", nv(&x["spanning_reads"]))
                        },
                        nv(&x["ambiguous_reads"])
                    ),
                    format!("{} → {}", pct(&x["left_gc"]), pct(&x["right_gc"])),
                    x["gc_delta"]
                        .as_f64()
                        .map(|v| format!("{} percentage points", fixed(100. * v, 2)))
                        .unwrap_or_else(|| "Not assessed".into()),
                    format!("{} → {}", depth(&x["left_depth"]), depth(&x["right_depth"])),
                    x["depth_ratio"]
                        .as_f64()
                        .map(|v| format!("{}×", fixed(v, 2)))
                        .unwrap_or_else(|| "Not assessed".into()),
                    esc(&joined(x, "evidence", "; ")),
                ]
            })
            .collect(),
    ));
    let filter = input("variant-filter");
    evidence.push_str(&table(
        "Small-variant examples (complete evidence in linked TSV)",
        &[
            "Position / region",
            "Type",
            "Reference → alternate",
            "All retained mappings support class",
            "Optional mapping-confidence annotation",
            "Optional nonsecondary MAPQ ≥10 support class",
            "Optional unique-read ref / alt / other / depth",
            "All mappings ref / callable records",
            "Alternate records",
            "Other-allele records",
            "Unanchored records",
            "All mappings A / C / G / T (SNVs)",
            "Unknown records / conflicting unique reads / ambiguous records",
            "Affected genes / indel length",
        ],
        array(variants, "sites")
            .iter()
            .filter(|x| accepted_site(&filter, eligible, x))
            .map(|x| {
                let mut support = esc(&support_label(val(x, "support")));
                if let Some(ci) = x["reference_fraction_ci95"].as_array() {
                    if ci.len() >= 2 {
                        support.push_str(&format!(
                            " (alignment-record fraction, nominal Wilson 95% interval {}–{})",
                            pct(&ci[0]),
                            pct(&ci[1])
                        ))
                    }
                }
                let panel = if eligible {
                    ""
                } else {
                    "Panel-local only; global tier not assessed · "
                };
                let impact = if yes(x, "frameshift") {
                    if array(x, "genes").is_empty() {
                        "Non-triplet indel (outside predicted genes)"
                    } else {
                        " · potential alternate-allele frameshift (length not divisible by 3)"
                    }
                } else {
                    ""
                };
                vec![
                    variant_region(&s, x),
                    esc(val(x, "kind")),
                    format!(
                        "{} → {}",
                        esc(val(x, "reference")),
                        esc(val(x, "alternate"))
                    ),
                    support,
                    format!(
                        "<span class=\"badge ambiguous\">{}</span>",
                        esc(&confidence_label(eligible, x))
                    ),
                    format!(
                        "{panel}{}",
                        esc(&support_label(val(x, "confident_support")))
                    ),
                    format!(
                        "{panel}{} / {} / {} / {}",
                        nv(&x["confident_reference_reads"]),
                        nv(&x["confident_alternate_reads"]),
                        nv(&x["confident_other_allele_reads"]),
                        nv(&x["confident_depth"])
                    ),
                    format!(
                        "{} / {}",
                        nv(&x["reference_reads"]),
                        nv(&x["callable_depth"])
                    ),
                    nv(&x["alternate_reads"]),
                    nv(&x["other_allele_reads"]),
                    nv(&x["unanchored_reads"]),
                    if val(x, "kind") == "snv" {
                        if let Some(counts) = x["base_counts"].as_array() {
                            counts.iter().map(nv).collect::<Vec<_>>().join(" / ")
                        } else {
                            "0 / 0 / 0 / 0".into()
                        }
                    } else {
                        "—".into()
                    },
                    format!(
                        "{} / {} / {}",
                        nv(&x["unknown_reads"]),
                        nv(&x["conflicting_reads"]),
                        nv(&x["ambiguous_mapping_reads"])
                    ),
                    format!("{}{impact}", esc(&joined(x, "genes", ", "))),
                ]
            })
            .collect(),
    ));
    if yes(variants, "sites_truncated") {
        evidence.push_str("<p class=\"small caution\">The report retains bounded variant examples. Use <a href=\"../small_variants.tsv\">small_variants.tsv</a> for every observed site; filtering this table only searches retained examples. Example retention is bounded; the complete TSV retains every observed site. Optional mapping-confidence annotations do not remove all-mapping flags.</p>")
    }
    evidence.push_str(&table(
        "Large-indel read evidence",
        &[
            "Region",
            "Type",
            "Length",
            "Supporting reads",
            "Ambiguous reads",
        ],
        array(c, "large_indels")
            .iter()
            .map(|x| {
                vec![
                    region_value(&s, x),
                    esc(val(x, "kind")),
                    format!("{} bp", nv(&x["length"])),
                    nv(&x["read_support"]),
                    uncertain(x, "ambiguous_reads"),
                ]
            })
            .collect(),
    ));
    evidence.push_str(&table(
        "Repeat-covered spans",
        &["Region", "Length"],
        array(&data["repeats"], "intervals")
            .iter()
            .map(|x| {
                vec![
                    region(&s, num(&x["start"]), num(&x["end"]), false),
                    format!("{} bp", n(num(&x["end"]) - num(&x["start"]))),
                ]
            })
            .collect(),
    ));
    evidence.push_str(&table(
        "Ribosomal-protein hits",
        &["Family", "Gene region", "Strand", "Score"],
        array(&data["rp"], "hits")
            .iter()
            .map(|x| {
                vec![
                    esc(val(x, "family")),
                    region(&s, num(&x["start"]), num(&x["end"]), false),
                    esc(val(x, "strand")),
                    fixed(num(&x["score"]), 2),
                ]
            })
            .collect(),
    ));
    el("evidence").set_inner_html(&evidence);
    Ok(())
}
pub(super) fn bind(shared: &Shared) -> Result<(), JsValue> {
    // One delegated handler survives table refreshes without leaking a Rust
    // closure for every discarded evidence button.
    let state = shared.clone();
    on(el("evidence").as_ref(), "click", move |event| {
        let Some(target) = event.target().and_then(|x| x.dyn_into::<Element>().ok()) else {
            return;
        };
        let Some(button) = target.closest("[data-a]").ok().flatten() else {
            return;
        };
        if !el("evidence").contains(Some(&button)) {
            return;
        }
        let mut s = state.borrow_mut();
        if button.get_attribute("data-wrap").as_deref() == Some("true") {
            let len = s.len;
            view(&mut s, 0., len)
        } else {
            let a = button
                .get_attribute("data-a")
                .and_then(|x| x.parse().ok())
                .unwrap_or(0.);
            let end = button
                .get_attribute("data-b")
                .and_then(|x| x.parse().ok())
                .unwrap_or(a + 1.);
            focus(&mut s, a, end)
        }
    })
}

pub(super) fn assessment(s: &State) {
    let data = &s.data;
    let c = &data["contig"];
    let structure = &data["structure"];
    let chimera = &structure["chimera"];
    let variants = &data["variants"];
    let repeats = &data["repeats"];
    let rp = &data["rp"];
    let eligible = confidence_eligible(s);
    let flags = flag_count(variants, "");
    let fallback = |v: &Value, key: &str, default: &str| {
        v[key]
            .as_str()
            .filter(|x| !x.is_empty())
            .unwrap_or(default)
            .to_owned()
    };
    let confident = |key: &str| if eligible { num(&variants[key]) } else { 0. };
    let details:Vec<(&str,String)>=vec![
        ("Whole-contig GC",format!("{}; denominator is canonical A/C/G/T only.",pct(&structure["gc_fraction"]))),
        ("GC display",format!("{} windows on a fixed 0–100% axis; undefined windows are gaps. GC and depth use independent display bins on aligned coordinates.",n(array(structure,"gc_bins").len()as f64))),
        ("Chimera assessment",fallback(chimera,"status","Not assessed")),
        ("Chimera method",fallback(chimera,"method","Not assessed")),
        ("Taxonomy","Not assessed. GC or coverage shifts alone do not establish a taxonomic chimera. Multi-copy single-copy-gene screening is also not assessed; RP hits are a separate circle-specific check.".into()),
        ("Mapping-confidence status",fallback(variants,"mapping_confidence_status","Not assessed")),
        ("Mapping-confidence scope",fallback(variants,"mapping_confidence_scope","The optional tier requires nonsecondary MAPQ ≥10 votes at callable depth ≥10 to corroborate the raw disagreement.")),
        ("Mapping-confidence note",fallback(variants,"mapping_confidence_note","Mapping confidence does not establish an assembly error. Base qualities and strand balance are not filtered.")),
        ("Default variant disagreements",format!("{} all-retained-mapping minority or unsupported sites or alleles. Secondary and low-MAPQ records remain included. The optional confidence annotation does not suppress these flags.",n(flags))),
        ("Mapping-confident unsupported",format!("{} SNVs; {} small indels.",n(confident("mapping_confident_unsupported_snvs")),n(confident("mapping_confident_unsupported_indels")))),
        ("Mapping-confident minority",format!("{} SNVs; {} small indels.",n(confident("mapping_confident_minority_snvs")),n(confident("mapping_confident_minority_indels")))),
        ("All retained mappings","Alignment-record allele evidence includes primary, supplementary and secondary mappings without a MAPQ or base-quality filter. Minority evidence may reflect strain mixture, ambiguous mapping or read error. This is an adaptation of the paper workflow, not a bit-identical anvi’o reproduction.".into()),
        ("Variant support unit",support_unit(variants["support_unit"].as_str().unwrap_or("alignment_records_with_circular_index_copy_deduplication"))),
        ("Optional confidence support unit",support_unit(variants["confident_support_unit"].as_str().unwrap_or("unique_unconflicted_source_reads"))),
        ("Coverage and variant depth","The coverage track counts distinct source-read unions. Variant allele depth counts retained alignment observations, so multiple mappings can increase variant depth above plotted coverage. Circular index-copy-equivalent placements count once.".into()),
        ("All-mapping observed small variants",format!("{} SNV sites; {} indel alleles. Pale bars include low-depth alternatives.",nv(&variants["snv_sites"]),nv(&variants["indel_sites"]))),
        ("All-mapping reference unsupported",format!("{} SNVs; {} small indels.",nv(&variants["unsupported_snvs"]),nv(&variants["unsupported_indels"]))),
        ("All-mapping reference minority",format!("{} SNVs; {} small indels.",nv(&variants["minority_snvs"]),nv(&variants["minority_indels"]))),
        ("All-mapping variant support rule",format!("Callable depth at least {}; reference unsupported means zero reference support, reference minority means reference support below 50%, while ≥50% is reference supported. Small indels are 1–{} bp. No base-quality filter; repetitive/alternative alignments may be ambiguous.",n(variants["min_callable_depth"].as_f64().unwrap_or(10.)),n(variants["max_indel_length"].as_f64().unwrap_or(50.)))),
        ("All-mapping callable positions",format!("{} bases with callable support; {} observed sites below callable depth; {} ambiguous or unassessed sites.",nv(&variants["callable_bases"]),nv(&variants["low_depth_sites"]),nv(&variants["unassessed_sites"]))),
        ("All-mapping unsupported variant rate",format!("{} SNV sites + indel alleles per Mb of assembly; {}",fixed(num(&variants["unsupported_per_mb_assembly"]),2),if variants["unsupported_per_mb_callable"].is_null(){"SNV callable-base rate not assessed".into()}else{format!("{} SNV sites per Mb of callable bases",fixed(num(&variants["unsupported_per_mb_callable"]),2))})),
        ("All-mapping minority variant rate",format!("{} SNV sites + indel alleles per Mb of assembly; {}",fixed(num(&variants["minority_per_mb_assembly"]),2),if variants["minority_per_mb_callable"].is_null(){"SNV callable-base rate not assessed".into()}else{format!("{} SNV sites per Mb of callable bases",fixed(num(&variants["minority_per_mb_callable"]),2))})),
        ("Alignment observations and ambiguity","Reference and alternate alleles from different retained alignments of the same read both contribute. Other-allele alignment records contribute to callable depth. Indel alignment records without sufficient anchors are shown separately. Conflicting-read counts describe unique source reads with incompatible placements; they are a separate diagnostic and are not added to the alignment-record denominator. Optional confidence annotations use only unique unconflicted source-read votes.".into()),
        ("Reference fraction interval","Nominal Wilson 95% intervals describe the observed alignment-record fraction. Alternative mappings from a source read are not independent. These intervals are not calibrated confidence intervals for an assembly error and do not model read error or strain mixture.".into()),
        ("Mapping-confident gene impact",format!("{} predicted genes overlap a mapping-confident disagreement; this remains a candidate signal, not proven loss of function.",n(array(variants,"mapping_confident_affected_genes").len()as f64))),
        ("Mapping-confident potential frameshift genes",format!("{} genes overlap a mapping-confident non-triplet indel.",n(array(variants,"mapping_confident_frameshift_genes").len()as f64))),
        ("All-mapping gene impact",format!("{} predicted genes overlap reference-minority or unsupported variants; predicted overlap does not prove loss of function.",n(array(variants,"affected_genes").len()as f64))),
        ("All-mapping unsupported-variant genes",format!("{} genes overlap a reference-unsupported site.",n(array(variants,"unsupported_genes").len()as f64))),
        ("All-mapping minority-variant genes",format!("{} genes overlap a reference-minority site.",n(array(variants,"minority_genes").len()as f64))),
        ("All-mapping potential frameshift genes",format!("{} genes overlap a reference-minority or unsupported indel whose length is not divisible by 3; this is a predicted coding effect, not a proven disrupted gene.",n(array(variants,"frameshift_genes").len()as f64))),
        ("Repeat assessment",fallback(repeats,"status","Not assessed")),
        ("Repeat-covered fraction",format!("{}% ({} bp)",fixed(100.*num(&repeats["repeat_fraction"]),2),nv(&repeats["repeat_bases"]))),
        ("RP assessment",fallback(rp,"status","Not assessed")),
        ("Distinct RP families",nv(&rp["family_count"])),
        ("Circular status",match data["circular_status"].as_bool(){Some(true)=>"Circular",Some(false)=>"Linear",None=>"Unknown; circular flags cannot be established"}.into()),
        ("Display resolution",if array(c,"depth_bins").is_empty(){"No depth display bins available.".into()}else{format!("{} depth bins. Zoom does not reconstruct within-bin values.",n(array(c,"depth_bins").len()as f64))}),
        ("Clipping display","Solid orange ticks identify flagged exact sites; dashed ticks identify conservative unsupported junctions. Raw endpoint bins are optional, initially hidden gray context; pooled bin counts are not exact-site clipping fractions.".into()),
        ("Breakpoint display","Gray markers summarize structural read evidence, including large indels; they are not confirmed bad joins. Red identifies the stricter possible-chimera heuristic. Both are visible by default.".into()),
        ("Coordinates","Viewer: 1-based inclusive; JSON and TSV: 0-based half-open. Circular deletion ends may exceed contig length in JSON/TSV; this viewer wraps those regions across the origin.".into()),
        ("Interpretation","Candidate signals. This report does not establish assembly correctness or assess strain phasing.".into()),
    ];
    el("assessment-details").set_inner_html(
        &details
            .iter()
            .map(|(k, v)| {
                format!(
                    "<div class=\"assessment-line\"><strong>{}: </strong>{}</div>",
                    esc(k),
                    esc(v)
                )
            })
            .collect::<String>(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn optional_confidence_never_changes_default_all_mapping_filters() {
        let site = json!({"support":"unsupported","mapping_confident_disagreement":false,"confidence":"partitioned_reference"});
        assert!(accepted_site("flagged", false, &site));
        assert!(accepted_site("unsupported", false, &site));
        assert!(!accepted_site("confident", false, &site));
        assert!(accepted_site("unassessed", false, &site));
    }
}
