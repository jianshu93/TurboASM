//! Browser-independent geometry shared by the interactive and complete SVG views.
use serde::Deserialize;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
    fmt::Write,
};

pub const ROW_HEIGHT: usize = 14;
pub const AXIS_HEIGHT: usize = 40;

#[derive(Clone, Debug, Deserialize)]
pub struct Record {
    pub read: u64,
    pub alignment: u32,
    pub start: i64,
    pub end: i64,
    pub query_start: usize,
    pub query_end: usize,
    pub query_length: usize,
    pub reverse: bool,
    pub mapq: i32,
    pub secondary: bool,
    pub supplementary: bool,
    pub left_clip: usize,
    pub right_clip: usize,
    pub cigar: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub start: i64,
    pub end: i64,
    pub center: i64,
    pub length: i64,
    pub circular: bool,
}

impl Region {
    pub fn new(center: i64, width: i64, length: i64, circular: bool) -> Self {
        let width = width.clamp(1, length);
        let start = if circular {
            center - (width + 1) / 2
        } else {
            (center - (width + 1) / 2).clamp(0, length - width)
        };
        Self {
            start,
            end: start + width,
            center,
            length,
            circular,
        }
    }
    pub fn canonical(self, pos: i64) -> i64 {
        if self.circular {
            pos.rem_euclid(self.length)
        } else {
            pos
        }
    }
    pub fn wraps(self) -> bool {
        self.circular
            && self.start.div_euclid(self.length) != (self.end - 1).div_euclid(self.length)
    }
    pub fn label(self) -> String {
        format!(
            "bases {}–{}{}",
            number(self.canonical(self.start) + 1),
            number(self.canonical(self.end - 1) + 1),
            if self.wraps() {
                " across the circular origin"
            } else {
                ""
            }
        )
    }
    pub fn shifts(self, r: &Record) -> Vec<i64> {
        if !self.circular {
            return if r.start < self.end && r.end > self.start {
                vec![0]
            } else {
                vec![]
            };
        }
        let first = (self.start - r.end).div_euclid(self.length) + 1;
        let last = (self.end - r.start - 1).div_euclid(self.length);
        (first..=last).map(|turn| turn * self.length).collect()
    }
    pub fn tile_ids(self, size: i64) -> BTreeSet<usize> {
        let mut result = BTreeSet::new();
        let mut at = self.start;
        while at < self.end {
            let canonical = self.canonical(at);
            let span = (self.end - at).min(self.length - canonical);
            result.extend((canonical / size..=(canonical + span - 1) / size).map(|i| i as usize));
            at += span;
        }
        result
    }
}

pub fn number(value: impl std::fmt::Display) -> String {
    let s = value.to_string();
    let (integer, fraction) = s
        .split_once('.')
        .map_or((s.as_str(), None), |(a, b)| (a, Some(b)));
    let mut out = String::new();
    let (sign, digits) = integer
        .strip_prefix('-')
        .map_or(("", integer), |v| ("-", v));
    out.push_str(sign);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if let Some(fraction) = fraction {
        out.push('.');
        out.push_str(fraction);
    }
    out
}
pub fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

impl Record {
    pub fn key(&self) -> (u64, u32) {
        (self.read, self.alignment)
    }
    pub fn operations(&self) -> Option<Vec<(i64, u8)>> {
        let mut n = 0i64;
        let mut target = 0i64;
        let mut query = 0i64;
        let mut ops = vec![];
        let mut pending = false;
        for c in self.cigar.bytes() {
            if c.is_ascii_digit() {
                pending = true;
                n = n.checked_mul(10)?.checked_add((c - b'0') as i64)?;
                continue;
            }
            if n == 0 || !b"MID=X".contains(&c) {
                return None;
            }
            if c != b'I' {
                target = target.checked_add(n)?;
            }
            if c != b'D' {
                query = query.checked_add(n)?;
            }
            ops.push((n, c));
            n = 0;
            pending = false;
        }
        (!pending
            && !ops.is_empty()
            && target == self.end.checked_sub(self.start)?
            && self.query_end >= self.query_start
            && usize::try_from(query).ok()? == self.query_end - self.query_start)
            .then_some(ops)
    }
    pub fn description(&self) -> String {
        format!(
            "Source read ID {}, placement {}; {}; {}; MAPQ {}; query {}–{} of {}; left/right clipped {}/{} bp; CIGAR {}",
            self.read,
            self.alignment,
            if self.secondary {
                "secondary"
            } else if self.supplementary {
                "supplementary"
            } else {
                "primary"
            },
            if self.reverse { "reverse" } else { "forward" },
            self.mapq,
            number(self.query_start + 1),
            number(self.query_end),
            number(self.query_length),
            number(self.left_clip),
            number(self.right_clip),
            self.cigar
        )
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub record: Record,
    pub shifts: Vec<i64>,
    pub ops: Vec<(i64, u8)>,
    pub row: usize,
    start: i64,
    end: i64,
}
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub items: Vec<Item>,
    pub rows: usize,
    pub unique_reads: usize,
    pub invalid: usize,
}

pub fn pack(view: Region, records: &BTreeMap<(u64, u32), Record>) -> Layout {
    let mut result = Layout::default();
    for r in records.values() {
        let shifts = view.shifts(r);
        if shifts.is_empty() {
            continue;
        }
        let Some(ops) = r.operations() else {
            result.invalid += 1;
            continue;
        };
        let start = shifts
            .iter()
            .map(|s| (r.start + s).max(view.start))
            .min()
            .unwrap();
        let end = shifts
            .iter()
            .map(|s| (r.end + s).min(view.end))
            .max()
            .unwrap();
        result.items.push(Item {
            record: r.clone(),
            shifts,
            ops,
            row: 0,
            start,
            end,
        });
    }
    result
        .items
        .sort_by_key(|i| (i.start, i.end, i.record.read, i.record.alignment));
    let gap = 6.0 * (view.end - view.start) as f64 / 1000.0;
    let mut heap: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    for item in &mut result.items {
        item.row = if heap
            .peek()
            .is_some_and(|v| v.0.0 as f64 + gap <= item.start as f64)
        {
            heap.pop().unwrap().0.1
        } else {
            let row = result.rows;
            result.rows += 1;
            row
        };
        heap.push(Reverse((item.end, item.row)));
    }
    result.unique_reads = result
        .items
        .iter()
        .map(|i| i.record.read)
        .collect::<BTreeSet<_>>()
        .len();
    result
}

/// Inner SVG markup. Full exports and virtualized browser rows share geometry.
pub fn drawing(
    view: Region,
    layout: &Layout,
    width: f64,
    top: f64,
    viewport: f64,
    full: bool,
    complete: bool,
) -> String {
    let left = 15.;
    let right = width - 20.;
    let height = (AXIS_HEIGHT + layout.rows * ROW_HEIGHT + 10).max(110);
    let x =
        |p: i64| left + (right - left) * (p - view.start) as f64 / (view.end - view.start) as f64;
    let mut out = String::new();
    for item in &layout.items {
        let y = (AXIS_HEIGHT + item.row * ROW_HEIGHT + 2) as f64;
        if !full && (y + 14. < top || y > top + viewport + 28.) {
            continue;
        }
        let r = &item.record;
        let description = escape(&r.description());
        let _ = write!(
            out,
            "<g class=\"pileup-read\" data-read=\"{}\" data-alignment=\"{}\" tabindex=\"0\" aria-label=\"{description}\"><title>{description}</title>",
            r.read, r.alignment
        );
        let color = if r.supplementary && !r.secondary {
            "#287e80"
        } else {
            "#7e8c9c"
        };
        let (mut blocks, mut deletions, mut insertions, mut clips, mut arrows) = (
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        );
        for &shift in &item.shifts {
            let mut at = r.start + shift;
            for &(count, op) in &item.ops {
                if op == b'I' {
                    if at >= view.start && at < view.end {
                        let xx = x(at);
                        let _ = write!(
                            insertions,
                            "M{},{}L{},{}L{},{}Z",
                            xx - 3.,
                            y - 1.,
                            xx + 3.,
                            y - 1.,
                            xx,
                            y + 5.
                        );
                    }
                } else {
                    let end = at + count;
                    if end > view.start && at < view.end {
                        let a = x(at.max(view.start));
                        let b = x(end.min(view.end));
                        if op == b'D' {
                            let _ = write!(deletions, "M{a},{}H{b}", y + 4.);
                        } else {
                            let _ = write!(blocks, "M{a},{y}H{b}V{}H{a}Z", y + 8.);
                        }
                    }
                    at = end;
                }
            }
            for (position, count, sign) in [
                (r.start + shift, r.left_clip, -1.),
                (r.end + shift, r.right_clip, 1.),
            ] {
                if count > 0 && position >= view.start && position <= view.end {
                    let xx = x(position);
                    let _ = write!(
                        clips,
                        "M{xx},{}V{}M{xx},{}l{},-3v6Z",
                        y - 1.,
                        y + 9.,
                        y + 4.,
                        sign * 5.
                    );
                }
            }
            let a = x((r.start + shift).max(view.start));
            let b = x((r.end + shift).min(view.end));
            if b - a > 15. {
                let xx = (a + b) / 2.;
                let sign = if r.reverse { -1. } else { 1. };
                let _ = write!(
                    arrows,
                    "M{},{}l{},3l{},3",
                    xx - sign * 3.,
                    y + 1.,
                    sign * 3.,
                    -sign * 3.
                );
            }
        }
        let opacity = if r.mapq == 0 {
            0.35
        } else if r.secondary {
            0.55
        } else {
            0.85
        };
        let dash = if r.secondary { "3 2" } else { "" };
        let _ = write!(
            out,
            "<path d=\"{blocks}\" fill=\"{color}\" stroke=\"{color}\" stroke-width=\"0.5\" stroke-dasharray=\"{dash}\" opacity=\"{opacity}\"/><path d=\"{deletions}\" fill=\"none\" stroke=\"#236db0\" stroke-width=\"1.4\"/><path d=\"{insertions}\" fill=\"#236db0\"/><path d=\"{arrows}\" fill=\"none\" stroke=\"white\"/><path d=\"{clips}\" fill=\"#c33d35\" stroke=\"#c33d35\" stroke-width=\"1.2\"/></g>"
        );
    }
    if view.circular {
        let mut at = (view.start.div_euclid(view.length) + 1) * view.length;
        while at < view.end {
            let xx = x(at);
            let _ = write!(
                out,
                "<path d=\"M{xx},{}V{height}\" stroke=\"#8ab2b8\" stroke-dasharray=\"3 3\" fill=\"none\"/>",
                top + AXIS_HEIGHT as f64
            );
            at += view.length;
        }
    }
    let _ = write!(
        out,
        "<g class=\"pileup-axis\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#42566a\"><rect x=\"0\" y=\"{top}\" width=\"{width}\" height=\"{AXIS_HEIGHT}\" fill=\"white\"/><path d=\"M{left},{}H{right}\" stroke=\"#6b7d8e\" fill=\"none\"/>",
        top + 27.
    );
    let count = (view.end - view.start).min(5);
    let mut seen = BTreeSet::new();
    for tick in 0..count {
        let at = view.start
            + if count == 1 {
                0
            } else {
                (view.end - view.start - 1) * tick / (count - 1)
            };
        if !seen.insert(at) {
            continue;
        }
        let xx = x(at);
        let label = view.canonical(at) + 1;
        let anchor = if tick == 0 {
            "start"
        } else if tick == count - 1 {
            "end"
        } else {
            "middle"
        };
        let _ = write!(
            out,
            "<path d=\"M{xx},{}v5\" stroke=\"#6b7d8e\"/><text x=\"{xx}\" y=\"{}\" text-anchor=\"{anchor}\" data-position-bp=\"{label}\">{}</text>",
            top + 27.,
            top + 19.,
            number(label)
        );
    }
    out.push_str("</g>");
    if layout.items.is_empty() {
        let label = if complete {
            "No retained alignments overlap this window."
        } else {
            "No overlapping alignments in the loaded subset. Load more evidence."
        };
        let _ = write!(
            out,
            "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"#5c6b7b\" font-family=\"sans-serif\" font-size=\"12\">{label}</text>",
            width / 2.,
            top + 75.
        );
    }
    out
}

pub fn full_svg(view: Region, layout: &Layout, title: &str) -> String {
    let content = (AXIS_HEIGHT + layout.rows * ROW_HEIGHT + 10).max(110);
    let height = content + 245;
    let mut out = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"{height}\" viewBox=\"0 0 1200 {height}\" role=\"img\"><rect width=\"1200\" height=\"{height}\" fill=\"white\"/><title>{} — {}</title><g font-family=\"sans-serif\" fill=\"#23364a\"><text x=\"85\" y=\"28\" font-size=\"18\">{} — read-position pileup</text><text x=\"85\" y=\"50\" font-size=\"12\">{}; all indexed evidence for this window</text><text x=\"85\" y=\"70\" font-size=\"12\">{} placements · {} distinct source reads · {} packed rows</text></g><svg x=\"85\" y=\"90\" width=\"1080\" height=\"{content}\" viewBox=\"0 0 1080 {content}\">",
        escape(title),
        escape(&view.label()),
        escape(title),
        escape(&view.label()),
        number(layout.items.len()),
        number(layout.unique_reads),
        number(layout.rows)
    );
    out.push_str(&drawing(
        view,
        layout,
        1080.,
        0.,
        content as f64,
        true,
        true,
    ));
    out.push_str("</svg>");
    out.push_str("<g font-family=\"sans-serif\" font-size=\"11\" fill=\"#42566a\" data-export-axes=\"pileup\">");
    let step = (layout.rows / 8).max(1);
    for row in (0..layout.rows).step_by(step) {
        let y = 90 + AXIS_HEIGHT + row * ROW_HEIGHT + 8;
        let _ = write!(
            out,
            "<text x=\"76\" y=\"{y}\" text-anchor=\"end\">{}</text>",
            number(row + 1)
        );
    }
    let _ = write!(
        out,
        "<text transform=\"translate(22 {}) rotate(-90)\" text-anchor=\"middle\" font-size=\"13\">Packed read row (not depth)</text><text x=\"625\" y=\"{}\" text-anchor=\"middle\" font-size=\"13\">Contig position (bp; 1-based)</text>",
        90 + content / 2,
        content + 113
    );
    for (i,label) in ["Gray: aligned blocks; red: true clipped ends; blue: insertions and deletions; teal: supplementary placements.","Dashed/light: secondary or MAPQ 0 evidence. White chevrons: strand. Dashed vertical guide: circular origin.","All rows and indexed chunks for the selected window are included. Positions and CIGAR geometry only.","This view shows retained mapping evidence; it does not establish assembly correctness."].iter().enumerate() {let _=write!(out,"<text x=\"85\" y=\"{}\">{}</text>",content+145+i*18,escape(label));}
    out.push_str("</g></svg>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record(id: u64, start: i64, end: i64) -> Record {
        Record {
            read: id,
            alignment: 0,
            start,
            end,
            query_start: 0,
            query_end: (end - start) as usize,
            query_length: (end - start) as usize,
            reverse: false,
            mapq: 60,
            secondary: false,
            supplementary: false,
            left_clip: 0,
            right_clip: 0,
            cigar: format!("{}M", end - start),
        }
    }
    #[test]
    fn full_export_includes_every_virtualized_row_and_escaped_title() {
        let view = Region::new(500, 1000, 1000, false);
        let records = (0..1000)
            .map(|i| {
                let r = record(i, 100, 900);
                (r.key(), r)
            })
            .collect();
        let layout = pack(view, &records);
        assert_eq!(layout.rows, 1000);
        let live = drawing(view, &layout, 1000., 0., 320., false, true);
        assert!(live.matches("class=\"pileup-read\"").count() < 30);
        let full = full_svg(view, &layout, "<unsafe>&\"");
        assert_eq!(full.matches("class=\"pileup-read\"").count(), 1000);
        assert!(full.contains("&lt;unsafe&gt;&amp;&quot;"));
        assert!(!full.contains("<unsafe>"));
        assert!(full.contains("height=\"14295\""));
        assert!(full.contains("Contig position (bp; 1-based)"));
    }
    #[test]
    fn circular_projection_deduplicates_source_and_preserves_true_clips() {
        let view = Region::new(5, 40, 100, true);
        assert!(view.wraps());
        assert_eq!(view.tile_ids(50), BTreeSet::from([0, 1]));
        let mut r = record(1, 90, 115);
        r.left_clip = 5;
        let layout = pack(view, &BTreeMap::from([(r.key(), r)]));
        assert_eq!(layout.items[0].shifts, [-100]);
        assert_eq!(layout.unique_reads, 1);
        let svg = full_svg(view, &layout, "circle");
        assert!(svg.contains("across the circular origin"));
        assert!(svg.contains("data-position-bp=\"86\""));
        assert!(svg.contains("#c33d35"));
    }
    #[test]
    fn invalid_cigar_is_reported_and_indels_are_not_clipping() {
        let mut r = record(1, 0, 100);
        r.cigar = "50M2I50M".into();
        r.query_end = 102;
        assert_eq!(r.operations().unwrap(), [(50, b'M'), (2, b'I'), (50, b'M')]);
        r.cigar = "100M1S".into();
        let view = Region::new(50, 100, 100, false);
        let layout = pack(view, &BTreeMap::from([(r.key(), r)]));
        assert_eq!(layout.invalid, 1);
    }
    #[test]
    fn packing_reuses_only_nonoverlapping_rows_with_stable_ties() {
        let view = Region::new(500, 1000, 1000, false);
        let records = [
            record(2, 0, 100),
            record(1, 0, 100),
            record(3, 106, 200),
            record(4, 105, 150),
        ]
        .into_iter()
        .map(|r| (r.key(), r))
        .collect();
        let layout = pack(view, &records);
        assert_eq!(
            layout
                .items
                .iter()
                .map(|i| (i.record.read, i.row))
                .collect::<Vec<_>>(),
            [(1, 0), (2, 1), (4, 2), (3, 0)]
        );
    }

    #[test]
    fn region_and_tick_fixtures_preserve_half_open_and_wrapped_coordinates() {
        let cases = [
            (
                "linear middle",
                50_000,
                5_000,
                100_000,
                false,
                47_500,
                52_500,
                vec![47_501, 48_750, 50_000, 51_250, 52_500],
            ),
            (
                "linear start",
                0,
                5_000,
                100_000,
                false,
                0,
                5_000,
                vec![1, 1_250, 2_500, 3_750, 5_000],
            ),
            (
                "linear end",
                100_000,
                5_000,
                100_000,
                false,
                95_000,
                100_000,
                vec![95_001, 96_250, 97_500, 98_750, 100_000],
            ),
            (
                "circular origin",
                200,
                5_000,
                100_000,
                true,
                -2_300,
                2_700,
                vec![97_701, 98_950, 200, 1_450, 2_700],
            ),
            ("one-base linear", 0, 5_000, 1, false, 0, 1, vec![1]),
            ("one-base circular", 0, 5_000, 1, true, -1, 0, vec![1]),
        ];
        for (name, center, width, length, circular, start, end, expected_ticks) in cases {
            let view = Region::new(center, width, length, circular);
            assert_eq!((view.start, view.end), (start, end), "{name}");
            let svg = drawing(view, &Layout::default(), 1_000., 0., 320., true, true);
            let ticks: Vec<i64> = svg
                .split("data-position-bp=\"")
                .skip(1)
                .map(|suffix| suffix.split('"').next().unwrap().parse().unwrap())
                .collect();
            assert_eq!(ticks, expected_ticks, "{name}");
            assert!(!svg.contains("NaN") && !svg.contains("Infinity"), "{name}");
        }
        let odd = Region::new(200, 5_001, 100_000, true);
        assert_eq!((odd.start, odd.end), (-2_301, 2_700));
        let whole_circle = Region::new(0, 25_000, 10_000, true);
        assert_eq!((whole_circle.start, whole_circle.end), (-5_000, 5_000));
    }

    #[test]
    fn tile_fixtures_do_not_load_a_tile_touched_only_at_the_exclusive_end() {
        let cases = [
            (100_000, false, 0, 50_000, vec![0]),
            (100_000, false, 49_999, 50_001, vec![0, 1]),
            (100_000, false, 50_000, 100_000, vec![1]),
            (100_000, true, -2_300, 2_700, vec![0, 1]),
            (120_001, false, 120_000, 120_001, vec![2]),
        ];
        for (length, circular, start, end, expected) in cases {
            let view = Region {
                start,
                end,
                center: start + (end - start) / 2,
                length,
                circular,
            };
            assert_eq!(
                view.tile_ids(50_000).into_iter().collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn cigar_fixtures_reject_unconsumed_digits_and_checked_consumption_overflow() {
        let cases = [
            ("20M", 20, 20, true),
            ("500M200D500M100I300M", 1_500, 1_400, true),
            ("100=2X98=", 200, 200, true),
            ("0M", 0, 0, false),
            ("10S20M", 20, 30, false),
            ("20Mjunk", 20, 20, false),
            ("20M0", 20, 20, false),
            ("20M000", 20, 20, false),
            ("20M", 21, 20, false),
            ("20M", 20, 21, false),
            ("20M4294967296I", 20, 20, false),
            ("18446744073709551616M", 20, 20, false),
        ];
        for (cigar, reference_span, query_span, valid) in cases {
            let mut r = record(1, 0, reference_span);
            r.query_end = query_span;
            r.query_length = query_span;
            r.cigar = cigar.into();
            assert_eq!(r.operations().is_some(), valid, "{cigar}");
        }
        let mut r = record(1, 0, 20);
        r.query_start = 21;
        assert!(
            r.operations().is_none(),
            "reversed query bounds must not underflow"
        );
    }

    #[test]
    fn circular_projection_fixtures_keep_one_placement_on_one_row() {
        let origin = Region {
            start: -2_300,
            end: 2_700,
            center: 200,
            length: 100_000,
            circular: true,
        };
        for (start, end, shifts) in [
            (99_000, 101_000, vec![-100_000]),
            (98_000, 103_000, vec![-100_000]),
            (2_700, 3_000, vec![]),
        ] {
            assert_eq!(origin.shifts(&record(1, start, end)), shifts);
        }
        let whole = Region {
            start: -5_000,
            end: 95_000,
            center: 45_000,
            length: 100_000,
            circular: true,
        };
        let r = record(1, 90_000, 110_000);
        assert_eq!(whole.shifts(&r), [-100_000, 0]);
        let layout = pack(whole, &BTreeMap::from([(r.key(), r)]));
        assert_eq!(
            (layout.items.len(), layout.rows, layout.unique_reads),
            (1, 1, 1)
        );
        assert_eq!(
            full_svg(whole, &layout, "circle")
                .matches("class=\"pileup-read\"")
                .count(),
            1
        );
    }

    #[test]
    fn fractional_row_spacing_does_not_round_down_to_an_earlier_reuse() {
        let view = Region::new(500, 1_001, 1_001, false);
        let records = [record(0, 0, 100), record(1, 106, 200), record(2, 107, 200)]
            .into_iter()
            .map(|r| (r.key(), r))
            .collect();
        let layout = pack(view, &records);
        assert_eq!(
            layout
                .items
                .iter()
                .map(|i| (i.record.read, i.row))
                .collect::<Vec<_>>(),
            [(0, 0), (1, 1), (2, 0)]
        );
        assert_eq!(layout.rows, 2);
    }

    #[test]
    fn complete_export_retains_more_than_32_placements_and_large_source_ids() {
        let view = Region::new(50_000, 5_000, 100_000, false);
        let mut records = BTreeMap::new();
        // Model two indexed tiles containing the same 40 placements. Distinct
        // placements of one source remain separate; duplicate tile copies do not.
        for _tile in 0..2 {
            for placement in 0..40 {
                let mut r = record(u64::from(u32::MAX) + 1 + placement / 2, 49_000, 51_000);
                r.alignment = (placement % 2) as u32;
                r.secondary = r.alignment == 1;
                records.insert(r.key(), r);
            }
        }
        let layout = pack(view, &records);
        assert_eq!(
            (layout.items.len(), layout.rows, layout.unique_reads),
            (40, 40, 20)
        );
        let full = full_svg(view, &layout, "complete selected window");
        assert_eq!(full.matches("class=\"pileup-read\"").count(), 40);
        assert!(full.contains("data-read=\"4294967296\""));
        assert!(full.contains("data-read=\"4294967315\""));
        assert!(full.contains("40 placements · 20 distinct source reads · 40 packed rows"));
        assert!(full.contains("All rows and indexed chunks for the selected window are included."));
        let live = drawing(view, &layout, 1_000., 0., 120., false, false);
        assert!(live.matches("class=\"pileup-read\"").count() < 20);
    }

    #[test]
    fn window_and_origin_boundaries_do_not_create_false_clipping_markers() {
        fn markers(svg: &str) -> usize {
            svg.split("<path ")
                .filter_map(|path| {
                    let tag = path.split("/>").next()?;
                    tag.contains("fill=\"#c33d35\"").then_some(tag)
                })
                .map(|tag| tag.matches("v6Z").count())
                .sum()
        }
        let view = Region {
            start: 200,
            end: 800,
            center: 500,
            length: 1_000,
            circular: false,
        };
        let mut spanning = record(1, 0, 1_000);
        spanning.left_clip = 10;
        spanning.right_clip = 20;
        let layout = pack(view, &BTreeMap::from([(spanning.key(), spanning)]));
        assert_eq!(markers(&full_svg(view, &layout, "window")), 0);

        let circle = Region {
            start: -2_300,
            end: 2_700,
            center: 200,
            length: 100_000,
            circular: true,
        };
        let mut crossing = record(1, 99_000, 101_000);
        crossing.left_clip = 50;
        crossing.right_clip = 60;
        let layout = pack(circle, &BTreeMap::from([(crossing.key(), crossing)]));
        assert_eq!(markers(&full_svg(circle, &layout, "origin")), 2);
        let mut right_outside = record(2, 98_000, 103_000);
        right_outside.left_clip = 50;
        right_outside.right_clip = 60;
        let layout = pack(
            circle,
            &BTreeMap::from([(right_outside.key(), right_outside)]),
        );
        assert_eq!(markers(&full_svg(circle, &layout, "origin")), 1);
    }
}
