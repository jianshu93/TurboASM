# TurboASM

TurboASM is a Rust assembler for long-read metagenomes based on the
multi-k minimizer de Bruijn graph algorithm of
[metaMDBG](https://doi.org/10.1038/s41587-023-01983-6).
PacBio HiFi is the default input. Nanopore reads use minimizer-space correction
before assembly [nanoMDBG](https://doi.org/10.1038/s41467-026-69760-y).

The CLI requires a subcommand: `turboasm asm` assembles reads, and
`turboasm diag` inspects an existing assembly. Assembly options follow `asm`.
Run `turboasm --help`, `turboasm asm --help` or `turboasm diag --help` for usage.
`diagnose` remains an alias for `diag`.
The [diagnostics report](#separate-assembly-diagnostics) combines coverage, GC,
clipping, variants, repeats, gene annotations and read-position pileups in an
offline interactive viewer. It accepts contigs from TurboASM or other assemblers.

The algorithm represents each read as an ordered sequence of minimizers and
assembles this smaller representation before reconstructing nucleotide contigs:

1. **Extract minimizers.** Needletail streams FASTA/FASTQ input. Murmur3
   hashes every canonical k-mer; a density threshold selects universal
   minimizers and records native compressed-run positions for assembly
   recruitment. HiFi reads undergo homopolymer compression for selection;
   physical DNA operations translate those positions back to raw offsets.
   Generic, ntHash and window sketches retain raw DNA offsets. The defaults are 15-base words and
   density 0.005. No sliding-window minimum is computed in this mode.
2. **Build the minimizer graph.** Consecutive groups of k′ minimizers form
   k-min-mers. Partitioned occurrence counting identifies graph support, and
   compact endpoint records identify nonbranching paths before unitig links
   are expanded. Exact keys share packed spellings, with collision-checked
   fingerprints for lookup. The initial k′ is 4.
3. **Clean and increase k′.** Progressive abundance filtering, tip removal and
   bubble simplification select unitig paths. Each subsequent integer k′ uses
   the preceding graph and inherited abundances. Short components are archived
   as the graph evolves. The final k′ is derived from read N50 and nominal
   minimizer density, or supplied with `--k-max`.
4. **Reconstruct DNA.** Minimizer paths recruit original reads. Read overlaps
   determine nucleotide stitching and terminal reconstruction.
   Large contigs precompute planned overlaps and read-error support in bounded
   source-read groups. Worker DNA caches share the original target allowance;
   results commit in original pair order before read-path traversal.
5. **Polish contigs.** Read mapping, unit-edit alignment, and local partial-order
   alignment produce two-pass consensus. Bit-vector scoring and checkpointed
   traceback reduce alignment memory while retaining deterministic gap placement.
   HiFi polishing is enabled by default; Nanopore polishing is enabled with `--polish`.
6. **Classify related contigs.** TurboANI separately identifies duplicates and
   alternate contigs from ANI and aligned fractions. Its default screening
   floor is 97.5% identity with k=16; duplicate and alternate ANI thresholds are
   99.9% and 99.0%. `--skip-dedup` skips this final classification.

The graph follows metaMDBG's compacted-unitig and multiplex evolution policies.
Unitig links use compact adjacency with indexed repeat hubs and batched edge
construction. Compaction keeps a growing spelling in traversal orientation
until the nonbranching path is complete and merges abundance counts in balanced
runs. Short successor lists remain contiguous in memory.
Universal sampling follows the same selection family as metaMDBG and rust-mdbg.
The default uses metaMDBG's MurmurHash3 x64/128 first 64-bit result, seed 42,
native canonical ACTG words, float-density bound and one-word endpoint trimming.
A fused rolling-word loop and an exact integer cutoff avoid redundant hashing
and full candidate arrays. It preserves native selection on valid DNA without
using the ntHash SIMD kernel. Murmur3 itself can be vectorized with a separate
kernel; the current hashing loop is scalar. Other mapping, alignment and ANI
SIMD paths remain enabled. Identical minimizers do not establish identical
downstream assemblies. Ambiguous bases split independent valid segments.
Hashes determine admission only: graph tokens retain exact canonical packed DNA
words, avoiding hash collisions as graph-node identities. Words above length 16
retain full 64-bit storage instead of truncating to the native u32 token type.
The CLI uses Murmur3 universal sampling with mode-specific homopolymer
compression. Older ntHash/window selectors remain in the library for retained
profile metadata and regression tests.
The resolved profile is recorded in `minimizer_selector.json`, `run.json` and
retained read-store metadata; incompatible saved sketches cannot be mixed.

Build with Rust 1.99 or newer. SIMD minimizer extraction requires AVX2 on
x86 or NEON on ARM. On x86-64, rust-edlib automatically selects its AVX-512F
kernel when the running CPU and operating system support it and the alignment
is eligible. This dispatch is enabled by default, including builds targeting
`x86-64-v3`; other machines use the portable bit-vector kernel.

## Compiling

For an x86-64 build with an AVX2 baseline and automatic Edlib AVX-512 dispatch:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

To also compile the optional POA AVX-512 support:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --features poa-avx512
```

Both builds enable Edlib's runtime dispatch. `poa-avx512` controls the separate
POA implementation. On ARM, use `cargo build --release --locked`.

The tests live beside their modules and cover minimizers/coordinates, native
Edlib/SPOA reference panels, compact graphs/spills, and CLI option contracts:

```sh
cargo test --release --locked
```

```sh
./target/release/turboasm asm --input reads.fastq.gz --out-dir assembly
```

For Nanopore input:

```sh
./target/release/turboasm asm --input reads.fastq.gz --nanopore --polish --out-dir assembly
```

Explicit `--correction-*` settings require `--nanopore`. ANI thresholds must
be between 80 and 100 percent, and cannot be combined with `--skip-dedup`.

Both modes accept multiple plain or gzip-compressed FASTA/FASTQ files after
`--input`. The output directory must be absent or empty. Threads default to all
logical CPU cores through `num_cpus`; `--threads N` overrides the default.
`--memory-gb` controls partition planning rather than imposing a process RAM
limit. Automatic final-mask query admission can reuse half the measured
headroom below the peak recorded before masking, after each complete target
index is resident. `--mask-memory-mb N` fixes the estimated concurrent query
budget in MiB; an oversized query runs alone. Masking refills the allowance as
queries finish. Each query reserves a fixed 8 MiB plus length-dependent work,
uses a local 1 MiB DP cache ceiling, and releases idle scratch before returning
its allowance. Active alignment matrices can exceed these estimates, which do
not impose a hard process RAM limit. `--temp-dir` selects the parent directory for temporary
data. Independent work shares a Rayon pool; k′ transitions and dependent graph
edits remain ordered. Run `turboasm asm --help` for all assembly options.

The CLI uses mimalloc by default for Rust allocations, reducing fragmentation
and retained RSS across repeated graph and mapping-index work. Library callers
retain control of their global allocator. Building the CLI with
`--no-default-features` selects the system allocator.

After graph preparation, the reconstruction-to-polishing transition and each
completed cohort wave, worker-local DP/POA scratch is released. At these
boundaries and between final masking/support phases, macOS and GNU Linux also
receive a best-effort request to return unused libc allocator pages to the OS;
mimalloc manages its own Rust-heap reclamation. These releases preserve live
allocations and configured memory budgets. Other platforms still release the
scratch buffers.

Finalization reports separate elapsed times for DNA interval masking, used-read
support, and terminal trimming with circular closure. Circular admission counts
supported, cropped circles within the configured estimated memory budget.
Automatic circular admission also uses measured headroom below the peak before
closure; an explicit `--circular-memory-mb` value retains its fixed allowance.
Each mask panel also reports index and query times, its query budget, and the
maximum admitted job count and estimated bytes.

The default nucleotide polishing kernel uses one score matrix when its
gap-opening penalty is zero and scores fit its SIMD range, reconstructing gap
scores during traceback with native SPOA's diagonal, deletion, then insertion
tie precedence. Nucleotide donors use deterministic GCC/libstdc++ sort ordering
for equal `(start, hash)` keys, matching the pinned native build.
Donor extraction follows native Edlib's edit-path ties and 1 MiB recursive
split convention using bounded Myers checkpoints, before nucleotide POA.
Nanopore minimizer-space POA retains its separate token alignment and consensus.

Logging defaults to `INFO`: one concise summary per k′ graph pass, stage
elapsed times/current and peak RSS, partition/panel progress and final assembly
statistics. Graph storage capacities, per-phase memory diagnostics and mapping
admission budgets are available at `DEBUG` through the existing logger:

```sh
RUST_LOG=turboasm=debug ./target/release/turboasm asm --input reads.fastq.gz --out-dir assembly
```

The primary assembly is `contigs.fasta`. Alternate and duplicate sequences are
written separately, while `all_contigs.fasta` retains all classified sequences.
`contig_classification.tsv`, `assembly_graph.gfa` and `run.json` provide the
classifications, graph paths and run statistics.

## Separate assembly diagnostics

`diag` examines existing contigs and original reads. It does not run or
modify the assembly pipeline. Its offline HTML report shows one selected
contig at a time, with aligned coverage and GC tracks, clipping, unsupported
intervals, SNVs, small indels, possible chimeric junctions, repeat spans and
ribosomal-protein annotations. Controls allow contig selection and zooming;
JSON and TSV outputs retain the underlying statistics.

[Open the interactive Zymo HiFi example](https://jianshu93.github.io/site-assets/turboasm-diag-zymo/report.html):
six example contigs from an assembly of 55,034 reads (500 Mb) from
[SRR13128014](https://www.ncbi.nlm.nih.gov/sra/SRR13128014). This is a testing subset,
not the full dataset. The demo retains the original full-assembly mapping evidence;
its downloadable JSON and TSV files cover all 278 contigs.

Use the same original reads to inspect assemblies produced by different tools.
Each assembly is mapped and assessed independently; provide its topology metadata
when the FASTA headers do not identify circular contigs.

```sh
./target/release/turboasm diag --input reads.fastq.gz --contigs assembly/contigs.fasta \
  --out-dir diagnostics --threads 32 --memory-gb 8
```

For Nanopore reads and an assembly with separate topology metadata:

```sh
./target/release/turboasm diag --input nanopore.fastq.gz --contigs contigs.fasta.gz \
  --nanopore --circular-metadata topology.tsv --out-dir nanopore-diagnostics
```

Open `diagnostics/report.html` in a browser with WebAssembly support. Keep the
complete output directory together, including `assets/`, `contigs/` and
`pileup/`, when sharing it. No server, Python, external mapper or internet
connection is needed. Diagnostics accepts multiple plain or gzip-compressed
FASTA/FASTQ read files after `--input`; its output directory must be absent or
empty. HiFi mapping is the default; `--nanopore` selects Nanopore parameters.

Start with the searchable contig list and its evidence filters, select a contig,
then zoom to a region or hover over a track to inspect the underlying evidence.
The report offers separate SVG exports for the current signal tracks, repeat
dotplot and complete selected read-pileup window.

| Output | Contents |
|---|---|
| `report.html`, `assets/`, `contigs/`, `pileup/` | Offline interactive report and read-position tiles |
| `report.json`, `summary.tsv` | Structured measurements, methods and per-contig summary |
| `small_variants.tsv` | All observed SNVs and small indels, support counts and gene overlaps |
| `genes.tsv` | Predicted gene coordinates, strands and window-edge status |
| `repeat_summary.tsv`, `repeat_alignments.tsv`, `repeat_families.tsv` | Repeat measurements, representative matches and observed family loci |

Read mapping runs in parallel through the in-process Rust mapper. All contigs
share one reference index, with known circles doubled, and every input file is
streamed once in batches targeting 64 MiB (at most 8,192 reads). This permits
global primary/secondary ranking without repeated decompression and mapping
passes. Coordinate-bin variant/coverage processing and per-contig HTML generation
also use the requested workers; output order is deterministic. Mapping progress
is logged at most every 30 seconds, with detailed read counts at `DEBUG`.
Stage timings separate mapping, evidence processing and report generation.
`--memory-gb` is a scratch-buffering hint; diagnostics has no hard RAM limit.
The complete reference index, concurrent workers and retained report data can
consume substantially more RAM than the former partitioned implementation.

Hover over the coverage track to open a **read-position pileup** for a 1, 5, 10,
25 or 50 kb window; click coverage to pin it, and use **Follow hover** to resume.
Gray blocks show aligned read positions, red marks true clipped ends, blue marks
indels and teal marks supplementary placements. Secondary and MAPQ 0 evidence
remains available and is shown lighter. Hover a read for its source ID, query
coordinates, strand, MAPQ and mapping role. Nonoverlapping placements share rows;
placement and distinct-source-read counts are separate from coverage depth.

The existing mapping pass captures CIGAR geometry without storing read DNA or
qualities. Coordinate tiles in `pileup/` load only for the inspected region;
**Load more alignments** extends a partial view. Display limits are labelled and
do not change diagnostic counts. Keep `pileup/` with the HTML/assets when copying
the report. Earlier reports need a new `diag` run to collect read positions.

**Save whole pileup SVG** exports the entire selected window, including every
packed read row below the scroll area. It loads all indexed evidence for that
window even when the screen shows a partial subset; missing chunks prevent a
partial download. Hovering elsewhere during export does not change the saved
window.

All diagnostic browser interactions are written in Rust and compiled to
WebAssembly. Reports embed the compiled viewer with generated browser bindings;
no server, Node or online assets are required. See
[the viewer build instructions](diagnostics-web/README.md) for source layout and
regeneration. Normal TurboASM builds use the bundled viewer asset.

**Save current SVG** exports the selected contig region and enabled tracks with
axis lines, ticks, numeric tick labels and axis titles. Coverage, GC and variant
counts retain their separate scales. **Save repeat SVG** includes both axes and
their units, tick marks and labels, contig title and legend while preserving the
repeat filters. Both exports are standalone vector images.

Repeat measurements cover linear and circular contigs, without an external
reference genome. For the selected contig, a self-alignment dotplot shows direct
and inverted matches with coordinates, lengths and identities; controls filter
both the overview highlights and the dotplot, and export the plot as SVG. The
initial display shows only alignments **at least 5 kb** long. Lower Minimum
alignment length to recover shorter matches. This is a display preference,
not a paper-defined alarm; ordinary self-alignment counts have neutral badges.
The repeat-rich-circle flag still uses the complete measured repeat coverage.
Summary statistics describe
retained, deduplicated representative alignments. Repeat-family tables report
distinct observed loci and their orientation. Their copy counts describe the
assembled sequence; they do not establish biological copy number or an assembly
error. Overlapping/tandem or inconsistent groups can have unresolved counts.
Short exact repeat loci can be projected through longer exact matches to recover
nested families; those families are labelled with their inferred evidence.
The short-circle repeat flag remains a separate screening result.

`repeat_summary.tsv` contains one row per contig, `repeat_alignments.tsv` the
retained off-diagonal matches, and `repeat_families.tsv` one row per reported
family locus. Coordinates are zero-based and half-open; identity is a fraction
from 0 to 1. Exact matching and seeded self-alignment run in parallel across
contigs. Work and detail limits prevent repetitive sequences from generating
quadratically many records; incomplete searches and truncated details are
explicitly labelled in the report and tables. A negative search does not prove
that a contig has no repeats. Family length is the longest retained alignment,
including gap columns, rather than an inferred tandem-repeat period. The JSON
report schema is version 5.

Automatic ribosomal-protein detection calls
[the FragGeneScanRs library](https://gitlab.com/Jianshu_Zhao/fraggenescanrs)
directly in memory, using its embedded `complete` training model. It launches no
gene-caller process and requires no installed FragGeneScanRs executable or
training files. The dependency is pinned in Cargo and recorded in each report.
Protein searches use
[hmmer-pure-rs](https://github.com/henriksson-lab/hmmer-pure-rs) as a Rust library.
Versioned bacterial/archaeal RP profiles and their gathering cutoffs are bundled
for offline use; their sources, accessions and checksums are recorded under
`resources/rp`. `--rp-models FILE` accepts an alternative HMM collection with
gathering cutoffs. Gene calls on all contigs provide variant-overlap annotations;
RP profile searches remain limited to eligible known circular contigs. Prediction
waves hold at most 1 MiB of DNA. Longer contigs use overlapping windows with
16 kb flanks; unusually long genes and window-edge predictions may be incomplete.
`genes.tsv` records contig-local gene IDs, spans, strands and window-edge status.
Protein bodies are released after each wave.

Circular topology is read from an adjacent TurboASM
`contig_classification.tsv` or `assembly_graph.gfa`, or from FASTA header fields
`circular=true` / `circular=false`, or metaMDBG's `circular=yes` /
`circular=no`. Native metaMDBG `contigs.fasta.gz` can be used directly without
decompression or a separate topology file. When headers lack topology, supply
`--circular-metadata FILE`: a TSV with `contig` and `circular` columns, or a GFA
with `TP:Z:circular` / `TP:Z:linear` tags. Missing topology is shown as unknown;
it cannot establish a repeat-rich-circle or RP-circle flag.

The report follows the screening ideas in
[Troubleshooting common errors in assemblies of long-read metagenomes](https://www.nature.com/articles/s41587-025-02971-8):

- Unsupported intervals have exact zero aligned-base depth for **more than
  1,000 bp**. Display binning does not determine these intervals.
- Clipping evidence records read-end positions and distinguishes exact-site
  clipping from the conservative alarms requiring no spanning-read rescue.
  By default, the plot shows only these warnings: exact-site flags require
  **100% clipping with at least 11 distinct aligned reads**, excluding the
  terminal 100 bp of linear references. This is slightly stricter than the
  paper's stated minimum of 10× coverage. The optional **Raw clipped-read
  endpoints (context)** checkbox reveals faint gray bins; these pool endpoints
  at different positions and do not represent a site-specific clipping fraction.
- GC tracks show **G+C / A+C+G+T**, excluding ambiguous bases, in windows
  targeting 1 kb (at most 2,000 display bins per contig). Hover and zoom compare
  GC with depth, clipping and zero-coverage intervals at the same coordinates.
- SNVs and **1–50 bp indels** use every retained **primary, secondary and
  supplementary alignment observation**, including MAPQ 0. Reference support
  from a secondary placement is retained even if another placement of that read
  disagrees. The default view uses these paper-style counts: **zero** reference
  support is unsupported; **nonzero but <50%** is minority. Classification needs
  **10 alignment observations**. No base-quality, MAPQ or primary-only gate applies.
- The optional **mapping-confident subset** uses at least 10 unique unconflicted
  source reads backed by nonsecondary MAPQ ≥10 placements corroborating the
  paper-style category. It never replaces or removes secondary support from the
  default statistics. All references share one index for globally ranked mapping
  labels and MAPQ. Neither tier proves an error.
- `small_variants.tsv` contains every observed variant and gene overlap;
  HTML/JSON retain bounded examples and display bins. Variant depth counts
  alignment records; coverage counts distinct-source-read unions, so their depths
  can differ. Only equivalent artificial circular-index copies are deduplicated
  in variant counts. Circular deletion ends may exceed contig length and carry
  an origin-wrap flag. Other indel alleles stay in the denominator; unanchored
  and compound events are unassessed. Assembly-length and callable-base rates
  use separate denominators. Non-triplet indels in genes indicate possible
  effects, not proven gene loss. Legacy raw fields ending in `_reads` count
  alignment observations; `support_unit` records this explicitly.
- Possible chimeric junctions combine read-support breaks with flanking GC or
  coverage changes. Candidates retain their supporting evidence and ambiguity.
  The composite thresholds are a documented heuristic inspired by Figure 2;
  taxonomy and single-copy-marker duplication are not assessed. GC changes alone
  do not establish a chimera, and an unflagged contig is not certified correct.
- Repeat-rich circles are **shorter than 50 kb**, with **more than 70%** repeat
  coverage from off-diagonal self-alignments of **more than 200 bp** and
  **at least 80%** identity. Measurements and dotplots are also reported for
  linear contigs and larger circles; those do not receive this circle-specific
  flag.
- RP circles are **shorter than 500 kb** and contain **at least three distinct
  RP families**. Multiple copies of one family count once.

These are investigation flags, not confirmed errors. This implementation is
paper-inspired, not a bit-identical reproduction of the published workflow:
secondary admission uses score ratio **1.0** and the native **five-secondary**
cap, matching `-p 1 -N 5`, including native near-score exceptions. Native preset
index/chain defaults are used without the former occurrence cap or `NO_LJOIN`
override. In-process DNA is available for secondary records, serving the role of
`--secondary-seq`. HiFi uses `map-hifi`; ONT uses `map-ont` as an extension.

Remaining adaptations are explicit: equivalent circular-index copies are removed
and coverage unions each source read's aligned bases. Primary/secondary ranking
uses the complete assembly in one index. Results can differ from earlier
partitioned diagnostic runs because those ranked alignments within each panel.
The Rust mapper does not guarantee
bit-identical minimap2 v2.28 alignments or anvi'o statistics.

Rust seeded self-alignment differs in repeat
sensitivity from BLAST, and FragGeneScanRs can predict different genes from
Prodigal. Exact direct/inverted repeats use a suffix array; a work cap bounds
the imperfect self-alignment fallback, and incomplete searches are labelled
explicitly. The report records these choices. `--memory-gb` tunes scratch
buffering; it does not split the reference index or impose a hard process limit.
Diagnostics run only when explicitly requested.

## Dependencies and license

TurboASM uses Murmur3 for default universal selection and SIMD ntHash from
[seq-hash](https://github.com/rust-seq/seq-hash) through
[SimdMinimizers](https://github.com/rust-seq/simd-minimizers) for optional
ntHash/window profiles,
[needletail](https://github.com/onecodex/needletail), petgraph and Rayon.
Mapping, nucleotide POA and ANI estimation are local Rust modules adapted from
[rammap](https://github.com/jwanglab/rammap),
[minipoa-rs](https://github.com/jianshu93/minipoa-rs) and
[TurboANI](https://github.com/jianshu93/TurboANI), respectively. Nanopore
minimizer-space correction follows the sparse/dense overlap and weighted
consensus approach of [nanoMDBG](https://doi.org/10.1038/s41467-026-69760-y).
No separate mapper, POA or ANI executable is
required.

TurboASM's own code uses the MIT license. Required copyright notices for
incorporated MIT code are retained in [LICENSE](LICENSE). The linked
`frag_gene_scan_rs` dependency is GPL-3.0-or-later; its upstream license is
[available here](https://gitlab.com/Jianshu_Zhao/fraggenescanrs/-/blob/main/LICENSE).
