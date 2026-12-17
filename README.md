# TurboASM

TurboASM is a Rust assembler for long-read metagenomes based on the
multi-k minimizer de Bruijn graph algorithm of
[metaMDBG](https://doi.org/10.1038/s41587-023-01983-6).
PacBio HiFi is the default input. Nanopore reads use minimizer-space correction
before assembly [nanoMDBG](https://doi.org/10.1038/s41467-026-69760-y).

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
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --locked
```

To also compile the optional POA AVX-512 support:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --locked --features poa-avx512
```

Both builds enable Edlib's runtime dispatch. `poa-avx512` controls the separate
POA implementation. On ARM, use `cargo build --release --locked`.

The tests live beside their modules and cover minimizers/coordinates, native
Edlib/SPOA reference panels, compact graphs/spills, and CLI option contracts:

```sh
cargo test --release --locked
```

```sh
./target/release/turboasm --input reads.fastq.gz --out-dir assembly
```

For Nanopore input:

```sh
./target/release/turboasm --input reads.fastq.gz --nanopore --polish --out-dir assembly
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
edits remain ordered. Run `--help` for all options.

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
RUST_LOG=turboasm=debug ./target/release/turboasm --input reads.fastq.gz --out-dir assembly
```

The primary assembly is `contigs.fasta`. Alternate and duplicate sequences are
written separately, while `all_contigs.fasta` retains all classified sequences.
`contig_classification.tsv`, `assembly_graph.gfa` and `run.json` provide the
classifications, graph paths and run statistics.

## Accuracy
A few common errors assemblers may have are computed and compared with other assemblers using the HADs dataset.

<div align="center">
  <img width="75%" src ="HADS-four-assembler-check.jpg">
</div>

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

TurboASM is distributed under the MIT license. Required copyright notices for
incorporated MIT code are retained in [LICENSE](LICENSE).
