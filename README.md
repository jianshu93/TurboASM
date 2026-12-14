# TurboASM

TurboASM is a Rust assembler for long-read metagenomes based on the
multi-k minimizer de Bruijn graph algorithm of
[metaMDBG](https://doi.org/10.1038/s41587-023-01983-6).
PacBio HiFi is the default input. Nanopore reads use minimizer-space correction
before assembly [nanoMDBG](https://doi.org/10.1038/s41467-026-69760-y).

The algorithm represents each read as an ordered sequence of minimizers and
assembles this smaller representation before reconstructing nucleotide contigs:

1. **Extract minimizers.** Needletail streams FASTA/FASTQ input. SimdMinimizers
   selects canonical minimizers and records their original-read positions.
   HiFi reads undergo homopolymer compression for selection. The defaults are
   15-base minimizers and a window of 399 consecutive k-mers, corresponding to
   a nominal density of 0.005.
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
Windowed SIMD anchor selection differs from metaMDBG's hash-threshold sampling,
so identical assembly output is not implied by the shared graph algorithm.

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

```sh
./target/release/turboasm --input reads.fastq.gz --out-dir assembly
```

For Nanopore input:

```sh
./target/release/turboasm --input reads.fastq.gz --nanopore --polish --out-dir assembly
```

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

Finalization reports separate elapsed times for DNA interval masking, used-read
support, and terminal trimming with circular closure. Circular admission counts
supported, cropped circles within the configured estimated memory budget.
Automatic circular admission also uses measured headroom below the peak before
closure; an explicit `--circular-memory-mb` value retains its fixed allowance.
Each mask panel also reports index and query times, its query budget, and the
maximum admitted job count and estimated bytes.

The default nucleotide polishing kernel uses one score matrix when its
gap-opening penalty is zero and scores fit its SIMD range, reconstructing gap
scores during traceback with the same tie decisions.
Nanopore minimizer-space POA retains its separate token alignment and consensus.

The primary assembly is `contigs.fasta`. Alternate and duplicate sequences are
written separately, while `all_contigs.fasta` retains all classified sequences.
`contig_classification.tsv`, `assembly_graph.gfa` and `run.json` provide the
classifications, graph paths and run statistics.

## Accuracy
A few common errors assemblers may have are computed and compared with other assemblers using the HADs dataset.

<div align="center">
  <img width="75%" src ="HADS-four-assembler-check.jpg">
</div>

TurboASM uses [SimdMinimizers](https://github.com/rust-seq/simd-minimizers),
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
