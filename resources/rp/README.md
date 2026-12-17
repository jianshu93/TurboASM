# Ribosomal-protein model panel

`ribosomal.hmm.gz` contains 55 distinct **Pfam** protein-family HMMs. It is data,
not code from anvi'o. Pfam distributes downloadable data under **CC0-1.0**:
https://pfam-docs.readthedocs.io/en/latest/pfam.html . The original model names,
accessions, parameters, and gathering cutoffs are retained.

Selection follows the reproducible workflow for *Troubleshooting common errors
in assemblies of long-read metagenomes*:
https://merenlab.org/data/benchmarking-long-read-assemblers/ . Select model names
containing `riboso` (case-insensitive) from `Bacteria_71` and `Archaea_76`; retain
one model per accession. Shared models have identical parameters; only their
HMMER version header differs. The bacterial copy is kept.

Source snapshot: anvi'o commit `0539100089adc890f3e12c0521e8c69e5786d6b1`:

- https://github.com/merenlab/anvio/blob/0539100089adc890f3e12c0521e8c69e5786d6b1/anvio/data/hmm/Bacteria_71/genes.hmm.gz
- https://github.com/merenlab/anvio/blob/0539100089adc890f3e12c0521e8c69e5786d6b1/anvio/data/hmm/Archaea_76/genes.hmm.gz

`models.tsv` records membership and sequence/domain GA cutoffs; `provenance.json`
records checksums. Both sequence and domain scores must pass their gathering
thresholds. `Bacteria_71` is the modified Lee set and `Archaea_76` the Lee set;
cite Lee 2019 (https://doi.org/10.1093/bioinformatics/btz188) and Pfam.

TurboASM predicts genes in memory using the **frag_gene_scan_rs** library from
https://gitlab.com/Jianshu_Zhao/fraggenescanrs, pinned at
`7bb6708a22786d9840d5f249993ae60cd15b7dd8` (package 1.0.1), with its embedded
`complete` training model and whole-genome mode (`-w 1 -t complete` equivalent),
then uses **hmmer-pure-rs 0.10.0**, pinned to release commit
`c58fa4484adbce44a2580b1626d3a104f709b327`. The original workflow used
Prodigal/anvi'o, so individual annotations may differ. The final RP-circle rule
is unchanged: a known circle shorter than 500,000 bp with at least three distinct
RP families. Multiple copies count once. Gene coordinates are zero-based,
half-open intervals covering the entire predicted gene. Linear-reference gene
prediction can miss an ORF crossing a circular sequence's origin.

FragGeneScanRs is linked as a Rust library (GPL-3.0-or-later); no executable,
protein FASTA file, or external training-model directory is required.
The HMM library is BSD-3-Clause. Failed model loading or annotation raises an
explicit diagnostics error rather than becoming a negative RP result.

The small gene-caller regression fixture `ecoli-test-operon.fasta` is the
NC_000913.3 interval 3,439,001–3,454,000 (one-based, inclusive). Tests predict
genes and RP families on both the original and reverse-complement sequence.

`ecoli-test-proteins.faa` contains the exact Escherichia coli K-12 MG1655 RefSeq
proteins NP_418411.1 (rplA/L1), NP_417776.1 (rplB/L2), and NP_417779.1 (rplC/L3).
It is a small positive test fixture from assembly GCF_000005845.2, downloaded
2026-12-17 from NCBI:
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_protein.faa.gz .
The test searches actual proteins against the complete panel and checks that
the three expected distinct families pass their model-specific cutoffs.
