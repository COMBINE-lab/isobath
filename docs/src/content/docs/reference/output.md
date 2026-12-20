---
title: Output files
description: Structure and columns of GTF catalogs, abundance tables, ambiguity families, profile intervals, and cohort matrices written by isobath.
---

Every `isobath` run writes its outputs atomically with BLAKE3 output checksums and full run provenance in a manifest JSON file, preventing partial or corrupted files if a job is interrupted. (Pass `--checksum-inputs` if you also want full BLAKE3 content checksums of every input BAM/FASTA/GTF.)

## Single-sample outputs (`isobath assemble`)

Under `isobath assemble -o <DIR>`, all files share the clean prefix `<DIR>/assembly`. (If you pass a multi-value `--lambda` sweep or invoke `solve-loci` directly, operating-point labels such as `.lambda64.g0-rep.gtf` are included to separate each sweep point.)

### Transcript catalogs (GTF)

`isobath` writes nested call sets in increasing order of permissiveness:

| File | Contents | Recommended use |
|---|---|---|
| `assembly.gtf` | Primary reported catalog (individually identified transcripts plus one representative per ambiguity family, with Bayesian endpoint placement). | Default downstream transcriptome annotation (matches `assembly.counts.tsv`). |
| `assembly.identified.gtf` | Strictly individually identified transcripts only (removal LRT passes threshold with ≥ 1 unique read). | Highest-specificity analyses excluding ambiguous isoforms. |
| `assembly.all_members.gtf` | Identified transcripts plus *all* active members of every reported ambiguity family. | Full catalog for member-level quantification or optional post-hoc `oarfish` re-quantification. |

### Abundance and identification tables (TSV)

| File | Description |
|---|---|
| `assembly.counts.tsv` | Representative-level estimated read counts and within-locus `theta` for every transcript in `assembly.gtf`. |
| `assembly.abundance.tsv` | Member-level posterior assigned read counts and relative abundances across all active transcripts and family members (`assembly.all_members.gtf`). |
| `assembly.identify.tsv` | Complete per-candidate table: locus, coordinates, `annotated_id`, `in_selection`, `tier` (`identified`, `representative`, `member`, `none`), removal `lrt`, threshold `delta`, `theta`, `theta_reported`, conditional 95% profile-likelihood bounds `theta_lo`/`theta_hi` (when `--intervals` is enabled), `n_compatible`, `n_unique`, novelty counts, family ID, `exons`, and numerical convergence diagnostics. |
| `assembly.families.tsv` | Ambiguity-family summary: locus, family ID, comma-separated member paths, chosen representative, joint removal LRT, family-level `theta`, assigned read count, and family-level conditional 95% profile bounds `theta_lo`/`theta_hi`. |

### Calibration, diagnostics, and provenance

| File | Description |
|---|---|
| `assembly.endmodel.txt` | Fitted truncation probabilities (`t5`, `t3`), exponential tail scales (`scale5`, `scale3`), and poly(A) sensitivity / false-positive rate. |
| `assembly.bayes_phat.txt` | Self-calibrated length-stratified 5' and 3' read-end completeness `p_hat(s, L)` measured from single-isoform loci. |
| `assembly.noise.txt` | Calibrated background contamination weight `eps`. |
| `assembly.loci.jsonl.gz` | Reusable compressed per-locus splice graphs and physical read classes (can be passed directly into `isobath solve-cohort`). |
| `assembly.manifest.json` | Full transactional provenance: binary version & BLAKE3 hash, resolved CLI options, input metadata (or BLAKE3 checksums with `--checksum-inputs`), output BLAKE3 checksums, and per-stage wall-time breakdown. |

## Multi-sample cohort outputs (`isobath solve-cohort`)

Given `-o <PREFIX>` and `K` named samples:

| File | Description |
|---|---|
| `{prefix}.gtf` | Unified cohort transcript catalog (identified transcripts plus ambiguity-family representatives). |
| `{prefix}.id.gtf` | Strictly individually identified cohort transcripts. |
| `{prefix}.counts_matrix.tsv` | `transcript x sample` matrix of representative-level estimated read counts. |
| `{prefix}.member_counts_matrix.tsv` | `transcript x sample` matrix of member-level posterior read counts across all active family members. |
| `{prefix}.theta_matrix.tsv` | `transcript x sample` matrix of per-sample within-locus relative abundances `theta^(k)`. |
| `{prefix}.cohort_identify.tsv` | Pooled removal LRT, per-sample compatibility counts, novelty status, and identification tier per cohort transcript. |
| `{prefix}.calibration.tsv` | Per-sample calibrated truncation, background noise, and completeness parameters across all `K` samples. |
| `{prefix}.manifest.json` | Cohort provenance manifest with input metadata and BLAKE3 output checksums. |
