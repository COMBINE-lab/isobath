---
title: Output files
description: Structure and columns of GTF catalogs, abundance tables, ambiguity families, profile intervals, and cohort matrices written by isobath.
---

Every `isobath` run writes its outputs atomically with full SHA-256 input/output provenance in a manifest JSON file, preventing partial or corrupted files if a job is interrupted.

## Single-sample outputs (`isobath assemble` / `solve-loci`)

Under `isobath assemble --out-dir <DIR>`, all files share the prefix `<DIR>/assembly` (with default penalty label `lambda64.g0` in guided mode or `lambda16.g0` in annotation-free mode).

### Transcript catalogs (GTF)

`isobath` writes nested call sets in increasing order of permissiveness:

| File | Contents | Recommended use |
|---|---|---|
| `assembly.lambda64.g0.gtf` | Primary reported catalog (individually identified transcripts plus one representative per ambiguity family). | Default downstream transcriptome annotation. |
| `assembly.lambda64.g0-id.gtf` | Strictly individually identified transcripts only (removal LRT passes threshold with ≥ 1 unique read). | Highest-specificity analyses excluding ambiguous isoforms. |
| `assembly.lambda64.g0-rep.gtf` | Identified transcripts plus one highest-ranked representative per reported ambiguity family. | Explicit representative-tier view matching `assembly.lambda64.g0.counts.tsv`. |
| `assembly.lambda64.g0-fam.gtf` | Identified transcripts plus *all* active members of every reported ambiguity family. | Full catalog for member-level quantification or optional post-hoc `oarfish` re-quantification. |

### Abundance and identification tables (TSV)

| File | Description |
|---|---|
| `assembly.lambda64.g0.counts.tsv` | Representative-level estimated read counts and within-locus `theta` for every transcript in the primary catalog. |
| `assembly.abundance.tsv` | Member-level posterior assigned read counts and relative abundances across all active transcripts and family members. |
| `assembly.identify.tsv` | Complete per-candidate table: locus, coordinates, `annotated_id`, `in_selection`, `tier` (`identified`, `family`, `none`), removal `lrt`, threshold `delta`, `theta`, `theta_reported`, conditional 95% profile-likelihood bounds `theta_lo`/`theta_hi` (when `--intervals true`), `n_compatible`, `n_unique`, novelty counts, family ID, `exons`, and numerical convergence diagnostics (`interval_status`, `interval_nonconverged_fits`, `interval_max_optimality_gap`). |
| `assembly.families.tsv` | Ambiguity-family summary: locus, family ID, comma-separated member paths, chosen representative, joint removal LRT, family-level `theta`, assigned read count, and family-level conditional 95% profile bounds `theta_lo`/`theta_hi`. |

### Calibration, diagnostics, and provenance

| File | Description |
|---|---|
| `assembly.endmodel.txt` | Fitted truncation probabilities (`t5`, `t3`), exponential tail scales (`scale5`, `scale3`), and poly(A) sensitivity / false-positive rate. |
| `assembly.bayes_phat.txt` | Self-calibrated length-stratified 5' and 3' read-end completeness `p_hat(s, L)` measured from single-isoform loci. |
| `assembly.noise.txt` | Calibrated background contamination weight `eps`. |
| `assembly.loci.jsonl.gz` | Reusable compressed per-locus splice graphs and physical read classes (can be passed directly into `isobath solve-cohort`). |
| `assembly.manifest.json` | Full transactional provenance: binary version & SHA-256, resolved CLI options, input/output SHA-256 checksums, and per-stage wall-time breakdown. |

## Multi-sample cohort outputs (`isobath solve-cohort`)

Given `--out <PREFIX>` and `K` named samples:

| File | Description |
|---|---|
| `{prefix}.gtf` | Unified cohort transcript catalog (identified transcripts plus ambiguity-family representatives). |
| `{prefix}.id.gtf` | Strictly individually identified cohort transcripts. |
| `{prefix}.counts_matrix.tsv` | `transcript x sample` matrix of representative-level estimated read counts. |
| `{prefix}.member_counts_matrix.tsv` | `transcript x sample` matrix of member-level posterior read counts across all active family members. |
| `{prefix}.theta_matrix.tsv` | `transcript x sample` matrix of per-sample within-locus relative abundances `theta^(k)`. |
| `{prefix}.cohort_identify.tsv` | Pooled removal LRT, per-sample compatibility counts, novelty status, and identification tier per cohort transcript. |
| `{prefix}.calibration.tsv` | Per-sample calibrated truncation, background noise, and completeness parameters across all `K` samples. |
| `{prefix}.manifest.json` | Cohort provenance manifest with SHA-256 checksums for all `K` input `.loci.jsonl.gz` files and every output file. |
