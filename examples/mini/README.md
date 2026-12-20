# Mini Quickstart Example

A tiny (<100 KB) synthetic dataset on a single 80 kb chromosome (`chr1`) containing:
- **6 single-isoform calibration genes** (`GENE_CAL1`–`GENE_CAL6`, 45 reads each)
- **1 multi-isoform gene** (`GENE_MULTI`) with 2 annotated isoforms (`TX_MULTI.1`, `TX_MULTI.2`) plus **1 novel exon-skipping isoform** (30 reads, withheld from `annotation.gtf`)
- **1 unannotated intergenic gene** (40 reads, absent from `annotation.gtf`)

## Try it (<1 second)

```sh
# Reference-guided discovery (recovers all 8 annotated isoforms + 1 novel isoform + 1 novel intergenic locus):
isobath assemble \
  -b examples/mini/reads.bam \
  -g examples/mini/annotation.gtf \
  -r examples/mini/genome.fa \
  -p pacbio \
  -o /tmp/isobath_mini_guided

# Pure annotation-free (de novo) discovery (omit -g):
isobath assemble \
  -b examples/mini/reads.bam \
  -r examples/mini/genome.fa \
  -p ont \
  -o /tmp/isobath_mini_denovo
```
