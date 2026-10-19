# Visualization Utilities

Run these tools from the StarTrak repository root in the pipeline's Python
environment. Plotting needs `numpy`, `pandas`, and `matplotlib`; BAM analysis also
needs `samtools`.

| Tool | Use |
| --- | --- |
| `viz/drawVAR6panel.py` | Plot a variant's spatial allele frequency and read counts |
| `viz/knowVAR.py` | Assign variant-supporting multi-mapping reads to genes |

Variants use `chrom:pos:ref:alt`, for example `MT:3243:A:G`.
Variant files contain one entry per line; blank lines and `#` comments are ignored.

## Spatial plots: drawVAR6panel.py

For an existing run, let the script locate the matrix, BAM, and spot metadata:

```bash
python3 viz/drawVAR6panel.py \
  --result-dir result \
  --variant-input variants.txt \
  --patho-img pathology.png
```

`--result-dir` accepts the output root or its `result` directory. Omit
`--patho-img` for three spatial panels. For explicit input paths:

```bash
python3 viz/drawVAR6panel.py \
  --variant-input 'MT:3243:A:G,7:140453136:A:T' \
  --variation-matrix result/RNA_var_mat.txt.gz \
  --spot-meta-tsv result/spot_meta.tsv \
  --patho-img pathology.png
```

The matrix is TSV or gzipped TSV with variant rows, spot columns, and
`alt/depth` cells. The variant column is usually `variation` or `vcfvar`.
`--variant-input` accepts either a file or a comma-separated list and removes
duplicates while preserving order.

To count directly from BAM, replace `--variation-matrix` with:

```bash
--bam result/sample.bam --ref-fasta reference/ref.fa --threads 8
```

- Supply `--spot-meta-tsv` or `--pixelloc` (one spot ID per line) when no matrix
  provides the spot IDs. IDs must match those encoded in BAM read names.
- `--bam2mat-awk RNA` or `--bam2mat-awk 10x` selects the read-name parsing mode.
- With both matrix and BAM, only missing variants are counted from BAM.
  Supply `--ref-fasta` for mpileup fallback, including in `--result-dir` mode.
- Unresolved variants are warned about and skipped; no matches means no figures.

### Coordinates and output

Metadata is keyed by `spot` or `pixel`; `*_spots_used.tsv` is also accepted.
Spots absent from metadata are omitted. Coordinate priority is:

1. `imageX/imageY`
2. `x_pixel/y_pixel`
3. `X/Y` (array layout only, without image overlay)

Six panels require a readable pathology image and finite image coordinates for
all plotted spots. Otherwise, the output has three panels. Without usable
coordinates, spot names such as `row_col` or `rowxcol` determine layout; a square
grid is the final fallback.

Each variant produces a PNG such as `rank001_MT_3243_A_G.png` under
`figure/var6panel/` beside the matrix, or beside the BAM in BAM-only mode.
Set `--out-dir` or `--dpi` to change the destination or resolution (default 180).

- **AF:** `alt / depth`, shown as percentages; the default color range usually
  uses the 10th–90th percentiles.
- **Mut count:** alt reads. **WT count:** `max(depth - alt, 0)`.
  Both count panels use `log(count + 1)` coloring.
- Gray spots form the spatial background; colored spots show informative values.

## Gene assignments: knowVAR.py

```bash
python3 viz/knowVAR.py variants.txt result/sample_MM.bam reference/genes.gtf \
  --output-prefix result/annotation/sample_mm_review \
  --threads 8
```

This tool requires a variant **file**, a BAM/SAM readable by `samtools view`
with valid `@SQ` headers, and a matching GTF. Use alignments that retain the
multi-mapping records of interest. Substitutions and simple insertions/deletions
are supported; complex variants are skipped with a warning.

The tool finds supporting read names, collects their mappings, and overlaps
them with GTF exons (or genes if exons are absent). Outputs are
`<prefix>.stranded.tsv` and `<prefix>.unstranded.tsv`; the default prefix is
`<variant-list-path>.knowVAR`.

Each row contains a variant followed by alternating gene and weight fields.
Each supporting read name with gene overlaps contributes a total weight of 1,
split equally among its genes. Genes are sorted by descending weight.
The stranded output checks alignment strand against the GTF; unstranded ignores it.

If assignments are empty, check BAM/GTF genome builds, contig names, and retained
alignments. Large BAMs are rescanned, so keep variant lists focused.

For all options:

```bash
python3 viz/drawVAR6panel.py --help
python3 viz/knowVAR.py --help
```
