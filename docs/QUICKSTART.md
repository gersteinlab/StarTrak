# Quick Start

Install the environment and check input formats in the [README](../README.md).
Run these commands from the `StarTrak/` directory, replacing `/path/to/...` with your files.
Use a reference and annotation VCFs that match the BAM's genome build and chromosome names.
The SNP and RNA-editing VCFs are optional; omitted sources are not used for annotation or exclusion.

## BAM input

```bash
bash StarTrak.sh \
  --input-bam /path/to/input.bam \
  --ref-fasta /path/to/ref.fa \
  --spot-meta-tsv /path/to/spot_meta.tsv \
  --exp-mat /path/to/expmat.tsv.gz \
  --snp-vcf /path/to/gnomad.vcf.gz \
  --rnaedit-vcf /path/to/rnaedit.vcf.gz \
  --sample-id SAMPLE --out-dir result --threads 8
```

Expression can also be supplied with `--exp-folder /path/to/10x_matrix_dir`.
Single-cell encode requires expression input. For spatial data, add
`--patho-img /path/to/image.png` to include image features.
Metadata needs a `spot` or `pixel` ID column; `call` also needs `tumor` labels.
Use `--no-tumor` to skip `call` when tumor labels are unavailable.

## 10x bundle

```bash
bash StarTrak.sh \
  --tenx-input /path/to/tenx_bundle \
  --ref-fasta /path/to/ref.fa \
  --snp-vcf /path/to/gnomad.vcf.gz \
  --rnaedit-vcf /path/to/rnaedit.vcf.gz \
  --sample-id SAMPLE --out-dir result --threads 8
```

The bundle needs `possorted_genome_bam.bam`, `possorted_bam.bam`, or one unique BAM;
a `*tissue_{hires,lowres,fullres}_image*.{png,jpg,jpeg,tif,tiff}` image;
`tissue_positions_list.csv(.gz)`; and `scalefactors_json.json(.gz)`.
Include `matrix.mtx(.gz)`, `features.tsv(.gz)` (or `peaks.bed(.gz)`), and `barcodes.tsv(.gz)`
in the root, `filtered_feature_bc_matrix/`, or `outs/filtered_feature_bc_matrix/`.
Minimal `spot_meta.tsv` must have exactly one ID column (`spot` or `pixel`),
optionally followed by `tumor`. See the [README inputs](../README.md#inputs) for metadata examples.
For existing full spatial metadata, explicitly add `--spot-meta-tsv /path/to/spot_meta.tsv`,
even if that file is already inside the bundle. UMI deduplication is enabled by default.

## ASTRO output

```bash
bash StarTrak.sh \
  --astroin /path/to/astro_output \
  --ref-fasta /path/to/ref.fa \
  --snp-vcf /path/to/gnomad.vcf.gz \
  --rnaedit-vcf /path/to/rnaedit.vcf.gz \
  --sample-id SAMPLE --out-dir result --threads 8
```

The adapter finds `tempfiltered(.sorted).bam` in `STAR/` or the input root,
`spot_meta.tsv(.gz)` in `cache/` or the root, expression from `expmat.bed(.gz)`,
`expmat.tsv(.gz)`, or `filteredout/addlowq_expmat.tsv(.gz)`, and `pathoimg.*`.
BED expression is converted automatically. Override nonstandard paths with
`--input-bam`, `--spot-meta-tsv`, `--exp-mat`, or `--patho-img`.

## Existing variant matrix

```bash
bash StarTrak.sh \
  --var-mat-gz /path/to/RNA_var_mat.txt.gz \
  --bam4mut /path/to/SAMPLE.curated.bam \
  --ref-fasta /path/to/ref.fa \
  --spot-meta-tsv /path/to/spot_meta.tsv \
  --exp-mat /path/to/expmat.tsv.gz \
  --snp-vcf /path/to/gnomad.vcf.gz \
  --rnaedit-vcf /path/to/rnaedit.vcf.gz \
  --sample-id SAMPLE --out-dir result --threads 8
```

This skips `varmat` and, without `--input-bam`, `dealbam`.
RNA read QC is on by default: retain the curated BAM and reference for QC and `call`.
The reference is needed to calculate missing NM tags. A raw BAM is not a substitute
for the mapping-filtered BAM used by the pipeline.

## Resume and Stage Control

The stage order is `dealbam -> varmat -> varanno -> encode -> build -> call`.
Rerun your original command to resume: the pipeline checks `.spvar_state` and output files.
Keep the same `--out-dir`, `--sample-id`, and required inputs. Append one option:

| Option | Action |
| --- | --- |
| `--from-stage encode` | Rerun encode and all later stages. |
| `--stages encode,build` | Run only these stages, in pipeline order. |
| `--stages build` | Rebuild from existing encode outputs. |
| `--no-resume` | Rerun from the first stage. |

Do not combine `--stages` with `--from-stage`. Supported substages are `vcfanno`,
`distanno`, `vafrank`, `varqc`, and `drawvar`; `tree` aliases `build`.
Do not select a parent stage and its substage together.
Rerun from `encode` after changing the candidate pool or encoder settings.

To rerun only somatic calling after a completed build:

```bash
bash StarTrak.sh \
  --stages call \
  --out-dir /path/to/result --sample-id SAMPLE \
  --spot-meta-tsv /path/to/spot_meta.tsv \
  --var-mat-gz /path/to/result/SAMPLE_RNA_var_mat.txt.gz \
  --bam4mut /path/to/result/SAMPLE.curated.bam \
  --ref-fasta /path/to/ref.fa --threads 8
```

The result directory must contain `SAMPLE_variant_metric.tsv`,
`final/SAMPLE_predict_tree.nwk`, and `final/SAMPLE_predict_variant_weights.tsv`.
Actual calls are written to `final/somatic_call.txt`; see the
[README outputs](../README.md#main-outputs) for the other result files.

For available options, run `bash StarTrak.sh --help`.
