#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LIBEXEC_DIR="${SCRIPT_DIR}"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<EOF
Usage:
  bash StarTrak.sh [options]

Common options:
  [--out-dir ${OUT_DIR}]
  [--sample-id ${SAMPLE_ID}]
  [--threads ${THREADS}]
  [--ffpe-filter <none|unstranded|stranded>]
  [--sample-desc <ffpe,dbit,liquidtumor>]
  [--enable-rna-variant-qc | --disable-rna-variant-qc]  # default ${ENABLE_RNA_VARIANT_QC} (1=on)
  [--embedregion <cells.txt|cells.tsv>]  # restrict encode and downstream cells
  [--multi_mapping4lineage]
  [--no-tree-tumor-expansion]
  [--stages <stage1,stage2,...> | --from-stage <stage> | --no-resume]

Reuse existing intermediates instead of rebuilding:
  [--var-mat-gz <RNA_var_mat.txt.gz>]
  [--embedding-tsv <embedding.tsv>]
  [--bam4mut <curated.bam>]

Stage-specific inputs:
  BAM -> varmat:
    --input-bam <input.bam>
    [--bam4mut <curated.bam>]
    --ref-fasta <ref.fa>
    [--nm-input-source <auto|original|fragment>]  # default auto; describes --input-bam
    --spot-meta-tsv <spot_meta.tsv>
    [--umi-deduplicate | --no-umi-deduplicate]
    [--bam4mut-mode <consider_multiple_mapping>]
    [--bam-layout <auto|single|paired>]
    [--bam4mut-barcode-tag <TAG|auto>]
    [--bam4mut-umi-tag <TAG|auto>]
    [--bam2mat-awk <RNA_custom.awk>]
    [--bam2mat-min-alt <N>]
    [--bam2mat-min-depth <N>]

  varanno:
    [--snp-vcf <gnomad.vcf.gz>]
    [--rnaedit-vcf <redi.vcf.gz>]
    --spot-meta-tsv <spot_meta.tsv>  # required to build spatial variant metric
    [--varanno-af-threshold ${VARANNO_AF_THRESHOLD}]
    [--spatial-metric-n-sim ${SPATIAL_METRIC_N_SIM}]
    [--resume-variant-metric]

  encode:
    --exp-mat <exp.tsv.gz> | --exp-folder <10x_matrix_dir>
    [--patho-img <image.jpg>]
    [--exclude_mitoembed]
    [--embedding-lr ${TRAIN_EMBEDDING_LR}]
    [--embedding-max-grad-norm ${TRAIN_EMBEDDING_MAX_GRAD_NORM}]
    [--embedding-threads <N>]  # defaults to --threads
    [--encoder4encode fusion|multiview|multiview_mut]  # default ${ENCODER4ENCODE}
    [--ed-normalization4encode euclidean_diameter|max_axis_span]
    [--train-max-iter ${TRAIN_MAX_ITER}]
    [--embedding-max-epochs <N>]  # overrides --train-max-iter for neural-network epochs
    [--admission_from_top_n_per_ranking ${ADMISSION_FROM_TOP_N_PER_RANKING}]  # raw candidates per ranking for encode/build
    [--graph-knn-k ${GRAPH_KNN_K}]  # neighbors for embedding cluster preview

  encode/build variant overrides:
    [--solid_germline_list <variants.txt>]
    [--solid_somatic_list <variants.txt>]

  build:
    substage alias: tree
    [--predict-tree-method evidence_weighted_jaccard|complex_diffusion]
    [--predict-tree-linkage-method <average|complete|weighted|spatial_weighted>]  # default ${PREDICT_TREE_LINKAGE_METHOD}
    [--predict-tree-spatial-distance-mode <none|pairwise_evidence>]
    [--predict-tree-embedding-neighbor-k ${PREDICT_TREE_EMBEDDING_NEIGHBOR_K}]
    [--predict-tree-embedding-diffusion-strength ${PREDICT_TREE_EMBEDDING_DIFFUSION_STRENGTH}]
    [--predict-tree-embedding-diffusion-steps ${PREDICT_TREE_EMBEDDING_DIFFUSION_STEPS}]
    [--predict-tree-embedding-diffusion-sigma-multiplier ${PREDICT_TREE_EMBEDDING_DIFFUSION_SIGMA_MULTIPLIER}]
    [--call-min-energy-z ${CALL_MIN_ENERGY_Z}]
    [--call-min-delta-vaf ${CALL_MIN_DELTA_VAF}]  # candidates not admitted by build
    [--predict-tree-variant-locus-window-bp ${PREDICT_TREE_VARIANT_LOCUS_WINDOW_BP}]
    [--predict-tree-variant-locus-normalization-power ${PREDICT_TREE_VARIANT_LOCUS_NORMALIZATION_POWER}]
    [--predict-tree-variant-locus-min-size ${PREDICT_TREE_VARIANT_LOCUS_MIN_SIZE}]
    [--predict-genome-detection-alt-prob ${PREDICT_GENOME_DETECTION_ALT_PROB}]
    [--predict-tree-admission-policy <cumulative|all_passing_topk|single_best>]  # default ${PREDICT_TREE_ADMISSION_POLICY}
    [--predict-tree-admission-margin-reference <fixed|candidate_mt_q95_auto_global_q95>]  # default ${PREDICT_TREE_ADMISSION_MARGIN_REFERENCE}
    [--predict-tree-admission-max-admitted ${PREDICT_TREE_ADMISSION_MAX_ADMITTED}]

  call:
    --spot-meta-tsv <spot_meta.tsv>  # must contain spot and tumor columns
    --var-mat-gz <RNA_var_mat.txt.gz>
    --bam4mut <curated.bam>
    # also reuses <out-dir>/<sample-id>_variant_metric.tsv and
    # <out-dir>/final/<sample-id>_predict_tree.nwk from earlier stages

10x input adapter:
  [--tenx-input <10x_bundle_folder>]
  [--meta-tsv <spot_meta.tsv>]
  [--patho-img-scale <auto|hires|lowres|fullres>]
  [--tenx-tissue-positions <positions.csv.gz>]
  [--tenx-scalefactors-json <scalefactors.json.gz>]
  [--tenx-barcodes <barcodes.tsv.gz>]
  [--tenx-addcb-script <addCB2readName.pl>]
  [--tenx-awk <RNA_10x.awk>]

ASTRO input adapter:
  [--astroin <astro_output_folder>]

ST pipeline input adapter:
  [--stpipelinein <st_pipeline_output_folder>]

  Notes:
    - Parameters are checked only when their stage actually runs.
    - --var-mat-gz skips BAM -> varmat input discovery and file generation.
    - --embedding-tsv skips auto-generated embedding lookup/output.
    - --patho-img-scale is used by the 10x input adapter; default is auto.
    - With --astroin, spot_meta/image/expression/BAM files are auto-discovered from the ASTRO output folder.
    - With --astroin, if spot_meta.tsv lacks imageX/imageY, pathology image overlay is skipped automatically.
    - With --stpipelinein, spot_meta/expression/BAM files are auto-discovered from the ST pipeline output folder.
    - spot_meta is parsed loosely: it only needs a spot/pixel key column up front.
    - --snp-vcf and --rnaedit-vcf are independently optional. Omitted sources are not used for annotation or exclusion.
    - When provided, varanno writes IN_VCF/IN_RNAEDIT source flags and VCF_AF_LE_0_001/VCF_AF_GT_0_001 threshold flags into the annotated VCF.
    - encode writes variant weights, somatic matrix, and embedding for build.
    - build (alias: tree) runs a tree-aware EM from encode outputs, then writes the final tree and variant outputs under final/.
    - call writes final biological somatic calls under final/ and can run independently with --stages call.
    - --multi_mapping4lineage enables multi-mapping for lineage tracing: MM variants are used by encode/build but are skipped by RNA variant QC.

Simple BAM example:
  bash StarTrak.sh \\
    --input-bam <input.bam> \\
    --ref-fasta /path/to/ref.fa \\
    --spot-meta-tsv /path/to/spot_meta.tsv \\
    --snp-vcf /path/to/af-only-gnomad_nochr.hg38.vcf.gz \\
    --rnaedit-vcf /path/to/REDIportal_TABLE1_hg38_v3.nochr.vcf.gz \\
    --out-dir result \\
    --sample-id SAMPLE

Simple 10x example:
  bash StarTrak.sh \\
    --tenx-input /path/to/tenx_bundle \\
    --ref-fasta /path/to/ref.fa \\
    --snp-vcf /path/to/af-only-gnomad_nochr.hg38.vcf.gz \\
    --rnaedit-vcf /path/to/REDIportal_TABLE1_hg38_v3.nochr.vcf.gz \\
    --out-dir result \\
    --sample-id SAMPLE

Simple ASTRO example:
  bash StarTrak.sh \\
    --astroin /path/to/astro_output \\
    --ref-fasta /path/to/ref.fa \\
    --snp-vcf /path/to/af-only-gnomad_nochr.hg38.vcf.gz \\
    --rnaedit-vcf /path/to/REDIportal_TABLE1_hg38_v3.nochr.vcf.gz \\
    --out-dir result \\
    --sample-id SAMPLE

Simple ST pipeline example:
  bash StarTrak.sh \\
    --stpipelinein /path/to/st_pipeline_output \\
    --ref-fasta /path/to/ref.fa \\
    --snp-vcf /path/to/af-only-gnomad_nochr.hg38.vcf.gz \\
    --rnaedit-vcf /path/to/REDIportal_TABLE1_hg38_v3.nochr.vcf.gz \\
    --out-dir result \\
    --sample-id SAMPLE

Stages:
  dealbam
  varmat
  varanno
    - substages: vcfanno, distanno
  encode
    - substages: vafrank, varqc, drawvar
  build
    - substage alias: tree
  call
EOF
}

build_pixelloc_from_meta_tsv() {
  local spot_meta_tsv="$1"
  local output_pixelloc="$2"
  local bam_for_pixelloc="${3:-}"
  local samtools_bin="${SAMTOOLS:-samtools}"
  python3 "${LIBEXEC_DIR}/build_pixelloc.py" \
    --spot-meta-tsv "${spot_meta_tsv}" \
    --output-pixelloc "${output_pixelloc}" \
    --bam "${bam_for_pixelloc}" \
    --samtools "${samtools_bin}"
}

vcf_chr_prefix_summary() {
  local vcf_path="$1"
  local summary=""
  if [[ -z "${vcf_path}" || ! -f "${vcf_path}" ]]; then
    printf 'missing\t0\t0\t0\tNA\n'
    return 0
  fi

  summary="$( { bcftools index -s "${vcf_path}" 2>/dev/null || true; } | awk '
    function add_chrom(chrom) {
      if (chrom == "" || total >= 1000) return
      total++
      if (chrom ~ /^chr/) chr_prefixed++
      else non_chr++
      if (example == "") example = chrom
    }
    { add_chrom($1); if (total >= 1000) exit }
    END {
      if (total == 0) {
        print "unknown\t0\t0\t0\tNA"
      } else if (chr_prefixed > 0 && non_chr == 0) {
        print "chr-prefixed\t" total "\t" chr_prefixed "\t" non_chr "\t" example
      } else if (non_chr > 0 && chr_prefixed == 0) {
        print "non-chr\t" total "\t" chr_prefixed "\t" non_chr "\t" example
      } else {
        print "mixed\t" total "\t" chr_prefixed "\t" non_chr "\t" example
      }
    }')"

  if [[ "${summary}" == unknown* ]]; then
    summary="$(awk '
      function add_chrom(chrom) {
        if (chrom == "" || total >= 1000) return
        total++
        if (chrom ~ /^chr/) chr_prefixed++
        else non_chr++
        if (example == "") example = chrom
      }
      { add_chrom($1); if (total >= 1000) exit }
      END {
        if (total == 0) {
          print "unknown\t0\t0\t0\tNA"
        } else if (chr_prefixed > 0 && non_chr == 0) {
          print "chr-prefixed\t" total "\t" chr_prefixed "\t" non_chr "\t" example
        } else if (non_chr > 0 && chr_prefixed == 0) {
          print "non-chr\t" total "\t" chr_prefixed "\t" non_chr "\t" example
        } else {
          print "mixed\t" total "\t" chr_prefixed "\t" non_chr "\t" example
        }
      }' < <(bcftools query -f '%CHROM\n' "${vcf_path}" 2>/dev/null))"
  fi

  if [[ -z "${summary}" ]]; then
    summary=$'unknown\t0\t0\t0\tNA'
  fi
  printf '%s\n' "${summary}"
}

log_vcf_chr_prefix_summary() {
  local label="$1"
  local summary="$2"
  local mode="" total="" chr_prefixed="" non_chr="" example=""
  IFS=$'\t' read -r mode total chr_prefixed non_chr example <<< "${summary}"
  echo "[INFO] ${label} chromosome naming: ${mode} (sampled=${total}, chr_prefixed=${chr_prefixed}, non_chr=${non_chr}, example=${example})"
}

warn_vcf_chr_prefix_mismatch() {
  local matrix_label="$1"
  local matrix_summary="$2"
  local annotation_label="$3"
  local annotation_summary="$4"
  local matrix_mode="" annotation_mode=""
  IFS=$'\t' read -r matrix_mode _ <<< "${matrix_summary}"
  IFS=$'\t' read -r annotation_mode _ <<< "${annotation_summary}"
  if [[ "${matrix_mode}" == "chr-prefixed" || "${matrix_mode}" == "non-chr" ]]; then
    if [[ "${annotation_mode}" == "chr-prefixed" || "${annotation_mode}" == "non-chr" ]]; then
      if [[ "${matrix_mode}" != "${annotation_mode}" ]]; then
        echo "[WARN] Chromosome naming mismatch: ${matrix_label} is ${matrix_mode}, but ${annotation_label} is ${annotation_mode}. bcftools annotate may miss overlaps; consider using matching chr/no-chr VCFs." >&2
      fi
    fi
  fi
}

# Prevent BLAS oversubscription inside each worker
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MKL_DYNAMIC=FALSE

# Load shared defaults/environment once; CLI options and input policies follow.
DEFAULT_ASSIGNMENTS="$(python3 "${REPO_ROOT}/spVarpy/defaults.py")"
eval "${DEFAULT_ASSIGNMENTS}"
unset DEFAULT_ASSIGNMENTS
export ENABLE_RNA_VARIANT_QC

# Optional inputs and runtime state, not alternative parameter defaults.
SAMPLE_DESC=""
FORCE_FROM_STAGE=""; FORCE_FROM_SUBSTAGE=""; FORCE_FROM_PARENT_STAGE=""
STAGE_LIST=""
TENX_INPUT_DIR=""
ASTRO_INPUT_DIR=""
STPIPELINE_INPUT_DIR=""
HAS_SPATIAL_COORDS=0
USE_EXPRESSION_INPUT=0
RNA_VARIANT_QC_SUBSAMPLE_SEED="${RNA_VARIANT_QC_SUBSAMPLE_SEED:-}"
TRAIN_EMBEDDING_MAX_EPOCHS=""
TRAIN_EMBEDDING_THREADS=""
SOLID_GERMLINE_LIST=""
SOLID_SOMATIC_LIST=""
NO_TUMOR_MODE=0
INPUT_BAM=""
REF_FASTA=""
NM_INPUT_SOURCE="auto"
# Internal spot list passed to bam2mat.sh.
PIXELLOC=""
BAM4MUT=""
BAM4MUT_MM=""
VAR_MAT_GZ=""
VAR_MAT_GZ_EXPLICIT=0
MM_VAR_MAT_GZ=""
SPOT_META_TSV=""
EMBEDREGION=""
LABEL_META_TSV=""
EMBEDDING_TSV=""
EXP_MAT=""
EXP_FOLDER=""
EXP_INPUT_EXPLICIT=0
PATHO_IMG=""
SNP_VCF=""
RNAEDIT_VCF=""
META_TSV=""
TENX_TISSUE_POS=""
TENX_SCALEFACTORS_JSON=""
TENX_BARCODES=""
TENX_ADDCB_SCRIPT=""
TENX_AWK=""
BAM2MAT_AWK=""
BAM_READNAME_REWRITE=""
BAM_READNAME_REWRITE_SCRIPT=""
BAM4MUT_BACKEND="python"
BAM_MAPPING_POLICY="all"
meta_has_spatial_coords() {
  local meta_tsv="${1:-}"
  [[ -n "${meta_tsv}" && -f "${meta_tsv}" ]] || return 1
  awk -F '\t' '
    NR == 1 {
      for (i = 1; i <= NF; i++) {
        col = $i
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", col)
        seen[col] = 1
      }
      if ((seen["imageX"] && seen["imageY"]) ||
          (seen["X"] && seen["Y"])) {
        exit 0
      }
      exit 1
    }
    END { if (NR == 0) exit 1 }
  ' < <([[ "${meta_tsv}" == *.gz ]] && gzip -dc "${meta_tsv}" || cat "${meta_tsv}")
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --sample-id) SAMPLE_ID="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --ffpe-filter|--ffpe_filter) FFPE_FILTER_MODE="$2"; shift 2 ;;
    --sample-desc|--sample_desc) SAMPLE_DESC="$2"; shift 2 ;;
    --var-mat-gz) VAR_MAT_GZ="$2"; VAR_MAT_GZ_EXPLICIT=1; shift 2 ;;
    --umi-deduplicate) UMI_DEDUP_MODE="on"; shift ;;
    --no-umi-deduplicate) UMI_DEDUP_MODE="off"; shift ;;
    --bam4mut-mode)
      IFS=',' read -r -a BAM4MUT_MODE_LIST <<< "$2"
      for BAM4MUT_MODE_TOKEN in "${BAM4MUT_MODE_LIST[@]}"; do
        BAM4MUT_MODE_TOKEN="${BAM4MUT_MODE_TOKEN//[[:space:]]/}"
        case "${BAM4MUT_MODE_TOKEN}" in
          consider_multiple_mapping) CONSIDER_MULTIPLE_MAPPING=1 ;;
          *)
            echo "[ERROR] Unknown --bam4mut-mode token: ${BAM4MUT_MODE_TOKEN}" >&2
            exit 1
            ;;
        esac
      done
      shift 2
      ;;
    --multi_mapping4lineage)
      CONSIDER_MULTIPLE_MAPPING=1
      MULTIMAPPING_TRACING=1
      shift
      ;;
    --bam-layout) BAM_LAYOUT="$2"; shift 2 ;;
    --bam4mut-barcode-tag) BAM4MUT_BARCODE_TAG="$2"; shift 2 ;;
    --bam4mut-umi-tag) BAM4MUT_UMI_TAG="$2"; shift 2 ;;
    --seed|--spvar-seed) SPVAR_SEED="$2"; shift 2 ;;
    --spot-meta-tsv) SPOT_META_TSV="$2"; shift 2 ;;
    --embedregion) EMBEDREGION="$2"; shift 2 ;;
    --embedding-tsv) EMBEDDING_TSV="$2"; shift 2 ;;
    --exp-mat) EXP_MAT="$2"; EXP_INPUT_EXPLICIT=1; shift 2 ;;
    --astroin) ASTRO_INPUT_DIR="$2"; shift 2 ;;
    --stpipelinein) STPIPELINE_INPUT_DIR="$2"; shift 2 ;;
    --tenx-input) TENX_INPUT_DIR="$2"; shift 2 ;;
    --exp-folder) EXP_FOLDER="$2"; EXP_INPUT_EXPLICIT=1; shift 2 ;;
    --patho-img) PATHO_IMG="$2"; shift 2 ;;
    --patho-img-scale) TENX_IMAGE_SCALE="$2"; shift 2 ;; ## depends on the image scale of the 10x image
    --exclude-mitoembed|--exclude_mitoembed) EXCLUDE_MITOEMBED=1; shift ;;
    --graph-knn-k) GRAPH_KNN_K="$2"; shift 2 ;;
    --encoder4encode) ENCODER4ENCODE="$2"; shift 2 ;;
    --ed-normalization4encode) ED_NORMALIZATION="$2"; shift 2 ;;
    --train-max-iter) TRAIN_MAX_ITER="$2"; shift 2 ;;
    --embedding-max-epochs) TRAIN_EMBEDDING_MAX_EPOCHS="$2"; shift 2 ;;
    --embedding-lr|--train-embedding-lr) TRAIN_EMBEDDING_LR="$2"; shift 2 ;;
    --embedding-max-grad-norm) TRAIN_EMBEDDING_MAX_GRAD_NORM="$2"; shift 2 ;;
    --embedding-threads) TRAIN_EMBEDDING_THREADS="$2"; shift 2 ;;
    --predict-tree-method|--build-tree-method) PREDICT_TREE_METHOD="$2"; shift 2 ;;
    --predict-tree-linkage-method) PREDICT_TREE_LINKAGE_METHOD="$2"; shift 2 ;;
    --predict-tree-spatial-distance-mode) PREDICT_TREE_SPATIAL_DISTANCE_MODE="$2"; shift 2 ;;
    --predict-tree-embedding-neighbor-k) PREDICT_TREE_EMBEDDING_NEIGHBOR_K="$2"; shift 2 ;;
    --predict-tree-embedding-diffusion-strength) PREDICT_TREE_EMBEDDING_DIFFUSION_STRENGTH="$2"; shift 2 ;;
    --predict-tree-embedding-diffusion-steps) PREDICT_TREE_EMBEDDING_DIFFUSION_STEPS="$2"; shift 2 ;;
    --predict-tree-embedding-diffusion-sigma-multiplier) PREDICT_TREE_EMBEDDING_DIFFUSION_SIGMA_MULTIPLIER="$2"; shift 2 ;;
    --predict-tree-variant-locus-window-bp) PREDICT_TREE_VARIANT_LOCUS_WINDOW_BP="$2"; shift 2 ;;
    --predict-tree-variant-locus-normalization-power) PREDICT_TREE_VARIANT_LOCUS_NORMALIZATION_POWER="$2"; shift 2 ;;
    --predict-tree-variant-locus-min-size) PREDICT_TREE_VARIANT_LOCUS_MIN_SIZE="$2"; shift 2 ;;
    --predict-tree-admission-max-rounds) PREDICT_TREE_ADMISSION_MAX_ROUNDS="$2"; shift 2 ;;
    --predict-tree-admission-min-branch-frac) PREDICT_TREE_ADMISSION_MIN_BRANCH_FRAC="$2"; shift 2 ;;
    --predict-tree-admission-margin-reference) PREDICT_TREE_ADMISSION_MARGIN_REFERENCE="$2"; shift 2 ;;
    --predict-tree-admission-max-p-out) PREDICT_TREE_ADMISSION_MAX_P_OUT="$2"; shift 2 ;;
    --predict-tree-admission-policy) PREDICT_TREE_ADMISSION_POLICY="$2"; shift 2 ;;
    --predict-tree-admission-max-admitted) PREDICT_TREE_ADMISSION_MAX_ADMITTED="$2"; shift 2 ;;
    --predict-genome-detection-alt-prob) PREDICT_GENOME_DETECTION_ALT_PROB="$2"; shift 2 ;;
    --predict-min-branch-spots) PREDICT_MIN_BRANCH_SPOTS="$2"; shift 2 ;;
    --solid-germline-list|--solid_germline_list) SOLID_GERMLINE_LIST="$2"; shift 2 ;;
    --solid-somatic-list|--solid_somatic_list) SOLID_SOMATIC_LIST="$2"; shift 2 ;;
    --strip-exclude|--strip_exclude) STRIP_EXCLUDE=1; shift ;;
    --no-tumor) NO_TUMOR_FORCE=1; shift ;;
    --no-tree-tumor-expansion) TREE_TUMOR_EXPANSION=0; shift ;;
    --call-min-energy-z) CALL_MIN_ENERGY_Z="$2"; shift 2 ;;
    --call-min-delta-vaf) CALL_MIN_DELTA_VAF="$2"; shift 2 ;;
    --meta-tsv) META_TSV="$2"; shift 2 ;;
    --tenx-tissue-positions) TENX_TISSUE_POS="$2"; shift 2 ;;
    --tenx-scalefactors-json) TENX_SCALEFACTORS_JSON="$2"; shift 2 ;;
    --tenx-barcodes) TENX_BARCODES="$2"; shift 2 ;;
    --tenx-addcb-script) TENX_ADDCB_SCRIPT="$2"; shift 2 ;;
    --tenx-awk) TENX_AWK="$2"; shift 2 ;;
    --bam2mat-awk) BAM2MAT_AWK="$2"; shift 2 ;;
    --bam2mat-min-alt) BAM2MAT_MIN_ALT="$2"; shift 2 ;;
    --bam2mat-min-depth) BAM2MAT_MIN_DEPTH="$2"; shift 2 ;;
    --no-resume) RESUME_MODE=0; shift ;;
    --from-stage) FORCE_FROM_STAGE="$2"; shift 2 ;;
    --stages) STAGE_LIST="$2"; shift 2 ;;
    --snp-vcf) SNP_VCF="$2"; shift 2 ;;
    --rnaedit-vcf) RNAEDIT_VCF="$2"; shift 2 ;;
    --varanno-af-threshold) VARANNO_AF_THRESHOLD="$2"; shift 2 ;;
    --spatial-metric-n-sim|--spatial_metric_n_sim) SPATIAL_METRIC_N_SIM="$2"; shift 2 ;;
    --resume-variant-metric) RESUME_VARIANT_METRIC=1; shift ;;
    --no-resume-variant-metric) RESUME_VARIANT_METRIC=0; shift ;;
    --enable-rna-variant-qc) ENABLE_RNA_VARIANT_QC=1; shift ;;
    --disable-rna-variant-qc) ENABLE_RNA_VARIANT_QC=0; shift ;;
    --admission_from_top_n_per_ranking) ADMISSION_FROM_TOP_N_PER_RANKING="$2"; shift 2 ;;
    --input-bam) INPUT_BAM="$2"; shift 2 ;;
    --ref-fasta) REF_FASTA="$2"; shift 2 ;;
    --nm-input-source) NM_INPUT_SOURCE="$2"; shift 2 ;;
    --bam4mut) BAM4MUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${RNA_VARIANT_QC_SUBSAMPLE_SEED}" ]]; then
  RNA_VARIANT_QC_SUBSAMPLE_SEED="${SPVAR_SEED}"
fi
if [[ "${MULTIMAPPING_TRACING}" -eq 1 ]]; then
  CONSIDER_MULTIPLE_MAPPING=1
fi
MM_RANKING_MODE="exclude"
if [[ "${MULTIMAPPING_TRACING}" -eq 1 ]]; then
  MM_RANKING_MODE="joint"
elif [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
  MM_RANKING_MODE="separate"
fi
case "${PREDICT_TREE_METHOD}" in
  evidence_weighted_jaccard|complex_diffusion) ;;
  *)
    echo "[ERROR] --predict-tree-method must be one of: evidence_weighted_jaccard, complex_diffusion" >&2
    exit 1
    ;;
esac
case "${ENCODER4ENCODE}" in
  fusion|multiview|multiview_mut) ;;
  *)
    echo "[ERROR] --encoder4encode must be one of: fusion, multiview, multiview_mut" >&2
    exit 1
    ;;
esac
case "${ED_NORMALIZATION}" in
  euclidean_diameter|max_axis_span) ;;
  *)
    echo "[ERROR] --ed-normalization4encode must be one of: euclidean_diameter, max_axis_span" >&2
    exit 1
    ;;
esac
case "${PREDICT_TREE_LINKAGE_METHOD}" in
  average|complete|weighted|spatial_weighted) ;;
  *)
    echo "[ERROR] --predict-tree-linkage-method must be one of: average, complete, weighted, spatial_weighted" >&2
    exit 1
    ;;
esac
case "${PREDICT_TREE_SPATIAL_DISTANCE_MODE}" in
  none|pairwise_evidence) ;;
  *)
    echo "[ERROR] --predict-tree-spatial-distance-mode must be one of: none, pairwise_evidence" >&2
    exit 1
    ;;
esac

sample_desc_has() {
  local want="$1"
  local token=""
  local -a _sample_desc_tokens=()
  IFS=',' read -r -a _sample_desc_tokens <<< "${SAMPLE_DESC}"
  for token in "${_sample_desc_tokens[@]}"; do
    token="${token//[[:space:]]/}"
    token="${token//-/}"
    token="${token,,}"
    if [[ "${token}" == "${want}" ]]; then
      return 0
    fi
  done
  return 1
}

# These sample policies intentionally require QC even after an explicit opt-out.
if sample_desc_has "dbit"; then
  STRIP_EXCLUDE=1
fi
if sample_desc_has "ffpe" || [[ "${FFPE_FILTER_MODE}" != "none" || "${STRIP_EXCLUDE}" -eq 1 ]]; then
  ENABLE_RNA_VARIANT_QC=1
fi

mkdir -p "${OUT_DIR}"
OUT_PREFIX="${OUT_DIR%/}/"
VAFRANK_DIR="${OUT_PREFIX}vafrank"

VAR_MAT_VCF_GZ="${OUT_PREFIX}${SAMPLE_ID}.asvcf.withAF.withREDI.vcf.gz"
RNA_VARIANT_QC_TSV="${OUT_PREFIX}encode/${SAMPLE_ID}_variant_quality_candidates.tsv"
RNA_VARIANT_QC_CANDIDATES_TSV="${RNA_VARIANT_QC_TSV}"
VAFRANK_RAW_QC_CANDIDATES_TSV="${VAFRANK_DIR}/${SAMPLE_ID}_vafrank_raw_top${ADMISSION_FROM_TOP_N_PER_RANKING}_variants.tsv.gz"
VARIANT_METRIC_TSV="${OUT_PREFIX}${SAMPLE_ID}_variant_metric.tsv"
MM_VARIANT_METRIC_TSV="${OUT_PREFIX}mm_variant_metric.tsv"
TRAIN_ITER_DIR="${OUT_PREFIX}encode"
TRAIN_SOMATIC_MAT_GZ="${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_somatic.mat.gz"
TRAIN_SOMATIC_LIST="${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_somatic_list.tsv"
TRAIN_CANDIDATE_MAT_GZ="${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_candidate.mat.gz"
TRAIN_CANDIDATE_LIST="${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_candidate_list.tsv"
TRAIN_WEIGHT_TSV="${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_variant_weights.tsv"
TRAIN_SPATIALDIFF_DIR="${OUT_PREFIX}figure/spatialdiff"
TRAIN_VAFRANK_DIR="${OUT_PREFIX}figure/vafdiff"
TRAIN_MM_SPATIALDIFF_DIR="${OUT_PREFIX}figure/mmspatialdiff"
TRAIN_MM_VAFRANK_DIR="${OUT_PREFIX}figure/mmvafdiff"
PREDICT_EM_DIR="${OUT_PREFIX}final"
PREDICT_EM_WEIGHT_TSV="${PREDICT_EM_DIR}/${SAMPLE_ID}_predict_variant_weights.tsv"
PREDICT_EM_TREE_NWK="${PREDICT_EM_DIR}/${SAMPLE_ID}_predict_tree.nwk"
PREDICT_EM_SUMMARY_JSON="${PREDICT_EM_DIR}/${SAMPLE_ID}_predict_em_summary.json"
PREDICT_EM_NOTEBOOK="${PREDICT_EM_DIR}/${SAMPLE_ID}_predict_result.ipynb"
BIOLOGICAL_SOMATIC_CALL_TXT="${PREDICT_EM_DIR}/somatic_call.txt"
TEMP_AS_VCF="${VAR_MAT_VCF_GZ%.withAF.withREDI.vcf.gz}.temp.$$.$RANDOM"
MITOEMBED_EMBEDDING_TSV="${VAFRANK_DIR}/${SAMPLE_ID}_vafrank_embedding.tsv"
VAFRANK_TOP_VARIANTS_TSV="${VAFRANK_DIR}/${SAMPLE_ID}_vafrank_top_variants.tsv.gz"
STATE_FILE="${OUT_PREFIX}.spvar_state"
GENERATED_SPOTS_USED="${OUT_PREFIX}${SAMPLE_ID}_spots_used.tsv"
TENX_GENERATED_EXP_MAT="${OUT_PREFIX}${SAMPLE_ID}_exp_from_10x.tsv.gz"
ASTRO_GENERATED_EXP_MAT="${OUT_PREFIX}${SAMPLE_ID}_exp_from_astro.tsv.gz"
STPIPELINE_GENERATED_EXP_MAT="${OUT_PREFIX}${SAMPLE_ID}_exp_from_stpipeline.tsv.gz"
GENERATED_PIXELLOC="${OUT_PREFIX}${SAMPLE_ID}.pixelloc.txt"
DEALBAM_BAM=""
DEALBAM_TEMP_BAM=""
DEALBAM_MM_BAM=""
DEALBAM_MM_TEMP_BAM=""

if [[ "${VAR_MAT_GZ_EXPLICIT}" -eq 1 && ! -f "${VAR_MAT_GZ}" ]]; then
  echo "[WARN] --var-mat-gz file not found, stages run as if it were not given: ${VAR_MAT_GZ}" >&2
  VAR_MAT_GZ_EXPLICIT=0
fi
if [[ -n "${INPUT_BAM}" && -z "${VAR_MAT_GZ}" ]]; then
  VAR_MAT_GZ="${OUT_PREFIX}${SAMPLE_ID}_RNA_var_mat.txt.gz"
fi
if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 && -z "${MM_VAR_MAT_GZ}" ]]; then
  MM_VAR_MAT_GZ="${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt.gz"
fi
if [[ -z "${EMBEDDING_TSV}" ]]; then
  EMBEDDING_TSV="${TRAIN_ITER_DIR}/${SAMPLE_ID}_RNA_embedding.tsv"
fi
STAGES=(
  "dealbam"
  "varmat"
  "varanno"
  "encode"
  "build"
  "call"
)

trim_spaces() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "${s}"
}

normalize_stage_name() {
  case "$1" in
    train) echo "encode" ;;
    predict) echo "build" ;;
    *) echo "$1" ;;
  esac
}

stage_parent() {
  case "$(normalize_stage_name "$1")" in
    vcfanno|distanno) echo "varanno" ;;
    vafrank|varqc|drawvar) echo "encode" ;;
    tree) echo "build" ;;
    *) return 1 ;;
  esac
}

stage_slot() {
  local stage parent
  stage="$(normalize_stage_name "$1")"
  if parent="$(stage_parent "${stage}")"; then
    echo "${parent}"
  else
    echo "${stage}"
  fi
}

valid_stage_names() {
  echo "${STAGES[*]} vcfanno distanno vafrank varqc drawvar tree"
}

stage_requested() {
  local target="$1"
  local raw="${2:-${STAGE_LIST}}"
  local req=()
  local token t
  target="$(normalize_stage_name "${target}")"
  IFS=',' read -r -a req <<< "${raw}"
  for token in "${req[@]}"; do
    t="$(normalize_stage_name "$(trim_spaces "${token}")")"
    if [[ "${t}" == "${target}" ]]; then
      return 0
    fi
  done
  return 1
}

stage_to_index() {
  local target
  target="$(stage_slot "$1")"
  local i=1
  for s in "${STAGES[@]}"; do
    if [[ "${s}" == "${target}" ]]; then
      echo "${i}"
      return 0
    fi
    ((i++))
  done
  return 1
}

index_to_stage() {
  local idx="$1"
  local zero=$((idx - 1))
  echo "${STAGES[$zero]}"
}

build_selected_stages() {
  local raw="$1"
  local req=()
  local token=""
  local t=""
  local s=""
  local selected=""
  local has_any=0
  IFS=',' read -r -a req <<< "${raw}"

  for token in "${req[@]}"; do
    t="$(normalize_stage_name "$(trim_spaces "${token}")")"
    if [[ -z "${t}" ]]; then
      continue
    fi
    has_any=1
    if ! stage_to_index "${t}" >/dev/null; then
      echo "[ERROR] Unknown stage in --stages: ${t}" >&2
      echo "[ERROR] Valid stages: $(valid_stage_names)" >&2
      exit 1
    fi
    if parent="$(stage_parent "${t}")" && stage_requested "${parent}" "${raw}"; then
      echo "[ERROR] --stages cannot include both parent stage '${parent}' and substage '${t}'." >&2
      exit 1
    fi
  done

  if [[ "${has_any}" -eq 0 ]]; then
    echo "[ERROR] --stages is empty." >&2
    exit 1
  fi

  for s in "${STAGES[@]}"; do
    for token in "${req[@]}"; do
      t="$(normalize_stage_name "$(trim_spaces "${token}")")"
      if [[ -n "${t}" && "$(stage_slot "${t}")" == "${s}" ]]; then
        if [[ -n "${selected}" ]]; then
          selected="${selected},${s}"
        else
          selected="${s}"
        fi
        break
      fi
    done
  done

  echo "${selected}"
}

stage_full_selected() {
  local stage="$1"; [[ -n "${FORCE_FROM_SUBSTAGE}" && "$(stage_slot "${stage}")" == "${FORCE_FROM_PARENT_STAGE}" ]] && return 0
  [[ -z "${SELECTED_STAGES}" ]] || stage_requested "${stage}"
}

substage_is_selected() {
  local parent="$1"; local child="$2"
  if [[ -n "${FORCE_FROM_SUBSTAGE}" && "${parent}" == "${FORCE_FROM_PARENT_STAGE}" ]]; then
    case "${parent}:${FORCE_FROM_SUBSTAGE}:${child}" in varanno:vcfanno:vcfanno|varanno:vcfanno:distanno|varanno:distanno:distanno|encode:vafrank:vafrank|encode:vafrank:varqc|encode:vafrank:drawvar|encode:varqc:varqc|encode:varqc:drawvar|encode:drawvar:drawvar|build:tree:tree) return 0 ;; *) return 1 ;; esac
  fi
  if [[ -z "${SELECTED_STAGES}" ]] || stage_requested "${parent}"; then return 0; fi
  stage_requested "${child}"
}

stage_is_selected() {
  local stage="$1"
  stage="$(normalize_stage_name "${stage}")"
  if [[ -z "${SELECTED_STAGES}" ]]; then
    return 0
  fi
  case ",${SELECTED_STAGES}," in
    *,"${stage}",*)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

is_stage_complete() {
  local stage="$1"
  [[ ! -f "${STATE_FILE}.${stage}_in_progress" ]] || return 1
  case "${stage}" in
    dealbam)
      ;;
    varmat)
      if [[ -z "${VAR_MAT_GZ}" || ! -f "${VAR_MAT_GZ}" ]]; then
        return 1
      fi
      if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
        [[ -n "${MM_VAR_MAT_GZ}" && -f "${MM_VAR_MAT_GZ}" ]]
      else
        return 0
      fi
      ;;
    varanno)
      if [[ ! -f "${VAR_MAT_VCF_GZ}" \
        || ( ! -f "${VAR_MAT_VCF_GZ}.tbi" && ! -f "${VAR_MAT_VCF_GZ}.csi" ) ]]; then
        return 1
      fi
      if [[ "${HAS_SPATIAL_COORDS}" -eq 1 ]]; then
        [[ -f "${VARIANT_METRIC_TSV}" ]]
      else
        return 0
      fi
      ;;
    encode)
      [[ -f "${TRAIN_SOMATIC_MAT_GZ}" \
        && -f "${TRAIN_SOMATIC_LIST}" \
        && -f "${TRAIN_CANDIDATE_MAT_GZ}" \
        && -f "${TRAIN_CANDIDATE_LIST}" \
        && -f "${TRAIN_WEIGHT_TSV}" \
        && -f "${EMBEDDING_TSV}" \
        && -f "${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_iteration_summary.json" ]] || return 1
      python3 - "${TRAIN_ITER_DIR}/${SAMPLE_ID}_train_iteration_summary.json" "${ADMISSION_FROM_TOP_N_PER_RANKING}" <<'PY'
import json
import sys
summary = json.load(open(sys.argv[1]))
requested = int(sys.argv[2])
actual = int(summary.get("admission_top_n_per_ranking", requested))
sys.exit(0 if actual == requested else 1)
PY
      ;;
    build)
      [[ -f "${PREDICT_EM_WEIGHT_TSV}" \
        && -f "${PREDICT_EM_TREE_NWK}" \
        && -f "${PREDICT_EM_SUMMARY_JSON}" ]]
      ;;
    call)
      if [[ "${NO_TUMOR_MODE}" -eq 1 ]]; then
        return 0
      fi
      [[ -f "${BIOLOGICAL_SOMATIC_CALL_TXT}" ]]
      ;;
    *)
      return 1
      ;;
  esac
}

save_state() {
  local stage="$1"
  local state_tmp="${STATE_FILE}.tmp.$$"
  printf 'LAST_DONE_STAGE=%s\nSAMPLE_ID=%s\nUPDATED_AT=%s\n' \
    "${stage}" "${SAMPLE_ID}" "$(date '+%Y-%m-%dT%H:%M:%S')" > "${state_tmp}"
  mv -f "${state_tmp}" "${STATE_FILE}"
}

ensure_varmat_ready() {
  :
}

prepare_bam_stage_targets() {
  if [[ -z "${BAM4MUT}" ]]; then
    BAM4MUT="${OUT_PREFIX}${SAMPLE_ID}.curated.bam"
  fi
  if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 && -z "${BAM4MUT_MM}" ]]; then
    BAM4MUT_MM="${OUT_PREFIX}${SAMPLE_ID}_MM.bam"
  fi

  DEALBAM_BAM="${BAM4MUT}"
  DEALBAM_MM_BAM="${BAM4MUT_MM}"
  if [[ -z "${INPUT_BAM}" ]]; then
    DEALBAM_TEMP_BAM=""
    DEALBAM_MM_TEMP_BAM=""
    return 0
  fi

  if [[ -n "${BAM_READNAME_REWRITE}" ]]; then
    DEALBAM_TEMP_BAM="${DEALBAM_BAM%.bam}.temp.$$.$RANDOM.bam"
    if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
      DEALBAM_MM_TEMP_BAM="${DEALBAM_MM_BAM%.bam}.temp.$$.$RANDOM.bam"
    else
      DEALBAM_MM_TEMP_BAM=""
    fi
  else
    DEALBAM_TEMP_BAM=""
    DEALBAM_MM_TEMP_BAM=""
  fi
}

remove_bam_with_indexes() {
  local bam_path="$1"
  if [[ -z "${bam_path}" ]]; then
    return 0
  fi

  rm -f "${bam_path}" "${bam_path}.bai" "${bam_path}.csi" "${bam_path}.nm_provenance.json"
  if [[ "${bam_path}" == *.bam ]]; then
    rm -f "${bam_path%.bam}.bai"
  fi
}

cleanup_varanno_temp_vcf() {
  local temp_prefix="$1"
  if [[ -z "${temp_prefix}" ]]; then
    return 0
  fi

  rm -f \
    "${temp_prefix}.vcf.gz" \
    "${temp_prefix}.vcf.gz.tbi" \
    "${temp_prefix}.vcf.gz.csi" \
    "${temp_prefix}.af.vcf.gz" \
    "${temp_prefix}.af.vcf.gz.tbi" \
    "${temp_prefix}.af.vcf.gz.csi" \
    "${temp_prefix}.af.rnaedit.vcf.gz" \
    "${temp_prefix}.af.rnaedit.vcf.gz.tbi" \
    "${temp_prefix}.af.rnaedit.vcf.gz.csi" \
    "${temp_prefix}.anno.vcf"
}

ensure_bam_index() {
  local bam_path="$1"
  local index_path=""
  if [[ -z "${bam_path}" || ! -f "${bam_path}" ]]; then
    return 1
  fi
  if [[ -f "${bam_path}.bai" ]]; then
    index_path="${bam_path}.bai"
  elif [[ "${bam_path}" == *.bam && -f "${bam_path%.bam}.bai" ]]; then
    index_path="${bam_path%.bam}.bai"
  fi
  if [[ -n "${index_path}" && "${index_path}" -nt "${bam_path}" ]]; then
    return 0
  fi

  echo "[INFO] Index BAM for RNA variant quality filter: ${bam_path}"
  "${SAMTOOLS:-samtools}" index -@ "${THREADS}" "${bam_path}"
}

resolve_bam_for_varmat() {
  printf '%s\n' "${BAM4MUT:-${OUT_PREFIX}${SAMPLE_ID}.curated.bam}"
}

resolve_mm_bam_for_varmat() {
  printf '%s\n' "${BAM4MUT_MM:-${OUT_PREFIX}${SAMPLE_ID}_MM.bam}"
}

detect_bam_layout() {
  local bam_path="$1"
  local max_records="${2:-20000}"
  python3 "${LIBEXEC_DIR}/detect_bam_layout.py" \
    --bam "${bam_path}" \
    --max-records "${max_records}" \
    --samtools "${SAMTOOLS:-samtools}"
}

resolve_bam_layout_for_varmat() {
  local bam_path="$1"
  if [[ "${BAM_LAYOUT}" == "auto" ]]; then
    detect_bam_layout "${bam_path}"
  else
    printf '%s\n' "${BAM_LAYOUT}"
  fi
}

copy_text_maybe_gzip() {
  local src="$1"
  local dst="$2"
  if [[ "${src}" == *.gz ]]; then
    gzip -dc "${src}" > "${dst}"
  else
    cp "${src}" "${dst}"
  fi
}

find_first_existing_file() {
  local candidate=""
  for candidate in "$@"; do
    if [[ -f "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 0
}

infer_tenx_image_scale_from_path() {
  local image_path="$1"
  local image_name=""
  image_name="$(basename -- "${image_path}")"
  image_name="${image_name,,}"
  case "${image_name}" in
    *fullres*)
      printf '%s\n' "fullres"
      ;;
    *hires*)
      printf '%s\n' "hires"
      ;;
    *lowres*)
      printf '%s\n' "lowres"
      ;;
    *)
      return 1
      ;;
  esac
}

has_tenx_spots_used_inputs() {
  [[ -n "${TENX_INPUT_DIR}" || -n "${META_TSV}" || -n "${TENX_TISSUE_POS}" || -n "${TENX_SCALEFACTORS_JSON}" || -n "${TENX_BARCODES}" ]]
}

configure_tenx_stage_inputs_if_needed() {
  if ! has_tenx_spots_used_inputs; then
    return 0
  fi
  if [[ -z "${TENX_ADDCB_SCRIPT}" ]]; then
    TENX_ADDCB_SCRIPT="${LIBEXEC_DIR}/addCB2readName.pl"
  fi
  if [[ -z "${TENX_AWK}" ]]; then
    TENX_AWK="${LIBEXEC_DIR}/RNA_10x.awk"
  fi
  BAM_READNAME_REWRITE="tenx-cb"
  BAM_READNAME_REWRITE_SCRIPT="${TENX_ADDCB_SCRIPT}"
  if [[ -z "${BAM2MAT_AWK}" ]]; then
    BAM2MAT_AWK="${TENX_AWK}"
  fi
  if [[ "${UMI_DEDUP_MODE}" == "auto" ]]; then
    UMI_DEDUP_MODE="on"
  fi
}

prepare_tenx_input_bundle_if_needed() {
  if [[ -z "${TENX_INPUT_DIR}" ]]; then
    return 0
  fi

  echo "[INFO] Use tenx bundle dir: ${TENX_INPUT_DIR}"
  BAM_MAPPING_POLICY="tenx"

  if [[ -z "${INPUT_BAM}" ]]; then
    INPUT_BAM="$(find_first_existing_file \
      "${TENX_INPUT_DIR}/possorted_genome_bam.bam" \
      "${TENX_INPUT_DIR}/possorted_bam.bam" \
      "${TENX_INPUT_DIR}/outs/possorted_genome_bam.bam" \
      "${TENX_INPUT_DIR}/outs/possorted_bam.bam")"
  fi

  if [[ -z "${TENX_SCALEFACTORS_JSON}" ]]; then
    TENX_SCALEFACTORS_JSON="$(find_first_existing_file \
      "${TENX_INPUT_DIR}/scalefactors_json.json.gz" \
      "${TENX_INPUT_DIR}/scalefactors_json.json" \
      "${TENX_INPUT_DIR}/outs/spatial/scalefactors_json.json.gz" \
      "${TENX_INPUT_DIR}/outs/spatial/scalefactors_json.json")"
  fi
  if [[ -z "${TENX_TISSUE_POS}" ]]; then
    TENX_TISSUE_POS="$(find_first_existing_file \
      "${TENX_INPUT_DIR}/tissue_positions_list.csv.gz" \
      "${TENX_INPUT_DIR}/tissue_positions_list.csv" \
      "${TENX_INPUT_DIR}/outs/spatial/tissue_positions_list.csv.gz" \
      "${TENX_INPUT_DIR}/outs/spatial/tissue_positions_list.csv")"
  fi
  if [[ -z "${PATHO_IMG}" ]]; then
    if [[ "${TENX_IMAGE_SCALE}" == "auto" ]]; then
      PATHO_IMG="$(find_first_existing_file \
        "${TENX_INPUT_DIR}/tissue_fullres_image.png" \
        "${TENX_INPUT_DIR}/tissue_hires_image.png" \
        "${TENX_INPUT_DIR}/tissue_lowres_image.png" \
        "${TENX_INPUT_DIR}/outs/spatial/tissue_hires_image.png" \
        "${TENX_INPUT_DIR}/outs/spatial/tissue_lowres_image.png")"
      if [[ -n "${PATHO_IMG}" ]]; then
        TENX_IMAGE_SCALE="$(infer_tenx_image_scale_from_path "${PATHO_IMG}" || true)"
      fi
    else
      PATHO_IMG="$(find_first_existing_file \
        "${TENX_INPUT_DIR}/tissue_${TENX_IMAGE_SCALE}_image.png" \
        "${TENX_INPUT_DIR}/outs/spatial/tissue_${TENX_IMAGE_SCALE}_image.png")"
    fi
  fi

  if [[ -z "${SPOT_META_TSV}" && -z "${META_TSV}" && -f "${TENX_INPUT_DIR}/spot_meta.tsv" ]]; then
    META_TSV="${TENX_INPUT_DIR}/spot_meta.tsv"
  fi

  if [[ -z "${EXP_MAT}" && -z "${EXP_FOLDER}" ]]; then
    if [[ -d "${TENX_INPUT_DIR}/filtered_feature_bc_matrix" ]]; then
      EXP_FOLDER="${TENX_INPUT_DIR}/filtered_feature_bc_matrix"
    elif [[ -d "${TENX_INPUT_DIR}/outs/filtered_feature_bc_matrix" ]]; then
      EXP_FOLDER="${TENX_INPUT_DIR}/outs/filtered_feature_bc_matrix"
    else
      EXP_FOLDER="${TENX_INPUT_DIR}"
    fi
  fi

  if [[ -z "${TENX_BARCODES}" && -n "${EXP_FOLDER}" ]]; then
    TENX_BARCODES="$(find_first_existing_file "${EXP_FOLDER}/barcodes.tsv.gz" "${EXP_FOLDER}/barcodes.tsv")"
  fi
}

prepare_astro_input_bundle_if_needed() {
  if [[ -z "${ASTRO_INPUT_DIR}" ]]; then
    return 0
  fi

  echo "[INFO] Use ASTRO bundle dir: ${ASTRO_INPUT_DIR}"
  BAM4MUT_BACKEND="perl"
  BAM_MAPPING_POLICY="astro"

  if [[ -z "${INPUT_BAM}" ]]; then
    INPUT_BAM="$(find_first_existing_file \
      "${ASTRO_INPUT_DIR}/STAR/tempfiltered.sorted.bam" \
      "${ASTRO_INPUT_DIR}/STAR/tempfiltered.bam" \
      "${ASTRO_INPUT_DIR}/tempfiltered.sorted.bam" \
      "${ASTRO_INPUT_DIR}/tempfiltered.bam")"
  fi

  if [[ -z "${SPOT_META_TSV}" ]]; then
    SPOT_META_TSV="$(find_first_existing_file \
      "${ASTRO_INPUT_DIR}/cache/spot_meta.tsv" \
      "${ASTRO_INPUT_DIR}/cache/spot_meta.tsv.gz" \
      "${ASTRO_INPUT_DIR}/spot_meta.tsv" \
      "${ASTRO_INPUT_DIR}/spot_meta.tsv.gz")"
  fi

  if [[ -z "${EXP_MAT}" && -z "${EXP_FOLDER}" ]]; then
    EXP_MAT="$(find_first_existing_file \
      "${ASTRO_INPUT_DIR}/expmat.bed" \
      "${ASTRO_INPUT_DIR}/expmat.bed.gz" \
      "${ASTRO_INPUT_DIR}/expmat.tsv" \
      "${ASTRO_INPUT_DIR}/expmat.tsv.gz" \
      "${ASTRO_INPUT_DIR}/filteredout/addlowq_expmat.tsv" \
      "${ASTRO_INPUT_DIR}/filteredout/addlowq_expmat.tsv.gz")"
  fi
  if [[ -z "${PATHO_IMG}" ]]; then
    PATHO_IMG="$(find_first_existing_file "${ASTRO_INPUT_DIR}"/pathoimg.* || true)"
  fi

}

prepare_astro_exp_mat_if_needed() {
  if [[ "${EXP_INPUT_EXPLICIT}" -eq 1 || ( -z "${ASTRO_INPUT_DIR}" && -z "${STPIPELINE_INPUT_DIR}" ) || -z "${EXP_MAT}" ]]; then
    return 0
  fi
  local generated_exp_mat="${ASTRO_GENERATED_EXP_MAT}"
  if [[ -n "${STPIPELINE_INPUT_DIR}" ]]; then
    generated_exp_mat="${STPIPELINE_GENERATED_EXP_MAT}"
  fi
  local exp_mat_lower=""
  exp_mat_lower="$(printf '%s' "${EXP_MAT}" | tr '[:upper:]' '[:lower:]')"
  case "${exp_mat_lower}" in
    *.bed|*.bed.gz) ;;
    *) return 0 ;;
  esac

  python3 "${LIBEXEC_DIR}/astro_bed_to_expr_matrix.py" \
    --input "${EXP_MAT}" \
    --output "${generated_exp_mat}" \
    --spot-meta-tsv "${SPOT_META_TSV}"
  EXP_MAT="${generated_exp_mat}"
}

prepare_stpipeline_input_bundle_if_needed() {
  if [[ -z "${STPIPELINE_INPUT_DIR}" ]]; then
    return 0
  fi

  echo "[INFO] Use ST pipeline bundle dir: ${STPIPELINE_INPUT_DIR}"
  if [[ -z "${TENX_ADDCB_SCRIPT}" ]]; then
    TENX_ADDCB_SCRIPT="${LIBEXEC_DIR}/addCB2readName.pl"
  fi
  BAM_READNAME_REWRITE="xy-tags"
  BAM_READNAME_REWRITE_SCRIPT="${TENX_ADDCB_SCRIPT}"
  BAM4MUT_BACKEND="perl"

  if [[ -z "${INPUT_BAM}" ]]; then
    INPUT_BAM="${STPIPELINE_INPUT_DIR}/demultiplexed_matched.bam"
  fi

  if [[ -z "${SPOT_META_TSV}" ]]; then
    SPOT_META_TSV="$(find_first_existing_file \
      "${STPIPELINE_INPUT_DIR}/cache/spot_meta.tsv" \
      "${STPIPELINE_INPUT_DIR}/cache/spot_meta.tsv.gz" \
      "${STPIPELINE_INPUT_DIR}/spot_meta.tsv" \
      "${STPIPELINE_INPUT_DIR}/spot_meta.tsv.gz")"
  fi

  if [[ -z "${EXP_MAT}" && -z "${EXP_FOLDER}" ]]; then
    EXP_MAT="$(find_first_existing_file \
      "${STPIPELINE_INPUT_DIR}/expmat.bed" \
      "${STPIPELINE_INPUT_DIR}/expmat.bed.gz" \
      "${STPIPELINE_INPUT_DIR}/expmat.tsv" \
      "${STPIPELINE_INPUT_DIR}/expmat.tsv.gz" \
      "${STPIPELINE_INPUT_DIR}/filteredout/addlowq_expmat.tsv" \
      "${STPIPELINE_INPUT_DIR}/filteredout/addlowq_expmat.tsv.gz")"
  fi
  if [[ -z "${PATHO_IMG}" ]]; then
    PATHO_IMG="$(find_first_existing_file "${STPIPELINE_INPUT_DIR}"/pathoimg.* || true)"
  fi
}

prepare_exp_mat_from_folder_if_needed() {
  if [[ -n "${EXP_MAT}" || -z "${EXP_FOLDER}" ]]; then
    return 0
  fi
  echo "[INFO] Build expression TSV from 10x folder: ${EXP_FOLDER}"
  python3 "${LIBEXEC_DIR}/utils.py" tenx-counts \
    --tenx-dir "${EXP_FOLDER}" \
    --output-tsv "${TENX_GENERATED_EXP_MAT}"
  EXP_MAT="${TENX_GENERATED_EXP_MAT}"
}

prepare_tenx_spots_used_if_needed() {
  if ! has_tenx_spots_used_inputs; then
    return 0
  fi

  if [[ -n "${SPOT_META_TSV}" ]]; then
    return 0
  fi

  if [[ -z "${META_TSV}" || -z "${TENX_TISSUE_POS}" || -z "${TENX_SCALEFACTORS_JSON}" ]]; then
    echo "[ERROR] 10x input requires metadata, tissue positions, and scalefactors to build ${GENERATED_SPOTS_USED}." >&2
    exit 1
  fi

  if [[ "${TENX_IMAGE_SCALE}" == "auto" && -n "${PATHO_IMG}" ]]; then
    TENX_IMAGE_SCALE="$(infer_tenx_image_scale_from_path "${PATHO_IMG}" || true)"
  fi
  if [[ "${TENX_IMAGE_SCALE}" == "auto" ]]; then
    echo "[ERROR] Cannot infer --patho-img-scale for 10x input. Pass --patho-img or --patho-img-scale." >&2
    exit 1
  fi

  echo "[INFO] Build spots_used.tsv from 10x inputs"
  TENX_PATHO_ARG=()
  if [[ -n "${PATHO_IMG}" ]]; then
    TENX_PATHO_ARG+=(--patho-img "${PATHO_IMG}")
  fi
  python3 "${LIBEXEC_DIR}/utils.py" spot-meta-10x \
    --meta-tsv "${META_TSV}" \
    --tissue-positions-csv "${TENX_TISSUE_POS}" \
    --scalefactors-json "${TENX_SCALEFACTORS_JSON}" \
    --image-scale "${TENX_IMAGE_SCALE}" \
    "${TENX_PATHO_ARG[@]}" \
    --output-tsv "${GENERATED_SPOTS_USED}"
  SPOT_META_TSV="${GENERATED_SPOTS_USED}"
}

prepare_pixelloc_if_needed() {
  local bam_for_pixelloc="${1:-}"
  if [[ -n "${SPOT_META_TSV}" ]]; then
    echo "[INFO] Build internal spot list from spot metadata: ${SPOT_META_TSV}"
    build_pixelloc_from_meta_tsv "${SPOT_META_TSV}" "${GENERATED_PIXELLOC}" "${bam_for_pixelloc}"
    PIXELLOC="${GENERATED_PIXELLOC}"
    return 0
  fi

  if [[ -z "${TENX_BARCODES}" && -n "${EXP_FOLDER}" ]]; then
    TENX_BARCODES="$(find_first_existing_file "${EXP_FOLDER}/barcodes.tsv.gz" "${EXP_FOLDER}/barcodes.tsv")"
  fi

  copy_text_maybe_gzip "${TENX_BARCODES}" "${GENERATED_PIXELLOC}"
  PIXELLOC="${GENERATED_PIXELLOC}"
}

prepare_mm_varmat_if_needed() {
  if [[ "${CONSIDER_MULTIPLE_MAPPING}" -ne 1 ]]; then
    return 0
  fi

  if [[ -z "${MM_VAR_MAT_GZ}" ]]; then
    MM_VAR_MAT_GZ="${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt.gz"
  fi

  local mm_bam=""
  mm_bam="$(resolve_mm_bam_for_varmat)"
  if [[ ! -f "${mm_bam}" ]]; then
    echo "[WARN] consider_multiple_mapping BAM not found; skip MM varmat: ${mm_bam}" >&2
    return 0
  fi

  if [[ -z "${PIXELLOC}" || ! -f "${PIXELLOC}" ]]; then
    prepare_pixelloc_if_needed "${mm_bam}"
  fi

  local mm_layout=""
  local mm_ignore_overlap=1
  local mm_var_mat_raw="${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt"
  local mm_awk_for_bam2mat="${LIBEXEC_DIR}/RNA.awk"

  mm_layout="$(resolve_bam_layout_for_varmat "${mm_bam}")"
  if [[ "${mm_layout}" == "paired" ]]; then
    mm_ignore_overlap=0
    echo "[INFO] Paired-end MM BAM detected for varmat; bam2mat will keep mpileup overlap removal enabled."
  else
    echo "[INFO] Single-end MM BAM detected for varmat; bam2mat will use mpileup -x (disable overlap removal)."
  fi

  if [[ -n "${BAM2MAT_AWK}" ]]; then
    mm_awk_for_bam2mat="${BAM2MAT_AWK}"
  fi

  echo "[INFO] Step B_MM: bam2mat (consider_multiple_mapping BAM -> MM RNA_var_mat)"
  bash "${LIBEXEC_DIR}/bam2mat.sh" \
    -i "${mm_bam}" \
    -r "${REF_FASTA}" \
    -o "${mm_var_mat_raw}" \
    -p "${PIXELLOC}" \
    -A "${BAM2MAT_MIN_ALT}" -W 0 -D "${BAM2MAT_MIN_DEPTH}" \
    -a "${mm_awk_for_bam2mat}" \
    -X "${mm_ignore_overlap}" \
    -t "${THREADS}"

  gzip -f "${mm_var_mat_raw}"
  MM_VAR_MAT_GZ="${mm_var_mat_raw}.gz"
}

resolve_no_tumor_mode() {
  NO_TUMOR_MODE="${NO_TUMOR_FORCE}"
  if [[ "${NO_TUMOR_MODE}" -eq 0 && -n "${SPOT_META_TSV}" ]] && ! awk -F '\t' 'NR==1{for(i=1;i<=NF;i++) if($i=="tumor") exit 0; exit 1}' < <([[ "${SPOT_META_TSV}" == *.gz ]] && gzip -dc "${SPOT_META_TSV}" || cat "${SPOT_META_TSV}"); then
    NO_TUMOR_MODE=1
    echo "[INFO] No-tumor mode auto-enabled: spot_meta.tsv has no tumor column"
  fi
}

INPUT_ADAPTER_COUNT=0
has_tenx_spots_used_inputs && INPUT_ADAPTER_COUNT=$((INPUT_ADAPTER_COUNT + 1))
[[ -n "${ASTRO_INPUT_DIR}" ]] && INPUT_ADAPTER_COUNT=$((INPUT_ADAPTER_COUNT + 1))
[[ -n "${STPIPELINE_INPUT_DIR}" ]] && INPUT_ADAPTER_COUNT=$((INPUT_ADAPTER_COUNT + 1))
if (( INPUT_ADAPTER_COUNT > 1 )); then
  echo "[ERROR] --tenx-input, --astroin and --stpipelinein cannot be used together." >&2
  exit 1
fi
prepare_stpipeline_input_bundle_if_needed
prepare_astro_input_bundle_if_needed
prepare_tenx_input_bundle_if_needed
configure_tenx_stage_inputs_if_needed
prepare_tenx_spots_used_if_needed
resolve_no_tumor_mode
if [[ "${MULTIMAPPING_TRACING}" -eq 1 ]]; then
  echo "[INFO] multi-mapping tracing enabled: MM variants skip RNA variant QC and are used by encode/build."
fi
if meta_has_spatial_coords "${SPOT_META_TSV}"; then
  HAS_SPATIAL_COORDS=1
fi
# Explicit and adapter-discovered expression use the same embedding path.
if [[ -n "${EXP_MAT}" || -n "${EXP_FOLDER}" ]]; then
  USE_EXPRESSION_INPUT=1
fi
case "${FFPE_FILTER_MODE}" in
  none|unstranded|stranded) ;;
  *)
    echo "[ERROR] --ffpe_filter must be one of: none, unstranded, stranded" >&2
    exit 1
    ;;
esac
if [[ -z "${VAR_MAT_GZ}" && -f "${OUT_PREFIX}${SAMPLE_ID}_RNA_var_mat.txt.gz" ]]; then
  VAR_MAT_GZ="${OUT_PREFIX}${SAMPLE_ID}_RNA_var_mat.txt.gz"
fi
if [[ -z "${VAR_MAT_GZ}" && ( -n "${INPUT_BAM}" || -n "${BAM4MUT}" ) ]]; then
  VAR_MAT_GZ="${OUT_PREFIX}${SAMPLE_ID}_RNA_var_mat.txt.gz"
fi
prepare_bam_stage_targets

LAST_DONE_STAGE=""
if [[ -f "${STATE_FILE}" ]]; then
  LAST_DONE_STAGE="$(sed -n 's/^LAST_DONE_STAGE=//p' "${STATE_FILE}" | head -n 1)"
fi

SELECTED_STAGES=""
if [[ -n "${STAGE_LIST}" ]]; then
  if [[ -n "${FORCE_FROM_STAGE}" ]]; then
    echo "[ERROR] --stages cannot be used together with --from-stage." >&2
    exit 1
  fi
  SELECTED_STAGES="$(build_selected_stages "${STAGE_LIST}")"
  echo "[INFO] Run selected stages (canonical order): ${SELECTED_STAGES}"
fi

detect_first_incomplete_stage_idx() {
  local i=1
  local s=""
  for s in "${STAGES[@]}"; do
    if ! is_stage_complete "${s}"; then
      echo "${i}"
      return 0
    fi
    ((i++))
  done
  echo $(( ${#STAGES[@]} + 1 ))
}

STATE_NEXT_IDX=1
if [[ -n "${LAST_DONE_STAGE}" ]]; then
  if state_idx="$(stage_to_index "${LAST_DONE_STAGE}")"; then
    STATE_NEXT_IDX=$((state_idx + 1))
  else
    echo "[WARN] Ignore unknown LAST_DONE_STAGE in state: ${LAST_DONE_STAGE}"
    STATE_NEXT_IDX=$(( ${#STAGES[@]} + 1 ))
  fi
fi

FILES_NEXT_IDX="$(detect_first_incomplete_stage_idx)"

START_STAGE_IDX=1
if [[ -n "${SELECTED_STAGES}" ]]; then
  START_STAGE_IDX=1
elif [[ -n "${FORCE_FROM_STAGE}" ]]; then
  FORCE_FROM_STAGE="$(normalize_stage_name "${FORCE_FROM_STAGE}")"; FORCE_FROM_PARENT_STAGE="$(stage_parent "${FORCE_FROM_STAGE}" 2>/dev/null || true)"; [[ -n "${FORCE_FROM_PARENT_STAGE}" ]] && FORCE_FROM_SUBSTAGE="${FORCE_FROM_STAGE}"
  if ! START_STAGE_IDX="$(stage_to_index "${FORCE_FROM_STAGE}")"; then
    echo "[ERROR] Unknown --from-stage: ${FORCE_FROM_STAGE}" >&2
    echo "[ERROR] Valid stages: $(valid_stage_names)" >&2
    exit 1
  fi
  echo "[INFO] Force rerun from stage: ${FORCE_FROM_STAGE}"
elif [[ "${RESUME_MODE}" -eq 1 ]]; then
  if (( STATE_NEXT_IDX < FILES_NEXT_IDX )); then
    START_STAGE_IDX="${STATE_NEXT_IDX}"
  else
    START_STAGE_IDX="${FILES_NEXT_IDX}"
  fi
else
  START_STAGE_IDX=1
fi

if [[ -z "${SELECTED_STAGES}" ]]; then
  if (( START_STAGE_IDX > ${#STAGES[@]} )); then
    echo "[INFO] Pipeline already complete. Nothing to run."
    exit 0
  fi
  START_STAGE_NAME="$(index_to_stage "${START_STAGE_IDX}")"
  echo "[INFO] Start stage: ${START_STAGE_NAME}"
fi

run_stage_gate() {
  local stage="$1"
  local idx
  local dependency
  if ! stage_is_selected "${stage}"; then
    echo "[INFO] Stage ${stage}: skip (not selected)"
    return 1
  fi

  if ! idx="$(stage_to_index "${stage}")"; then
    echo "[INFO] Stage ${stage}: skip (removed from active pipeline)"
    return 1
  fi
  if (( idx < START_STAGE_IDX )); then
    echo "[INFO] Stage ${stage}: skip (already done)"
    return 1
  fi
  # A user-supplied --var-mat-gz replaces varmat; --stages/--from-stage still win.
  if [[ "${VAR_MAT_GZ_EXPLICIT}" -eq 1 && -z "${SELECTED_STAGES}" && -z "${FORCE_FROM_STAGE}" ]]; then
    case "${stage}" in
      varmat)
        echo "[INFO] Stage varmat: skip (--var-mat-gz supplied: ${VAR_MAT_GZ})"
        return 1
        ;;
      dealbam)
        if [[ -z "${INPUT_BAM}" ]]; then
          echo "[INFO] Stage dealbam: skip (--var-mat-gz supplied and no --input-bam)"
          return 1
        fi
        ;;
    esac
  fi
  for dependency in varanno encode build; do
    if [[ -f "${STATE_FILE}.${dependency}_in_progress" ]] && (( idx > $(stage_to_index "${dependency}") )); then
      echo "[ERROR] ${dependency} was interrupted; complete ${dependency} before consuming its outputs in ${stage}." >&2
      exit 1
    fi
  done
  echo "[INFO] Stage ${stage}: run"
  return 0
}

if [[ "${USE_EXPRESSION_INPUT}" -eq 1 ]] && stage_full_selected "encode"; then
  ENCODE_STAGE_IDX="$(stage_to_index "encode")"
  if (( ENCODE_STAGE_IDX >= START_STAGE_IDX )); then
    prepare_astro_exp_mat_if_needed
    prepare_exp_mat_from_folder_if_needed
    if [[ -z "${EXP_MAT}" || ! -f "${EXP_MAT}" ]]; then
      echo "[ERROR] expression input could not be prepared: ${EXP_MAT}" >&2
      exit 1
    fi
  fi
fi

curate_bam_with_nm() {
  local INPUT_BAM="$1" DEALBAM_BAM="$2" DEALBAM_MM_BAM="${3:-}"
  local CONSIDER_MULTIPLE_MAPPING=0
  [[ -n "${DEALBAM_MM_BAM}" ]] && CONSIDER_MULTIPLE_MAPPING=1
  local DEALBAM_TEMP_BAM="${DEALBAM_BAM}.curate.tmp.bam"
  local DEALBAM_MM_TEMP_BAM=""
  [[ -z "${DEALBAM_MM_BAM}" ]] || DEALBAM_MM_TEMP_BAM="${DEALBAM_MM_BAM}.curate.tmp.bam"
  local BAM_FOR_DEAL BAM_FOR_DEAL_MM EFFECTIVE_UMI_DEDUP BAM4MUT_OUT BAM4MUT_MM_OUT
  local BAM4MUT_PYTHON_POLICY FINAL_DEAL_BAM SPLIT_DEAL_BAM
  local -a bam4mut_cmd split_nm_args=(--defer-qc-nm --skip-qc-nm)
  BAM_FOR_DEAL="${INPUT_BAM}"
  BAM_FOR_DEAL_MM=""
  EFFECTIVE_UMI_DEDUP=0
  case "${UMI_DEDUP_MODE}" in
    on) EFFECTIVE_UMI_DEDUP=1 ;;
    off) EFFECTIVE_UMI_DEDUP=0 ;;
    auto) EFFECTIVE_UMI_DEDUP=0 ;;
  esac
  if [[ "${BAM4MUT_BACKEND}" == "perl" && "${CONSIDER_MULTIPLE_MAPPING}" -eq 0 && "${EFFECTIVE_UMI_DEDUP}" -eq 1 ]]; then
    echo "[WARN] The Perl bam4mut backend used for ASTRO/ST-pipeline inputs does not implement UMI deduplication; --umi-deduplicate and --bam4mut-*-tag are ignored for this run." >&2
    EFFECTIVE_UMI_DEDUP=0
  fi
  echo "[INFO] Step A: bam4mut curate (backend=${BAM4MUT_BACKEND}, mapping_policy=${BAM_MAPPING_POLICY}, umi_deduplicate=${EFFECTIVE_UMI_DEDUP})"
  BAM4MUT_OUT="${DEALBAM_BAM}"
  BAM4MUT_MM_OUT=""
  if [[ -n "${BAM_READNAME_REWRITE}" ]]; then
    BAM4MUT_OUT="${DEALBAM_TEMP_BAM}"
    if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
      BAM4MUT_MM_OUT="${DEALBAM_MM_TEMP_BAM}"
    fi
  elif [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
    BAM4MUT_MM_OUT="${DEALBAM_MM_BAM}"
  fi
  if [[ "${BAM4MUT_BACKEND}" == "perl" && "${CONSIDER_MULTIPLE_MAPPING}" -eq 0 ]]; then
    bam4mut_cmd=(perl "${LIBEXEC_DIR}/bam4mut.pl" -i "${INPUT_BAM}" -o "${BAM4MUT_OUT}")
    if [[ "${BAM_MAPPING_POLICY}" != "astro" ]]; then
      bam4mut_cmd+=(-m "${BAM_MAPPING_POLICY}")
    fi
    "${bam4mut_cmd[@]}"
  else
    BAM4MUT_PYTHON_POLICY="${BAM_MAPPING_POLICY}"
    if [[ "${BAM_MAPPING_POLICY}" == "astro" ]]; then
      BAM4MUT_PYTHON_POLICY="primary"
    fi
    bam4mut_cmd=(
      python3 "${LIBEXEC_DIR}/bam4mut_complex.py"
      --input-bam "${INPUT_BAM}"
      --output-bam "${BAM4MUT_OUT}"
      --mapping-policy "${BAM4MUT_PYTHON_POLICY}"
      --threads "${THREADS}"
    )
    if [[ "${EFFECTIVE_UMI_DEDUP}" -eq 1 ]]; then
      bam4mut_cmd+=(
        --umi-deduplicate
        --barcode-tag "${BAM4MUT_BARCODE_TAG}"
        --umi-tag "${BAM4MUT_UMI_TAG}"
      )
    fi
    if [[ -n "${BAM4MUT_MM_OUT}" ]]; then
      bam4mut_cmd+=(--consider-multiple-mapping-output-bam "${BAM4MUT_MM_OUT}")
    fi
    "${bam4mut_cmd[@]}"
  fi
  BAM_FOR_DEAL="${BAM4MUT_OUT}"
  BAM_FOR_DEAL_MM="${BAM4MUT_MM_OUT}"

  if [[ "${BAM_READNAME_REWRITE}" == "tenx-cb" ]]; then
    echo "[INFO] Step B0: 10x barcode rewrite (CB tag -> read name)"
    perl "${BAM_READNAME_REWRITE_SCRIPT}" -i "${BAM_FOR_DEAL}" -o "${DEALBAM_BAM}" -t "${THREADS}"
    if [[ -n "${BAM_FOR_DEAL_MM}" ]]; then
      perl "${BAM_READNAME_REWRITE_SCRIPT}" -i "${BAM_FOR_DEAL_MM}" -o "${DEALBAM_MM_BAM}" -t "${THREADS}"
    fi
  elif [[ "${BAM_READNAME_REWRITE}" == "xy-tags" ]]; then
    echo "[INFO] Step B0: ST pipeline spot rewrite (B1/B2 tag -> read name)"
    perl "${BAM_READNAME_REWRITE_SCRIPT}" -i "${BAM_FOR_DEAL}" -o "${DEALBAM_BAM}" -t "${THREADS}" --x-tag B1 --y-tag B2
    if [[ -n "${BAM_FOR_DEAL_MM}" ]]; then
      perl "${BAM_READNAME_REWRITE_SCRIPT}" -i "${BAM_FOR_DEAL_MM}" -o "${DEALBAM_MM_BAM}" -t "${THREADS}" --x-tag B1 --y-tag B2
    fi
  fi
  if [[ -n "${DEALBAM_TEMP_BAM}" && "${DEALBAM_TEMP_BAM}" != "${DEALBAM_BAM}" ]]; then
    echo "[INFO] Clean intermediate BAM: ${DEALBAM_TEMP_BAM}"
    remove_bam_with_indexes "${DEALBAM_TEMP_BAM}"
  fi
  if [[ -n "${DEALBAM_MM_TEMP_BAM}" && "${DEALBAM_MM_TEMP_BAM}" != "${DEALBAM_MM_BAM}" ]]; then
    echo "[INFO] Clean intermediate MM BAM: ${DEALBAM_MM_TEMP_BAM}"
    remove_bam_with_indexes "${DEALBAM_MM_TEMP_BAM}"
  fi
  for FINAL_DEAL_BAM in "${DEALBAM_BAM}" "${DEALBAM_MM_BAM}"; do
    if [[ -z "${FINAL_DEAL_BAM}" || ! -f "${FINAL_DEAL_BAM}" ]]; then
      continue
    fi
    SPLIT_DEAL_BAM="${FINAL_DEAL_BAM}.split.$$.$RANDOM.tmp.bam"
    echo "[INFO] Step dealbam-final: split N CIGAR reads: ${FINAL_DEAL_BAM}"
    python3 "${LIBEXEC_DIR}/split_ncigar_bam.py" \
      --input-bam "${FINAL_DEAL_BAM}" \
      --output-bam "${SPLIT_DEAL_BAM}" \
      --threads "${THREADS}" \
      --reference-fasta "${REF_FASTA}" \
      "${split_nm_args[@]}" \
      --samtools "${SAMTOOLS:-samtools}"
    mv -f "${SPLIT_DEAL_BAM}" "${FINAL_DEAL_BAM}"
    mv -f "${SPLIT_DEAL_BAM}.bai" "${FINAL_DEAL_BAM}.bai"
    if [[ -f "${SPLIT_DEAL_BAM}.nm_provenance.json" ]]; then
      mv -f "${SPLIT_DEAL_BAM}.nm_provenance.json" "${FINAL_DEAL_BAM}.nm_provenance.json"
    fi
  done
  echo "[INFO] dealbam output: ${DEALBAM_BAM}"
  if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 && -f "${DEALBAM_MM_BAM}" ]]; then
    echo "[INFO] consider_multiple_mapping output: ${DEALBAM_MM_BAM}"
  fi

}

# Stage: dealbam
if run_stage_gate "dealbam"; then
  curate_bam_with_nm "${INPUT_BAM}" "${DEALBAM_BAM}" "${DEALBAM_MM_BAM}"
  save_state "dealbam"
fi

# Stage: varmat
if run_stage_gate "varmat"; then
  BAM_FOR_MAT="$(resolve_bam_for_varmat)"
  prepare_pixelloc_if_needed "${BAM_FOR_MAT}"

  BAM_LAYOUT_FOR_MAT="$(resolve_bam_layout_for_varmat "${BAM_FOR_MAT}")"
  B2M_IGNORE_OVERLAP=1
  if [[ "${BAM_LAYOUT_FOR_MAT}" == "paired" ]]; then
    B2M_IGNORE_OVERLAP=0
    echo "[INFO] Paired-end BAM detected for varmat; bam2mat will keep mpileup overlap removal enabled."
  else
    echo "[INFO] Single-end BAM detected for varmat; bam2mat will use mpileup -x (disable overlap removal)."
  fi
  VAR_MAT_RAW="${OUT_PREFIX}${SAMPLE_ID}_RNA_var_mat.txt"
  BAM2MAT_EXTRA_ARGS=()

  AWK_FOR_BAM2MAT="${LIBEXEC_DIR}/RNA.awk"
  if [[ -n "${BAM2MAT_AWK}" ]]; then
    AWK_FOR_BAM2MAT="${BAM2MAT_AWK}"
  fi

  echo "[INFO] Step B: bam2mat (prepared BAM -> RNA_var_mat)"
  bash "${LIBEXEC_DIR}/bam2mat.sh" \
    -i "${BAM_FOR_MAT}" \
    -r "${REF_FASTA}" \
    -o "${VAR_MAT_RAW}" \
    -p "${PIXELLOC}" \
    -A "${BAM2MAT_MIN_ALT}" -W 0 -D "${BAM2MAT_MIN_DEPTH}" \
    -a "${AWK_FOR_BAM2MAT}" \
    -X "${B2M_IGNORE_OVERLAP}" \
    "${BAM2MAT_EXTRA_ARGS[@]}" \
    -t "${THREADS}"

  gzip -f "${VAR_MAT_RAW}"
  VAR_MAT_GZ="${VAR_MAT_RAW}.gz"
  prepare_mm_varmat_if_needed

  ensure_varmat_ready
  save_state "varmat"
fi

# Stage: varanno
if run_stage_gate "varanno"; then
  ensure_varmat_ready
  printf '%s\n' "varanno" > "${STATE_FILE}.varanno_in_progress"
  save_state "varmat"
  rm -f "${OUT_PREFIX}somatic.mat" "${OUT_PREFIX}somatic.mat.gz"

  if substage_is_selected "varanno" "vcfanno"; then
    echo "[INFO] Build and annotate variant VCF"
    zcat "${VAR_MAT_GZ}" | awk 'BEGIN{FS=OFS="\t"} NR==1{next}
{
  split($2,a,":");
  print a[1],a[2],".",a[3],a[4],".",".","."
}' | sort -k1,1 -k2,2n | awk 'BEGIN{FS=OFS="\t"}
BEGIN{
  print "##fileformat=VCFv4.2";
  print "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
} {print}' | bgzip -@ "${THREADS}" -c > "${TEMP_AS_VCF}.vcf.gz"
    tabix -f -p vcf "${TEMP_AS_VCF}.vcf.gz"

    VARANNO_CANDIDATE_CHR_SUMMARY="$(vcf_chr_prefix_summary "${TEMP_AS_VCF}.vcf.gz")"
    log_vcf_chr_prefix_summary "varanno candidate VCF" "${VARANNO_CANDIDATE_CHR_SUMMARY}"

    VARANNO_ANNOTATION_INPUT="${TEMP_AS_VCF}.vcf.gz"
    if [[ -n "${SNP_VCF}" ]]; then
      if [[ ! -f "${SNP_VCF}" ]]; then
        echo "[ERROR] SNP annotation VCF does not exist: ${SNP_VCF}" >&2
        exit 1
      fi
      VARANNO_SNP_CHR_SUMMARY="$(vcf_chr_prefix_summary "${SNP_VCF}")"
      log_vcf_chr_prefix_summary "SNP annotation VCF" "${VARANNO_SNP_CHR_SUMMARY}"
      warn_vcf_chr_prefix_mismatch "varanno candidate VCF" "${VARANNO_CANDIDATE_CHR_SUMMARY}" "SNP annotation VCF" "${VARANNO_SNP_CHR_SUMMARY}"
      bcftools annotate --threads "${THREADS}" -a "${SNP_VCF}" -c INFO/AF \
        -Oz -o "${TEMP_AS_VCF}.af.vcf.gz" "${VARANNO_ANNOTATION_INPUT}"
      tabix -f -p vcf "${TEMP_AS_VCF}.af.vcf.gz"
      VARANNO_ANNOTATION_INPUT="${TEMP_AS_VCF}.af.vcf.gz"
    else
      echo "[INFO] Skip population SNP/AF annotation: --snp-vcf was not provided."
    fi

    if [[ -n "${RNAEDIT_VCF}" ]]; then
      if [[ ! -f "${RNAEDIT_VCF}" ]]; then
        echo "[ERROR] RNA-edit annotation VCF does not exist: ${RNAEDIT_VCF}" >&2
        exit 1
      fi
      VARANNO_RNAEDIT_CHR_SUMMARY="$(vcf_chr_prefix_summary "${RNAEDIT_VCF}")"
      log_vcf_chr_prefix_summary "RNA-edit annotation VCF" "${VARANNO_RNAEDIT_CHR_SUMMARY}"
      warn_vcf_chr_prefix_mismatch "varanno candidate VCF" "${VARANNO_CANDIDATE_CHR_SUMMARY}" "RNA-edit annotation VCF" "${VARANNO_RNAEDIT_CHR_SUMMARY}"
      bcftools annotate --threads "${THREADS}" -a "${RNAEDIT_VCF}" -c INFO/IN_REDI:=1 \
        -h <(printf '##INFO=<ID=IN_REDI,Number=0,Type=Flag,Description="Site present in REDIportal_TABLE1_hg38_v3">\n') \
        -Oz -o "${TEMP_AS_VCF}.af.rnaedit.vcf.gz" "${VARANNO_ANNOTATION_INPUT}"
      tabix -f -p vcf "${TEMP_AS_VCF}.af.rnaedit.vcf.gz"
      VARANNO_ANNOTATION_INPUT="${TEMP_AS_VCF}.af.rnaedit.vcf.gz"
    else
      echo "[INFO] Skip RNA-edit annotation: --rnaedit-vcf was not provided."
    fi

    python3 "${LIBEXEC_DIR}/mark_varanno_vcf.py" \
      --input-vcf "${VARANNO_ANNOTATION_INPUT}" \
      --output-vcf "${TEMP_AS_VCF}.anno.vcf" \
      --af-threshold "${VARANNO_AF_THRESHOLD}"
    bgzip -@ "${THREADS}" -c "${TEMP_AS_VCF}.anno.vcf" > "${VAR_MAT_VCF_GZ}"
    tabix -f -p vcf "${VAR_MAT_VCF_GZ}"
    cleanup_varanno_temp_vcf "${TEMP_AS_VCF}"

    rm -f "${RNA_VARIANT_QC_TSV}" "${RNA_VARIANT_QC_CANDIDATES_TSV}"
    if [[ "${ENABLE_RNA_VARIANT_QC}" -eq 1 ]]; then
      echo "[INFO] Defer RNA variant quality filter to encode-stage top${ADMISSION_FROM_TOP_N_PER_RANKING} spatial/vafrank candidates."
    else
      echo "[INFO] Skip RNA variant quality filter: disabled by configuration." >&2
    fi
  fi

  if substage_is_selected "varanno" "distanno"; then
    if [[ "${HAS_SPATIAL_COORDS}" -eq 0 ]]; then
      echo "[INFO] Skip spatial variant metric: no spatial coordinates; retain VAF-ranked mutation candidates."
      rm -f "${VARIANT_METRIC_TSV}"
    else
      if [[ ! -f "${VAR_MAT_VCF_GZ}" ]]; then
        echo "[ERROR] distanno requires annotated VCF from vcfanno: ${VAR_MAT_VCF_GZ}" >&2
        exit 1
      fi
      prepare_mm_varmat_if_needed
      echo "[INFO] Build variant metric: ${VARIANT_METRIC_TSV}"
      VARIANT_METRIC_MM_MAT=""
      if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
        if [[ -n "${MM_VAR_MAT_GZ}" && -f "${MM_VAR_MAT_GZ}" ]]; then
          VARIANT_METRIC_MM_MAT="${MM_VAR_MAT_GZ}"
        elif [[ -f "${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt.gz" ]]; then
          VARIANT_METRIC_MM_MAT="${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt.gz"
        fi
      fi
      VARIANT_METRIC_CMD=(
        python3 "${LIBEXEC_DIR}/build_variant_metric.py"
        --matrix "${VAR_MAT_GZ}"
        --annotated-vcf "${VAR_MAT_VCF_GZ}"
        --out-tsv "${VARIANT_METRIC_TSV}"
        --mm-ranking "${MM_RANKING_MODE}"
        --n-sim "${SPATIAL_METRIC_N_SIM}"
        --jobs "${THREADS}"
        --seed "${SPVAR_SEED}"
      )
      VARIANT_METRIC_CMD+=(--spot-meta "${SPOT_META_TSV}")
      if [[ -n "${VARIANT_METRIC_MM_MAT}" ]]; then
        VARIANT_METRIC_CMD+=(--mm-matrix "${VARIANT_METRIC_MM_MAT}")
      fi
      if [[ "${RESUME_VARIANT_METRIC}" -eq 1 ]]; then
        VARIANT_METRIC_CMD+=(--resume)
      fi
      "${VARIANT_METRIC_CMD[@]}"
      if [[ -n "${VARIANT_METRIC_MM_MAT}" && -f "${VARIANT_METRIC_TSV}" ]]; then
        echo "[INFO] Write multiple-mapping variant metric: ${MM_VARIANT_METRIC_TSV}"
        awk 'BEGIN{FS=OFS="\t"} NR==1 || $2=="multimapping" {print}' \
          "${VARIANT_METRIC_TSV}" > "${MM_VARIANT_METRIC_TSV}"
      fi
    fi
  fi

  rm -f "${STATE_FILE}.varanno_in_progress"
  if stage_full_selected "varanno" || substage_is_selected "varanno" "distanno"; then
    if is_stage_complete "varanno"; then
      save_state "varanno"
    fi
  fi
fi

# Stage: encode
if run_stage_gate "encode"; then
  if [[ -n "${EMBEDREGION}" ]]; then
    [[ -s "${EMBEDREGION}" ]] || { echo "[ERROR] Missing or empty --embedregion: ${EMBEDREGION}" >&2; exit 1; }
    printf '%s\n' "encode" > "${STATE_FILE}.encode_in_progress"
    save_state "varanno"
    REGION_DIR="${OUT_PREFIX}embedregion"
    REGION_CMD=(python3 "${LIBEXEC_DIR}/apply_embedregion_filters.py"
      --repo-root "${REPO_ROOT}" --embedregion "${EMBEDREGION}"
      --summary-json "${REGION_DIR}/${SAMPLE_ID}_summary.json"
      --varmat-in "${VAR_MAT_GZ}" --varmat-out "${REGION_DIR}/${SAMPLE_ID}_RNA_var_mat.txt.gz")
    if [[ -n "${EXP_MAT}" ]]; then
      REGION_CMD+=(--expression-in "${EXP_MAT}" --expression-out "${REGION_DIR}/${SAMPLE_ID}_expression.tsv.gz")
    fi
    if [[ -n "${SPOT_META_TSV}" ]]; then
      REGION_CMD+=(--spot-meta-in "${SPOT_META_TSV}" --spot-meta-out "${REGION_DIR}/${SAMPLE_ID}_spot_meta.tsv")
    fi
    if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 && -f "${MM_VAR_MAT_GZ}" ]]; then
      REGION_CMD+=(--mm-varmat-in "${MM_VAR_MAT_GZ}" --mm-varmat-out "${REGION_DIR}/${SAMPLE_ID}_MM_RNA_var_mat.txt.gz")
    fi
    echo "[INFO] Apply --embedregion before encode rankings and training: ${EMBEDREGION}"
    "${REGION_CMD[@]}"
    VAR_MAT_GZ="${REGION_DIR}/${SAMPLE_ID}_RNA_var_mat.txt.gz"
    [[ -z "${EXP_MAT}" ]] || EXP_MAT="${REGION_DIR}/${SAMPLE_ID}_expression.tsv.gz"
    [[ -z "${SPOT_META_TSV}" ]] || SPOT_META_TSV="${REGION_DIR}/${SAMPLE_ID}_spot_meta.tsv"
    if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 && -f "${MM_VAR_MAT_GZ}" ]]; then
      MM_VAR_MAT_GZ="${REGION_DIR}/${SAMPLE_ID}_MM_RNA_var_mat.txt.gz"
    fi
  fi
  ensure_varmat_ready
  RUN_ENCODE_MAIN=0
  RUN_VARQC=0
  RUN_DRAWVAR=0
  RUN_VAFRANK=0
  stage_full_selected "encode" && RUN_ENCODE_MAIN=1
  substage_is_selected "encode" "varqc" && RUN_VARQC=1
  substage_is_selected "encode" "drawvar" && RUN_DRAWVAR=1
  substage_is_selected "encode" "vafrank" && RUN_VAFRANK=1
  if [[ "${RUN_ENCODE_MAIN}" -eq 1 ]]; then
    printf '%s\n' "encode" > "${STATE_FILE}.encode_in_progress"
    save_state "varanno"
  fi

  if [[ "${RUN_ENCODE_MAIN}" -eq 1 && -n "${SOLID_GERMLINE_LIST}" && ! -f "${SOLID_GERMLINE_LIST}" ]]; then
    echo "[ERROR] --solid_germline_list does not exist: ${SOLID_GERMLINE_LIST}" >&2
    exit 1
  fi
  if [[ "${RUN_ENCODE_MAIN}" -eq 1 && -n "${SOLID_SOMATIC_LIST}" && ! -f "${SOLID_SOMATIC_LIST}" ]]; then
    echo "[ERROR] --solid_somatic_list does not exist: ${SOLID_SOMATIC_LIST}" >&2
    exit 1
  fi

  if [[ "${RUN_ENCODE_MAIN}" -eq 1 && "${HAS_SPATIAL_COORDS}" -eq 1 && ! -f "${VARIANT_METRIC_TSV}" ]]; then
    echo "[ERROR] encode requires variant metric from varanno/distanno: ${VARIANT_METRIC_TSV}" >&2
    exit 1
  fi
  MM_CANDIDATE_MAT=""
  if [[ "${CONSIDER_MULTIPLE_MAPPING}" -eq 1 ]]; then
    if [[ -n "${MM_VAR_MAT_GZ}" && -f "${MM_VAR_MAT_GZ}" ]]; then
      MM_CANDIDATE_MAT="${MM_VAR_MAT_GZ}"
    elif [[ -f "${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt.gz" ]]; then
      MM_CANDIDATE_MAT="${OUT_PREFIX}${SAMPLE_ID}_MM_RNA_var_mat.txt.gz"
    fi
  fi
  TRAIN_MM_MAT=""
  if [[ "${MULTIMAPPING_TRACING}" -eq 1 && -n "${MM_CANDIDATE_MAT}" ]]; then
    TRAIN_MM_MAT="${MM_CANDIDATE_MAT}"
  fi

  if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && "${RUN_ENCODE_MAIN}" -eq 1 && ( -z "${SPOT_META_TSV}" || ! -f "${SPOT_META_TSV}" ) ]]; then
    echo "[ERROR] spatial embedding requires --spot-meta-tsv with coordinates. Missing: ${SPOT_META_TSV}" >&2
    exit 1
  fi
  if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && "${RUN_DRAWVAR}" -eq 1 && ( -z "${SPOT_META_TSV}" || ! -f "${SPOT_META_TSV}" ) ]]; then
    echo "[ERROR] drawvar requires --spot-meta-tsv. Missing: ${SPOT_META_TSV}" >&2
    exit 1
  fi

  mkdir -p "${TRAIN_ITER_DIR}"
  if [[ "${RUN_VAFRANK}" -eq 1 && "${EXCLUDE_MITOEMBED}" -eq 0 ]]; then
    echo "[INFO] Rank raw vaf top${ADMISSION_FROM_TOP_N_PER_RANKING} candidates for RNA variant QC: ${VAFRANK_RAW_QC_CANDIDATES_TSV}"
    RAW_VAFRANK_QC_CMD=(
      python3 "${LIBEXEC_DIR}/starTrak_embedding.py"
      --output-dir "${VAFRANK_DIR}"
      --sample-id "${SAMPLE_ID}"
      --var-mat-gz "${VAR_MAT_GZ}"
      --vafrank-rank-only
      --vafrank-raw-candidates-out "${VAFRANK_RAW_QC_CANDIDATES_TSV}"
      --vafrank-candidate-top-n "${ADMISSION_FROM_TOP_N_PER_RANKING}"
      --mm-ranking "${MM_RANKING_MODE}"
      --seed "${SPVAR_SEED}"
      --threads "${THREADS}"
    )
    if [[ -n "${MM_CANDIDATE_MAT}" ]]; then
      RAW_VAFRANK_QC_CMD+=(--mm-var-mat-gz "${MM_CANDIDATE_MAT}")
    fi
    "${RAW_VAFRANK_QC_CMD[@]}"
  fi

  ENCODE_CANDIDATE_TOP_N="${ADMISSION_FROM_TOP_N_PER_RANKING}"
  VAFRANK_TRAIN_CANDIDATES_TSV="${VAFRANK_RAW_QC_CANDIDATES_TSV}"
  if [[ -f "${VAFRANK_DIR}/${SAMPLE_ID}_vafrank_raw_ranked_variants.tsv.gz" ]]; then
    VAFRANK_TRAIN_CANDIDATES_TSV="${VAFRANK_DIR}/${SAMPLE_ID}_vafrank_raw_ranked_variants.tsv.gz"
  fi
  if [[ "${RUN_VARQC}" -eq 1 ]]; then
    RNA_VARIANT_QC_BAM=""
    if [[ -n "${BAM4MUT}" && -f "${BAM4MUT}" ]]; then
      RNA_VARIANT_QC_BAM="${BAM4MUT}"
    elif [[ -f "${OUT_PREFIX}${SAMPLE_ID}.curated.bam" ]]; then
      RNA_VARIANT_QC_BAM="${OUT_PREFIX}${SAMPLE_ID}.curated.bam"
    elif [[ "${BAM_MAPPING_POLICY}" == "astro" && -n "${INPUT_BAM}" && -f "${INPUT_BAM}" ]]; then
      RNA_VARIANT_QC_BAM="${INPUT_BAM}"
    elif [[ "${ENABLE_RNA_VARIANT_QC}" -eq 1 && "${BAM_MAPPING_POLICY}" != "astro" ]]; then
      echo "[ERROR] RNA QC requires a mapping-filtered BAM; run dealbam or provide --bam4mut. Raw BAM fallback would bypass mapping_policy=${BAM_MAPPING_POLICY}." >&2
      exit 1
    fi

    echo "[INFO] Prepare fixed rank candidates; extend top${ADMISSION_FROM_TOP_N_PER_RANKING} only if initialization is short."
    RNA_VARIANT_QC_CMD=(
      python3 "${LIBEXEC_DIR}/prepare_encode_candidates.py"
      --top-n "${ADMISSION_FROM_TOP_N_PER_RANKING}"
      --mm-ranking "${MM_RANKING_MODE}"
      --out-tsv "${RNA_VARIANT_QC_CANDIDATES_TSV}"
      --qc-output "${RNA_VARIANT_QC_TSV}"
      --read-name-rewrite "${BAM_READNAME_REWRITE:-none}"
      --annotated-vcf "${VAR_MAT_VCF_GZ}"
      --samtools "${SAMTOOLS:-samtools}"
      --threads "${THREADS}"
      --max-depth "${RNA_VARIANT_QC_MAX_DEPTH}"
      --chunk-size "${RNA_VARIANT_QC_CHUNK_SIZE}"
      --subsample-frac "${RNA_VARIANT_QC_SUBSAMPLE_FRAC}"
      --subsample-seed "${RNA_VARIANT_QC_SUBSAMPLE_SEED}"
    )
    if [[ -f "${VARIANT_METRIC_TSV}" ]]; then
      RNA_VARIANT_QC_CMD+=(--variant-metric "${VARIANT_METRIC_TSV}")
    fi
    if [[ "${EXCLUDE_MITOEMBED}" -eq 0 && -f "${VAFRANK_TRAIN_CANDIDATES_TSV}" ]]; then
      RNA_VARIANT_QC_CMD+=(--vafrank-raw-candidates "${VAFRANK_TRAIN_CANDIDATES_TSV}")
    fi
    if [[ -n "${SOLID_GERMLINE_LIST}" ]]; then
      RNA_VARIANT_QC_CMD+=(--solid-germline-list "${SOLID_GERMLINE_LIST}")
    fi
    if [[ "${ENABLE_RNA_VARIANT_QC}" -eq 0 ]]; then
      RNA_VARIANT_QC_CMD+=(--skip-read-qc)
    elif [[ -n "${RNA_VARIANT_QC_BAM}" ]]; then
      if [[ "${RNA_VARIANT_QC_BAM}" != "${INPUT_BAM}" || "${BAM_MAPPING_POLICY}" != "astro" ]]; then
        RNA_VARIANT_QC_CMD+=(--include-secondary)
      fi
      ensure_bam_index "${RNA_VARIANT_QC_BAM}"
      RNA_VARIANT_QC_CMD+=(--bam "${RNA_VARIANT_QC_BAM}" --reference-fasta "${REF_FASTA}")
    else
      echo "[ERROR] Encode read-QC requires a BAM." >&2
      exit 1
    fi
    if [[ -n "${SAMPLE_DESC}" ]]; then
      RNA_VARIANT_QC_CMD+=(--sample-desc "${SAMPLE_DESC}")
    fi
    if [[ "${FFPE_FILTER_MODE}" != "none" ]]; then
      RNA_VARIANT_QC_CMD+=(--ffpe-filter "${FFPE_FILTER_MODE}")
    fi
    if [[ "${STRIP_EXCLUDE}" -eq 1 ]]; then
      RNA_VARIANT_QC_CMD+=(--strip-exclude)
      if [[ -n "${SPOT_META_TSV}" && -f "${SPOT_META_TSV}" ]]; then
        RNA_VARIANT_QC_CMD+=(--spot-meta-tsv "${SPOT_META_TSV}")
      fi
    fi
    "${RNA_VARIANT_QC_CMD[@]}"
    if [[ "${EXCLUDE_MITOEMBED}" -eq 0 ]]; then
      rm -f "${VAFRANK_TOP_VARIANTS_TSV}" "${MITOEMBED_EMBEDDING_TSV}"
    fi
  fi
  if [[ -f "${RNA_VARIANT_QC_CANDIDATES_TSV}.selection.json" ]]; then
    ENCODE_CANDIDATE_TOP_N="$(python3 -c 'import json,sys; selection=json.load(open(sys.argv[1])); requested=int(sys.argv[2]); print(max(requested, int(selection["effective_top_n"])) if selection.get("initial_top_n") == requested else requested)' "${RNA_VARIANT_QC_CANDIDATES_TSV}.selection.json" "${ADMISSION_FROM_TOP_N_PER_RANKING}")"
  fi

  if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && "${RUN_DRAWVAR}" -eq 1 && -f "${RNA_VARIANT_QC_TSV}" ]]; then
    mkdir -p "${TRAIN_SPATIALDIFF_DIR}"
    echo "[INFO] Draw encode spatialdiff top${TRAIN_SPATIALDIFF_TOP_N} panels under: ${TRAIN_SPATIALDIFF_DIR}"
    TRAIN_SPATIALDIFF_CMD=(
      python3 "${LIBEXEC_DIR}/build_spatialdiff_var6panel.py"
      --qc-candidates-tsv "${RNA_VARIANT_QC_TSV}"
      --normal-matrix "${VAR_MAT_GZ}"
      --out-dir "${TRAIN_SPATIALDIFF_DIR}"
      --mm-ranking "${MM_RANKING_MODE}"
      --draw-script "${REPO_ROOT}/viz/drawVAR6panel.py"
      --top-n "${TRAIN_SPATIALDIFF_TOP_N}"
      --source normal
    )
    if [[ -n "${SPOT_META_TSV}" ]]; then
      TRAIN_SPATIALDIFF_CMD+=(--spot-meta-tsv "${SPOT_META_TSV}")
    fi
    if [[ -n "${PATHO_IMG}" ]]; then
      TRAIN_SPATIALDIFF_CMD+=(--patho-img "${PATHO_IMG}")
    fi
    "${TRAIN_SPATIALDIFF_CMD[@]}"
  fi

  if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && "${RUN_DRAWVAR}" -eq 1 && -f "${RNA_VARIANT_QC_TSV}" && -n "${MM_CANDIDATE_MAT}" ]]; then
    mkdir -p "${TRAIN_MM_SPATIALDIFF_DIR}"
    echo "[INFO] Draw encode MM spatialdiff top${TRAIN_SPATIALDIFF_TOP_N} panels under: ${TRAIN_MM_SPATIALDIFF_DIR}"
    TRAIN_MM_SPATIALDIFF_CMD=(
      python3 "${LIBEXEC_DIR}/build_spatialdiff_var6panel.py"
      --qc-candidates-tsv "${RNA_VARIANT_QC_TSV}"
      --normal-matrix "${MM_CANDIDATE_MAT}"
      --out-dir "${TRAIN_MM_SPATIALDIFF_DIR}"
      --mm-ranking "${MM_RANKING_MODE}"
      --draw-script "${REPO_ROOT}/viz/drawVAR6panel.py"
      --top-n "${TRAIN_SPATIALDIFF_TOP_N}"
      --source mm
    )
    if [[ -n "${SPOT_META_TSV}" ]]; then
      TRAIN_MM_SPATIALDIFF_CMD+=(--spot-meta-tsv "${SPOT_META_TSV}")
    fi
    if [[ -n "${PATHO_IMG}" ]]; then
      TRAIN_MM_SPATIALDIFF_CMD+=(--patho-img "${PATHO_IMG}")
    fi
    "${TRAIN_MM_SPATIALDIFF_CMD[@]}"
  fi

  if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && "${RUN_DRAWVAR}" -eq 1 && "${EXCLUDE_MITOEMBED}" -eq 0 && -f "${RNA_VARIANT_QC_TSV}" ]]; then
    mkdir -p "${TRAIN_VAFRANK_DIR}"
    echo "[INFO] Draw encode vafdiff top${TRAIN_VAFRANK_TOP_N} panels under: ${TRAIN_VAFRANK_DIR}"
    TRAIN_VAFRANK_FIG_CMD=(
      python3 "${LIBEXEC_DIR}/build_spatialdiff_var6panel.py"
      --qc-candidates-tsv "${RNA_VARIANT_QC_TSV}"
      --normal-matrix "${VAR_MAT_GZ}"
      --out-dir "${TRAIN_VAFRANK_DIR}"
      --mm-ranking "${MM_RANKING_MODE}"
      --draw-script "${REPO_ROOT}/viz/drawVAR6panel.py"
      --top-n "${TRAIN_VAFRANK_TOP_N}"
      --label vafdiff
      --source normal
    )
    if [[ -n "${SPOT_META_TSV}" ]]; then
      TRAIN_VAFRANK_FIG_CMD+=(--spot-meta-tsv "${SPOT_META_TSV}")
    fi
    if [[ -n "${PATHO_IMG}" ]]; then
      TRAIN_VAFRANK_FIG_CMD+=(--patho-img "${PATHO_IMG}")
    fi
    "${TRAIN_VAFRANK_FIG_CMD[@]}"
  fi

  if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && "${RUN_DRAWVAR}" -eq 1 && "${EXCLUDE_MITOEMBED}" -eq 0 && -f "${RNA_VARIANT_QC_TSV}" && -n "${MM_CANDIDATE_MAT}" ]]; then
    mkdir -p "${TRAIN_MM_VAFRANK_DIR}"
    echo "[INFO] Draw encode MM vafdiff top${TRAIN_VAFRANK_TOP_N} panels under: ${TRAIN_MM_VAFRANK_DIR}"
    TRAIN_MM_VAFRANK_FIG_CMD=(
      python3 "${LIBEXEC_DIR}/build_spatialdiff_var6panel.py"
      --qc-candidates-tsv "${RNA_VARIANT_QC_TSV}"
      --normal-matrix "${MM_CANDIDATE_MAT}"
      --out-dir "${TRAIN_MM_VAFRANK_DIR}"
      --mm-ranking "${MM_RANKING_MODE}"
      --draw-script "${REPO_ROOT}/viz/drawVAR6panel.py"
      --top-n "${TRAIN_VAFRANK_TOP_N}"
      --label vafdiff
      --source mm
    )
    if [[ -n "${SPOT_META_TSV}" ]]; then
      TRAIN_MM_VAFRANK_FIG_CMD+=(--spot-meta-tsv "${SPOT_META_TSV}")
    fi
    if [[ -n "${PATHO_IMG}" ]]; then
      TRAIN_MM_VAFRANK_FIG_CMD+=(--patho-img "${PATHO_IMG}")
    fi
    "${TRAIN_MM_VAFRANK_FIG_CMD[@]}"
  fi

  if [[ "${RUN_ENCODE_MAIN}" -eq 1 && "${USE_EXPRESSION_INPUT}" -eq 0 && "${HAS_SPATIAL_COORDS}" -eq 0 ]]; then
    echo "[ERROR] Single-cell encode requires expression input via --exp-mat, --exp-folder, or an input adapter." >&2
    echo "[ERROR] To include mutation features with expression, select --encoder4encode multiview_mut." >&2
    exit 1
  fi

  if [[ "${RUN_ENCODE_MAIN}" -eq 1 ]]; then
    echo "[INFO] Run encode outputs under: ${TRAIN_ITER_DIR}"
    TRAIN_ITER_CMD=(
      python3 "${LIBEXEC_DIR}/run_train_phyloembed_iterations.py"
      --matrix "${VAR_MAT_GZ}"
      --iteration-dir "${TRAIN_ITER_DIR}"
      --sample-id "${SAMPLE_ID}"
      --final-embedding "${EMBEDDING_TSV}"
      --final-matrix "${TRAIN_SOMATIC_MAT_GZ}"
      --final-list "${TRAIN_SOMATIC_LIST}"
      --candidate-somatic-matrix "${TRAIN_CANDIDATE_MAT_GZ}"
      --candidate-list "${TRAIN_CANDIDATE_LIST}"
      --weight-tsv "${TRAIN_WEIGHT_TSV}"
      --candidate-top-n "${ENCODE_CANDIDATE_TOP_N}"
      --admission-top-n "${ADMISSION_FROM_TOP_N_PER_RANKING}"
      --annotated-vcf "${VAR_MAT_VCF_GZ}"
      --encoder4encode "${ENCODER4ENCODE}"
      --ed-normalization4encode "${ED_NORMALIZATION}"
      --max-iterations "${TRAIN_MAX_ITER}"
      --embedding-lr "${TRAIN_EMBEDDING_LR}"
      --embedding-max-grad-norm "${TRAIN_EMBEDDING_MAX_GRAD_NORM}"
      --knn-k "${GRAPH_KNN_K}"
      --threads "${TRAIN_EMBEDDING_THREADS:-${THREADS}}"
      --seed "${SPVAR_SEED}"
    )
    if [[ -n "${TRAIN_EMBEDDING_MAX_EPOCHS}" ]]; then
      TRAIN_ITER_CMD+=(--embedding-max-epochs "${TRAIN_EMBEDDING_MAX_EPOCHS}")
    fi
    if [[ ( "${USE_EXPRESSION_INPUT}" -eq 1 || "${HAS_SPATIAL_COORDS}" -eq 1 ) && -f "${VARIANT_METRIC_TSV}" ]]; then
      TRAIN_ITER_CMD+=(--variant-metric "${VARIANT_METRIC_TSV}")
    fi
    if [[ "${USE_EXPRESSION_INPUT}" -eq 1 && -n "${EXP_MAT}" ]]; then
      TRAIN_ITER_CMD+=(--exp-mat "${EXP_MAT}")
    fi
    if [[ -n "${TRAIN_MM_MAT}" ]]; then
      TRAIN_ITER_CMD+=(--mm-matrix "${TRAIN_MM_MAT}")
    fi
    if [[ "${MULTIMAPPING_TRACING}" -eq 1 ]]; then
      TRAIN_ITER_CMD+=(--multi_mapping4lineage)
    fi
    if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && -n "${SPOT_META_TSV}" ]]; then
      TRAIN_ITER_CMD+=(--spot-meta-tsv "${SPOT_META_TSV}")
    fi
    if [[ "${HAS_SPATIAL_COORDS}" -eq 1 && -n "${PATHO_IMG}" ]]; then
      TRAIN_ITER_CMD+=(--patho-img "${PATHO_IMG}")
    fi
    if [[ -f "${RNA_VARIANT_QC_TSV}" ]]; then
      TRAIN_ITER_CMD+=(--variant-quality-tsv "${RNA_VARIANT_QC_TSV}")
    fi
    if [[ "${ENABLE_RNA_VARIANT_QC}" -eq 1 ]]; then
      TRAIN_ITER_CMD+=(--require-qc)
    fi
    if [[ "${EXCLUDE_MITOEMBED}" -eq 0 && -f "${VAFRANK_TRAIN_CANDIDATES_TSV}" ]]; then
      TRAIN_ITER_CMD+=(--vafrank-top-variants "${VAFRANK_TRAIN_CANDIDATES_TSV}")
    fi
    if [[ -n "${SOLID_GERMLINE_LIST}" ]]; then
      TRAIN_ITER_CMD+=(--solid-germline-list "${SOLID_GERMLINE_LIST}")
    fi
    if [[ -n "${SOLID_SOMATIC_LIST}" ]]; then
      TRAIN_ITER_CMD+=(--solid-somatic-list "${SOLID_SOMATIC_LIST}")
    fi
    "${TRAIN_ITER_CMD[@]}"
    save_state "encode"
    rm -f "${STATE_FILE}.encode_in_progress"
  fi
fi

# Stage: build
if run_stage_gate "build"; then
  ensure_varmat_ready
  printf '%s\n' "build" > "${STATE_FILE}.build_in_progress"
  save_state "encode"
  RUN_BUILD_TREE=0
  substage_is_selected "build" "tree" && RUN_BUILD_TREE=1

  if [[ "${RUN_BUILD_TREE}" -eq 1 ]]; then
    if ! is_stage_complete "encode"; then
      echo "[ERROR] build requires encode outputs prepared for top${ADMISSION_FROM_TOP_N_PER_RANKING} candidates per ranking; rerun from --from-stage encode." >&2
      exit 1
    fi
    if [[ -n "${SOLID_GERMLINE_LIST}" && ! -f "${SOLID_GERMLINE_LIST}" ]]; then
      echo "[ERROR] --solid_germline_list does not exist: ${SOLID_GERMLINE_LIST}" >&2
      exit 1
    fi
    if [[ -n "${SOLID_SOMATIC_LIST}" && ! -f "${SOLID_SOMATIC_LIST}" ]]; then
      echo "[ERROR] --solid_somatic_list does not exist: ${SOLID_SOMATIC_LIST}" >&2
      exit 1
    fi
    mkdir -p "${PREDICT_EM_DIR}"
    echo "[INFO] Run build/tree final tree EM outputs under: ${PREDICT_EM_DIR}"
    PREDICT_EM_CMD=(
      python3 "${LIBEXEC_DIR}/run_predict_tree_em.py"
      --embedding-tsv "${EMBEDDING_TSV}"
      --encode-dir "${TRAIN_ITER_DIR}"
      --out-dir "${PREDICT_EM_DIR}"
      --sample-id "${SAMPLE_ID}"
      --tree-method "${PREDICT_TREE_METHOD}"
      --tree-linkage-method "${PREDICT_TREE_LINKAGE_METHOD}"
      --tree-spatial-distance-mode "${PREDICT_TREE_SPATIAL_DISTANCE_MODE}"
      --tree-embedding-neighbor-k "${PREDICT_TREE_EMBEDDING_NEIGHBOR_K}"
      --tree-embedding-diffusion-strength "${PREDICT_TREE_EMBEDDING_DIFFUSION_STRENGTH}"
      --tree-embedding-diffusion-steps "${PREDICT_TREE_EMBEDDING_DIFFUSION_STEPS}"
      --tree-embedding-diffusion-sigma-multiplier "${PREDICT_TREE_EMBEDDING_DIFFUSION_SIGMA_MULTIPLIER}"
      --tree-variant-locus-window-bp "${PREDICT_TREE_VARIANT_LOCUS_WINDOW_BP}"
      --tree-variant-locus-normalization-power "${PREDICT_TREE_VARIANT_LOCUS_NORMALIZATION_POWER}"
      --tree-variant-locus-min-size "${PREDICT_TREE_VARIANT_LOCUS_MIN_SIZE}"
      --tree-admission-max-rounds "${PREDICT_TREE_ADMISSION_MAX_ROUNDS}"
      --tree-admission-min-branch-frac "${PREDICT_TREE_ADMISSION_MIN_BRANCH_FRAC}"
      --tree-admission-margin-reference "${PREDICT_TREE_ADMISSION_MARGIN_REFERENCE}"
      --tree-admission-max-p-out "${PREDICT_TREE_ADMISSION_MAX_P_OUT}"
      --tree-admission-policy "${PREDICT_TREE_ADMISSION_POLICY}"
      --tree-admission-max-admitted "${PREDICT_TREE_ADMISSION_MAX_ADMITTED}"
      --genome-detection-alt-prob "${PREDICT_GENOME_DETECTION_ALT_PROB}"
      --min-branch-spots "${PREDICT_MIN_BRANCH_SPOTS}"
      --jobs "${THREADS}"
    )
    if [[ -f "${TRAIN_WEIGHT_TSV}" ]]; then
      PREDICT_EM_CMD+=(--somatic-weight-tsv "${TRAIN_WEIGHT_TSV}")
    fi
    if [[ -n "${SOLID_GERMLINE_LIST}" ]]; then
      PREDICT_EM_CMD+=(--solid-germline-list "${SOLID_GERMLINE_LIST}")
    fi
    if [[ -n "${SOLID_SOMATIC_LIST}" ]]; then
      PREDICT_EM_CMD+=(--solid-somatic-list "${SOLID_SOMATIC_LIST}")
      if [[ -n "${VAR_MAT_GZ}" && -f "${VAR_MAT_GZ}" ]]; then
        PREDICT_EM_CMD+=(--raw-variation-matrix "${VAR_MAT_GZ}")
      fi
    fi
    "${PREDICT_EM_CMD[@]}"
    if [[ "${HAS_SPATIAL_COORDS}" -eq 0 ]]; then
      echo "[INFO] Skip predict notebook: spot metadata has no spatial coordinates."
    elif [[ -n "${SPOT_META_TSV}" && -f "${SPOT_META_TSV}" ]] && meta_has_spatial_coords "${SPOT_META_TSV}"; then
      echo "[INFO] Build predict notebook: ${PREDICT_EM_NOTEBOOK}"
      PREDICT_NOTEBOOK_CMD=(
        python3 "${LIBEXEC_DIR}/build_notebook.py" predict
        --output-dir "${PREDICT_EM_DIR}"
        --sample-id "${SAMPLE_ID}"
        --predict-tree "${PREDICT_EM_TREE_NWK}"
        --spot-meta-tsv "${SPOT_META_TSV}"
      )
      if [[ -n "${PATHO_IMG}" && -f "${PATHO_IMG}" ]]; then
        PREDICT_NOTEBOOK_CMD+=(--patho-img "${PATHO_IMG}")
      fi
      if ! "${PREDICT_NOTEBOOK_CMD[@]}"; then
        echo "[WARN] Predict notebook generation/execution failed; continuing. See ${PREDICT_EM_DIR}/${SAMPLE_ID}_predict_result.execute.log if present." >&2
      fi
    elif [[ -n "${SPOT_META_TSV}" && -f "${SPOT_META_TSV}" ]]; then
      echo "[INFO] Skip predict notebook: spot_meta.tsv has no spatial coordinate columns."
    else
      echo "[WARN] Skip predict notebook: missing --spot-meta-tsv." >&2
    fi
  fi

  save_state "build"
  rm -f "${STATE_FILE}.build_in_progress"
fi

# Stage: call
if run_stage_gate "call"; then
  ensure_varmat_ready
  printf '%s\n' "call" > "${STATE_FILE}.call_in_progress"
  save_state "build"
  if [[ "${NO_TUMOR_MODE}" -eq 1 ]]; then
    echo "[WARN] Skip call: no-tumor mode is enabled." >&2
  else
    BIOLOGICAL_CALL_LABEL_META="${LABEL_META_TSV:-${SPOT_META_TSV}}"
    if [[ -z "${BIOLOGICAL_CALL_LABEL_META}" || ! -f "${BIOLOGICAL_CALL_LABEL_META}" ]]; then
      echo "[ERROR] call requires label metadata with spot and tumor columns. Missing: ${BIOLOGICAL_CALL_LABEL_META}" >&2
      exit 1
    fi
    if [[ -z "${VARIANT_METRIC_TSV}" || ! -f "${VARIANT_METRIC_TSV}" ]]; then
      echo "[ERROR] call requires variant metric: ${VARIANT_METRIC_TSV}" >&2
      exit 1
    fi
    if [[ -z "${VAR_MAT_GZ}" || ! -f "${VAR_MAT_GZ}" ]]; then
      echo "[ERROR] call requires RNA variant matrix: ${VAR_MAT_GZ}" >&2
      exit 1
    fi
    if [[ ! -f "${PREDICT_EM_TREE_NWK}" ]]; then
      echo "[ERROR] call requires predict tree: ${PREDICT_EM_TREE_NWK}" >&2
      exit 1
    fi
    if [[ ! -f "${PREDICT_EM_WEIGHT_TSV}" ]]; then
      echo "[ERROR] call requires final build admission weights: ${PREDICT_EM_WEIGHT_TSV}" >&2
      exit 1
    fi
    if [[ -z "${BAM4MUT}" || ! -f "${BAM4MUT}" ]]; then
      echo "[ERROR] call requires curated BAM: ${BAM4MUT}" >&2
      exit 1
    fi

    BIOLOGICAL_CALL_S_QC=()
    if sample_desc_has "dbit" || [[ "${STRIP_EXCLUDE}" -eq 1 ]]; then
      BIOLOGICAL_CALL_S_QC+=(DBiT)
    fi
    if sample_desc_has "ffpe" || [[ "${FFPE_FILTER_MODE}" != "none" ]]; then
      BIOLOGICAL_CALL_S_QC+=(FFPE)
    fi
    BIOLOGICAL_CALL_S_QC_ARG=""
    if [[ "${#BIOLOGICAL_CALL_S_QC[@]}" -gt 0 ]]; then
      BIOLOGICAL_CALL_S_QC_ARG="$(IFS=,; echo "${BIOLOGICAL_CALL_S_QC[*]}")"
    fi

    echo "[INFO] Run call biological somatic calls: ${BIOLOGICAL_SOMATIC_CALL_TXT}"
    BIOLOGICAL_CALL_CMD=(
      python3 "${LIBEXEC_DIR}/biological_somatic_call.py"
      "${BIOLOGICAL_CALL_LABEL_META}"
      "${VARIANT_METRIC_TSV}"
      "${VAR_MAT_GZ}"
      "${PREDICT_EM_TREE_NWK}"
      "${BAM4MUT}"
      "${BIOLOGICAL_SOMATIC_CALL_TXT}"
      --build-variant-weights "${PREDICT_EM_WEIGHT_TSV}"
      --min-energy-z "${CALL_MIN_ENERGY_Z}"
      --min-delta-vaf "${CALL_MIN_DELTA_VAF}"
      --threads "${THREADS}"
      --samtools "${SAMTOOLS:-samtools}"
      --qc-max-depth "${RNA_VARIANT_QC_MAX_DEPTH}"
      --qc-chunk-size "${RNA_VARIANT_QC_CHUNK_SIZE}"
      --qc-subsample-frac "${RNA_VARIANT_QC_SUBSAMPLE_FRAC}"
      --qc-subsample-seed "${RNA_VARIANT_QC_SUBSAMPLE_SEED}"
      --qc-read-name-rewrite "${BAM_READNAME_REWRITE:-none}"
      --reference-fasta "${REF_FASTA}"
    )
    if [[ -f "${RNA_VARIANT_QC_TSV}" ]]; then
      BIOLOGICAL_CALL_CMD+=(--variant-quality-tsv "${RNA_VARIANT_QC_TSV}")
    fi
    if [[ "${TREE_TUMOR_EXPANSION}" -eq 0 ]]; then
      BIOLOGICAL_CALL_CMD+=(--no-tree-tumor-expansion)
    fi
    if [[ -n "${SPOT_META_TSV}" && -f "${SPOT_META_TSV}" ]]; then
      BIOLOGICAL_CALL_CMD+=(--dbit-spot-meta-tsv "${SPOT_META_TSV}")
    fi
    if [[ "${FFPE_FILTER_MODE}" != "none" ]]; then
      BIOLOGICAL_CALL_CMD+=(--ffpe-filter "${FFPE_FILTER_MODE}")
    fi
    if [[ -n "${BIOLOGICAL_CALL_S_QC_ARG}" ]]; then
      BIOLOGICAL_CALL_CMD+=(--s_qc "${BIOLOGICAL_CALL_S_QC_ARG}")
    fi
    "${BIOLOGICAL_CALL_CMD[@]}"
  fi
  save_state "call"
  rm -f "${STATE_FILE}.call_in_progress"
fi
