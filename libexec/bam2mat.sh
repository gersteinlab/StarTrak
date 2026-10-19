#default values
set -e -o pipefail

threads=16
ALTcntlow=2
WTcntlow=2
DPcntlow=5
filteroutBYvcf=0
awkforpixel='NA'
ignore_overlap_removal=1
selected_chromosomes=''

#parse input arguments
while getopts ":i:r:o:V:v:t:p:b:C:A:W:D:Fa:X:" opt; do
  case $opt in
    i) bamin="$OPTARG" ;;
    r) refseqin="$OPTARG" ;;
    o) outputmat="$OPTARG" ;;
    t) threads="$OPTARG" ;;
    p) pixelloc="$OPTARG" ;;
    b) bedselect="$OPTARG" ;;
    C) selected_chromosomes="$OPTARG" ;;
    A) ALTcntlow="$OPTARG" ;;
    W) WTcntlow="$OPTARG" ;;
    D) DPcntlow="$OPTARG" ;;
    F) filteroutBYvcf=1 ;;
    a) awkforpixel="$OPTARG";;
    X) ignore_overlap_removal="$OPTARG" ;;
    *) echo "Unknown option -$OPTARG" ;;
  esac
done

case "${ignore_overlap_removal}" in
  0|1) ;;
  *)
    echo "[ERROR] -X must be 0 or 1 (got: ${ignore_overlap_removal})" >&2
    exit 1
    ;;
esac

scriptfold="$(dirname "${BASH_SOURCE[0]}")"
samtools_bin="${SAMTOOLS:-samtools}"
export samtools_bin
bam2mat_workdir="$(mktemp -d -- "${outputmat}.tmp.XXXXXX")"
working_matrix="${bam2mat_workdir}/matrix"
chromosome_list="${bam2mat_workdir}/chromosomes"
cleanup_bam2mat() {
    rm -f -- "${working_matrix}" "${working_matrix}.filtered" \
        "${chromosome_list}" "${chromosome_list}.ordered"
    rmdir -- "${bam2mat_workdir}"
}
trap cleanup_bam2mat EXIT
python3 "${scriptfold}/pileup2mat.py" -p "$pixelloc" -L > "${working_matrix}"

if [[ $awkforpixel == 'NA' ]]; then
    awkforpixel=${scriptfold}/RNA.awk
fi
if [[ $awkforpixel == 'RNA' ]]; then
    awkforpixel=${scriptfold}/RNA.awk
fi
if [[ $awkforpixel == 'ATAC' ]]; then
    awkforpixel=${scriptfold}/ATAC.awk
fi
if [[ $awkforpixel == 'cellranger' ]]; then
    perl ${scriptfold}/addCB2readName.pl -i $bamin -o ${outputmat}.adjusted.bam
    awkforpixel=${scriptfold}/cellranger.awk
fi

if [[ $awkforpixel == '10x' ]]; then
    awkforpixel=${scriptfold}/cellranger.awk
fi

if (( filteroutBYvcf )); then
    echo "-b should input vcf file!"
    echo "-b should input vcf file!!"
    echo "-b should input vcf file!!!"
    awk 'BEGIN{OFS="\t"}{print $1, $2, $4, $5}' $bedselect > ${outputmat}.select.bed
    awk 'BEGIN{OFS=":"}{print $1, $2, $4, $5}' $bedselect | sed $'s/$/\\t/' > ${outputmat}.selectvar.txt
    bedselect=${outputmat}.select.bed
fi

deal1chr(){
  set -o pipefail
  local chr=$1
  local bamin=$2
  local refseqin=$3
  local pixelloc=$4
  local ALTcntlow=$5
  local WTcntlow=$6
  local DPcntlow=$7
  local scriptfold=$8
  local awkforpixel=$9
  local bedselect=${10}
  local ignore_overlap_removal=${11}
  if [[ "$bedselect" == "__NO_BEDSELECT__" ]]; then
    bedselect=''
  fi
  if [[ -n "$bedselect" ]]; then
    bedselect=" -l $bedselect "
  fi
  local mpileup_overlap_opt=''
  local mpileup_min_bq=1
  if [[ "${ignore_overlap_removal}" == "1" ]]; then
    mpileup_overlap_opt=' -x '
    mpileup_min_bq=0
  fi

  # Overlap removal sets one mate's BQ to zero; -Q 0 would count it again.
  # -X 1 retains the original single-end behavior, including genuine BQ 0 bases.
  "${samtools_bin}" mpileup -r "$chr" $bedselect -A -B -d 0 -Q "${mpileup_min_bq}" --ff 0 ${mpileup_overlap_opt} -f "$refseqin" --no-output-ends --output-QNAME "$bamin" | \
  awk -v ALTcntlow="$ALTcntlow" -v WTcntlow="$WTcntlow" -v DPcntlow="$DPcntlow" -v OFS='\t' -f "$awkforpixel" | python3 "${scriptfold}/pileup2mat.py" -p "$pixelloc" -c "$ALTcntlow" --min-depth "$DPcntlow" || return $?
  echo "[INFO] bam2mat finished chromosome: ${chr}" >&2
}
export -f deal1chr
if [[ -n "$selected_chromosomes" ]]; then
    printf '%s\n' "$selected_chromosomes" | tr ',' '\n' | awk 'NF>=1 && !seen[$1]++{print $1}' > "${chromosome_list}"
elif [[ -n "$bedselect" && -f "$bedselect" ]]; then
    awk 'NF>=1{print $1}' "$bedselect" | awk '!seen[$0]++' > "${chromosome_list}"
else
    "${samtools_bin}" view -H "$bamin" | grep '@SQ' | cut -f2 | sed 's/SN://' > "${chromosome_list}"
fi
mapfile -t chromosomes < "${chromosome_list}"
if [[ "${#chromosomes[@]}" -eq 0 ]]; then
    if [[ -z "$selected_chromosomes" && -n "$bedselect" && -f "$bedselect" ]]; then
        echo "[INFO] Empty variant selection; writing a header-only matrix." >&2
        mv -f -- "${working_matrix}" "${outputmat}"
        exit 0
    fi
    echo "[ERROR] No chromosomes selected for bam2mat." >&2
    exit 1
fi
printf '%s\n' "${chromosomes[@]}" | awk 'BEGIN{IGNORECASE=1} /^(mt|m|chrm|chrmt)$/ {mt[++n]=$0; next} {other[++m]=$0} END{for(i=1;i<=n;i++) print mt[i]; for(i=1;i<=m;i++) print other[i]}' > "${chromosome_list}.ordered"
mapfile -t chromosomes < "${chromosome_list}.ordered"

parallel_bedselect="$bedselect"
if [[ -z "$parallel_bedselect" ]]; then
    parallel_bedselect="__NO_BEDSELECT__"
fi
parallel --halt soon,fail=1 --line-buffer -j "$threads" deal1chr {} "$bamin" "$refseqin" "$pixelloc" "$ALTcntlow" "$WTcntlow" "$DPcntlow" "$scriptfold" "$awkforpixel" "$parallel_bedselect" "$ignore_overlap_removal" ::: "${chromosomes[@]}" >> "${working_matrix}"

if (( filteroutBYvcf )); then
    head -n 1 "${working_matrix}" > "${working_matrix}.filtered"
    grep_status=0
    grep -F -f "${outputmat}.selectvar.txt" "${working_matrix}" >> "${working_matrix}.filtered" || grep_status=$?
    if [[ "${grep_status}" -gt 1 ]]; then
        exit "${grep_status}"
    fi
    mv -- "${working_matrix}.filtered" "${working_matrix}"
fi
mv -f -- "${working_matrix}" "${outputmat}"
