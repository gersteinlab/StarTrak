# Source resolution for the candidate-only, final NM QC step.
# Sourced by pipeline_core.sh after all input adapters have run.

classify_nm_input() {
  python3 - "${LIBEXEC_DIR}" "$1" "${NM_INPUT_SOURCE}" "${SAMTOOLS:-samtools}" <<'PY'
import sys
from pathlib import Path
import subprocess
sys.path.insert(0, sys.argv[1])
from nm_provenance import read_nm_provenance
bam, choice, samtools = sys.argv[2:]
if choice not in {"auto", "original", "fragment"}:
    raise SystemExit("[ERROR] --nm-input-source must be auto, original, or fragment")
known = read_nm_provenance(bam, samtools)
if known:
    print(known["source"])
elif choice != "auto":
    print(choice)
else:
    header = subprocess.check_output([samtools, "view", "-H", bam], text=True)
    legacy_split = any(x in header.lower() for x in ("splitncigar", "split_ncigar", ".split."))
    legacy_curated = ".curated." in Path(bam).name.lower()
    print("fragment" if legacy_split or legacy_curated else "original")
PY
}

# A preserved score does not make a curated alignment an original read.
resolve_nm_original_bam() {
  local input="${1:-}"
  [[ -n "${input}" && -f "${input}" ]] || return 0
  local source
  source="$(classify_nm_input "${input}")"
  python3 - "${LIBEXEC_DIR}" "${input}" "${source}" "${SAMTOOLS:-samtools}" <<'PYCODE'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from nm_provenance import read_nm_provenance
bam, source, samtools = sys.argv[2:]
meta = read_nm_provenance(bam, samtools)
if meta:
    saved = meta.get("original_bam") if meta["source"] == "original" else None
    if saved and saved.get("path"):
        print(saved["path"])
elif source == "original":
    print(Path(bam).resolve())
PYCODE
}
