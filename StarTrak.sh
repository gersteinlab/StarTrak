#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CORE_SCRIPT="${SCRIPT_DIR}/libexec/pipeline_core.sh"

if [[ ! -f "${CORE_SCRIPT}" ]]; then
  echo "[ERROR] Missing core script: ${CORE_SCRIPT}" >&2
  exit 1
fi

exec bash "${CORE_SCRIPT}" "$@"
