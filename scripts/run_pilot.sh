#!/usr/bin/env bash
# Run from a checkout with the local, gate, math, evalplus and excel extras installed.
set -euo pipefail
umask 077

usage() {
    cat <<'HELP'
Usage: bash scripts/run_pilot.sh [--samples N] [--output-dir DIR] [--dry-run | --prepare-only]
       bash scripts/run_pilot.sh --resume PILOT_DIR
       bash scripts/run_pilot.sh --verify PILOT_DIR

Runs 12 benchmarks with Original, Full-heterogeneous, then each of six
Homogeneous models. Default: 1 task per condition, 96 submissions total.
--dry-run prints the plan without writing files or contacting any service.
--prepare-only verifies releases and freezes task IDs before live probes.
--resume continues the same pilot. --verify audits saved results offline.

Set local worker URLs in .env or LAS_WORKERS. GATE_CHECKPOINT_PATH overrides
artifacts/gate/best_model_state.pt. GATE_MODEL_NAME can be a local model folder.
PYTHON selects the interpreter. Results default to results/pilot_<UTC timestamp>.
HELP
}

mode=run
parent=results
samples=
root=
while (( $# )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --samples) samples=${2:?expected a positive sample count}; shift 2 ;;
        --output-dir) parent=${2:?expected an output directory}; shift 2 ;;
        --verify|--resume|--dry-run|--prepare-only)
            [[ $mode == run ]] || { usage >&2; exit 2; }
            mode=${1#--}
            shift
            if [[ $mode == verify || $mode == resume ]]; then
                root=${1:?expected the existing timestamped pilot directory}
                shift
            fi ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ -n $root ]]; then
    [[ -f $root/manifest.json && -z $samples && $parent == results ]] || { usage >&2; exit 2; }
else
    samples=${samples:-1}
    [[ $samples =~ ^([1-9]|[1-5][0-9]|6[0-5])$ ]] || {
        echo 'Choose 1 to 65 tasks. The smallest benchmarks contain 65 tasks.' >&2
        exit 2
    }
    if [[ $mode != dry-run ]]; then
        mkdir -p -- "$parent"
        root="$parent/pilot_$(date -u +%Y%m%dT%H%M%SZ)"
        mkdir -- "$root"  # Never reuse the output of another invocation.
    fi
fi

# Resolve caller-relative paths before entering the checkout.
if [[ -n $root ]]; then
    root=$(cd -- "$root" && pwd -P)
    printf 'Pilot directory: %s\n' "$root"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
pilot=("${PYTHON:-python}" -B -u -m las_mbpp.cli.pilot "$mode" "$root" "$samples")
if [[ $mode == dry-run || $mode == verify ]]; then
    exec "${pilot[@]}"
fi
"${pilot[@]}" 2>&1 | tee -a "$root/pilot.log"
