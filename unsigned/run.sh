#!/usr/bin/env bash
# Unsigned shift-subtract readout. Default: the four headline configurations;
# --configs selects others, see configs.py. Results go to outputs/results.json.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "$*" == *"--configs"* ]]; then
    python pipeline.py "$@"
else
    python pipeline.py --configs best_ptq best_ptq_k best_lora best_lora_k "$@"
fi
