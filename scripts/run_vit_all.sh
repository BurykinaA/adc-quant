#!/usr/bin/env bash
# The vision table for all four backbones
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for MODEL in \
    vit_small_patch16_224 \
    vit_base_patch16_224 \
    deit_small_patch16_224 \
    deit_base_patch16_224
do
    echo "=========== $MODEL ==========="
    MODEL="$MODEL" bash "$HERE/run_vit.sh"
done
