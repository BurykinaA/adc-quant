#!/usr/bin/env bash
# CPU-only unit tests, no downloads
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
python -m pytest tests -q
