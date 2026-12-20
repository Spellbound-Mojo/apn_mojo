#!/usr/bin/env bash
# Shared trial selection for the consumer checks and paired benchmark.
set -euo pipefail
cd "$(dirname "$0")/../.."
tools=experiments/unified_math
case "${1:-}" in
    --sparse) python3 "$tools/stage.py" --sparse ;;
    --decoupled|"") python3 "$tools/stage.py" ;;
    *) echo "usage: $0 [--decoupled|--sparse]" >&2; exit 2 ;;
esac
if [[ -n "${1:-}" ]]; then
    python3 "$tools/decouple.py"
fi
