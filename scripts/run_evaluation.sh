#!/usr/bin/env bash
set -euo pipefail
python -m fitshot.evaluation.main_results.evaluate "$@"
