#!/usr/bin/env bash
# Downloads the PEP sources (python/peps) at a pinned commit, so results are reproducible.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=11c90dd248b4d144a8ded297c40d14685087730f
if [ ! -d data/peps/.git ]; then
  git clone --filter=blob:none --no-checkout https://github.com/python/peps data/peps
fi
git -C data/peps fetch --depth 1 origin "$COMMIT"
git -C data/peps checkout -q "$COMMIT"
echo "PEPs ready in data/peps/peps ($(ls data/peps/peps/pep-*.rst | wc -l) files)"
