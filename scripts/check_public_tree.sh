#!/bin/sh
# Check the distributed files for local paths.
set -eu
cd "$(dirname "$0")/.."
PATTERN='/Users/|/home/[[:alnum:]_.-]+/|SynologyDrive|CloudStorage'
STATUS=0
if command -v rg >/dev/null 2>&1; then
    rg -n "$PATTERN" src tests docs results manifests figures \
      README.md NOTICE.md LICENSE pyproject.toml tailkeep.example.toml || STATUS=$?
else
    # -I skips binary files.
    grep -rInE "$PATTERN" src tests docs results manifests figures \
      README.md NOTICE.md LICENSE pyproject.toml tailkeep.example.toml || STATUS=$?
fi
case "$STATUS" in
    0) echo "Local paths found" >&2; exit 1 ;;
    1) echo "No local paths found." ;;
    *) echo "Scan failed (status $STATUS)" >&2; exit "$STATUS" ;;
esac
