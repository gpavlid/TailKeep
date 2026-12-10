#!/bin/sh
# Runs offline unless --download is given.
set -eu
ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CONFIG=""
DOWNLOAD=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --config)
            if [ "$#" -lt 2 ]; then echo "--config requires a file" >&2; exit 2; fi
            CONFIG=$2
            shift 2 ;;
        --download) DOWNLOAD=1; shift ;;
        *) echo "Usage: $0 --config FILE [--download]" >&2; exit 2 ;;
    esac
done
if [ -z "$CONFIG" ]; then echo "Provide your local --config file" >&2; exit 2; fi
if [ "$DOWNLOAD" -eq 1 ]; then
    exec tailkeep --config "$CONFIG" reproduce --ids "$ROOT_DIR/manifests/experiment6/cohort.json" --download
fi
exec tailkeep --config "$CONFIG" reproduce --ids "$ROOT_DIR/manifests/experiment6/cohort.json"
