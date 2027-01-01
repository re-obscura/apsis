#!/usr/bin/env bash
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SRC/.." && pwd)"
export PATH="$ROOT/tools/blood:$HOME/.local/bin:$PATH"
export BLOOD_CC="$ROOT/tools/bin/wgpu-clang"
DST="$ROOT/tools/blood-src/apps/apsis-forge"
mkdir -p "$DST"
rsync -a --delete --exclude build.sh --exclude '*.log' --exclude '*.png' "$SRC/" "$DST/"
cd "$ROOT/tools/blood-src"
exec "$ROOT/tools/blood/blood" "$@"
