#!/bin/sh
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
BUILD="$HERE/build"
OUT="$ROOT/output/pdf"
mkdir -p "$BUILD" "$OUT"
cd "$HERE"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$BUILD" report.tex
cp "$BUILD/report.pdf" "$OUT/wind-along-path-regression.pdf"
echo "$OUT/wind-along-path-regression.pdf"
