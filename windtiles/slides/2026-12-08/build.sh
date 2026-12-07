#!/bin/sh
# Weekly sync 8 Dec 2026 (wind): numbers + figures from windtiles results -> slides.pdf
#   sh windtiles/slides/2026-12-08/build.sh
cd "$(dirname "$0")" || exit 1
WT=$(cd ../.. && pwd)
PATH="/Library/TeX/texbin:$PATH"; export PATH
"$WT/.venv/bin/python" make_assets.py > /dev/null || exit 1
latexmk -pdf -interaction=nonstopmode -halt-on-error -silent slides.tex > build.log 2>&1 \
  && { latexmk -c slides.tex >/dev/null 2>&1; rm -f slides.nav slides.snm slides.vrb build.log; echo "$(pwd)/slides.pdf"; } \
  || { echo "LaTeX FAILED, see build.log"; tail -25 build.log; exit 1; }
