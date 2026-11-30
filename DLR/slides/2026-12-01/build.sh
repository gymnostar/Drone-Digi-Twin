#!/bin/sh
# Weekly report 1 Dec 2026: numbers + figures from the result JSONs -> slides.pdf
#   sh DLR/slides/2026-12-01/build.sh
cd "$(dirname "$0")" || exit 1
REPO=$(cd ../../.. && pwd)
PATH="/Library/TeX/texbin:$PATH"; export PATH
"$REPO/.venv/bin/python" make_assets.py || exit 1
latexmk -pdf -interaction=nonstopmode -halt-on-error -silent slides.tex > build.log 2>&1 \
  && { latexmk -c slides.tex >/dev/null 2>&1; rm -f slides.nav slides.snm slides.vrb build.log; echo "$(pwd)/slides.pdf"; } \
  || { echo "LaTeX FAILED, see build.log"; tail -25 build.log; exit 1; }
