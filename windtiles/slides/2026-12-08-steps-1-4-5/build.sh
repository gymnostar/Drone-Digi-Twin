#!/bin/sh
# Steps 1, 4, 5 (Henry), in the style of Fausto's "Wind on the radio tiles" deck.
#   sh windtiles/slides/2026-12-08-steps-1-4-5/build.sh  -> slides.pdf (to show) + notes.pdf (what to say)
# Numbers: ../2026-12-08/numbers.tex. Tile crops: make_assets.py. Font: Excalifont (OFL-1.1, from Excalidraw).
cd "$(dirname "$0")" || exit 1
PATH="/Library/TeX/texbin:$PATH"; export PATH
[ -f tile_grid.png ] || ../../.venv/bin/python make_assets.py > /dev/null || exit 1
for job in slides notes; do
  if [ $job = notes ]; then src='\def\withnotes{}\input{slides}'; else src='\input{slides}'; fi
  xelatex -interaction=nonstopmode -halt-on-error -jobname=$job "$src" > $job.build.log 2>&1 \
    && xelatex -interaction=nonstopmode -halt-on-error -jobname=$job "$src" > $job.build.log 2>&1 \
    || { echo "LaTeX FAILED ($job), see $job.build.log"; grep -A5 '^!' $job.build.log | head -30; exit 1; }
  rm -f $job.aux $job.nav $job.snm $job.toc $job.out $job.vrb $job.log $job.build.log
done
echo "$(pwd)/slides.pdf"; echo "$(pwd)/notes.pdf"
