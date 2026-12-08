#!/bin/sh
# Steps 1, 4, 5 (Henry): tiles, U-Net, test. Same look as the 8 Dec weekly deck.
#   sh windtiles/slides/2026-12-08-steps-1-4-5/build.sh  -> slides.pdf (to show) + notes.pdf (what to say)
# Numbers: ../2026-12-08/numbers.tex and its figures. Tile crops: make_assets.py.
cd "$(dirname "$0")" || exit 1
PATH="/Library/TeX/texbin:$PATH"; export PATH
[ -f tile_grid.png ] || ../../.venv/bin/python make_assets.py > /dev/null || exit 1
for job in slides notes; do
  if [ $job = notes ]; then src='\def\withnotes{}\input{slides}'; else src='\input{slides}'; fi
  pdflatex -interaction=nonstopmode -halt-on-error -jobname=$job "$src" > $job.build.log 2>&1 \
    && pdflatex -interaction=nonstopmode -halt-on-error -jobname=$job "$src" > $job.build.log 2>&1 \
    || { echo "LaTeX FAILED ($job), see $job.build.log"; grep -A5 '^!' $job.build.log | head -30; exit 1; }
  grep -q "Overfull \\\\vbox" $job.log && echo "warning: a slide in $job overflows vertically"
  rm -f $job.aux $job.nav $job.snm $job.toc $job.out $job.vrb $job.log $job.build.log
done
echo "$(pwd)/slides.pdf"; echo "$(pwd)/notes.pdf"
