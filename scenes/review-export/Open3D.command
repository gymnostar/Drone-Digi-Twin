#!/bin/zsh
set -e
cd -- "${0:A:h}"
scene="${1:-turbine-reference}"
case "$scene" in
  turbine-reference) ;;
  *) print 'Choose turbine-reference'; exit 1 ;;
esac
apps=(/Applications/ParaView*.app(N))
if (( ${#apps} == 0 )); then
  print 'Install ParaView, then run this launcher again.'; exit 1
fi
exec "${apps[-1]}/Contents/MacOS/paraview" --state="$PWD/$scene.pvsm"
