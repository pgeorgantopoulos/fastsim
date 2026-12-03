#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
mkdir -p build/tex-cache
for turing_pass in 1 2; do
  TEXMFCACHE="$PWD/build/tex-cache" TEXMFVAR="$PWD/build/tex-cache" \
    lualatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
done
